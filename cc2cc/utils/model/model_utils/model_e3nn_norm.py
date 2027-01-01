"""Distance- and angle-aware E3nn with smooth 1-homogeneous channel-norm readout.

Learned radial weights use distances normalized by EDGE_LEN. For l > 0, each
angular order is linearly mixed across channels without bias, reduced to a
cancellation-free smooth Euclidean norm, and merged linearly into scalar outputs.
"""

from typing import cast

import torch
from e3nn import o3

from cc2cc.utils.helper.runtime.env_var import CUBE_MIDDLE, EDGE_LEN, EDGE_SIZE
from cc2cc.utils.model.model_utils.e3nn_projection import _ProjectedE3nn


class E3nn(_ProjectedE3nn):
    """Scalar readout with learned radial weights and smooth equivariant norms."""

    def __init__(
        self,
        cube_type: str,
        cube_size: int,
        input_level: int,
        lmax: int,
        eps: float = 1e-8,
    ):
        super().__init__(input_level)
        self.input_level = input_level
        self.cube_type = cube_type
        self.cube_size = cube_size
        self.lmax = lmax
        self.eps = float(eps)

        if self.cube_type != "cube":
            raise NotImplementedError("Only cube type is implemented.")

        axis = (
            torch.arange(EDGE_SIZE, dtype=torch.float64, device="cpu") - CUBE_MIDDLE
        ) * EDGE_LEN
        edge_vec = torch.stack(
            torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1
        ).reshape(EDGE_SIZE**3, 3)
        radii = torch.linalg.vector_norm(edge_vec, dim=-1, keepdim=True) / EDGE_LEN

        irreps_input = o3.Irreps(f"{self.input_level}x0e")
        hidden_irreps = o3.Irreps(
            "+".join(
                f"{self.input_level}x{i}{'e' if i % 2 == 0 else 'o'}"
                for i in range(self.lmax + 1)
            )
        )
        irreps_sh = o3.Irreps.spherical_harmonics(lmax=self.lmax)
        sh = o3.spherical_harmonics(
            irreps_sh, edge_vec, normalize=True, normalization="component"
        )

        self.tp1 = o3.FullyConnectedTensorProduct(
            irreps_input,
            irreps_sh,
            hidden_irreps,
            shared_weights=False,
            internal_weights=False,
        )
        self.tp1.to(device="cpu", dtype=torch.float64)
        self.radial = torch.nn.Sequential(
            torch.nn.Linear(1, 16, device="cpu", dtype=torch.float64),
            torch.nn.GELU(),
            torch.nn.Linear(
                16, cast(int, self.tp1.weight_numel), device="cpu", dtype=torch.float64
            ),
        )

        self.head_0 = torch.nn.Linear(
            self.input_level,
            self.cube_size,
            bias=False,
            device="cpu",
            dtype=torch.float64,
        )
        self.ang_proj = torch.nn.ModuleList(
            [
                torch.nn.Linear(
                    self.input_level,
                    self.cube_size,
                    bias=False,
                    device="cpu",
                    dtype=torch.float64,
                )
                for _ in range(1, self.lmax + 1)
            ]
        )
        self.ang_head = torch.nn.ModuleList(
            [
                torch.nn.Linear(
                    self.cube_size,
                    self.cube_size,
                    bias=False,
                    device="cpu",
                    dtype=torch.float64,
                )
                for _ in range(1, self.lmax + 1)
            ]
        )

        self.register_buffer("edge_vec", edge_vec, persistent=False)
        self.register_buffer("radii", radii, persistent=False)
        self.register_buffer("sh", sh, persistent=False)

    def forward(self, f_in: torch.Tensor) -> torch.Tensor:
        """Map [..., EDGE_SIZE**3, input_level] to [..., 1, cube_size]."""
        weights = self.radial(self.radii)
        kernel = self.tp1(self.channel_basis, self.sh, weights)
        f_hidden = self._project(f_in, kernel) / self.sh.shape[0]

        c = self.input_level
        offset = c
        out = self.head_0(f_hidden[..., :offset])
        eps_sq = self.eps * self.eps
        for l_order, (proj_l, head_l) in enumerate(
            zip(self.ang_proj, self.ang_head), start=1
        ):
            dim_m = 2 * l_order + 1
            next_offset = offset + c * dim_m
            h_l = f_hidden[..., offset:next_offset].unflatten(-1, (c, dim_m))
            v_l = proj_l(h_l.transpose(-1, -2))
            norm_sq = v_l.square().mean(dim=-2)
            # Cancellation-free form of sqrt(norm_sq + eps^2) - eps; stays 0.0 in vacuum.
            q_l = norm_sq / (torch.sqrt(norm_sq + eps_sq) + self.eps)
            out = out + head_l(q_l)
            offset = next_offset
        return out
