"""Distance-aware E3nn with radii normalized by EDGE_LEN.

Import E3nn from this module to use spacing-normalized radial inputs.
The constructor and input/output shapes match model_e3nn_correct2, but
checkpoints are not interchangeable.
"""

from typing import cast

import torch
from e3nn import o3

from cc2cc.utils.helper.runtime.env_var import CUBE_MIDDLE, EDGE_LEN, EDGE_SIZE
from cc2cc.utils.model.model_utils.e3nn_projection import _ProjectedE3nn


class E3nn(_ProjectedE3nn):
    """Scalar readout with learned radial tensor-product weights.

    Radial dependence works even at lmax=0. The radial input is the distance
    from each grid point to the cube center, divided by EDGE_LEN.
    """

    def __init__(
        self,
        cube_type: str,
        cube_size: int,
        input_level: int,
        lmax: int,
        point_indices: torch.Tensor | None = None,
    ):
        super().__init__(input_level)
        self.input_level = input_level
        self.cube_type = cube_type
        self.cube_size = cube_size
        self.lmax = lmax

        if self.cube_type not in ("cube", "cube5"):
            raise NotImplementedError("Only cube and cube5 types are implemented.")
        if self.cube_type == "cube5" and point_indices is None:
            raise ValueError("cube5 requires explicit point indices.")

        axis = (
            torch.arange(EDGE_SIZE, dtype=torch.float64, device="cpu") - CUBE_MIDDLE
        ) * EDGE_LEN
        edge_vec = torch.stack(
            torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1
        ).reshape(EDGE_SIZE**3, 3)
        if point_indices is not None:
            edge_vec = edge_vec.index_select(0, point_indices)
        radii = torch.linalg.vector_norm(edge_vec, dim=-1, keepdim=True) / EDGE_LEN

        irreps_input = o3.Irreps(f"{self.input_level}x0e")
        hidden_irreps = o3.Irreps(
            "+".join(f"{self.input_level}x{i}e" for i in range(self.lmax + 1))
        )
        irreps_output = o3.Irreps(f"{self.cube_size}x0e")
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
        self.readout = o3.Linear(hidden_irreps, irreps_output)
        self.readout = self.readout.to(device="cpu", dtype=torch.float64)

        self.register_buffer("edge_vec", edge_vec, persistent=False)
        self.register_buffer("radii", radii, persistent=False)
        self.register_buffer("sh", sh, persistent=False)

    def forward(self, f_in: torch.Tensor) -> torch.Tensor:
        """Map [..., points, input_level] to [..., 1, cube_size].

        Inputs must follow point_indices order when a subset is selected.
        """
        weights = self.radial(self.radii)
        kernel = self.tp1(self.channel_basis, self.sh, weights)
        f_hidden = self._project(f_in, kernel) / self.sh.shape[0]
        return self.readout(f_hidden)
