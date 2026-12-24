import os

import torch

from cc2cc.utils.helper.runtime.env_var import EDGE_SIZE

from cc2cc.utils.model.model_utils.model_dense import DenseNet
from cc2cc.utils.model.model_utils.model_transformer import Transformer
from cc2cc.utils.model.model_utils.model_e3nn_correct import E3nn


class _ProjectedE3nn(E3nn):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        basis = torch.eye(self.input_level, dtype=torch.float64, device="cpu")
        self.register_buffer("channel_basis", basis[:, None, :], persistent=False)

    def forward(self, f_in):
        # The tensor product is linear in the input. Project the channel basis
        # once per cube position instead of expanding weights over every grid.
        weights = self.radial(self.radii)
        kernel = self.tp1(self.channel_basis, self.sh, weights)
        kernel = kernel.transpose(0, 1).flatten(0, 1)
        hidden = (f_in.flatten(-2) @ kernel) / self.cube_size
        return self.readout(hidden.unsqueeze(-2))


class Model(torch.nn.Module):
    """Four-channel mixed model with decoupled signed raw gates and neural blend."""

    def __init__(self):
        super().__init__()

        self.cube_type = "cube"
        self.cube_size = EDGE_SIZE**3
        self.cube_middle = (self.cube_size - 1) // 2
        self.input_level = 4
        self.before_weight = False
        self.lmax = 0
        self.flat_size = self.input_level * self.cube_size

        e3nn_args = {
            "cube_type": self.cube_type,
            "cube_size": self.cube_size,
            "input_level": self.input_level,
            "lmax": self.lmax,
        }
        projection = os.environ.get("DFT2CC_GATE_PROJECTION", "0")
        if projection not in ("0", "1"):
            raise ValueError("DFT2CC_GATE_PROJECTION must be 0 or 1")
        conv = _ProjectedE3nn if projection == "1" else E3nn
        for i in range(1, self.input_level + 1):
            setattr(self, f"conv{i}", conv(**e3nn_args))

        self.predictor = Transformer(
            d_model=self.cube_size,
            seq_len=self.input_level,
            num_layer=5,
            qkv_bias=False,
            ffn_bias=False,
            mlp_ratio=1,
            atte_actv="gelu",
        ).to(device="cpu", dtype=torch.float64)

        self.densenet = DenseNet(
            d_model=self.flat_size,
            mlp=108,
            depth=5,
            dense_bias=False,
            if_skip_connection_dense=1,
            dense_actv="gelu",
        ).to(device="cpu", dtype=torch.float64)

        self.densenet_center = DenseNet(
            d_model=self.input_level,
            mlp=108,
            depth=5,
            dense_bias=False,
            if_skip_connection_dense=1,
            drop_rate=0,
            dense_actv="gelu",
        ).to(device="cpu", dtype=torch.float64)

        # Signed bounded raw-channel gate decouples DFT add/subtract from neural blend.
        self.raw_gate = torch.nn.Linear(
            self.flat_size,
            self.input_level,
            device="cpu",
            dtype=torch.float64,
        )
        torch.nn.init.zeros_(self.raw_gate.bias)
        self.raw_scale = torch.nn.Parameter(
            torch.ones(self.input_level, dtype=torch.float64, device="cpu")
        )

        self.neural_gate = torch.nn.Linear(
            self.flat_size,
            1,
            device="cpu",
            dtype=torch.float64,
        )
        torch.nn.init.zeros_(self.neural_gate.bias)

    def forward(self, x):
        x_center = x[:, :, self.cube_middle]
        x_in = x.permute(0, 2, 1).contiguous()

        x_cube = torch.cat(
            tuple(
                (getattr(self, f"conv{i}"))(x_in)
                for i in range(1, self.input_level + 1)
            ),
            dim=-2,
        )
        cube_flat = x_cube.reshape(-1, self.flat_size)

        raw_weights = torch.tanh(self.raw_gate(cube_flat)) * self.raw_scale
        blend = torch.sigmoid(self.neural_gate(cube_flat))

        x_cube = self.densenet(self.predictor(x_cube).reshape(-1, self.flat_size))
        center_values = x_center.reshape(-1, self.input_level)
        x_center = self.densenet_center(center_values)

        neural_out = blend * x_cube + (1.0 - blend) * x_center
        raw_out = (raw_weights * center_values).sum(dim=-1, keepdim=True)
        return neural_out + raw_out
