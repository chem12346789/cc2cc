import torch


class _ProjectedE3nn(torch.nn.Module):
    def __init__(self, input_level: int):
        super().__init__()
        basis = torch.eye(input_level, dtype=torch.float64, device="cpu")
        self.register_buffer("channel_basis", basis[:, None, :], persistent=False)

    def _project(self, f_in: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        # The tensor product is linear in the input. Its channel-basis responses
        # are shared by every grid point, in (cube position, channel) order.
        matrix = kernel.transpose(0, 1).flatten(0, 1)
        return (f_in.flatten(-2) @ matrix).unsqueeze(-2)
