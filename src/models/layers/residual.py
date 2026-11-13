from torch import Tensor, nn


class ResBlock(nn.Module):
    """Bloc residual: conv -> ReLU -> conv, més la connexió directa amb l'entrada."""

    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size // 2)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size // 2)

    def forward(self, x: Tensor) -> Tensor:
        res = self.conv1(x)
        res = self.relu(res)
        res = self.conv2(res)
        return self.relu(res + x)
