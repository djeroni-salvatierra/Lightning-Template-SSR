from torch import Tensor, nn

from superres.models.layers.residual import ResBlock


class SRNet(nn.Module):
    """Xarxa de super resolució que aprèn el residu respecte a la interpolació bicúbica.

    Args:
        sampling: factor d'augment de resolució.
        features: nombre de canals interns dels blocs residuals.
        kernel_size: mida del nucli de les convolucions.
        blocks: nombre de blocs residuals.
        channels: canals de la imatge (3 per a RGB).
    """

    def __init__(
        self, sampling: int, features: int = 64, kernel_size: int = 3, blocks: int = 3, channels: int = 3
    ) -> None:
        super().__init__()
        self.sampling = sampling
        up_kernel = 2 * sampling + 1
        self.upsample = nn.ConvTranspose2d(
            channels,
            channels,
            kernel_size=up_kernel,
            stride=sampling,
            padding=up_kernel // 2,
            output_padding=sampling - 1,
        )
        self.add_features = nn.Conv2d(channels, features, kernel_size, padding=kernel_size // 2)
        self.residual = nn.Sequential(*[ResBlock(features, kernel_size) for _ in range(blocks)])
        self.obtain_channels = nn.Conv2d(features, channels, kernel_size, padding=kernel_size // 2)

    def forward(self, low: Tensor) -> Tensor:
        bic = nn.functional.interpolate(low, scale_factor=self.sampling, mode="bicubic", align_corners=False)
        features = self.add_features(self.upsample(low))
        features = self.residual(features)
        return bic + self.obtain_channels(features)
