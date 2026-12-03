from torch import Tensor, nn

from src.models.layers.residual import ResBlock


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
        """Construeix les capes de ``SRNet`` (upsampling entrenable + cos residual)."""
        super().__init__()
        self.sampling = sampling

        # ConvTranspose2d "pinta" un filtre de mida `up_kernel` per cada píxel d'entrada:
        #   - stride=sampling: separa cada píxel en `s` posicions (marca l'escala x2/x4/x8).
        #   - kernel_size=2*s+1: prou ample perquè els filtres veïns se solapin sense salts.
        #   - padding=up_kernel//2: retalla els extrems sobrants de la sortida expandida.
        #   - output_padding=s-1: afegeix els píxels finals a la vora dreta/inferior perquè
        #     una entrada (H, W) surti sempre amb mida exacta (H*s, W*s).
        up_kernel = 2 * sampling + 1
        self.upsample = nn.ConvTranspose2d(
            channels,
            channels,
            kernel_size=up_kernel,
            stride=sampling,
            padding=up_kernel // 2,
            output_padding=sampling - 1,
        )
        # Projecta la imatge pujada (3 canals RGB) a un espai intern ric de `features` canals.
        self.add_features = nn.Conv2d(channels, features, kernel_size, padding=kernel_size // 2)
        # Cos profund de la xarxa: cadena de blocs residuals mantenint sempre mida i canals.
        self.residual = nn.Sequential(*[ResBlock(features, kernel_size) for _ in range(blocks)])
        # Torna dels `features` canals interns als `channels` de sortida (el residu RGB).
        self.obtain_channels = nn.Conv2d(features, channels, kernel_size, padding=kernel_size // 2)

    def forward(self, low: Tensor) -> Tensor:
        """Prediu la imatge d'alta resolució sumant el residu après a la interpolació bicúbica."""
        # Base segura: interpolació bicúbica fixa fins a la resolució final.
        bic = nn.functional.interpolate(low, scale_factor=self.sampling, mode="bicubic", align_corners=False)
        # Branca entrenable: puja `low` amb pesos apresos i n'extreu els detalls d'alta freqüència.
        features = self.add_features(self.upsample(low))
        features = self.residual(features)
        # Aprenentatge residual global: la xarxa només ha de predir la diferència respecte a `bic`.
        return bic + self.obtain_channels(features)
