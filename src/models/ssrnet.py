"""CNN residual per a Superresolució Espectral (SSR / LSSR)."""

import torch.nn.functional as F
from torch import Tensor, nn


class ChannelAttention(nn.Module):
    """Atenció espectral lleugera (Squeeze-and-Excitation) per ponderar canals segons el context global."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        weights = self.mlp(self.pool(x))
        return x * weights


class SpectralResBlock(nn.Module):
    """Bloc residual estil EDSR (sense ReLU final) amb *Channel Attention* opcional.

    No posar ReLU després de ``res + x`` evita el problema de *Dying ReLU* en xarxes sense
    BatchNorm i permet propagar correccions positives i negatives lliurement.
    """

    def __init__(self, channels: int, kernel_size: int = 3, use_ca: bool = True) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(channels, channels, kernel_size, padding=padding)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size, padding=padding)
        self.ca = ChannelAttention(channels) if use_ca else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        res = self.conv2(self.act(self.conv1(x)))
        res = self.ca(res)
        return x + res


class SSRNet(nn.Module):
    """Xarxa CNN residual per a Superresolució Espectral (RGB -> cub multiespectral de 31 bandes).

    Funciona tant en **SSR pura** (``sampling=1``, mateixa resolució espacial ``H x W``) com en
    **LSSR** (``sampling > 1``, upsampling bicúbic inicial abans de la projecció espectral).

    Args:
        in_channels: canals d'entrada (3 per a RGB).
        out_channels: bandes espectrals de sortida (31 per a CAVE).
        features: canals interns dels blocs residuals.
        blocks: nombre de blocs ``SpectralResBlock``.
        kernel_size: mida del nucli de les convolucions espacials.
        sampling: factor d'augment espacial (1 per a SSR pura; 2, 4, 8 per a LSSR).
        use_ca: si és ``True``, activa *Channel Attention* dins de cada bloc residual.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 31,
        features: int = 96,
        blocks: int = 8,
        kernel_size: int = 3,
        sampling: int = 1,
        use_ca: bool = True,
    ) -> None:
        super().__init__()
        if sampling < 1:
            raise ValueError(f"sampling ha de ser >= 1, no {sampling}")
        self.sampling = sampling

        padding = kernel_size // 2
        # Skip espectral global: aprèn la projecció lineal base 3 -> 31 píxel a píxel.
        self.spectral_skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.in_proj = nn.Conv2d(in_channels, features, kernel_size, padding=padding)
        self.body = nn.Sequential(
            *[SpectralResBlock(features, kernel_size=kernel_size, use_ca=use_ca) for _ in range(blocks)]
        )
        self.out_proj = nn.Conv2d(features, out_channels, kernel_size, padding=padding)

    def forward(self, low: Tensor) -> Tensor:
        x = (
            F.interpolate(low, scale_factor=self.sampling, mode="bicubic", align_corners=False)
            if self.sampling > 1
            else low
        )
        skip = self.spectral_skip(x)
        res = self.out_proj(self.body(self.in_proj(x)))
        return skip + res
