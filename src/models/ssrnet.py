"""CNN residual per a Superresolució Espectral (SSR / LSSR)."""

import torch.nn.functional as F
from torch import Tensor, nn


class ChannelAttention(nn.Module):
    """Atenció espectral lleugera (Squeeze-and-Excitation) per ponderar canals segons el context global."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        # Resumeix cada mapa d'activacions (H, W) en un únic escalar mitjà per canal.
        self.pool = nn.AdaptiveAvgPool2d(1)
        # Xarxa coll d'ampolla 1x1 que aprèn quins canals/bandes són més rellevants en cada escena
        # i els assigna un pes entre 0 i 1 (Sigmoid).
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Multiplica cada canal pel seu pes après d'importància espectral."""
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
        # GELU és suau a prop de zero i evita que les neurones morin com passa sovint amb ReLU.
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size, padding=padding)
        self.ca = ChannelAttention(channels) if use_ca else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """Calcula ``x + CA(Conv2(GELU(Conv1(x))))`` preservant tant valors positius com negatius."""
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
        # Equivalent espectral del `bic + residu` de SRNet: una convolució 1x1 aprèn la projecció
        # lineal base 3 -> 31 píxel a píxel, i els blocs residuals només hi afegeixen detalls.
        self.spectral_skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        # Expandeix l'entrada RGB (3 canals) a un espai latent ric de `features` canals (96).
        self.in_proj = nn.Conv2d(in_channels, features, kernel_size, padding=padding)
        # Cadena de blocs residuals amb Channel Attention:
        #   1) En apilar `blocks=8`, el camp receptiu creix fins a 37x37 px i cada bloc només
        #      aprèn un refinament incremental petit sobre l'anterior.
        #   2) Tenir CA a CADA bloc filtra i repondera els 96 canals a cada nivell d'abstracció
        #      (vores bàsiques als primers blocs -> materials complexos als darrers) amb només ~1,4%
        #      més de pesos, evitant arrossegar soroll cap endavant.
        #   3) La connexió `x + res` (sense ReLU final) dóna derivada `1 + f'(x)`: en encadenar
        #      blocs (y_2 = y_1 + f_2(y_1)), les derivades es multipliquen ((1+f_2')*(1+f_1') = 1 + ...),
        #      així que el terme directe sempre és `1` (mai `2` ni `8`) i el gradient viatja sense
        #      esvair-se ni explotar des de l'últim bloc fins al primer (gradients sans).
        self.body = nn.Sequential(
            *[SpectralResBlock(features, kernel_size=kernel_size, use_ca=use_ca) for _ in range(blocks)]
        )
        # Projecta de nou els `features` canals interns cap a les 31 bandes de sortida.
        self.out_proj = nn.Conv2d(features, out_channels, kernel_size, padding=padding)

    def forward(self, low: Tensor) -> Tensor:
        """Transforma ``[B, 3, H/r, W/r]`` en ``[B, 31, H, W]`` sumant el residu al skip lineal."""
        # En SSR pura (sampling=1) l'entrada ja té mida HxW; en LSSR (sampling>1) la pugem abans.
        x = (
            F.interpolate(low, scale_factor=self.sampling, mode="bicubic", align_corners=False)
            if self.sampling > 1
            else low
        )
        skip = self.spectral_skip(x)
        res = self.out_proj(self.body(self.in_proj(x)))
        return skip + res
