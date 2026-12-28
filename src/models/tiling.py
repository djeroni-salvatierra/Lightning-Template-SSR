"""Inferència per rajoles solapades (overlapping tiled inference) per a imatges d'alta resolució.

Per què cal aquest mòdul?
    ``SRNet`` fa l'upsampling al principi de la xarxa i executa tots els ``ResBlock`` (128 canals
    per defecte) a resolució completa d'alta resolució. En una imatge 2K com ``2040x2040``, un sol
    tensor d'activacions en ``float32`` ocupa ~2,0 GiB (``128 * 2040 * 2040 * 4 B``), i dins un
    ``ResBlock`` en coexisteixen fins a tres (~6,0 GiB), superant els 6 GiB de VRAM d'una RTX 3060
    fins i tot durant ``test`` sense gradients.

Com evita les costures (seams) entre rajoles?
    Cada rajola d'entrada s'amplia amb un marge de context (``tile_overlap`` en píxels HR) que
    cobreix el radi del camp receptiu de la xarxa. Per a ``SRNet`` amb ``kernel_size=k`` (3 per
    defecte), cada convolució afegeix ``(k - 1) // 2`` píxels HR de radi per banda:
        - ``upsample`` (``ConvTranspose2d``, nucli ``2*s + 1``): ``s`` px HR
        - ``add_features`` (1 conv): ``(k - 1) // 2`` px HR
        - ``residual`` (``blocks`` x ``ResBlock``, 2 convs cadascun): ``2 * blocks * ((k - 1) // 2)``
        - ``obtain_channels`` (1 conv): ``(k - 1) // 2`` px HR
    Total: ``R_HR = sampling + (2 * blocks + 2) * ((k - 1) // 2)``.
    Quan ``tile_overlap=None``, ``recommended_tile_overlap`` inspecciona automàticament les capes
    de la xarxa (tenint en compte ``kernel_size``, ``dilation``, ``blocks`` i ``sampling``) i
    triarà un marge segur arrodonit a múltiple de ``scale``. Un cop processada la rajola, aquest
    marge es descarta i només es copia la regió interior vàlida.
"""

import math

import torch
from torch import Tensor, nn


def _pair(value: int | tuple[int, int]) -> tuple[int, int]:
    return (value, value) if isinstance(value, int) else value


def estimate_receptive_radius(net: nn.Module, scale: int) -> int:
    """Estima el radi màxim del camp receptiu (en píxels HR) inspeccionant les capes de ``net``.

    Té en compte ``kernel_size`` i ``dilation`` de totes les capes ``Conv2d`` i
    ``ConvTranspose2d``. Si la xarxa conté ``PixelShuffle`` (arquitectura *post-upsampling*),
    escala el radi de les convolucions per ``scale`` perquè operen en baixa resolució.
    """
    conv_radius = 0
    deconv_radius = 0
    has_pixel_shuffle = any(isinstance(m, nn.PixelShuffle) for m in net.modules())

    for module in net.modules():
        if isinstance(module, nn.Conv2d):
            kh, kw = _pair(module.kernel_size)
            dh, dw = _pair(module.dilation)
            # Un nucli k té 1 píxel central i (k-1)//2 veïns per banda (multiplicat per dilation).
            # En posar capes una darrere l'altra, el radi total és la suma de cada capa.
            conv_radius += max(((kh - 1) * dh) // 2, ((kw - 1) * dw) // 2)
        elif isinstance(module, nn.ConvTranspose2d):
            kh, kw = _pair(module.kernel_size)
            dh, dw = _pair(module.dilation)
            # En SRNet, up_kernel = 2*sampling + 1, així que ((2*s + 1) - 1) // 2 = sampling.
            deconv_radius += max(((kh - 1) * dh) // 2, ((kw - 1) * dw) // 2)

    if has_pixel_shuffle:
        # Si l'upsampling és al final (PixelShuffle), les Conv2d operen en baixa resolució:
        # 1 píxel de radi en LR equival a `scale` píxels en HR.
        conv_radius *= scale

    return conv_radius + deconv_radius


def recommended_tile_overlap(net: nn.Module, scale: int, min_overlap: int = 32) -> int:
    """Calcula un ``tile_overlap`` segur (en px HR, múltiple de ``scale``) per a ``net``."""
    # min_overlap actua com a coixí de seguretat (per si una xarxa té capes no convolucionals
    # com nn.Upsample que estimate_receptive_radius no compta) amb un cost computacional mínim.
    radius = max(estimate_receptive_radius(net, scale), min_overlap)
    # Arrodonim cap amunt al següent múltiple de `scale` perquè pad_lr sigui enter.
    return math.ceil(radius / scale) * scale


def tiled_forward(
    net: nn.Module,
    low: Tensor,
    scale: int,
    tile_size: int | None = 512,
    tile_overlap: int | None = None,
) -> Tensor:
    """Executa ``net(low)`` dividint la imatge en rajoles solapades si supera ``tile_size``.

    Args:
        net: model de superresolució que transforma ``(B, C_in, H_lr, W_lr)`` en
            ``(B, C_out, H_lr * scale, W_lr * scale)``.
        low: tensor d'entrada de baixa resolució amb forma ``(B, C_in, H_lr, W_lr)``.
        scale: factor d'augment espacial entre baixa i alta resolució (p. ex. 1, 2, 4 o 8).
        tile_size: mida màxima (en píxels d'alta resolució) de cada rajola útil. Si és ``None``
            o la imatge sencera hi cap, executa ``net(low)`` directament.
        tile_overlap: marge de context afegit a cada costat de la rajola (en píxels d'alta
            resolució). Si és ``None``, es calcula automàticament segons el camp receptiu de
            ``net`` (``kernel_size``, ``blocks``, ``dilation`` i ``scale``).

    Returns:
        Tensor d'alta resolució de mida ``(B, C_out, H_lr * scale, W_lr * scale)``.
    """
    if scale <= 0:
        raise ValueError(f"El factor scale ha de ser positiu, no {scale}")
    if tile_size is None:
        return net(low)
    if tile_size <= 0 or tile_size % scale != 0:
        raise ValueError(f"tile_size ({tile_size}) ha de ser positiu i múltiple de scale={scale}")

    overlap = recommended_tile_overlap(net, scale) if tile_overlap is None else tile_overlap
    if overlap < 0 or overlap % scale != 0:
        raise ValueError(f"tile_overlap ({overlap}) ha de ser >= 0 i múltiple de scale={scale}")

    b, _, h_lr, w_lr = low.shape
    h_hr, w_hr = h_lr * scale, w_lr * scale

    # Camí ràpid: si tota la imatge cap dins una única rajola, no cal dividir-la.
    if h_hr <= tile_size and w_hr <= tile_size:
        return net(low)

    tile_lr = tile_size // scale
    pad_lr = overlap // scale

    # Reservem `output` a partir del nombre de canals reals de la primera rajola (suporta C_out != C_in,
    # p. ex. SSRNet 3 -> 31), mantenint el dtype de `low` (float32) encara que `net` usi 16-mixed.
    output: Tensor | None = None

    for y0_lr in range(0, h_lr, tile_lr):
        y1_lr = min(y0_lr + tile_lr, h_lr)
        # Ampliem la finestra d'entrada amb `pad_lr` dins els límits de la imatge.
        iy0 = max(y0_lr - pad_lr, 0)
        iy1 = min(y1_lr + pad_lr, h_lr)

        for x0_lr in range(0, w_lr, tile_lr):
            x1_lr = min(x0_lr + tile_lr, w_lr)
            ix0 = max(x0_lr - pad_lr, 0)
            ix1 = min(x1_lr + pad_lr, w_lr)

            tile_out = net(low[:, :, iy0:iy1, ix0:ix1])
            if output is None:
                output = torch.empty(
                    (b, tile_out.size(1), h_hr, w_hr), device=low.device, dtype=low.dtype
                )

            # Descartem el marge de context (que pot tenir efectes de vora) i copiem només
            # la regió interior corresponent a [y0_lr:y1_lr, x0_lr:x1_lr].
            cy0 = (y0_lr - iy0) * scale
            cy1 = cy0 + (y1_lr - y0_lr) * scale
            cx0 = (x0_lr - ix0) * scale
            cx1 = cx0 + (x1_lr - x0_lr) * scale

            output[:, :, y0_lr * scale : y1_lr * scale, x0_lr * scale : x1_lr * scale] = (
                tile_out[:, :, cy0:cy1, cx0:cx1].to(output.dtype)
            )

    assert output is not None
    return output
