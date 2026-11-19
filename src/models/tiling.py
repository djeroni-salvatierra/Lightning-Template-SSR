"""Inferència per rajoles solapades (overlapping tiled inference) per a imatges d'alta resolució.

Per què cal aquest mòdul?
    ``SRNet`` fa l'upsampling al principi de la xarxa i executa tots els ``ResBlock`` (128 canals
    per defecte) a resolució completa d'alta resolució. En una imatge 2K com ``2040x2040``, un sol
    tensor d'activacions en ``float32`` ocupa ~2,0 GiB (``128 * 2040 * 2040 * 4 B``), i dins un
    ``ResBlock`` en coexisteixen fins a tres (~6,0 GiB), superant els 6 GiB de VRAM d'una RTX 3060
    fins i tot durant ``test`` sense gradients.

Com evita les costures (seams) entre rajoles?
    Cada rajola d'entrada s'amplia amb un marge de context (``tile_overlap`` en píxels HR) que
    cobreix el camp receptiu efectiu de la xarxa (~24 px HR amb ``blocks=3, sampling=8`` i ~26 px
    amb ``blocks=8, sampling=4``). Un cop processada la rajola, es descarta aquest marge solapat i
    només es copia la regió interior vàlida, aconseguint una sortida equivalent a processar tota
    la imatge d'un sol cop però consumint una fracció mínima de VRAM.
"""

import torch
from torch import Tensor, nn


def tiled_forward(
    net: nn.Module,
    low: Tensor,
    scale: int,
    tile_size: int | None = 512,
    tile_overlap: int = 32,
) -> Tensor:
    """Executa ``net(low)`` dividint la imatge en rajoles solapades si supera ``tile_size``.

    Args:
        net: model de superresolució que transforma ``(B, C, H_lr, W_lr)`` en
            ``(B, C, H_lr * scale, W_lr * scale)``.
        low: tensor d'entrada de baixa resolució amb forma ``(B, C, H_lr, W_lr)``.
        scale: factor d'augment espacial entre baixa i alta resolució (p. ex. 2, 4 o 8).
        tile_size: mida màxima (en píxels d'alta resolució) de cada rajola útil. Si és ``None``
            o la imatge sencera hi cap, executa ``net(low)`` directament.
        tile_overlap: marge de context afegit a cada costat de la rajola (en píxels d'alta
            resolució) per eliminar artefactes de vora entre rajoles. Ha de ser múltiple de ``scale``.

    Returns:
        Tensor d'alta resolució de mida ``(B, C, H_lr * scale, W_lr * scale)``.
    """
    if scale <= 0:
        raise ValueError(f"El factor scale ha de ser positiu, no {scale}")
    if tile_size is None:
        return net(low)
    if tile_size <= 0 or tile_size % scale != 0:
        raise ValueError(f"tile_size ({tile_size}) ha de ser positiu i múltiple de scale={scale}")
    if tile_overlap < 0 or tile_overlap % scale != 0:
        raise ValueError(f"tile_overlap ({tile_overlap}) ha de ser >= 0 i múltiple de scale={scale}")

    b, c, h_lr, w_lr = low.shape
    h_hr, w_hr = h_lr * scale, w_lr * scale

    # Camí ràpid: si tota la imatge cap dins una única rajola, no cal dividir-la.
    if h_hr <= tile_size and w_hr <= tile_size:
        return net(low)

    tile_lr = tile_size // scale
    pad_lr = tile_overlap // scale

    # Reservem la sortida en el dtype de `low` (float32) perquè mantingui precisió completa encara
    # que dins `net(...)` s'executi autocast en float16 (`precision: 16-mixed`).
    output = torch.empty((b, c, h_hr, w_hr), device=low.device, dtype=low.dtype)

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

            # Descartem el marge de context (que pot tenir efectes de vora) i copiem només
            # la regió interior corresponent a [y0_lr:y1_lr, x0_lr:x1_lr].
            cy0 = (y0_lr - iy0) * scale
            cy1 = cy0 + (y1_lr - y0_lr) * scale
            cx0 = (x0_lr - ix0) * scale
            cx1 = cx0 + (x1_lr - x0_lr) * scale

            output[:, :, y0_lr * scale : y1_lr * scale, x0_lr * scale : x1_lr * scale] = (
                tile_out[:, :, cy0:cy1, cx0:cx1].to(output.dtype)
            )

    return output
