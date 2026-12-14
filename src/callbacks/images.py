from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import torch
from torch import Tensor, nn
from torchvision.utils import make_grid, save_image


def bicubic_upsample(low: Tensor, like: Tensor) -> Tensor:
    """Interpola ``low`` fins a la mida espacial de ``like``."""
    if low.shape[-2:] == like.shape[-2:]:
        return low
    return nn.functional.interpolate(low, size=like.shape[-2:], mode="bicubic", align_corners=False)


def to_visual_rgb(tensor: Tensor, srf: Tensor | None = None, gamma: float = 2.2) -> Tensor:
    """Converteix un tensor RGB (3 canals) o multiespectral (C > 3) a RGB visual en [0, 1]."""
    c = tensor.size(1)
    if c == 3:
        return tensor.clamp(0.0, 1.0)
    if srf is not None and c == srf.size(1):
        # Projectem les 31 bandes a RGB lineal amb la matriu SRF i apliquem correcció gamma
        # (1 / 2.2) perquè la imatge es vegi amb brillantor i contrast naturals a pantalla.
        srf_t = srf.to(device=tensor.device, dtype=torch.float32)
        rgb = torch.einsum("rc,bchw->brhw", srf_t, tensor.float().clamp(0.0, 1.0))
        return rgb.clamp(1e-6, 1.0).pow(1.0 / gamma)
    # Fallback sense SRF: tres bandes equiespaiades (vermell, verd, blau aproximats).
    indices = [25, 14, 5] if c >= 26 else [c - 1, c // 2, 0]
    return tensor[:, indices].float().clamp(0.0, 1.0)


class ImageLogger(pl.Callback):
    """Dibuixa a tensorboard la comparació visual del primer batch de validació."""

    def __init__(self, srf: Tensor | None = None) -> None:
        super().__init__()
        self.srf = srf

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ) -> None:
        if batch_idx != 0 or trainer.sanity_checking:
            return
        high, low, pred = outputs["high"], outputs["low"], outputs["pred"]
        if high.size(1) == 3:
            # Tant `pred` (pel residu) com la bicúbica (per petits *overshoots* prop de vores)
            # poden sortir lleugerament de [0, 1]; clamp(0, 1) evita valors invàlids a TensorBoard.
            rows = torch.cat([high, bicubic_upsample(low, like=high), pred], dim=3).clamp(0, 1)
            tag = "Image comparison: Ref ~ Bic ~ Pred"
        else:
            ref_rgb = to_visual_rgb(high, self.srf)
            inp_rgb = bicubic_upsample(to_visual_rgb(low, self.srf), like=high)
            pred_rgb = to_visual_rgb(pred, self.srf)
            rows = torch.cat([ref_rgb, inp_rgb, pred_rgb], dim=3).clamp(0, 1)
            tag = "Image comparison: Ref ~ Input ~ Pred"

        grid = make_grid(rows.cpu(), nrow=1)
        trainer.logger.experiment.add_image(tag, grid, trainer.current_epoch)


class ImageSaver(pl.Callback):
    """Guarda a disc les imatges resultants de test (PNGs en RGB, o pseudo-RGB + cub .npy en SSR)."""

    def __init__(self, output_dir: str | Path, srf: Tensor | None = None) -> None:
        super().__init__()
        self.output_dir = Path(output_dir)
        self.srf = srf

    def on_test_start(self, trainer, pl_module) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0) -> None:
        high, low, pred = outputs["high"], outputs["low"], outputs["pred"]
        if pred.size(1) == 3:
            save_image(pred.clamp(0, 1), self.output_dir / f"{batch_idx}_out.png")
            save_image(low.clamp(0, 1), self.output_dir / f"{batch_idx}_low.png")
            save_image(bicubic_upsample(low, like=pred).clamp(0, 1), self.output_dir / f"{batch_idx}_bic.png")
        else:
            # En SSR guardem tant la vista pseudo-RGB (PNG per inspecció visual) com el cub
            # multiespectral complet de 31 bandes en float32 (.npy) per a anàlisi quantitativa.
            save_image(to_visual_rgb(pred, self.srf), self.output_dir / f"{batch_idx}_out_rgb.png")
            save_image(to_visual_rgb(high, self.srf), self.output_dir / f"{batch_idx}_ref_rgb.png")
            save_image(
                bicubic_upsample(to_visual_rgb(low, self.srf), like=pred),
                self.output_dir / f"{batch_idx}_in_rgb.png",
            )
            cube_np = pred.squeeze(0).detach().cpu().numpy().astype(np.float32)
            np.save(self.output_dir / f"{batch_idx}_out.npy", cube_np)
