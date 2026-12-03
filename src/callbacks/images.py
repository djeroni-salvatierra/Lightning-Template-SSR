from pathlib import Path

import lightning.pytorch as pl
import torch
from torch import Tensor, nn
from torchvision.utils import make_grid, save_image


def bicubic_upsample(low: Tensor, like: Tensor) -> Tensor:
    """Interpola ``low`` fins a la mida espacial de ``like``."""
    return nn.functional.interpolate(low, size=like.shape[-2:], mode="bicubic", align_corners=False)


class ImageLogger(pl.Callback):
    """Dibuixa a tensorboard la comparació Ref ~ Bic ~ Pred del primer batch de validació."""

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ) -> None:
        if batch_idx != 0 or trainer.sanity_checking:
            return
        high, low, pred = outputs["high"], outputs["low"], outputs["pred"]
        # Tant `pred` (pel residu) com la bicúbica (per petits *overshoots* prop de vores)
        # poden sortir lleugerament de [0, 1]; clamp(0, 1) evita valors invàlids a TensorBoard.
        rows = torch.cat([high, bicubic_upsample(low, like=high), pred], dim=3).clamp(0, 1)
        grid = make_grid(rows.cpu(), nrow=1)
        trainer.logger.experiment.add_image("Image comparison: Ref ~ Bic ~ Pred", grid, trainer.current_epoch)


class ImageSaver(pl.Callback):
    """Guarda a disc, per a cada imatge de test, la predicció, la baixa resolució i la bicúbica."""

    def __init__(self, output_dir: str | Path) -> None:
        super().__init__()
        self.output_dir = Path(output_dir)

    def on_test_start(self, trainer, pl_module) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0) -> None:
        low, pred = outputs["low"], outputs["pred"]
        save_image(pred, self.output_dir / f"{batch_idx}_out.png")
        save_image(low, self.output_dir / f"{batch_idx}_low.png")
        save_image(bicubic_upsample(low, like=pred), self.output_dir / f"{batch_idx}_bic.png")
