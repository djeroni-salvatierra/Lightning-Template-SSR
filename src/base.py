from collections.abc import Callable, Iterable
from typing import Any

import lightning.pytorch as pl
from torch import Tensor, nn
from torch.optim import Optimizer
from torchmetrics import MetricCollection
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

from src.models.tiling import tiled_forward

Batch = tuple[Tensor, Tensor]  # (alta resolució, baixa resolució)


class Experiment(pl.LightningModule):
    """Defineix què vol dir entrenar i avaluar un model de super resolució.

    Rep les peces ja construïdes: no sap res de fitxers de configuració, de manera que es
    pot crear a mà en un notebook o en un test.

    Args:
        net: xarxa que transforma la imatge de baixa resolució en una d'alta.
        loss: funció de pèrdua entre la predicció i la referència.
        optimizer: funció que, donats els paràmetres de la xarxa, torna l'optimitzador.
        tile_size: mida màxima de rajola (en px HR) en validació/test per evitar OOM amb
            imatges 2K. Si és ``None``, processa la imatge sencera d'un sol cop.
        tile_overlap: marge de context solapat entre rajoles (en px HR). Si és ``None``,
            es calcula automàticament segons el camp receptiu del model.
        metrics: col·lecció de mètriques a registrar en validació i test. Si és ``None``,
            usa PSNR i SSIM estàndard per a RGB.
        scheduler: funció opcional que, donat l'optimitzador, retorna un ``lr_scheduler``.
    """

    def __init__(
        self,
        net: nn.Module,
        loss: nn.Module,
        optimizer: Callable[[Iterable[nn.Parameter]], Optimizer],
        tile_size: int | None = 512,
        tile_overlap: int | None = None,
        metrics: MetricCollection | None = None,
        scheduler: Callable[[Optimizer], Any] | None = None,
    ) -> None:
        """Inicialitza l'experiment amb el model, la funció de pèrdua, l'optimitzador i les mètriques."""
        super().__init__()
        self.net = net
        self.loss = loss
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap

        # Col·lecció de mètriques (per defecte PSNR i SSIM RGB; en SSR s'injecta build_ssr_metrics)
        if metrics is None:
            metrics = MetricCollection(
                {
                    "PSNR": PeakSignalNoiseRatio(data_range=1.0),
                    "SSIM": StructuralSimilarityIndexMeasure(data_range=1.0),
                }
            )
        # Clonam les mètriques per separar els acumuladors de validació i test
        self.validation_metrics = metrics.clone(postfix="/validation")
        self.test_metrics = metrics.clone(postfix="/test")

    def forward(self, low: Tensor) -> Tensor:
        """Executa la passada endavant del model sobre una imatge de baixa resolució."""
        return self.net(low)

    def predict_eval(self, low: Tensor, high: Tensor) -> Tensor:
        """Prediu en validació/test usant inferència per rajoles per no exhaurir la VRAM en 2K."""
        # Deduïm el factor d'escala directament de les dimensions per no acoblar Experiment a SRNet.
        scale = high.size(-1) // low.size(-1)
        return tiled_forward(
            self.net,
            low,
            scale=scale,
            tile_size=self.tile_size,
            tile_overlap=self.tile_overlap,
        )

    def training_step(self, batch: Batch, batch_idx: int) -> Tensor:
        """Calcula i registra la pèrdua d'un batch d'entrenament."""
        high, low = batch
        loss = self.loss(self(low), high)
        # on_epoch=True: Lightning en fa la mitjana de tot l'epoch i l'escriu a tensorboard
        self.log("loss/train", loss, on_step=False, on_epoch=True, batch_size=high.size(0))
        return loss

    def validation_step(self, batch: Batch, batch_idx: int) -> dict[str, Tensor]:
        """Avalua un batch de validació, registra la pèrdua i les mètriques, i retorna les imatges."""
        high, low = batch
        # Convertim a float32: amb precision="16-mixed", la xarxa pot retornar float16; forçar
        # float32 evita pèrdua de precisió a PSNR/SSIM i errors de tipus a ImageLogger/ImageSaver.
        pred = self.predict_eval(low, high).float()
        high_f32 = high.float()
        # Registra el resultat de la funció loss
        self.log("loss/validation", self.loss(pred, high_f32), prog_bar=True, batch_size=high.size(0))
        # Retallam la predicció a [0, 1] per calcular PSNR i SSIM dins del rang vàlid
        self.validation_metrics.update(pred.clamp(0, 1), high_f32)
        # Registra múltiples mètriques d'un sol cop a partir de MetricCollection
        # Internament fa un self.log per a cada entrada
        self.log_dict(self.validation_metrics)
        # El que es torna aquí arriba als callbacks (vegeu callbacks/images.py)
        return {"high": high_f32, "low": low.float(), "pred": pred}

    def test_step(self, batch: Batch, batch_idx: int) -> dict[str, Tensor]:
        """Avalua un batch de test, registra les mètriques i retorna les imatges per desar-les."""
        high, low = batch
        # Convertim a float32 per les mateixes raons que a validation_step (16-mixed -> PSNR/SSIM/PNG).
        pred = self.predict_eval(low, high).float()
        high_f32 = high.float()
        # Retallam la predicció a [0, 1] per calcular PSNR i SSIM dins del rang vàlid
        self.test_metrics.update(pred.clamp(0, 1), high_f32)
        self.log_dict(self.test_metrics)
        return {"high": high_f32, "low": low.float(), "pred": pred}

    def configure_optimizers(self) -> Optimizer | dict[str, Any]:
        """Construeix i retorna l'optimitzador (i opcionalment el scheduler) del model."""
        opt = self.optimizer_factory(self.parameters())
        if self.scheduler_factory is None:
            return opt
        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": self.scheduler_factory(opt),
                "interval": "epoch",
            },
        }
