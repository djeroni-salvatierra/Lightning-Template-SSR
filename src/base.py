from collections.abc import Callable, Iterable

import lightning.pytorch as pl
from torch import Tensor, nn
from torch.optim import Optimizer
from torchmetrics import MetricCollection
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

Batch = tuple[Tensor, Tensor]  # (alta resolució, baixa resolució)


class Experiment(pl.LightningModule):
    """Defineix què vol dir entrenar i avaluar un model de super resolució.

    Rep les peces ja construïdes: no sap res de fitxers de configuració, de manera que es
    pot crear a mà en un notebook o en un test.

    Args:
        net: xarxa que transforma la imatge de baixa resolució en una d'alta.
        loss: funció de pèrdua entre la predicció i la referència.
        optimizer: funció que, donats els paràmetres de la xarxa, torna l'optimitzador.
    """

    def __init__(
        self,
        net: nn.Module,
        loss: nn.Module,
        optimizer: Callable[[Iterable[nn.Parameter]], Optimizer],
    ) -> None:
        """Inicialitza l'experiment amb el model, la funció de pèrdua, l'optimitzador i les mètriques."""
        super().__init__()
        self.net = net
        self.loss = loss
        self.optimizer_factory = optimizer

        # Col·lecció de mètriques d'imatge (esperen valors normalitzats entre 0 i 1)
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
        pred = self(low)
        # Registra el resultat de la funció loss
        self.log("loss/validation", self.loss(pred, high), prog_bar=True, batch_size=high.size(0))
        # Retallam la predicció a [0, 1] per calcular PSNR i SSIM dins del rang vàlid
        self.validation_metrics.update(pred.clamp(0, 1), high)
        # Registra múltiples mètriques d'un sol cop a partir de MetricCollection
        # Internament fa un self.log per a cada entrada
        self.log_dict(self.validation_metrics)
        # El que es torna aquí arriba als callbacks (vegeu callbacks/images.py)
        return {"high": high, "low": low, "pred": pred}

    def test_step(self, batch: Batch, batch_idx: int) -> dict[str, Tensor]:
        """Avalua un batch de test, registra les mètriques i retorna les imatges per desar-les."""
        high, low = batch
        pred = self(low)
        # Retallam la predicció a [0, 1] per calcular PSNR i SSIM dins del rang vàlid
        self.test_metrics.update(pred.clamp(0, 1), high)
        self.log_dict(self.test_metrics)
        return {"high": high, "low": low, "pred": pred}

    def configure_optimizers(self) -> Optimizer:
        """Construeix i retorna l'optimitzador amb els paràmetres del model."""
        return self.optimizer_factory(self.parameters())
