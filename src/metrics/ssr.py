"""Mètriques estàndard per a Superresolució Espectral (mPSNR, mSSIM, SAM, ERGAS i MRAE)."""

import math

import torch
from torch import Tensor
from torchmetrics import Metric, MetricCollection
from torchmetrics.functional.image import structural_similarity_index_measure


class MeanBandPSNR(Metric):
    """PSNR mitjà per banda espectral (dB, com més alt millor)."""

    is_differentiable = False
    higher_is_better = True
    full_state_update = False

    def __init__(self, data_range: float = 1.0, eps: float = 1e-10) -> None:
        super().__init__()
        self.data_range = data_range
        self.eps = eps
        self.add_state("sum_psnr", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor) -> None:
        p = preds.float()
        t = target.float()
        mse_per_band = ((p - t) ** 2).mean(dim=(-2, -1))  # (B, C)
        psnr_per_band = 10.0 * torch.log10((self.data_range**2) / (mse_per_band + self.eps))
        psnr_per_sample = psnr_per_band.mean(dim=1)  # (B,)
        self.sum_psnr += psnr_per_sample.sum().to(torch.float64)
        self.count += p.size(0)

    def compute(self) -> Tensor:
        return (self.sum_psnr / self.count.clamp(min=1)).float()


class MeanBandSSIM(Metric):
    """SSIM mitjà calculat independentment sobre cada banda espectral (en [0, 1], més alt millor)."""

    is_differentiable = False
    higher_is_better = True
    full_state_update = False

    def __init__(self, data_range: float = 1.0) -> None:
        super().__init__()
        self.data_range = data_range
        self.add_state("sum_ssim", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor) -> None:
        b, c, h, w = preds.shape
        p = preds.float().reshape(b * c, 1, h, w)
        t = target.float().reshape(b * c, 1, h, w)
        ssim_vals = structural_similarity_index_measure(p, t, data_range=self.data_range, reduction="none")
        self.sum_ssim += ssim_vals.sum().to(torch.float64)
        self.count += b * c

    def compute(self) -> Tensor:
        return (self.sum_ssim / self.count.clamp(min=1)).float()


class SpectralAngleMapper(Metric):
    """Angle espectral mitjà SAM en graus (0 graus = espectre idèntic, més baix millor)."""

    is_differentiable = False
    higher_is_better = False
    full_state_update = False

    def __init__(self, eps: float = 1e-12) -> None:
        super().__init__()
        self.eps = eps
        self.add_state("sum_sam", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor) -> None:
        # Calculem en float64 perquè sqrt(2 * eps_float32) a acos(1 - delta) donaria ~0.006 graus.
        p = preds.to(torch.float64)
        t = target.to(torch.float64)
        dot = (p * t).sum(dim=1)
        norm_p = torch.linalg.vector_norm(p, dim=1)
        norm_t = torch.linalg.vector_norm(t, dim=1)
        cos_sim = (dot / (norm_p * norm_t + self.eps)).clamp(-1.0, 1.0)
        angles_deg = torch.acos(cos_sim) * (180.0 / math.pi)
        # Mitjana per imatge perquè totes les imatges pesin igual a l'època.
        self.sum_sam += angles_deg.mean(dim=(-2, -1)).sum()
        self.count += p.size(0)

    def compute(self) -> Tensor:
        return (self.sum_sam / self.count.clamp(min=1)).float()


class ERGAS(Metric):
    """Erreur Relative Globale Adimensionnelle de Synthèse (0 = perfecte, més baix millor)."""

    is_differentiable = False
    higher_is_better = False
    full_state_update = False

    def __init__(self, ratio: int = 1, eps: float = 1e-8) -> None:
        super().__init__()
        self.ratio = max(int(ratio), 1)
        self.eps = eps
        self.add_state("sum_ergas", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor) -> None:
        p = preds.float()
        t = target.float()
        mse_c = ((p - t) ** 2).mean(dim=(-2, -1))  # (B, C)
        mean_c = t.mean(dim=(-2, -1))  # (B, C)
        rel_err_sq = mse_c / (mean_c**2 + self.eps)
        ergas_per_sample = (100.0 / self.ratio) * torch.sqrt(rel_err_sq.mean(dim=1))
        self.sum_ergas += ergas_per_sample.sum().to(torch.float64)
        self.count += p.size(0)

    def compute(self) -> Tensor:
        return (self.sum_ergas / self.count.clamp(min=1)).float()


class MRAE(Metric):
    """Mean Relative Absolute Error (mètrica oficial dels reptes NTIRE SSR, més baix millor)."""

    is_differentiable = False
    higher_is_better = False
    full_state_update = False

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps = eps
        self.add_state("sum_mrae", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor) -> None:
        p = preds.float()
        t = target.float()
        rel_err = torch.abs(p - t) / (torch.abs(t) + self.eps)
        self.sum_mrae += rel_err.mean(dim=(-3, -2, -1)).sum().to(torch.float64)
        self.count += p.size(0)

    def compute(self) -> Tensor:
        return (self.sum_mrae / self.count.clamp(min=1)).float()


def build_ssr_metrics(ratio: int = 1) -> MetricCollection:
    """Construeix la col·lecció estàndard de mètriques SSR per a ``Experiment``."""
    return MetricCollection(
        {
            "PSNR": MeanBandPSNR(data_range=1.0),
            "SSIM": MeanBandSSIM(data_range=1.0),
            "SAM": SpectralAngleMapper(),
            "ERGAS": ERGAS(ratio=ratio),
            "MRAE": MRAE(),
        }
    )
