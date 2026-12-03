"""Funcions de pèrdua per a Superresolució Espectral (SSR)."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.data.cave_dataset import load_srf


class CharbonnierLoss(nn.Module):
    """Pèrdua Charbonnier (L1 diferenciable i suau): sqrt((pred - target)^2 + eps^2)."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps_sq = eps**2

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        diff = pred.float() - target.float()
        return torch.sqrt(diff * diff + self.eps_sq).mean()


class SAMLoss(nn.Module):
    """Spectral Angle Mapper Loss (en radians) calculat en float32 per seguretat amb 16-mixed."""

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        p = pred.float()
        t = target.float()
        dot = (p * t).sum(dim=1)
        norm_p = torch.linalg.vector_norm(p, dim=1)
        norm_t = torch.linalg.vector_norm(t, dim=1)
        # El clamp dins (-1 + 1e-6, 1 - 1e-6) evita NaNs a la derivada d'acos quan pred == target.
        cos_sim = (dot / (norm_p * norm_t + self.eps)).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        return torch.acos(cos_sim).mean()


class SSRLoss(nn.Module):
    """Pèrdua combinada per a SSR: Charbonnier + SAM + consistència física amb la matriu SRF.

    Args:
        w_charb: pes de la pèrdua espacial-espectral Charbonnier.
        w_sam: pes de la pèrdua d'angle espectral (SAM).
        w_srf: pes de la consistència física RGB (projectant el cub predit amb ``srf``).
        srf_path: camí al CSV de la matriu SRF; obligatori si ``w_srf > 0``.
        eps: paràmetre de suavitzat de Charbonnier.
    """

    def __init__(
        self,
        w_charb: float = 1.0,
        w_sam: float = 0.05,
        w_srf: float = 0.1,
        srf_path: str | Path | None = None,
        eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.w_charb = w_charb
        self.w_sam = w_sam
        self.w_srf = w_srf
        self.charb = CharbonnierLoss(eps=eps)
        self.sam = SAMLoss()

        self.srf: Tensor | None
        if w_srf > 0:
            if srf_path is None:
                raise ValueError("Cal indicar `srf_path` quan `w_srf > 0`")
            self.register_buffer("srf", load_srf(srf_path))
        else:
            self.srf = None

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        p = pred.float()
        t = target.float()
        loss = p.new_zeros(())
        if self.w_charb > 0:
            loss = loss + self.w_charb * self.charb(p, t)
        if self.w_sam > 0:
            loss = loss + self.w_sam * self.sam(p, t)
        if self.w_srf > 0 and self.srf is not None:
            srf = self.srf.to(device=p.device, dtype=torch.float32)
            rgb_pred = torch.einsum("rc,bchw->brhw", srf, p)
            rgb_target = torch.einsum("rc,bchw->brhw", srf, t)
            loss = loss + self.w_srf * F.l1_loss(rgb_pred, rgb_target)
        return loss
