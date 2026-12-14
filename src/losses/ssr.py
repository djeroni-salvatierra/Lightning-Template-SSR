"""Funcions de pèrdua per a Superresolució Espectral (SSR)."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.data.cave_dataset import load_srf


class CharbonnierLoss(nn.Module):
    """Pèrdua Charbonnier (L1 diferenciable i suau): sqrt((pred - target)^2 + eps^2).

    Manté la nitidesa de les vores pròpia de L1 però sense pic angulós a zero, fent
    l'optimització més estable amb precisió mixta (16-mixed).
    """

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps_sq = eps**2

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        # Calculem sempre en float32 perquè eps^2 (1e-6) no perdi precisió en float16.
        diff = pred.float() - target.float()
        return torch.sqrt(diff * diff + self.eps_sq).mean()


class SAMLoss(nn.Module):
    """Spectral Angle Mapper Loss (en radians) calculat en float32 per seguretat amb 16-mixed.

    A cada píxel tracta les 31 bandes com un vector en R^31 i calcula l'angle entre l'espectre
    predit ``p`` i el real ``t`` mitjançant el producte escalar:

        SAM(p, t) = arccos( (p · t) / (||p||_2 * ||t||_2 + eps) )

    Com que només mesura la direcció del vector (i no la seva longitud/brillantor), penalitza
    les distorsions de color o de forma espectral fins i tot en zones d'ombra.
    """

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        p = pred.float()
        t = target.float()
        # 1) Numerador: producte escalar sum_c (p_c * t_c) al llarg de les 31 bandes (dim=1).
        dot = (p * t).sum(dim=1)
        # 2) Denominador: normes euclidianes ||p||_2 i ||t||_2 de cada píxel.
        norm_p = torch.linalg.vector_norm(p, dim=1)
        norm_t = torch.linalg.vector_norm(t, dim=1)
        # 3) Cosinus de l'angle: clamp(-1+1e-6, 1-1e-6) evita NaNs a la derivada d'arccos
        #    (d/dx arccos(x) = -1/sqrt(1 - x^2) -> infinit si x = ±1 quan pred == target).
        cos_sim = (dot / (norm_p * norm_t + self.eps)).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        # 4) Angle en radians [0, pi] promitjat sobre tots els píxels i el batch.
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
            # register_buffer fa que `srf` viatgi automàticament a GPU quan fem model.to('cuda').
            self.register_buffer("srf", load_srf(srf_path))
        else:
            self.srf = None

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """Combina fidelitat espacial (Charbonnier), forma espectral (SAM) i projecció RGB (SRF)."""
        p = pred.float()
        t = target.float()
        loss = p.new_zeros(())
        if self.w_charb > 0:
            loss = loss + self.w_charb * self.charb(p, t)
        if self.w_sam > 0:
            loss = loss + self.w_sam * self.sam(p, t)
        if self.w_srf > 0 and self.srf is not None:
            # Restricció física: si fotografiéssim el cub predit `p` amb la càmera real (SRF),
            # hauria de donar exactament la mateixa imatge RGB que el cub real `t`.
            #
            # `srf` té forma (3, 31): cada fila `r` (R, G, B) pondera les `c=31` bandes (400-700 nm).
            # `einsum("rc,bchw->brhw", srf, p)` fa la suma ponderada per píxel:
            #     rgb[b, r, h, w] = sum_{c=1..31} srf[r, c] * p[b, c, h, w]
            # passant de (B, 31, H, W) a (B, 3, H, W). Després mesurem l'error L1 mitjà entre
            # les dues projeccions RGB (es fa contra `t` per tenir la mateixa mida HxW en SSR i LSSR).
            srf = self.srf.to(device=p.device, dtype=torch.float32)
            rgb_pred = torch.einsum("rc,bchw->brhw", srf, p)
            rgb_target = torch.einsum("rc,bchw->brhw", srf, t)
            loss = loss + self.w_srf * F.l1_loss(rgb_pred, rgb_target)
        return loss
