"""Mòdul de PyTorch Lightning per a models de difusió condicionals (DDPM i DDIM).

Aquesta classe separa completament l'esquema d'entrenament i mostreig per difusió de la
regressió directa definida a ``src/base.py`` (``Experiment``), reutilitzant els mateixos
``DataModule`` (CAVE i DIV2K), mètriques (``build_ssr_metrics`` o PSNR/SSIM), callbacks
(``ImageLogger`` i ``ImageSaver``) i scripts (``src/train.py``, ``src/test.py``,
``src/inspect_bands.py``).

Esquema general (estil SR3):
  - **Normalització**: les imatges passen de ``[0, 1]`` a ``[-1, 1]`` per ser simètriques
    respecte al soroll gaussià ``N(0, I)``, i tornen a ``[0, 1]`` en avaluar mètriques i desar PNGs.
  - **Condicionament**: l'entrada ``low`` s'escala espacialment (interpolació bicúbica) fins a la
    mida de ``high`` si ``sampling > 1`` i es concatena pel canal amb ``x_t``:
    ``net_in = cat([x_t, cond], dim=1)``.
  - **Entrenament**: es mostreja un pas ``t ~ Uniform(0, T-1)``, es genera ``x_t`` afegint soroll
    gaussià ``eps`` i la xarxa aprèn a predir ``eps``, ``v`` (velocitat) o ``x0`` (imatge neta)
    segons ``prediction_type``.
  - **Validació / Test**: es reconstrueix ``pred`` partint de soroll pur ``N(0, I)`` mitjançant
    el procés invers **DDPM** (tots els ``T`` passos) o **DDIM** (subconjunt accelerat de passos).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim import Optimizer
from torchmetrics import MetricCollection
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure


def make_beta_schedule(
    schedule: str,
    timesteps: int,
    beta_start: float = 1e-4,
    beta_end: float = 2e-2,
    cosine_s: float = 0.008,
) -> Tensor:
    """Genera el calendari de variàncies ``betas`` en ``float64`` (``linear`` o ``cosine``)."""
    if timesteps < 2:
        raise ValueError(f"timesteps ha de ser >= 2, no {timesteps}")

    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)

    if schedule == "cosine":
        # Calendari cosinus (Nichol & Dhariwal, 2021): evita destruir massa ràpid el senyal al principi.
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
        alphas_cumprod = torch.cos(((x / timesteps) + cosine_s) / (1.0 + cosine_s) * (math.pi * 0.5)) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return betas.clamp(1e-4, 0.999)

    raise ValueError(f"beta_schedule ha de ser 'linear' o 'cosine', no {schedule!r}")


def _extract(buf: Tensor, t: Tensor, target_shape: torch.Size) -> Tensor:
    """Extreu ``buf[t]`` i li dóna forma ``(B, 1, 1, 1)`` per fer *broadcast* amb ``(B, C, H, W)``."""
    out = buf.gather(0, t)
    return out.view(t.shape[0], *((1,) * (len(target_shape) - 1)))


def _randn_like_seeded(tensor: Tensor, generator: torch.Generator | None) -> Tensor:
    """Genera soroll ``N(0, I)`` compatible amb ``torch.Generator`` determinista en CPU o GPU."""
    if generator is None:
        return torch.randn_like(tensor)
    return torch.randn(tensor.shape, device=tensor.device, dtype=tensor.dtype, generator=generator)


class DiffusionExperiment(pl.LightningModule):
    """LightningModule per entrenar i avaluar models de difusió condicionals amb DDPM i DDIM.

    Args:
        net: xarxa denoiser condicional (ex. ``src.models.sr3_unet.UNet``) amb signatura
            ``net(cat([x_t, cond], dim=1), t) -> eps_pred``.
        loss: funció de pèrdua sobre el soroll predit (ex. ``L1Loss`` o ``MSELoss``).
        optimizer: fàbrica parcial que, donats els paràmetres, retorna l'optimitzador.
        timesteps: nombre total de passos de difusió ``T`` (defecte: ``1000``).
        beta_schedule: tipus de calendari de soroll (``"linear"`` o ``"cosine"``).
        beta_start: valor inicial de ``beta`` per a ``schedule="linear"``.
        beta_end: valor final de ``beta`` per a ``schedule="linear"``.
        prediction_type: objectiu de predicció de la xarxa: ``"eps"`` (soroll), ``"v"``
            (velocitat ``sqrt(ab)*eps - sqrt(1-ab)*x0``, sense divisió a ``t=T-1``) o ``"x0"``
            (imatge neta directa en ``[-1, 1]``).
        val_sampler: esquema de mostreig en validació (``"ddim"`` o ``"ddpm"``).
        test_sampler: esquema de mostreig en test (``"ddim"`` o ``"ddpm"``).
        ddim_steps: nombre de passos accelerats quan s'usa ``DDIM`` (ex. ``50``).
        ddim_eta: estocasticitat de DDIM (``0.0`` = determinista; ``1.0`` = variància tipus DDPM).
        clip_denoised: si és ``True``, retalla ``x_0`` estimat dins ``[-1, 1]`` a cada pas invers.
        sample_seed: llavor fixa per al mostreig en validació/test (fa les mètriques comparables).
        tile_size: mida màxima de rajola HR en validació/test (``None`` = imatge sencera).
        tile_overlap: marge de solapament entre rajoles quan ``H`` o ``W`` superen ``tile_size``.
        unet_divisor: múltiple espacial mínim requerit pels nivells de *downsampling* de la UNet
            (es fa *reflect padding* temporal només si una imatge o rajola no n'és múltiple).
        metrics: col·lecció de mètriques (ex. ``build_ssr_metrics`` per CAVE; PSNR/SSIM per defecte).
        scheduler: fàbrica opcional per al ``lr_scheduler``.
    """

    def __init__(
        self,
        net: nn.Module,
        loss: nn.Module,
        optimizer: Callable[[Iterable[nn.Parameter]], Optimizer],
        timesteps: int = 1000,
        beta_schedule: str = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        prediction_type: str = "eps",
        val_sampler: str = "ddim",
        test_sampler: str = "ddim",
        ddim_steps: int = 50,
        ddim_eta: float = 0.0,
        clip_denoised: bool = True,
        sample_seed: int | None = 42,
        tile_size: int | None = 512,
        tile_overlap: int | None = 32,
        unet_divisor: int = 16,
        metrics: MetricCollection | None = None,
        scheduler: Callable[[Optimizer], Any] | None = None,
    ) -> None:
        super().__init__()
        if prediction_type not in ("eps", "v", "x0"):
            raise ValueError(f"prediction_type ha de ser 'eps', 'v' o 'x0', no {prediction_type!r}")
        if val_sampler not in ("ddpm", "ddim"):
            raise ValueError(f"val_sampler ha de ser 'ddpm' o 'ddim', no {val_sampler!r}")
        if test_sampler not in ("ddpm", "ddim"):
            raise ValueError(f"test_sampler ha de ser 'ddpm' o 'ddim', no {test_sampler!r}")
        if not (1 <= ddim_steps <= timesteps):
            raise ValueError(f"ddim_steps ({ddim_steps}) ha d'estar dins [1, {timesteps}]")
        if ddim_eta < 0.0:
            raise ValueError(f"ddim_eta ha de ser >= 0, no {ddim_eta}")

        self.net = net
        self.loss = loss
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler
        self.timesteps = int(timesteps)
        self.beta_schedule = beta_schedule
        self.beta_start = float(beta_start)
        self.beta_end = float(beta_end)
        self.prediction_type = prediction_type
        self.val_sampler = val_sampler
        self.test_sampler = test_sampler
        self.ddim_steps = int(ddim_steps)
        self.ddim_eta = float(ddim_eta)
        self.clip_denoised = bool(clip_denoised)
        self.sample_seed = sample_seed
        self.tile_size = tile_size
        self.tile_overlap = 32 if tile_overlap is None else int(tile_overlap)
        self.unet_divisor = max(int(unet_divisor), 1)

        # Precalculem totes les constants de difusió en float64 i les registrem com a buffers float32
        # perquè viatgin automàticament al dispositiu (CPU/GPU) amb el model.
        for name, buf in self._build_schedule_buffers().items():
            self.register_buffer(name, buf)

        if metrics is None:
            metrics = MetricCollection(
                {
                    "PSNR": PeakSignalNoiseRatio(data_range=1.0),
                    "SSIM": StructuralSimilarityIndexMeasure(data_range=1.0),
                }
            )
        self.validation_metrics = metrics.clone(postfix="/validation")
        self.test_metrics = metrics.clone(postfix="/test")

    def _build_schedule_buffers(self) -> dict[str, Tensor]:
        """Construeix els 8 buffers de difusió a partir de ``beta_schedule`` en ``float64`` -> ``float32``."""
        betas = make_beta_schedule(self.beta_schedule, self.timesteps, self.beta_start, self.beta_end)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_log_variance_clipped = torch.log(posterior_variance.clamp(min=1e-20))
        posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)

        return {
            "betas": betas.float(),
            "alphas_cumprod": alphas_cumprod.float(),
            "alphas_cumprod_prev": alphas_cumprod_prev.float(),
            "sqrt_alphas_cumprod": torch.sqrt(alphas_cumprod).float(),
            "sqrt_one_minus_alphas_cumprod": torch.sqrt(1.0 - alphas_cumprod).float(),
            "posterior_log_variance_clipped": posterior_log_variance_clipped.float(),
            "posterior_mean_coef1": posterior_mean_coef1.float(),
            "posterior_mean_coef2": posterior_mean_coef2.float(),
        }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Manté els buffers de ``beta_schedule`` configurats a ``__init__`` en carregar un checkpoint.

        Sense aquest ganxo, ``load_state_dict`` sobreescriuria ``betas`` i ``alphas_cumprod``
        amb els del checkpoint (p. ex. ``cosine``) i ignoraria silenciosament un override com
        ``lightning.beta_schedule=linear`` durant ``src.test``.
        """
        state_dict = checkpoint.get("state_dict")
        if not isinstance(state_dict, dict):
            return
        for key, buf in self._build_schedule_buffers().items():
            if key in state_dict:
                state_dict[key] = buf.to(device=state_dict[key].device, dtype=state_dict[key].dtype)

    @staticmethod
    def scale_to_diffusion(x: Tensor) -> Tensor:
        """Transforma valors d'imatge de ``[0, 1]`` a ``[-1, 1]``."""
        return x * 2.0 - 1.0

    @staticmethod
    def scale_from_diffusion(x: Tensor) -> Tensor:
        """Transforma valors de ``[-1, 1]`` de tornada a ``[0, 1]``."""
        return ((x + 1.0) * 0.5).clamp(0.0, 1.0)

    def prepare_condition(self, low: Tensor, target_hw: tuple[int, int]) -> Tensor:
        """Puja ``low`` a la resolució ``target_hw`` (si cal) i la normalitza a ``[-1, 1]``."""
        cond = low.float()
        if cond.shape[-2:] != target_hw:
            # Igual que a SR3, la condició LR es reescala bicúbicament per concatenar-la amb x_t.
            cond = F.interpolate(cond, size=target_hw, mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        return self.scale_to_diffusion(cond)

    def q_sample(self, x_start: Tensor, t: Tensor, noise: Tensor | None = None) -> Tensor:
        """Procés directe de difusió: ``x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps``."""
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_ab = _extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_ab = _extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_ab * x_start + sqrt_one_minus_ab * noise

    def predict_raw(self, x_t: Tensor, cond: Tensor, t: Tensor) -> Tensor:
        """Concatena ``[x_t, cond]`` pel canal i crida la UNet amb *padding* segur si cal."""
        h, w = x_t.shape[-2:]
        pad_h = (self.unet_divisor - h % self.unet_divisor) % self.unet_divisor
        pad_w = (self.unet_divisor - w % self.unet_divisor) % self.unet_divisor

        net_in = torch.cat([x_t, cond], dim=1)
        if pad_h > 0 or pad_w > 0:
            net_in = F.pad(net_in, (0, pad_w, 0, pad_h), mode="reflect")
            out = self.net(net_in, t.float())
            return out[..., :h, :w].float()
        return self.net(net_in, t.float()).float()

    def predict_eps(self, x_t: Tensor, cond: Tensor, t: Tensor) -> Tensor:
        """Alias retrocompatible de ``predict_raw`` (retorna ``eps_pred`` en mode ``eps``)."""
        return self.predict_raw(x_t, cond, t)

    def predict_x0_from_eps(self, x_t: Tensor, t: Tensor, eps_pred: Tensor) -> Tensor:
        """Estima la imatge neta ``x_0`` a partir de ``x_t`` i el soroll predit ``eps_pred``."""
        sqrt_ab = _extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus_ab = _extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        x0 = (x_t - sqrt_one_minus_ab * eps_pred) / sqrt_ab.clamp(min=1e-8)
        if self.clip_denoised:
            x0 = x0.clamp(-1.0, 1.0)
        return x0

    def predict_x0_and_eps(self, x_t: Tensor, cond: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
        """Obté ``(x0_pred, eps_pred)`` segons ``prediction_type`` (``eps``, ``v`` o ``x0``)."""
        model_out = self.predict_raw(x_t, cond, t)
        sqrt_ab = _extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus_ab = _extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)

        if self.prediction_type == "eps":
            eps_pred = model_out
            x0_pred = (x_t - sqrt_one_minus_ab * eps_pred) / sqrt_ab.clamp(min=1e-8)
            if self.clip_denoised:
                x0_pred = x0_pred.clamp(-1.0, 1.0)
            return x0_pred, eps_pred

        if self.prediction_type == "v":
            # Salimans & Ho (ICLR 2022): combinació lineal pura, sense divisió per sqrt(alpha_bar_t).
            x0_pred = sqrt_ab * x_t - sqrt_one_minus_ab * model_out
            eps_pred = sqrt_ab * model_out + sqrt_one_minus_ab * x_t
            if self.clip_denoised:
                x0_pred = x0_pred.clamp(-1.0, 1.0)
            return x0_pred, eps_pred

        # prediction_type == "x0": predicció directa de la imatge neta en [-1, 1].
        x0_pred = model_out.clamp(-1.0, 1.0) if self.clip_denoised else model_out
        eps_pred = (x_t - sqrt_ab * x0_pred) / sqrt_one_minus_ab.clamp(min=1e-8)
        return x0_pred, eps_pred

    @torch.no_grad()
    def sample_ddpm(
        self,
        cond: Tensor,
        out_channels: int,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Mostreig invers complet **DDPM** (``T`` passos, Ho et al., 2020) en ``[-1, 1]``.

        Resol una equació diferencial estocàstica (**SDE**): el soroll fresc afegit a cada pas
        ``t > 0`` compensa el pas mitjà. Si simplement s'esborrés aquest soroll sense adaptar
        la fórmula (com fa DDIM/ODE), la trajectòria col·lapsaria cap a la mitjana borrosa.
        """
        b, _, h, w = cond.shape
        x = torch.randn((b, out_channels, h, w), device=cond.device, dtype=torch.float32, generator=generator)

        for step in range(self.timesteps - 1, -1, -1):
            t = torch.full((b,), step, device=cond.device, dtype=torch.long)
            x0_pred, _ = self.predict_x0_and_eps(x, cond, t)

            # Mitjana posterior q(x_{t-1} | x_t, x_0_pred) (Eq. 7 de DDPM).
            coef1 = _extract(self.posterior_mean_coef1, t, x.shape)
            coef2 = _extract(self.posterior_mean_coef2, t, x.shape)
            mean = coef1 * x0_pred + coef2 * x

            if step > 0:
                log_var = _extract(self.posterior_log_variance_clipped, t, x.shape)
                noise = _randn_like_seeded(x, generator)
                x = mean + torch.exp(0.5 * log_var) * noise
            else:
                x = mean

        return x

    @torch.no_grad()
    def sample_ddim(
        self,
        cond: Tensor,
        out_channels: int,
        steps: int | None = None,
        eta: float | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Mostreig invers accelerat **DDIM** (Song et al., 2021) en ``[-1, 1]``.

        Quan ``eta=0.0`` resol una **Probability Flow ODE** determinista que preserva les
        mateixes distribucions marginals ``p_t(x_t)`` que DDPM (sense caure al centre borrós)
        i segueix trajectòries llises que permeten fer salts llargs (ex. 50 passos vs 1000).
        Amb ``eta=1.0`` i ``steps=timesteps`` recupera la variància estocàstica de DDPM.
        """
        num_steps = self.ddim_steps if steps is None else int(steps)
        eta_val = self.ddim_eta if eta is None else float(eta)
        b, _, h, w = cond.shape

        # Subseqüència uniforme d'índexs temporals de T-1 fins a 0 (sempre inclou 0 i T-1).
        if num_steps == 1:
            time_seq = [self.timesteps - 1]
        else:
            time_seq = torch.linspace(0, self.timesteps - 1, num_steps).round().long().tolist()
            time_seq = list(reversed(time_seq))

        x = torch.randn((b, out_channels, h, w), device=cond.device, dtype=torch.float32, generator=generator)

        for idx, t_cur in enumerate(time_seq):
            t_prev = time_seq[idx + 1] if idx + 1 < len(time_seq) else -1
            t_tensor = torch.full((b,), t_cur, device=cond.device, dtype=torch.long)

            x0_pred, eps_pred = self.predict_x0_and_eps(x, cond, t_tensor)

            if t_prev < 0:
                x = x0_pred
                continue

            alpha_bar_t = self.alphas_cumprod[t_cur]
            alpha_bar_prev = self.alphas_cumprod[t_prev]

            # Equació (12) de DDIM: direcció determinista amb eps_pred directe (sense recalcular
            # eps_eff a partir d'un x0_pred retallat, que injectava soroll a passos alts) + terme estocàstic.
            sigma_sq = (
                (eta_val**2)
                * ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t).clamp(min=1e-8))
                * (1.0 - alpha_bar_t / alpha_bar_prev.clamp(min=1e-8))
            ).clamp(min=0.0)
            sigma = torch.sqrt(sigma_sq)
            dir_xt = torch.sqrt((1.0 - alpha_bar_prev - sigma_sq).clamp(min=0.0)) * eps_pred

            x = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt
            if eta_val > 0.0:
                x = x + sigma * _randn_like_seeded(x, generator)

        return x

    def _sample_cond(
        self,
        cond: Tensor,
        out_channels: int,
        sampler: str,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Executa DDPM o DDIM sobre ``cond`` i converteix la sortida de ``[-1, 1]`` a ``[0, 1]``."""
        if sampler == "ddpm":
            x_hat = self.sample_ddpm(cond, out_channels=out_channels, generator=generator)
        elif sampler == "ddim":
            x_hat = self.sample_ddim(cond, out_channels=out_channels, generator=generator)
        else:
            raise ValueError(f"Sampler desconegut {sampler!r}; ha de ser 'ddpm' o 'ddim'")
        return self.scale_from_diffusion(x_hat)

    @torch.no_grad()
    def sample(
        self,
        low: Tensor,
        high: Tensor,
        sampler: str | None = None,
        seed: int | None = None,
    ) -> Tensor:
        """Reconstrueix ``pred`` en ``[0, 1]`` a la mida de ``high`` (amb suport de *tiling* si cal)."""
        chosen_sampler = self.val_sampler if sampler is None else sampler
        b, out_channels, h_hr, w_hr = high.shape
        cond = self.prepare_condition(low, (h_hr, w_hr))

        gen: torch.Generator | None = None
        if seed is not None:
            gen = torch.Generator(device=cond.device).manual_seed(int(seed))

        # Camí ràpid: si tota la imatge cap dins `tile_size` (p. ex. CAVE 512x512 amb tile_size=512).
        if self.tile_size is None or (h_hr <= self.tile_size and w_hr <= self.tile_size):
            return self._sample_cond(cond, out_channels=out_channels, sampler=chosen_sampler, generator=gen)

        # Inferència per rajoles solapades per a imatges molt grans (ex. DIV2K 2K o tile_size reduït).
        output = torch.empty((b, out_channels, h_hr, w_hr), device=cond.device, dtype=torch.float32)
        overlap = self.tile_overlap
        for y0 in range(0, h_hr, self.tile_size):
            y1 = min(y0 + self.tile_size, h_hr)
            iy0 = max(y0 - overlap, 0)
            iy1 = min(y1 + overlap, h_hr)
            for x0 in range(0, w_hr, self.tile_size):
                x1 = min(x0 + self.tile_size, w_hr)
                ix0 = max(x0 - overlap, 0)
                ix1 = min(x1 + overlap, w_hr)

                tile_pred = self._sample_cond(
                    cond[:, :, iy0:iy1, ix0:ix1],
                    out_channels=out_channels,
                    sampler=chosen_sampler,
                    generator=gen,
                )
                cy0, cx0 = y0 - iy0, x0 - ix0
                output[:, :, y0:y1, x0:x1] = tile_pred[:, :, cy0 : cy0 + (y1 - y0), cx0 : cx0 + (x1 - x0)]
        return output

    def forward(self, x_t: Tensor, cond: Tensor, t: Tensor) -> Tensor:
        """Passada endavant del denoiser: prediu ``eps``, ``v`` o ``x0`` donats ``(x_t, cond, t)``."""
        return self.predict_raw(x_t, cond, t)

    def _compute_noise_loss(
        self,
        high: Tensor,
        low: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Calcula la pèrdua d'entrenament de difusió (``eps``, ``v`` o ``x0``) en un pas aleatori ``t``."""
        b = high.size(0)
        x_0 = self.scale_to_diffusion(high.float())
        cond = self.prepare_condition(low.float(), high.shape[-2:])

        t = torch.randint(0, self.timesteps, (b,), device=high.device, dtype=torch.long, generator=generator)
        noise = _randn_like_seeded(x_0, generator)
        x_t = self.q_sample(x_0, t, noise)

        if self.prediction_type == "eps":
            target = noise
        elif self.prediction_type == "v":
            sqrt_ab = _extract(self.sqrt_alphas_cumprod, t, x_0.shape)
            sqrt_one_minus_ab = _extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
            target = sqrt_ab * noise - sqrt_one_minus_ab * x_0
        else:  # "x0"
            target = x_0

        # Aproximem el camp objectiu amb la UNet condicional [x_t, cond] -> pred.
        pred = self.predict_raw(x_t, cond, t)
        return self.loss(pred.float(), target.float())

    def training_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        """Pas d'entrenament DDPM: afegeix soroll a ``x_0`` en ``t`` aleatori i entrena a predir-lo."""
        high, low = batch
        loss = self._compute_noise_loss(high, low)
        self.log("loss/train", loss, on_step=False, on_epoch=True, batch_size=high.size(0))
        return loss

    def validation_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> dict[str, Tensor]:
        """Calcula ``loss/validation`` i genera mostres amb ``val_sampler`` (DDIM o DDPM) per mètriques."""
        high, low = batch
        high_f32 = high.float()
        low_f32 = low.float()

        # Llavor determinista per batch_idx perquè `loss/validation` i les mètriques siguin comparables
        # entre èpoques i `ModelCheckpoint(monitor='loss/validation')` sigui estable.
        val_seed = None if self.sample_seed is None else int(self.sample_seed) + batch_idx
        loss_gen = None if val_seed is None else torch.Generator(device=high.device).manual_seed(val_seed)
        val_loss = self._compute_noise_loss(high_f32, low_f32, generator=loss_gen)
        self.log("loss/validation", val_loss, prog_bar=True, batch_size=high.size(0))

        pred = self.sample(low_f32, high_f32, sampler=self.val_sampler, seed=val_seed)
        self.validation_metrics.update(pred.clamp(0.0, 1.0), high_f32)
        self.log_dict(self.validation_metrics)
        return {"high": high_f32, "low": low_f32, "pred": pred}

    def test_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> dict[str, Tensor]:
        """Reconstrueix cada escena de test amb ``test_sampler`` (DDIM o DDPM) i registra les mètriques."""
        high, low = batch
        high_f32 = high.float()
        low_f32 = low.float()

        test_seed = None if self.sample_seed is None else int(self.sample_seed) + batch_idx
        pred = self.sample(low_f32, high_f32, sampler=self.test_sampler, seed=test_seed)
        self.test_metrics.update(pred.clamp(0.0, 1.0), high_f32)
        self.log_dict(self.test_metrics)
        return {"high": high_f32, "low": low_f32, "pred": pred}

    def configure_optimizers(self) -> Optimizer | dict[str, Any]:
        """Construeix l'optimitzador (i opcionalment el scheduler) igual que ``Experiment``."""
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
