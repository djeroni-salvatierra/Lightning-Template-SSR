"""UNet condicional amb injecció de temps/soroll basada fidelment en SR3 (Janspiry).

Adaptació directa de:
    https://github.com/Janspiry/Image-Super-Resolution-via-Iterative-Refinement/blob/master/model/sr3_modules/unet.py

L'arquitectura manté exactament els blocs originals d'SR3 (``PositionalEncoding``,
``FeatureWiseAffine``, ``Swish``, ``Upsample``, ``Downsample``, ``Block``, ``ResnetBlock``,
``SelfAttention``, ``ResnetBlocWithAttn`` i ``UNet``) sense afegir-hi mòduls extra.

Com rep la condició?
    Igual que a l'article SR3, la imatge condicional (ja pujada a la resolució espacial de
    l'objectiu) es concatena pel canal amb l'entrada sorollosa ``x_t`` abans d'entrar a ``UNet``:
        - En CAVE SSR/LSSR (31 bandes + 3 canals RGB): ``in_channel=34, out_channel=31``
        - En DIV2K RGB SR (3 canals + 3 canals RGB):   ``in_channel=6,  out_channel=3``
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from inspect import isfunction

import torch
from torch import Tensor, nn


def exists(x: object) -> bool:
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


class PositionalEncoding(nn.Module):
    """Codificació posicional sinusoïdal per injectar el pas de temps o nivell de soroll."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, noise_level: Tensor) -> Tensor:
        # Assegurem tensor 1D en punt flotant perquè step / count no faci divisió entera.
        noise_level = noise_level.view(-1).float()
        count = self.dim // 2
        step = torch.arange(count, dtype=noise_level.dtype, device=noise_level.device) / count
        encoding = noise_level.unsqueeze(1) * torch.exp(-math.log(1e4) * step.unsqueeze(0))
        encoding = torch.cat([torch.sin(encoding), torch.cos(encoding)], dim=-1)
        return encoding


class FeatureWiseAffine(nn.Module):
    """Injecta l'embedding temporal dins dels mapes de característiques (suma o FiLM gamma/beta)."""

    def __init__(self, in_channels: int, out_channels: int, use_affine_level: bool = False) -> None:
        super().__init__()
        self.use_affine_level = use_affine_level
        self.noise_func = nn.Sequential(
            nn.Linear(in_channels, out_channels * (1 + int(self.use_affine_level)))
        )

    def forward(self, x: Tensor, noise_embed: Tensor) -> Tensor:
        batch = x.shape[0]
        if self.use_affine_level:
            gamma, beta = self.noise_func(noise_embed).view(batch, -1, 1, 1).chunk(2, dim=1)
            x = (1 + gamma) * x + beta
        else:
            x = x + self.noise_func(noise_embed).view(batch, -1, 1, 1)
        return x


class Swish(nn.Module):
    """Activació Swish / SiLU original d'SR3: x * sigmoid(x)."""

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.sigmoid(x)


class Upsample(nn.Module):
    """Pujada de resolució x2 amb interpolació nearest + convolució 3x3."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(self.up(x))


class Downsample(nn.Module):
    """Reducció de resolució x2 mitjançant convolució 3x3 amb stride=2."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, 2, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class Block(nn.Module):
    """Bloc bàsic d'SR3: GroupNorm -> Swish -> Dropout opcional -> Conv3x3."""

    def __init__(self, dim: int, dim_out: int, groups: int = 32, dropout: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(groups, dim),
            Swish(),
            nn.Dropout(dropout) if dropout != 0 else nn.Identity(),
            nn.Conv2d(dim, dim_out, 3, padding=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ResnetBlock(nn.Module):
    """Bloc residual d'SR3 amb injecció temporal entre ``block1`` i ``block2``."""

    def __init__(
        self,
        dim: int,
        dim_out: int,
        noise_level_emb_dim: int | None = None,
        dropout: float = 0.0,
        use_affine_level: bool = False,
        norm_groups: int = 32,
    ) -> None:
        super().__init__()
        self.noise_func = (
            FeatureWiseAffine(noise_level_emb_dim, dim_out, use_affine_level)
            if exists(noise_level_emb_dim)
            else None
        )
        self.block1 = Block(dim, dim_out, groups=norm_groups)
        self.block2 = Block(dim_out, dim_out, groups=norm_groups, dropout=dropout)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x: Tensor, time_emb: Tensor | None) -> Tensor:
        h = self.block1(x)
        if self.noise_func is not None and time_emb is not None:
            h = self.noise_func(h, time_emb)
        h = self.block2(h)
        return h + self.res_conv(x)


class SelfAttention(nn.Module):
    """Self-Attention espacial 2D original d'SR3 amb connexió residual."""

    def __init__(self, in_channel: int, n_head: int = 1, norm_groups: int = 32) -> None:
        super().__init__()
        self.n_head = n_head
        self.norm = nn.GroupNorm(norm_groups, in_channel)
        self.qkv = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out = nn.Conv2d(in_channel, in_channel, 1)

    def forward(self, x: Tensor) -> Tensor:
        batch, channel, height, width = x.shape
        n_head = self.n_head
        head_dim = channel // n_head

        norm = self.norm(x)
        qkv = self.qkv(norm).view(batch, n_head, head_dim * 3, height, width)
        query, key, value = qkv.chunk(3, dim=2)

        attn = torch.einsum("bnchw, bncyx -> bnhwyx", query, key).contiguous() / math.sqrt(channel)
        attn = attn.view(batch, n_head, height, width, -1)
        attn = torch.softmax(attn, -1)
        attn = attn.view(batch, n_head, height, width, height, width)

        out = torch.einsum("bnhwyx, bncyx -> bnchw", attn, value).contiguous()
        out = self.out(out.view(batch, channel, height, width))
        return out + x


class ResnetBlocWithAttn(nn.Module):
    """Combina un ``ResnetBlock`` condicional en temps amb ``SelfAttention`` opcional."""

    def __init__(
        self,
        dim: int,
        dim_out: int,
        *,
        noise_level_emb_dim: int | None = None,
        norm_groups: int = 32,
        dropout: float = 0.0,
        with_attn: bool = False,
    ) -> None:
        super().__init__()
        self.with_attn = with_attn
        self.res_block = ResnetBlock(
            dim,
            dim_out,
            noise_level_emb_dim=noise_level_emb_dim,
            norm_groups=norm_groups,
            dropout=dropout,
        )
        if with_attn:
            self.attn = SelfAttention(dim_out, norm_groups=norm_groups)

    def forward(self, x: Tensor, time_emb: Tensor | None) -> Tensor:
        x = self.res_block(x, time_emb)
        if self.with_attn:
            x = self.attn(x)
        return x


class UNet(nn.Module):
    """UNet d'SR3 per a models de difusió condicionals.

    Args:
        in_channel: canals totals d'entrada (``x_t`` concatenat amb la condició reescalada).
        out_channel: canals de sortida (soroll predit ``eps``, mateix nombre de canals que ``x_t``).
        inner_channel: canals base del primer nivell de la UNet.
        norm_groups: nombre de grups per a ``GroupNorm`` (ha de dividir ``inner_channel``).
        channel_mults: multiplicadors de canals per a cada nivell de l'encoder/decoder.
        attn_res: resolucions (respecte a ``image_size``) on s'activa ``SelfAttention``.
        res_blocks: nombre de blocs residuals per nivell.
        dropout: probabilitat de dropout dins els blocs residuals.
        with_noise_level_emb: si és ``True``, activa la injecció temporal via ``noise_level_mlp``.
        image_size: resolució espacial de referència per decidir en quins nivells s'activa ``attn_res``.
    """

    def __init__(
        self,
        in_channel: int = 6,
        out_channel: int = 3,
        inner_channel: int = 32,
        norm_groups: int = 32,
        channel_mults: Sequence[int] = (1, 2, 4, 8, 8),
        attn_res: Sequence[int] = (8,),
        res_blocks: int = 3,
        dropout: float = 0.0,
        with_noise_level_emb: bool = True,
        image_size: int = 128,
    ) -> None:
        super().__init__()

        if with_noise_level_emb:
            noise_level_channel = inner_channel
            self.noise_level_mlp = nn.Sequential(
                PositionalEncoding(inner_channel),
                nn.Linear(inner_channel, inner_channel * 4),
                Swish(),
                nn.Linear(inner_channel * 4, inner_channel),
            )
        else:
            noise_level_channel = None
            self.noise_level_mlp = None

        num_mults = len(channel_mults)
        pre_channel = inner_channel
        feat_channels = [pre_channel]
        now_res = image_size

        # Encoder (camí de baixada)
        downs: list[nn.Module] = [nn.Conv2d(in_channel, inner_channel, kernel_size=3, padding=1)]
        for ind in range(num_mults):
            is_last = ind == num_mults - 1
            use_attn = now_res in attn_res
            channel_mult = inner_channel * channel_mults[ind]
            for _ in range(res_blocks):
                downs.append(
                    ResnetBlocWithAttn(
                        pre_channel,
                        channel_mult,
                        noise_level_emb_dim=noise_level_channel,
                        norm_groups=norm_groups,
                        dropout=dropout,
                        with_attn=use_attn,
                    )
                )
                feat_channels.append(channel_mult)
                pre_channel = channel_mult
            if not is_last:
                downs.append(Downsample(pre_channel))
                feat_channels.append(pre_channel)
                now_res = now_res // 2
        self.downs = nn.ModuleList(downs)

        # Coll d'ampolla central (sempre amb SelfAttention al primer bloc, com a SR3 original)
        self.mid = nn.ModuleList(
            [
                ResnetBlocWithAttn(
                    pre_channel,
                    pre_channel,
                    noise_level_emb_dim=noise_level_channel,
                    norm_groups=norm_groups,
                    dropout=dropout,
                    with_attn=True,
                ),
                ResnetBlocWithAttn(
                    pre_channel,
                    pre_channel,
                    noise_level_emb_dim=noise_level_channel,
                    norm_groups=norm_groups,
                    dropout=dropout,
                    with_attn=False,
                ),
            ]
        )

        # Decoder (camí de pujada amb connexions skip concatenades)
        ups: list[nn.Module] = []
        for ind in reversed(range(num_mults)):
            is_last = ind < 1
            use_attn = now_res in attn_res
            channel_mult = inner_channel * channel_mults[ind]
            for _ in range(res_blocks + 1):
                ups.append(
                    ResnetBlocWithAttn(
                        pre_channel + feat_channels.pop(),
                        channel_mult,
                        noise_level_emb_dim=noise_level_channel,
                        norm_groups=norm_groups,
                        dropout=dropout,
                        with_attn=use_attn,
                    )
                )
                pre_channel = channel_mult
            if not is_last:
                ups.append(Upsample(pre_channel))
                now_res = now_res * 2
        self.ups = nn.ModuleList(ups)

        self.final_conv = Block(pre_channel, default(out_channel, in_channel), groups=norm_groups)

    def forward(self, x: Tensor, time: Tensor | None) -> Tensor:
        """Prediu el soroll ``eps`` donats ``x = cat([x_t, cond], dim=1)`` i el temps ``time``."""
        t = self.noise_level_mlp(time) if exists(self.noise_level_mlp) else None

        feats: list[Tensor] = []
        for layer in self.downs:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(x, t)
            else:
                x = layer(x)
            feats.append(x)

        for layer in self.mid:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(x, t)
            else:
                x = layer(x)

        for layer in self.ups:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(torch.cat((x, feats.pop()), dim=1), t)
            else:
                x = layer(x)

        return self.final_conv(x)
