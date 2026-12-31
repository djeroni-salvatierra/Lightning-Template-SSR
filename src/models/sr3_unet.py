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
    """Comprova si un valor no és ``None``.

    Inputs: ``x`` (qualsevol objecte o ``None``).
    Output: ``bool`` (``True`` si ``x is not None``).
    """
    return x is not None


def default(val, d):
    """Retorna ``val`` si existeix; si és ``None``, retorna ``d`` (o el resultat de cridar ``d()``).

    Inputs: ``val`` (valor opcional), ``d`` (valor per defecte o funció sense arguments).
    Output: ``val`` si no és ``None``, sinó el valor per defecte.
    """
    if exists(val):
        return val
    return d() if isfunction(d) else d


class PositionalEncoding(nn.Module):
    """Codificació posicional sinusoïdal per injectar el pas de temps o nivell de soroll.

    Per què no passem directament el número ``t`` (ex. 500) a la xarxa?
        Un sol escalar és massa pobre i costa que la xarxa distingeixi fàcilment ``t=10`` de
        ``t=11`` alhora que cobreix fins a ``t=999``. Aquest mòdul converteix ``t`` en un
        "codi de barres" suau de ``dim`` números (com les busques d'un rellotge: unes giren
        molt ràpid i unes altres molt a poc a poc), de manera que cada ``t`` té una empremta
        única de forma ``(B, dim)`` (ex. ``(B, 32)``).
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, noise_level: Tensor) -> Tensor:
        """Converteix cada pas temporal ``t`` en una empremta sinusoïdal.

        Inputs: ``noise_level`` ``(B,)`` (o tensor escalar/aplanable amb el pas ``t``).
                És un vector on cada imatge del batch té el seu propi t (pas de temps).
        Output: ``encoding`` ``(B, dim)`` amb valors dins ``[-1, 1]``.

        Recordatori: unsqueeze(dim) afegeix una dimensió de mida 1 a la posició dim
        """
        # 1) Assegurem tensor 1D en punt flotant de forma (B,) (array unidimensional) perquè step / count no faci divisió entera.
        noise_level = noise_level.view(-1).float()
        # 2) Creem `dim // 2` freqüències (la meitat seran sin i l'altra meitat cos -> total = dim).
        count = self.dim // 2
        # `step` va de 0 a ~1: determina la velocitat de cada "busca del rellotge".
        # torch.arange(count) crea nombres des de 0 fins count-1, en dividir entre count tenim nombres
        # equidistants entre 0 i 1
        # dtype i device asseguren que la llista sigui del mateix tipus de nombre i que estigui al
        # mateix dispositiu que noise_level
        step = torch.arange(count, dtype=noise_level.dtype, device=noise_level.device) / count
        # `exp(-log(1e4) * step)` és el mateix que `1 / (10000 ** step)`:
        #   - Quan step=0 -> freqüència = 1 (ona ràpida: diferencia t=10 vs t=11).
        #   - Quan step->1 -> freqüència ~ 1/10000 (ona lenta: diferencia t=50 vs t=900).
        # Resultat de forma (B, count): cada fila és el pas `t` multiplicat per totes les freqüències.
        # noise_level.unsqueeze(1) transforma el array en una matriu de B files * 1 columna
        # step.unsqueeze(0) transforma el array en una matriu de 1 fila * count columnes
        # la multiplicació crea una matriu de B files * count columnes on cada element es el
        # producte de noise_level.unsqueeze(1) * torch.exp(-math.log(1e4) * step.unsqueeze(0))
        encoding = noise_level.unsqueeze(1) * torch.exp(-math.log(1e4) * step.unsqueeze(0))
        # 3) Apliquem sin i cos i els concatenem -> (B, dim), valors sempre acotats dins [-1, 1].
        # torch.sin(encoding) i torch.cos(encoding) transformen el tensor en una matriu de B files * count columnes
        # concatenem per obtenir una matriu de B files * dim columnes on cada fila és de la forma
        # [sin(freq_0*t), ..., sin(freq_{count-1}*t), cos(freq_0*t), ..., cos(freq_{count-1}*t)]
        encoding = torch.cat([torch.sin(encoding), torch.cos(encoding)], dim=-1)
        return encoding


class FeatureWiseAffine(nn.Module):
    """Injecta l'embedding temporal dins dels mapes de característiques (suma o FiLM gamma/beta).

    Com ajuda a la xarxa?
        Els pesos convolucionals són els mateixos tant per a t=900 (molt soroll) com per a t=10
        (detalls fins). Aquesta capa actua com una taula de mescles que adapta cada canal segons t:
          - ``beta`` (desplaçament) puja o baixa el nivell base de cada canal.
          - ``1 + gamma`` (escala, només si ``use_affine_level=True``) fa de rodeta de volum:
            pot apagar un canal (gamma ~ -1 -> 0) o amplificar-lo (gamma > 0). Usar ``1 + gamma``
            fa que a l'inici (quan els pesos estan prop de 0) el multiplicador comenci en 1.
    """

    def __init__(self, in_channels: int, out_channels: int, use_affine_level: bool = False) -> None:
        super().__init__()
        self.use_affine_level = use_affine_level
        # Embolicat en nn.Sequential per fidelitat al codi original d'SR3 (Janspiry).
        # Si use_affine_level=True, treu el doble de canals (per a gamma i beta).
        self.noise_func = nn.Sequential(
            nn.Linear(in_channels, out_channels * (1 + int(self.use_affine_level)))
        )

    def forward(self, x: Tensor, noise_embed: Tensor) -> Tensor:
        """Modula el mapa ``x`` amb l'embedding temporal ``noise_embed``.

        Inputs: ``x`` ``(B, out_channels, H, W)``, ``noise_embed`` ``(B, in_channels)``
        En principi, in_channels és count*2 (veure PositionalEncoding).
        Output: tensor modulat ``(B, out_channels, H, W)``.
        """
        # Agafam la mida del batch
        batch = x.shape[0]
        if self.use_affine_level:
            # 1) self.noise_func(noise_embed): (B, in_channels) -> (B, 2*out_channels)
            # 2) .view(batch, -1, 1, 1): reorganitza a (B, 2*out_channels, 1, 1).
            #    Les dues dimensions finals valen 1 perquè, donat un canal, PyTorch apliqui
            #    exactament la mateixa escala i desplaçament a TOTS els píxels (H x W) via broadcasting.
            # 3) .chunk(2, dim=1): parteix els 2*out_channels en dues meitats iguals ->
            #    gamma (B, out_channels, 1, 1) i beta (B, out_channels, 1, 1).
            gamma, beta = self.noise_func(noise_embed).view(batch, -1, 1, 1).chunk(2, dim=1)
            x = (1 + gamma) * x + beta
        else:
            # Mode per defecte: només desplaçament (B, out_channels, 1, 1) aplicat a tots els H x W píxels.
            x = x + self.noise_func(noise_embed).view(batch, -1, 1, 1)
        return x


class Swish(nn.Module):
    """Activació Swish / SiLU original d'SR3: x * sigmoid(x)."""

    def forward(self, x: Tensor) -> Tensor:
        """Aplica l'activació Swish element a element.

        Inputs: ``x`` (qualsevol forma ``(...)``).
        Output: tensor de la mateixa forma que ``x``.
        """
        return x * torch.sigmoid(x)


class Upsample(nn.Module):
    """Pujada de resolució x2 amb interpolació nearest + convolució 3x3."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        """Duplica la resolució espacial (nearest x2 + Conv3x3).

        Inputs: ``x`` ``(B, dim, H, W)``.
        Output: tensor ``(B, dim, 2*H, 2*W)``.
        """
        return self.conv(self.up(x))


class Downsample(nn.Module):
    """Reducció de resolució x2 mitjançant convolució 3x3 amb stride=2."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, 2, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Redueix a la meitat la resolució espacial (Conv3x3 amb stride=2).

        Inputs: ``x`` ``(B, dim, H, W)``.
        Output: tensor ``(B, dim, H/2, W/2)``.
        """
        return self.conv(x)


class Block(nn.Module):
    """Bloc bàsic d'SR3: GroupNorm -> Swish -> Dropout opcional -> Conv3x3.

    Què fa ``GroupNorm(groups, dim)``?
        Divideix els ``dim`` canals de CADA imatge per separat en ``groups`` grups (ex. ``32`` canals
        en ``16`` grups de ``2`` canals) i normalitza cada grup a mitjana ``0`` i desviació ``1``,
        seguit d'un ajust entrenable ``gamma * x_norm + beta`` per canal (``2 * dim`` pesos).
        A diferència de ``BatchNorm``, no depèn de les altres imatges del batch, així que és
        totalment estable amb ``batch_size=4`` (entrenament) o ``batch_size=1`` (validació/test).
    """

    def __init__(self, dim: int, dim_out: int, groups: int = 32, dropout: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            # `groups` ha de dividir exactament `dim` (per això a sr3_unet.yaml posem norm_groups=16 amb inner_channel=32).
            nn.GroupNorm(groups, dim),
            Swish(),
            nn.Dropout(dropout) if dropout != 0 else nn.Identity(),
            nn.Conv2d(dim, dim_out, 3, padding=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Aplica GroupNorm -> Swish -> Dropout opcional -> Conv3x3.

        Inputs: ``x`` ``(B, dim, H, W)``.
        Output: tensor ``(B, dim_out, H, W)``.
        """
        return self.block(x)


class ResnetBlock(nn.Module):
    """Bloc residual d'SR3 amb injecció temporal entre ``block1`` i ``block2``.

    Args:
        dim: nombre de canals d'entrada.
        dim_out: nombre de canals de sortida.
        noise_level_emb_dim: dimensió de l'embedding temporal (``None`` = sense injecció de temps).
        dropout: probabilitat d'apagar activacions aleatòriament a ``block2`` (regularització).
        use_affine_level: ``True`` usa escala+desplaçament (FiLM); ``False`` només desplaçament.
        norm_groups: nombre de grups per a ``GroupNorm`` dins de ``block1`` i ``block2``.
    """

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
        """Executa ``block1``, injecta el temps (si existeix), ``block2`` i suma la residual.

        Inputs: ``x`` ``(B, dim, H, W)``, ``time_emb`` ``(B, noise_level_emb_dim)`` o ``None``.
        Output: tensor ``(B, dim_out, H, W)``.
        """
        h = self.block1(x)
        if self.noise_func is not None and time_emb is not None:
            h = self.noise_func(h, time_emb)
        h = self.block2(h)
        return h + self.res_conv(x)


class SelfAttention(nn.Module):
    """Self-Attention espacial 2D original d'SR3 amb connexió residual.

    Args:
        in_channel: nombre de canals d'entrada i sortida del bloc d'atenció.
        n_head: nombre de *caps d'atenció* (Multi-Head Attention) en paral·lel.
            Divideix ``in_channel`` en ``n_head`` sub-espais independents de mida
            ``head_dim = in_channel // n_head`` perquè cada cap pugui fixar-se en un tipus
            de relació diferent (ex. color, il·luminació o textura). Això, clar, suposant
            que cada grup de canals mira un tipus de relació diferent. Per defecte val ``1``
            (atenció d'un sol cap, com a l'SR3 original); ha de dividir ``in_channel``.
        norm_groups: nombre de grups per a la capa ``GroupNorm`` prèvia a calcular Q, K i V.
    """

    def __init__(self, in_channel: int, n_head: int = 1, norm_groups: int = 32) -> None:
        super().__init__()
        self.n_head = n_head
        self.norm = nn.GroupNorm(norm_groups, in_channel)
        self.qkv = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out = nn.Conv2d(in_channel, in_channel, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Calcula Self-Attention 2D entre tots els píxels espacials i hi suma ``x``.

        Inputs: ``x`` ``(B, in_channel, H, W)``.
        Output: tensor ``(B, in_channel, H, W)``.
        """
        batch, channel, height, width = x.shape
        n_head = self.n_head
        # Cada cap d'atenció rep una porció igual dels canals.
        head_dim = channel // n_head

        # 1) Normalitzem cada imatge per separat (GroupNorm) per estabilitzar l'atenció.
        norm = self.norm(x)
        # 2) Una sola Conv1x1 calcula Q, K i V de cop -> (B, 3*C, H, W).
        #    Amb .view() separem els `n_head` caps -> (B, n_head, 3*head_dim, H, W).
        qkv = self.qkv(norm).view(batch, n_head, head_dim * 3, height, width)
        # 3) Tallem la dimensió 2 en 3 parts iguals -> cadascuna de forma (B, n_head, head_dim, H, W):
        #      - query (Q): "què busca aquest píxel?"
        #      - key   (K): "què ofereix cada altre píxel?"
        #      - value (V): "quina informació conté cada píxel per compartir?"
        query, key, value = qkv.chunk(3, dim=2)

        # 4) Puntuació de similitud entre TOTES les parelles de píxels (h, w) i (y, x):
        #    - einsum: tota lletra que surt a l'esquerra però NO a la dreta (aquí `c`) es multiplica
        #      i se suma: attn[b,n,h,w,y,x] = sum_c(query[b,n,c,h,w] * key[b,n,c,y,x]).
        #    - .contiguous(): reordena els valors seguits en memòria perquè el .view() següent no falli.
        #    - / sqrt(channel): evita números massa grans que saturarien el softmax (tot a 0 menys un 1).
        #    Resultat: (B, n_head, H, W, H, W).
        attn = torch.einsum("bnchw, bncyx -> bnhwyx", query, key).contiguous() / math.sqrt(channel)
        # 5) Aplanem la parella (y, x) en una sola llista de H*W píxels per aplicar softmax:
        #    així, per a cada píxel (h, w), els pesos cap a tots els (y, x) sumen 1.0 (percentatges).
        attn = attn.view(batch, n_head, height, width, -1)
        attn = torch.softmax(attn, -1)
        #    Recuperem la forma 2D (B, n_head, H, W, H, W) per al següent einsum.
        attn = attn.view(batch, n_head, height, width, height, width)

        # 6) Per a cada píxel (h, w), fem la suma ponderada dels `value` de tots els píxels (y, x)
        #    segons els percentatges d'atenció `attn` -> (B, n_head, head_dim, H, W).
        out = torch.einsum("bnhwyx, bncyx -> bnchw", attn, value).contiguous()
        # 7) Tornem a ajuntar tots els caps a (B, C, H, W) i mesclem amb la Conv1x1 final `self.out`.
        out = self.out(out.view(batch, channel, height, width))
        # 8) Connexió residual: sumem el resultat a l'entrada original `x`.
        return out + x


class ResnetBlocWithAttn(nn.Module):
    """Combina un ``ResnetBlock`` condicional en temps amb ``SelfAttention`` opcional.

    Args:
        dim: nombre de canals d'entrada.
        dim_out: nombre de canals de sortida.
        noise_level_emb_dim: dimensió de l'embedding temporal (``None`` = sense temps).
        norm_groups: nombre de grups per a ``GroupNorm`` (tant al ResNet com a l'atenció).
        dropout: probabilitat de dropout dins el ``ResnetBlock``.
        with_attn: si és ``True``, afegeix ``SelfAttention`` just després del ``ResnetBlock``.
    """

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
        """Passa ``x`` pel ``ResnetBlock`` (amb temps) i opcionalment per ``SelfAttention``.

        Inputs: ``x`` ``(B, dim, H, W)``, ``time_emb`` ``(B, noise_level_emb_dim)`` o ``None``.
        Output: tensor ``(B, dim_out, H, W)``.
        """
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
        """Prediu el soroll ``eps`` donats ``x = cat([x_t, cond], dim=1)`` i el temps ``time``.

        Inputs: ``x`` ``(B, in_channel, H, W)``, ``time`` ``(B,)`` o ``None``.
        Output: ``eps_pred`` ``(B, out_channel, H, W)``.
        """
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
