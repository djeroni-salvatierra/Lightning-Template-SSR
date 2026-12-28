import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


def load_srf(path: str | Path) -> Tensor:
    """Llegeix la matriu de resposta espectral (SRF) del sensor i la normalitza per canal RGB.

    Args:
        path: camí al CSV de 31 files x 3 columnes (R, G, B) sense capçalera.

    Returns:
        Tensor ``float32`` de forma ``(3, C)`` amb suma unitària per a cada fila RGB.
    """
    df = pd.read_csv(path, header=None)
    # Transponem de (31 bandes, 3 canals) a (3 canals RGB, 31 bandes) i normalitzem cada fila
    # perquè un espectre pla blanc (tot 1.0) produeixi un blanc equilibrat (R=G=B=1.0).
    srf = torch.tensor(df.values, dtype=torch.float32).permute(1, 0)  # (3, C)
    return srf / srf.sum(dim=1, keepdim=True)


class CAVE(Dataset):
    """Dataset multiespectral CAVE (32 escenes x 31 bandes entre 400 i 700 nm).

    Suporta tant **SSR pura** (``task="ssr"``, ``sampling=1``, entrada ``rgb`` de mida
    ``[3, H, W]`` -> sortida ``[31, H, W]``) com **LSSR conjunta espacial+espectral**
    (``task="lssr"``, ``sampling > 1``, entrada ``lssr`` ``[3, H/r, W/r]`` -> ``[31, H, W]``).

    Tractament d'anomalies de ``complete_ms_data/``:
        - Les escenes estan doblement niades (``<root>/<scene>/<scene>/*.png``) i contenen
          fitxers auxiliars (``Thumbs.db``, ``*.bmp``, ``*:Zone.Identifier``); es filtren
          estrictament els ``.png``.
        - ``watercolors_ms`` és l'única escena desada en ``RGBA`` 8-bit ``uint8`` en lloc de
          ``I;16`` 16-bit ``uint16``: es llegeix pel canal 0 normalitzat per ``255.0`` i s'inclou
          només al split de ``train`` per no distorsionar les mètriques de ``val``/``test``.

    Cada escena sencera (512x512) es guarda en caché a ``<root>/cache/`` per evitar descodificar
    992 PNGs a cada execució, i el retall (``random_crop``) + *augmentation* D4 s'apliquen
    dinàmicament a ``__getitem__``.

    Args:
        root: carpeta arrel amb les escenes originals (ex. ``complete_ms_data``).
        split_path: camí al YAML que defineix quines escenes van a ``train``, ``val`` i ``test``.
        srf_path: camí al CSV amb la matriu SRF (31 x 3) per projectar els cubs a RGB.
        subset: conjunt a carregar (``"train"``, ``"val"`` o ``"test"``).
        sampling: factor d'escala espacial (``1`` en SSR pura; ``2``, ``4`` o ``8`` en LSSR).
        task: ``"ssr"`` (entrada RGB HR -> 31 bandes) o ``"lssr"`` (entrada RGB LR -> 31 bandes HR).
        patch_size: mida dels pegats quadrats; si és ``None``, retorna l'escena sencera 512x512.
        random_crop: ``True`` extreu pegats aleatoris (train); ``False`` fa retall central (val).
        patches_per_scene: quants pegats es mostregen per escena en cada època.
        augment: si és ``True``, aplica flips H/V i rotacions de 90 graus (D4) a entrada i GT.
        noise_std: desviació estàndard de soroll gaussià fix afegit a l'entrada (0 = desactivat).
        noise_seed: llavor aleatòria per al soroll determinista ``noise_std``.
        train_noise_levels: llista opcional de nivells de soroll aleatoris en train (None = off). 
        train_noise_scale: escala dels valors de ``train_noise_levels`` (255.0 per nivells 8-bit).
            Cada valor de la llista es divideix per aquest valor.
        use_cache: si és ``True``, guarda/llegeix les escenes simulades a ``<root>/cache/``.
    """

    CACHE_SUBDIR = "cache"

    def __init__(
        self,
        root: str | Path,
        split_path: str | Path,
        srf_path: str | Path,
        subset: str,
        sampling: int = 1,
        task: str = "ssr",
        patch_size: int | None = 128,
        random_crop: bool = False,
        patches_per_scene: int = 1,
        augment: bool = False,
        noise_std: float = 0.0,
        noise_seed: int = 0,
        train_noise_levels: list[float] | None = None,
        train_noise_scale: float = 255.0,
        use_cache: bool = True,
    ) -> None:
        super().__init__()

        # Pas 1: Validar tots els arguments abans de llegir cap fitxer del disc.
        if subset not in ("train", "val", "test"):
            raise ValueError(f"subset ha de ser 'train', 'val' o 'test', no {subset!r}")
        if sampling < 1:
            raise ValueError(f"sampling ha de ser >= 1, no {sampling}")
        if task not in ("ssr", "lssr"):
            raise ValueError(f"task ha de ser 'ssr' o 'lssr', no {task!r}")
        if task == "ssr" and sampling != 1:
            raise ValueError(
                f"Amb task='ssr' cal sampling=1 (rebut sampling={sampling}); "
                "per a superresolució espacial+espectral usa dataset.datamodule.task=lssr."
            )
        if patch_size is not None and (patch_size <= 0 or patch_size % sampling != 0):
            raise ValueError(f"patch_size ({patch_size}) ha de ser positiu i múltiple de sampling={sampling}")
        if patches_per_scene < 1:
            raise ValueError(f"patches_per_scene ha de ser >= 1, no {patches_per_scene}")
        if noise_std < 0:
            raise ValueError(f"noise_std ha de ser >= 0, no {noise_std}")
        if train_noise_levels is not None and any(lvl < 0 for lvl in train_noise_levels):
            raise ValueError(f"train_noise_levels ha de ser >= 0, rebut {list(train_noise_levels)}")

        # Pas 2: Desar la configuració, normalitzar els nivells de soroll i carregar la matriu SRF.
        self.root = Path(root)
        self.ratio = sampling
        self.task = task
        self.patch_size = patch_size
        self.random_crop = random_crop
        self.patches_per_scene = patches_per_scene
        self.augment = augment
        self.noise_std = noise_std
        self.noise_seed = noise_seed

        self.train_noise_stds: Tensor | None = None
        if train_noise_levels:
            self.train_noise_stds = torch.tensor(
                [float(lvl) / float(train_noise_scale) for lvl in train_noise_levels],
                dtype=torch.float32,
            )

        self.srf = load_srf(srf_path)  # (3, C)

        # Pas 3: Carregar el subconjunt des de caché (.pt) si existeix; si no, llegir PNGs,
        # simular les imatges RGB/LR i desar la caché per a futures execucions.
        cache_path = self.root / self.CACHE_SUBDIR / f"{subset}_x{self.ratio}.pt"
        if use_cache and cache_path.is_file():
            # Primera càrrega ràpida: llegim directament els tensors ja simulats del disc.
            cached = torch.load(cache_path, weights_only=True)
            self.gt, self.rgb, self.low_hs, self.lssr, self.names = (
                cached["gt"],
                cached["rgb"],
                cached["low_hs"],
                cached["lssr"],
                cached["names"],
            )
        else:
            with open(split_path, "r", encoding="utf-8") as f:
                scenes = yaml.safe_load(f)[subset]

            cubes, names = self._load_scenes(self.root, scenes)
            gt, pan, lr, lssr = self._simulate_scenes(cubes)
            self.gt, self.rgb, self.low_hs, self.lssr, self.names = gt, pan, lr, lssr, names

            if use_cache:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                # Escriptura atòmica: escrivim en un fitxer temporal i després reanomenem
                # perquè un tall a mitges no deixi una caché corrupta al disc.
                tmp_path = cache_path.with_name(f"{cache_path.name}.tmp.{os.getpid()}")
                torch.save(
                    {"gt": gt, "rgb": pan, "low_hs": lr, "lssr": lssr, "names": names},
                    tmp_path,
                )
                os.replace(tmp_path, cache_path)

        # Pas 4: Seleccionar quina imatge RGB entra al model (SSR = alta res., LSSR = baixa res.)
        # i aplicar-hi soroll fix si s'ha configurat `noise_std > 0`.
        self.inp = self.rgb if self.task == "ssr" else self.lssr
        if self.noise_std > 0:
            self.inp = self._add_input_noise(self.inp, self.noise_std, self.noise_seed)

        self.channels = self.gt.shape[1]

    @staticmethod
    def _resolve_scene_dir(root: Path, scene: str) -> Path:
        """Resol tant `<root>/<scene>/*.png` com la carpeta doblement niada `<root>/<scene>/<scene>/*.png`."""
        nested = root / scene / scene
        if nested.is_dir() and any(p.name.endswith(".png") for p in nested.iterdir()):
            return nested
        direct = root / scene
        if direct.is_dir() and any(p.name.endswith(".png") for p in direct.iterdir()):
            return direct
        raise FileNotFoundError(f"No s'han trobat fitxers .png per a l'escena {scene!r} dins {root}")

    @classmethod
    def _load_one_scene(cls, root: Path, scene: str) -> np.ndarray:
        """Carrega les 31 bandes espectrals d'una escena normalitzades a float32 dins [0, 1]."""
        scene_dir = cls._resolve_scene_dir(root, scene)
        # Filtre estricte per `.png` (ignora Thumbs.db, *_RGB.bmp i *:Zone.Identifier).
        pngs = sorted(f for f in os.listdir(scene_dir) if f.endswith(".png"))
        cube = []
        for filename in pngs:
            with Image.open(scene_dir / filename) as im:
                arr = np.array(im)
            # Anomalia coneguda de watercolors_ms: PNG RGBA de 8 bits (512, 512, 4) amb R=G=B.
            if arr.ndim == 3 or scene == "watercolors_ms":
                band = arr[..., 0].astype(np.float32) / 255.0
            else:
                band = arr.astype(np.float32) / 65535.0
            if band.shape != (512, 512):
                raise ValueError(f"Mida inesperada {band.shape} a {scene_dir / filename}")
            cube.append(band)

        if len(cube) != 31:
            raise ValueError(f"S'esperaven 31 bandes a {scene_dir}, trobades {len(cube)}")
        return np.stack(cube, axis=0)

    @classmethod
    def _load_scenes(cls, root: Path, scenes: list[str]) -> tuple[list[np.ndarray], list[str]]:
        """Decodifica totes les escenes del subconjunt en paral·lel per minimitzar esperes de disc."""
        with ThreadPoolExecutor(max_workers=min(32, (os.cpu_count() or 4) * 2)) as pool:
            cubes = list(pool.map(lambda s: cls._load_one_scene(root, s), scenes))
        names = [scene[:-3] if scene.endswith("_ms") else scene for scene in scenes]
        return cubes, names

    def _simulate_scenes(self, cubes: list[np.ndarray]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Genera el cub GT, la projecció RGB (via SRF) i les versions de baixa resolució."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        channels = cubes[0].shape[0]
        # Ajuntem totes les escenes del subconjunt en un sol tensor (N, 31, 512, 512) per simular
        # en paral·lel a GPU/CPU amb una sola crida vectoritzada.
        x = torch.tensor(np.stack(cubes, axis=0), dtype=torch.float32, device=device)
        srf = self.srf.to(device)

        # Projecció física del cub hiperespectral (C=31) a imatge RGB (R=3): rgb[r] = sum_c srf[r,c] * x[c].
        pan = torch.einsum("rc,nchw->nrhw", srf, x)
        # Quantitzem a 8 bits (0..255) per simular un sensor de càmera RGB estàndard.
        pan = (255.0 * pan.clamp(0.0, 1.0)).to(torch.uint8).float() / 255.0

        if self.ratio == 1:
            # En SSR pura (sampling=1) no s'aplica desenfocament gaussià ni reducció espacial.
            lr = x
            lssr = pan
        else:
            # En LSSR (sampling > 1), simulem primer el desenfocament òptic (PSF gaussiana per banda)
            # i després reduïm la resolució espacial abans de projectar a RGB.
            sigma = 0.5 * self.ratio
            # Assegurem un nucli sempre senar perquè padding=kernel_size//2 preservi la mida exacta.
            kernel_size = 2 * int(round(sigma)) + 1
            padding = kernel_size // 2
            kernel = self._gaussian_kernel(kernel_size, sigma, channels).to(device)

            # groups=channels aplica el mateix filtre 2D a cada una de les 31 bandes per separat.
            lr = F.conv2d(x, kernel, padding=padding, groups=channels)
            lr = F.interpolate(lr, scale_factor=1.0 / self.ratio, mode="bilinear", align_corners=False)
            lssr = torch.einsum("rc,nchw->nrhw", srf, lr)

            lr = (255.0 * lr.clamp(0.0, 1.0)).to(torch.uint8).float() / 255.0
            lssr = (255.0 * lssr.clamp(0.0, 1.0)).to(torch.uint8).float() / 255.0

        return x.cpu(), pan.cpu(), lr.cpu(), lssr.cpu()

    @staticmethod
    def _gaussian_kernel(kernel_size: int, sigma: float, channels: int) -> Tensor:
        """Construeix un filtre gaussià 2D normalitzat replicat per a les ``channels`` bandes."""
        ax = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1, dtype=torch.float32)
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kernel = torch.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
        kernel_2d = kernel / kernel.sum()
        return kernel_2d.expand(channels, 1, kernel_size, kernel_size)

    @staticmethod
    def _add_input_noise(inp: Tensor, noise_std: float, noise_seed: int) -> Tensor:
        """Afegeix soroll gaussià determinista a l'entrada (útil per avaluar robustesa en test)."""
        gen = torch.Generator(device="cpu").manual_seed(int(noise_seed))
        noise = torch.randn(inp.shape, generator=gen, dtype=torch.float32)
        return (inp.float() + noise_std * noise).clamp_(0.0, 1.0).to(inp.dtype)

    def _augment_input_noise(self, inp: Tensor) -> Tensor:
        """Afegeix aleatòriament un dels nivells de soroll configurats durant l'entrenament."""
        std = float(self.train_noise_stds[torch.randint(len(self.train_noise_stds), (1,))].item())
        if std == 0.0:
            return inp
        return (inp + std * torch.randn_like(inp)).clamp_(0.0, 1.0)

    @staticmethod
    def _random_augment_pair(high: Tensor, low: Tensor) -> tuple[Tensor, Tensor]:
        """Aplica les mateixes simetries D4 a la parella (high, low) per mantenir alineació."""
        if torch.rand(()) < 0.5:
            high = torch.flip(high, dims=(2,))
            low = torch.flip(low, dims=(2,))
        if torch.rand(()) < 0.5:
            high = torch.flip(high, dims=(1,))
            low = torch.flip(low, dims=(1,))
        if high.size(1) == high.size(2) and torch.rand(()) < 0.5:
            high = high.transpose(1, 2)
            low = low.transpose(1, 2)
        return high, low

    def __len__(self) -> int:
        # Cada època visita `patches_per_scene` vegades cada escena (amb pegats aleatoris diferents).
        return len(self.names) * self.patches_per_scene

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """Retorna una parella ``(cub_gt_31, entrada_rgb_3)`` amb retall i *augmentation* aplicats."""
        # El mòdul (%) fa que l'índex doni la volta sobre les N escenes del split.
        scene_idx = index % len(self.names)
        high = self.gt[scene_idx]
        low = self.inp[scene_idx]

        # Factor espacial efectiu entre sortida (31 bandes HR) i entrada (3 bandes RGB).
        scale = high.size(-1) // low.size(-1)

        if self.patch_size is not None:
            # Treballem en coordenades de l'entrada (`p_lr`) i multipliquem per `scale` a `high`
            # perquè tots dos pegats quedin alineats píxel a píxel fins i tot quan sampling > 1.
            p_lr = self.patch_size // scale
            _, h_lr, w_lr = low.shape
            if h_lr < p_lr or w_lr < p_lr:
                raise ValueError(f"Escena ({h_lr}x{w_lr} LR) més petita que p_lr={p_lr}")
            if self.random_crop:
                top_lr = int(torch.randint(0, h_lr - p_lr + 1, ()).item())
                left_lr = int(torch.randint(0, w_lr - p_lr + 1, ()).item())
            else:
                top_lr = (h_lr - p_lr) // 2
                left_lr = (w_lr - p_lr) // 2

            low = low[:, top_lr : top_lr + p_lr, left_lr : left_lr + p_lr]
            high = high[
                :,
                top_lr * scale : (top_lr + p_lr) * scale,
                left_lr * scale : (left_lr + p_lr) * scale,
            ]

        if self.augment:
            high, low = self._random_augment_pair(high, low)

        if self.train_noise_stds is not None:
            low = self._augment_input_noise(low)

        return high, low


class CAVEDataModule(pl.LightningDataModule):
    """DataModule de Lightning per a CAVE (SSR o LSSR).

    En entrenament extreu ``patches_per_scene`` pegats aleatoris de ``patch_size`` amb
    *augmentation* D4. En validació i test entrega les escenes senceres (512x512) amb
    ``batch_size=1``.

    Args:
        root: carpeta arrel de les escenes (ex. ``complete_ms_data``).
        split_path: YAML amb la llista d'escenes de ``train``, ``val`` i ``test``.
        srf_path: CSV amb la resposta espectral (SRF) del sensor RGB.
        sampling: factor espacial (``1`` per a SSR pura; ``2/4/8`` per a LSSR).
        task: ``"ssr"`` (RGB HR -> 31 bandes) o ``"lssr"`` (RGB LR -> 31 bandes HR).
        patch_size: mida dels pegats en entrenament (``None`` = escena sencera 512x512).
        val_patch_size: mida dels pegats en validació (``None`` = escenes 512x512 senceres).
        patches_per_scene: nombre de pegats aleatoris per escena i època en entrenament.
        augment: activa flips i rotacions D4 en entrenament.
        batch_size: nombre de pegats per batch en entrenament (i validació si ``val_patch_size`` != None).
        num_workers: processos de CPU en paral·lel per carregar batches.
        noise_std: soroll gaussià fix a l'entrada RGB (0.0 = sense soroll).
        train_noise_levels: nivells de soroll aleatoris opcionals durant l'entrenament.
        use_cache: si és ``True``, utilitza la caché ``.pt`` a ``<root>/cache/``.
    """

    def __init__(
        self,
        root: str,
        split_path: str,
        srf_path: str,
        sampling: int = 1,
        task: str = "ssr",
        patch_size: int | None = 128,
        val_patch_size: int | None = None,
        patches_per_scene: int = 32,
        augment: bool = True,
        batch_size: int = 8,
        num_workers: int = 4,
        noise_std: float = 0.0,
        train_noise_levels: list[float] | None = None,
        use_cache: bool = True,
    ) -> None:
        super().__init__()
        self.root = root
        self.split_path = split_path
        self.srf_path = srf_path
        self.sampling = sampling
        self.task = task
        self.patch_size = patch_size
        self.val_patch_size = val_patch_size
        self.patches_per_scene = patches_per_scene
        self.augment = augment
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.noise_std = noise_std
        self.train_noise_levels = train_noise_levels
        self.use_cache = use_cache

    def setup(self, stage: str | None = None) -> None:
        """Instancia els datasets corresponents a cada fase (``fit``, ``validate`` o ``test``)."""
        if stage in ("fit", None):
            # Train: pegats aleatoris + augmentation D4 per evitar memoritzar les 20 escenes.
            self.train_set = CAVE(
                root=self.root,
                split_path=self.split_path,
                srf_path=self.srf_path,
                subset="train",
                sampling=self.sampling,
                task=self.task,
                patch_size=self.patch_size,
                random_crop=True,
                patches_per_scene=self.patches_per_scene,
                augment=self.augment,
                noise_std=self.noise_std,
                train_noise_levels=self.train_noise_levels,
                use_cache=self.use_cache,
            )
        if stage in ("fit", "validate", None):
            # Validation: determinista (sense augmentation ni random_crop) per comparar èpoques.
            self.val_set = CAVE(
                root=self.root,
                split_path=self.split_path,
                srf_path=self.srf_path,
                subset="val",
                sampling=self.sampling,
                task=self.task,
                patch_size=self.val_patch_size,
                random_crop=False,
                patches_per_scene=1,
                augment=False,
                noise_std=self.noise_std,
                use_cache=self.use_cache,
            )
        if stage in ("test", None):
            # Test: sempre les 6 escenes senceres (512x512) sense alteracions aleatòries.
            self.test_set = CAVE(
                root=self.root,
                split_path=self.split_path,
                srf_path=self.srf_path,
                subset="test",
                sampling=self.sampling,
                task=self.task,
                patch_size=None,
                random_crop=False,
                patches_per_scene=1,
                augment=False,
                noise_std=self.noise_std,
                use_cache=self.use_cache,
            )

    def train_dataloader(self) -> DataLoader:
        """DataLoader d'entrenament amb barreja aleatòria i càrrega paral·lela en CPU."""
        train_bs = self.batch_size if self.patch_size is not None else 1
        return DataLoader(
            self.train_set,
            batch_size=train_bs,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        """DataLoader de validació (``batch_size=1`` quan s'avaluen escenes senceres)."""
        val_bs = self.batch_size if self.val_patch_size is not None else 1
        return DataLoader(
            self.val_set,
            batch_size=val_bs,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.num_workers > 0,
        )

    def test_dataloader(self) -> DataLoader:
        """DataLoader de test (1 escena 512x512 per pas)."""
        return DataLoader(
            self.test_set,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
