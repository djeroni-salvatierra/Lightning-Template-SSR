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

        if subset not in ("train", "val", "test"):
            raise ValueError(f"subset ha de ser 'train', 'val' o 'test', no {subset!r}")
        if sampling < 1:
            raise ValueError(f"sampling ha de ser >= 1, no {sampling}")
        if task not in ("ssr", "lssr"):
            raise ValueError(f"task ha de ser 'ssr' o 'lssr', no {task!r}")
        if patch_size is not None and (patch_size <= 0 or patch_size % sampling != 0):
            raise ValueError(f"patch_size ({patch_size}) ha de ser positiu i múltiple de sampling={sampling}")
        if patches_per_scene < 1:
            raise ValueError(f"patches_per_scene ha de ser >= 1, no {patches_per_scene}")
        if noise_std < 0:
            raise ValueError(f"noise_std ha de ser >= 0, no {noise_std}")
        if train_noise_levels is not None and any(lvl < 0 for lvl in train_noise_levels):
            raise ValueError(f"train_noise_levels ha de ser >= 0, rebut {list(train_noise_levels)}")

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

        cache_path = self.root / self.CACHE_SUBDIR / f"{subset}_x{self.ratio}.pt"
        if use_cache and cache_path.is_file():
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
                tmp_path = cache_path.with_name(f"{cache_path.name}.tmp.{os.getpid()}")
                torch.save(
                    {"gt": gt, "rgb": pan, "low_hs": lr, "lssr": lssr, "names": names},
                    tmp_path,
                )
                os.replace(tmp_path, cache_path)

        # Seleccionem l'entrada RGB segons la tasca: alta resolució (SSR) o baixa resolució (LSSR).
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
        x = torch.tensor(np.stack(cubes, axis=0), dtype=torch.float32, device=device)
        srf = self.srf.to(device)

        pan = torch.einsum("rc,nchw->nrhw", srf, x)
        pan = (255.0 * pan.clamp(0.0, 1.0)).to(torch.uint8).float() / 255.0

        if self.ratio == 1:
            # En SSR pura (sampling=1) no s'aplica desenfocament gaussià ni reducció espacial.
            lr = x
            lssr = pan
        else:
            sigma = 0.5 * self.ratio
            # Assegurem un nucli sempre senar perquè padding=kernel_size//2 preservi la mida exacta.
            kernel_size = 2 * int(round(sigma)) + 1
            padding = kernel_size // 2
            kernel = self._gaussian_kernel(kernel_size, sigma, channels).to(device)

            lr = F.conv2d(x, kernel, padding=padding, groups=channels)
            lr = F.interpolate(lr, scale_factor=1.0 / self.ratio, mode="bilinear", align_corners=False)
            lssr = torch.einsum("rc,nchw->nrhw", srf, lr)

            lr = (255.0 * lr.clamp(0.0, 1.0)).to(torch.uint8).float() / 255.0
            lssr = (255.0 * lssr.clamp(0.0, 1.0)).to(torch.uint8).float() / 255.0

        return x.cpu(), pan.cpu(), lr.cpu(), lssr.cpu()

    @staticmethod
    def _gaussian_kernel(kernel_size: int, sigma: float, channels: int) -> Tensor:
        ax = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1, dtype=torch.float32)
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kernel = torch.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
        kernel_2d = kernel / kernel.sum()
        return kernel_2d.expand(channels, 1, kernel_size, kernel_size)

    @staticmethod
    def _add_input_noise(inp: Tensor, noise_std: float, noise_seed: int) -> Tensor:
        gen = torch.Generator(device="cpu").manual_seed(int(noise_seed))
        noise = torch.randn(inp.shape, generator=gen, dtype=torch.float32)
        return (inp.float() + noise_std * noise).clamp_(0.0, 1.0).to(inp.dtype)

    def _augment_input_noise(self, inp: Tensor) -> Tensor:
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
        return len(self.names) * self.patches_per_scene

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        scene_idx = index % len(self.names)
        high = self.gt[scene_idx]
        low = self.inp[scene_idx]

        # Factor espacial efectiu entre sortida (31 bandes HR) i entrada (3 bandes RGB).
        scale = high.size(-1) // low.size(-1)

        if self.patch_size is not None:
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
        if stage in ("fit", None):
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
        return DataLoader(
            self.test_set,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
