from collections.abc import Callable
from pathlib import Path

import lightning.pytorch as pl
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from src.data.degradation import average_downsample

SAMPLINGS = (2, 4, 8)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


class DIV2K(Dataset):
    """Parelles (alta resolució, baixa resolució) llegides sota demanda des de disc (Opció D).

    Decisions de disseny (pensat per escalar a centenars o milers d'imatges):
        - **Consum de RAM constant O(1)**: només guarda les rutes dels fitxers i llegeix cada
          mostra dins ``__getitem__``, de manera que el consum de memòria no creix encara que
          s'hi afegeixin milers d'imatges al dataset.
        - **Pre-tallat en ``train/``**: les imatges d'entrenament (sub-imatges de 512x512
          generades amb ``src.data.prepare_dataset``) són ràpides de llegir del disc i permeten
          ``patches_per_image=1`` com a valor natural (~600 sub-imatges a partir de 50 originals).
        - **2K senceres en ``validation/`` i ``test/``**: admet imatges de qualsevol resolució i
          extensió (``.png``, ``.jpg``, ``.jpeg``), ajustant les vores amb ``mod_crop`` perquè
          siguin múltiples exactes de ``sampling`` (fins i tot amb ``sampling=8``).
        - **Eficiència en ``uint8``**: el retall i el *data augmentation* es fan en ``uint8`` abans
          de passar a ``float32`` i degradar, reduint còpies i càlculs innecessaris.

    Args:
        path: carpeta que conté ``train/``, ``validation/`` i ``test/``.
        subset: nom de la subcarpeta que es vol llegir.
        sampling: factor entre l'alta i la baixa resolució (2, 4 o 8).
        patch_size: si no és ``None``, mida dels pegats quadrats a extreure.
        random_crop: si és ``True``, extreu pegats aleatoris; si no, fa un retall central.
        patches_per_image: quants pegats es mostregen per fitxer en cada època.
        augment: si és ``True``, aplica simetries del grup D4 (flips i transposició en quadrats).
        degradation: funció que genera la baixa resolució a partir d'un tensor ``(B, C, H, W)``.
    """

    def __init__(
        self,
        path: str | Path,
        subset: str,
        sampling: int,
        patch_size: int | None = None,
        random_crop: bool = False,
        patches_per_image: int = 1,
        augment: bool = False,
        degradation: Callable[[Tensor, int], Tensor] = average_downsample,
    ) -> None:
        super().__init__()
        if sampling not in SAMPLINGS:
            raise ValueError(f"El sampling ha de ser un de {SAMPLINGS}, no {sampling}")
        if patch_size is not None and (patch_size <= 0 or patch_size % sampling != 0):
            raise ValueError(f"El patch_size ha de ser positiu i múltiple de {sampling}, no {patch_size}")
        if patches_per_image < 1:
            raise ValueError(f"patches_per_image ha de ser >= 1, no {patches_per_image}")

        subset_dir = Path(path) / subset
        if not subset_dir.is_dir():
            raise FileNotFoundError(f"No existeix la carpeta del subconjunt: {subset_dir}")

        image_paths = sorted(
            p for p in subset_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_paths:
            raise FileNotFoundError(f"No hi ha cap imatge {sorted(IMAGE_EXTENSIONS)} a {subset_dir}")

        self.image_paths = image_paths
        self.sampling = sampling
        self.patch_size = patch_size
        self.random_crop = random_crop
        self.patches_per_image = patches_per_image
        self.augment = augment
        self.degradation = degradation

    def __len__(self) -> int:
        return len(self.image_paths) * self.patches_per_image

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        img_idx = index % len(self.image_paths)
        high_u8 = self.read_image_uint8(self.image_paths[img_idx])

        # Retallem ABANS de convertir a float32: en pegats de 128x128 només normalitzem
        # i degradem el tros útil en lloc de tota la sub-imatge.
        if self.patch_size is not None:
            high_u8 = self.crop_patch(high_u8, self.patch_size, self.random_crop)
        else:
            high_u8 = self.mod_crop(high_u8, self.sampling)

        # Apliquem el data augmentation sobre la imatge HR abans de degradar-la perquè la parella
        # (alta, baixa) sigui exactament coherent.
        if self.augment:
            high_u8 = self.random_augment(high_u8)

        high = high_u8.float() / 255.0
        # Afegim i treiem la dimensió de batch perquè `degradation` espera (B, C, H, W).
        low = self.degradation(high.unsqueeze(0), self.sampling).squeeze(0)
        return high, low

    @staticmethod
    def read_image_uint8(path: Path) -> Tensor:
        """Llegeix una imatge del disc com a tensor ``uint8`` ``(C, H, W)`` en ``[0, 255]``."""
        with Image.open(path) as img:
            return TF.pil_to_tensor(img.convert("RGB"))

    @staticmethod
    def crop_patch(image: Tensor, patch_size: int, random_crop: bool) -> Tensor:
        """Extreu un pegat quadrat de mida ``patch_size`` d'un tensor ``(C, H, W)``."""
        _, h, w = image.shape
        if h < patch_size or w < patch_size:
            raise ValueError(f"La imatge ({h}x{w}) és més petita que patch_size={patch_size}")

        if random_crop:
            # Usem torch.randint perquè sigui determinista amb pl.seed_everything(..., workers=True).
            top = int(torch.randint(0, h - patch_size + 1, ()).item())
            left = int(torch.randint(0, w - patch_size + 1, ()).item())
        else:
            top = (h - patch_size) // 2
            left = (w - patch_size) // 2
        return image[:, top : top + patch_size, left : left + patch_size]

    @staticmethod
    def mod_crop(image: Tensor, sampling: int) -> Tensor:
        """Retalla les vores sobrants perquè H i W siguin múltiples exactes de ``sampling``.

        A DIV2K moltes imatges tenen dimensions múltiples de 12 (ex. 1356, 1404, 1140) que són
        divisibles per 2 i 4, però NO per 8 (residu 4). Sense aquest ajust, ``avg_pool2d``
        truncaria la sortida i ``SRNet`` retornaria una mida inferior a la de referència.
        """
        h = (image.size(1) // sampling) * sampling
        w = (image.size(2) // sampling) * sampling
        if h == 0 or w == 0:
            raise ValueError(
                f"La imatge ({image.size(1)}x{image.size(2)}) és massa petita per sampling={sampling}"
            )
        return image[:, :h, :w]

    @staticmethod
    def random_augment(image: Tensor) -> Tensor:
        """Aplica aleatòriament les 8 simetries del grup D4 (flips H/V i rotacions de 90 graus)."""
        if torch.rand(()) < 0.5:
            image = torch.flip(image, dims=(2,))  # flip horitzontal
        if torch.rand(()) < 0.5:
            image = torch.flip(image, dims=(1,))  # flip vertical
        # La transposició només manté dimensions compatibles amb batches si el pegat és quadrat.
        if image.size(1) == image.size(2) and torch.rand(()) < 0.5:
            image = image.transpose(1, 2)
        return image


class DIV2KDataModule(pl.LightningDataModule):
    """Agrupa train (sub-imatges pre-tallades) i validation/test (imatges 2K senceres).

    En entrenament llegeix les sub-imatges de 512x512 des de disc i n'extreu pegats aleatoris
    de ``patch_size`` amb *data augmentation* (consum de RAM O(1), apte per escalar a milers
    d'imatges). En validació i test entrega les imatges 2K senceres amb ``batch_size=1`` perquè
    ``Experiment`` les avaluï mitjançant *tiled inference* dins la VRAM disponible.
    """

    def __init__(
        self,
        path: str,
        sampling: int,
        patch_size: int | None = 128,
        val_patch_size: int | None = None,
        patches_per_image: int = 1,
        augment: bool = True,
        batch_size: int = 8,
        num_workers: int = 8,
    ) -> None:
        super().__init__()
        self.path = path
        self.sampling = sampling
        self.patch_size = patch_size
        self.val_patch_size = val_patch_size
        self.patches_per_image = patches_per_image
        self.augment = augment
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage: str | None = None) -> None:
        if stage in ("fit", None):
            self.train_set = DIV2K(
                self.path,
                "train",
                self.sampling,
                patch_size=self.patch_size,
                random_crop=True,
                patches_per_image=self.patches_per_image,
                augment=self.augment,
            )
        if stage in ("fit", "validate", None):
            self.validation_set = DIV2K(
                self.path,
                "validation",
                self.sampling,
                patch_size=self.val_patch_size,
                random_crop=False,
                patches_per_image=1,
                augment=False,
            )
        if stage in ("test", None):
            # En test sempre avaluam les imatges 2K senceres.
            self.test_set = DIV2K(
                self.path,
                "test",
                self.sampling,
                patch_size=None,
                random_crop=False,
                patches_per_image=1,
                augment=False,
            )

    def train_dataloader(self) -> DataLoader:
        train_batch_size = self.batch_size if self.patch_size is not None else 1
        return DataLoader(
            self.train_set,
            batch_size=train_batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        # Amb val_patch_size=None les imatges 2K tenen resolucions diferents i cal batch_size=1.
        val_batch_size = self.batch_size if self.val_patch_size is not None else 1
        return DataLoader(
            self.validation_set,
            batch_size=val_batch_size,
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
