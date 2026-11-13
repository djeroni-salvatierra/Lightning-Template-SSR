from collections.abc import Callable
from pathlib import Path

import lightning.pytorch as pl
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from superres.data.degradation import average_downsample

IMAGE_SIZE = 512
SAMPLINGS = (2, 4, 8)


class DIV2K(Dataset):
    """Parelles (alta resolució, baixa resolució) a partir d'imatges de 512x512.

    Tot el subconjunt es carrega a memòria en crear l'objecte. És simple i suficient per a
    un conjunt petit; amb un dataset gros caldria llegir cada imatge dins ``__getitem__``.

    Args:
        path: carpeta que conté ``train/``, ``validation/`` i ``test/``.
        subset: nom de la subcarpeta que es vol llegir.
        sampling: factor entre l'alta i la baixa resolució.
        patch_size: si no és ``None``, cada imatge es talla en pegats d'aquesta mida.
        degradation: funció que genera la baixa resolució.
    """

    def __init__(
        self,
        path: str | Path,
        subset: str,
        sampling: int,
        patch_size: int | None = None,
        degradation: Callable[[Tensor, int], Tensor] = average_downsample,
    ) -> None:
        super().__init__()
        if sampling not in SAMPLINGS:
            raise ValueError(f"El sampling ha de ser un de {SAMPLINGS}, no {sampling}")
        if patch_size is not None and IMAGE_SIZE % patch_size != 0:
            raise ValueError(f"El patch_size ha de ser un divisor de {IMAGE_SIZE}, no {patch_size}")

        image_paths = sorted((Path(path) / subset).glob("*.png"))
        if not image_paths:
            raise FileNotFoundError(f"No hi ha cap imatge .png a {Path(path) / subset}")

        high = torch.stack([self.read_image(p) for p in image_paths])
        if patch_size is not None:
            high = self.split_in_patches(high, patch_size)
        self.high = high
        self.low = degradation(high, sampling)

    def __len__(self) -> int:
        return len(self.high)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.high[index], self.low[index]

    @staticmethod
    def read_image(path: Path) -> Tensor:
        """Llegeix una imatge com a tensor (C, H, W) amb valors entre 0 i 1."""
        return TF.pil_to_tensor(Image.open(path).convert("RGB")).float() / 255.0

    @staticmethod
    def split_in_patches(images: Tensor, patch_size: int) -> Tensor:
        """Converteix (B, C, H, W) en (B * n_pegats, C, patch_size, patch_size)."""
        channels = images.size(1)
        patches = images.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
        return patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, channels, patch_size, patch_size)


class DIV2KDataModule(pl.LightningDataModule):
    """Agrupa els tres subconjunts i sap com crear-ne els ``DataLoader``."""

    def __init__(
        self, path: str, sampling: int, patch_size: int = 64, batch_size: int = 4, num_workers: int = 8
    ) -> None:
        super().__init__()
        self.path = path
        self.sampling = sampling
        self.patch_size = patch_size
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage: str | None = None) -> None:
        if stage in ("fit", None):
            self.train_set = DIV2K(self.path, "train", self.sampling, self.patch_size)
        if stage in ("fit", "validate", None):
            self.validation_set = DIV2K(self.path, "validation", self.sampling, self.patch_size)
        if stage in ("test", None):
            # En test avaluam les imatges senceres, sense tallar-les en pegats
            self.test_set = DIV2K(self.path, "test", self.sampling, patch_size=None)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.train_set, self.batch_size, shuffle=True, num_workers=self.num_workers)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.validation_set, self.batch_size, shuffle=False, num_workers=self.num_workers)

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.test_set, batch_size=1, shuffle=False, num_workers=self.num_workers)
