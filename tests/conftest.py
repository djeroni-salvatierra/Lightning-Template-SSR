from pathlib import Path

import pytest
import torch
from torchvision.utils import save_image


@pytest.fixture
def fake_div2k(tmp_path: Path) -> Path:
    """Crea un DIV2K minúscul amb imatges aleatòries de 512x512."""
    for subset in ("train", "validation", "test"):
        folder = tmp_path / "data" / subset
        folder.mkdir(parents=True)
        for i in range(2):
            save_image(torch.rand(3, 512, 512), folder / f"img{i}.png")
    return tmp_path / "data"
