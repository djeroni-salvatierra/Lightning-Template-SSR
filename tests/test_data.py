from pathlib import Path

import pytest
import torch

from superres.data.degradation import average_downsample
from superres.data.div2k import DIV2K


def test_average_downsample_averages_each_block() -> None:
    high = torch.tensor([[[[1.0, 3.0], [5.0, 7.0]]]])
    assert average_downsample(high, sampling=2).tolist() == [[[[4.0]]]]


def test_dataset_splits_images_in_patches(fake_div2k: Path) -> None:
    dataset = DIV2K(fake_div2k, "train", sampling=4, patch_size=128)
    high, low = dataset[0]
    assert len(dataset) == 2 * (512 // 128) ** 2
    assert high.shape == (3, 128, 128)
    assert low.shape == (3, 32, 32)


def test_patches_cover_the_image_in_reading_order(fake_div2k: Path) -> None:
    image = DIV2K.read_image(sorted((fake_div2k / "train").glob("*.png"))[0])
    dataset = DIV2K(fake_div2k, "train", sampling=2, patch_size=256)
    assert torch.equal(dataset[1][0], image[:, :256, 256:])


def test_dataset_rejects_invalid_sampling(fake_div2k: Path) -> None:
    with pytest.raises(ValueError):
        DIV2K(fake_div2k, "train", sampling=3)
