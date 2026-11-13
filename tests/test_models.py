import pytest
import torch

from superres.models.srnet import SRNet


@pytest.mark.parametrize("sampling", [2, 4, 8])
def test_srnet_multiplies_the_resolution(sampling: int) -> None:
    net = SRNet(sampling=sampling, features=8, blocks=1)
    low = torch.rand(2, 3, 16, 16)
    assert net(low).shape == (2, 3, 16 * sampling, 16 * sampling)
