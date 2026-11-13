"""Funcions que generen la imatge de baixa resolució a partir de la d'alta.

Per provar una altra degradació (bicúbica, amb renou...) basta escriure aquí una funció
amb la mateixa signatura i passar-la al dataset.
"""

from torch import Tensor, nn


def average_downsample(high: Tensor, sampling: int) -> Tensor:
    """Baixa la resolució fent la mitjana de blocs de ``sampling`` x ``sampling`` píxels.

    Args:
        high: imatges d'alta resolució, de mida (B, C, H, W).
        sampling: factor de reducció; H i W n'han de ser múltiples.
    """
    return nn.functional.avg_pool2d(high, kernel_size=sampling)
