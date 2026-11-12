from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class Temperature(nn.Module):
    """Coeficiente α do bônus de entropia.

    Parametrizado como log α para que α > 0 sem restrição explícita na otimização.
    """

    def __init__(self, init_alpha: float, target_entropy: float, learnable: bool = True):
        super().__init__()
        self.target_entropy = target_entropy
        self.learnable = learnable
        self.log_alpha = nn.Parameter(
            torch.tensor(math.log(init_alpha), dtype=torch.float32), requires_grad=learnable
        )

    @property
    def alpha(self) -> Tensor:
        return self.log_alpha.exp().detach()
