from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Batch:
    """Transições (s, a, r, s', d) empilhadas; d = 1 só em término real (não em truncamento)."""

    obs: Tensor
    action: Tensor
    reward: Tensor
    next_obs: Tensor
    terminated: Tensor

    def __len__(self) -> int:
        return self.obs.shape[0]

    def concat(self, other: Batch) -> Batch:
        return Batch(
            obs=torch.cat([self.obs, other.obs]),
            action=torch.cat([self.action, other.action]),
            reward=torch.cat([self.reward, other.reward]),
            next_obs=torch.cat([self.next_obs, other.next_obs]),
            terminated=torch.cat([self.terminated, other.terminated]),
        )
