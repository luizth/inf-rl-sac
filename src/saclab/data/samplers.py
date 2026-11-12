"""Samplers decidem a composição de cada batch de treino.

Separar "de onde vem o batch" do agente permite trocar SAC vanilla por amostragem
simétrica (C4) ou por RaE (C7) sem tocar em SACAgent.
"""

from __future__ import annotations

from typing import Protocol

import torch

from saclab.core.batch import Batch
from saclab.data.replay_buffer import ReplayBuffer


class Sampler(Protocol):
    def sample(self) -> Batch: ...


class UniformSampler:
    def __init__(self, buffer: ReplayBuffer, batch_size: int, device: str | torch.device = "cpu"):
        self.buffer = buffer
        self.batch_size = batch_size
        self.device = device

    def sample(self) -> Batch:
        return self.buffer.sample(self.batch_size, self.device)


class SymmetricSampler:
    """Batch = n_on transições do buffer online + n_off de um buffer fixo (RLPD, Ball et al. 2023).

    A proporção fixa garante que os dados offline continuem relevantes mesmo quando
    o buffer online fica muito maior que o dataset.
    """

    def __init__(
        self,
        online: ReplayBuffer,
        offline: ReplayBuffer,
        online_batch_size: int,
        offline_batch_size: int,
        device: str | torch.device = "cpu",
    ):
        self.online = online
        self.offline = offline
        self.online_batch_size = online_batch_size
        self.offline_batch_size = offline_batch_size
        self.device = device

    def sample(self) -> Batch:
        if len(self.online) == 0:
            return self.offline.sample(
                self.online_batch_size + self.offline_batch_size, self.device
            )
        on = self.online.sample(self.online_batch_size, self.device)
        off = self.offline.sample(self.offline_batch_size, self.device)
        return on.concat(off)
