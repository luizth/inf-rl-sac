"""D_πo compacto em disco, lido com `mmap`, para datasets grandes como o Minari Humanoid.

O `ReplayBuffer` guarda `obs` e `next_obs` em float32. Para o Humanoid (999k transições,
348 dims) isso dá 2,8 GB por processo. Aqui cada episódio guarda as suas `T+1` observações uma
única vez, e `next_obs` da transição *i* é a linha seguinte de `obs` (`obs_index[i] + 1`). Os
`.npy` são abertos com `mmap_mode="r"`: o page cache do sistema é compartilhado entre os
processos de treino, então o dataset ocupa RAM uma vez só, por mais workers que existam.

A amostragem é numericamente idêntica à do `ReplayBuffer` com as mesmas transições e a mesma
semente: mesmo gerador, mesmos índices, mesmos valores float32.

Formato do diretório:

- `obs.npy`: float32, (transições + episódios, obs_dim);
- `action.npy`: float32, (N, act_dim), já em [-1, 1];
- `reward.npy`, `terminated.npy`: float32, (N,);
- `obs_index.npy`: int64, (N,), linha de `obs` da transição *i*.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from saclab.core.batch import Batch

FILES = ("obs", "action", "reward", "terminated", "obs_index")


@dataclass
class Episode:
    """Um episódio: `observations` tem T+1 linhas; as demais têm T."""

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminations: np.ndarray


class MmapOfflineBuffer:
    """Buffer offline somente leitura com a interface de amostragem do `ReplayBuffer`."""

    def __init__(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        terminated: np.ndarray,
        obs_index: np.ndarray,
        seed: int = 0,
    ):
        n = len(obs_index)
        assert len(action) == len(reward) == len(terminated) == n
        self.obs = obs
        self.action = action
        self.reward = reward
        self.terminated = terminated
        self.obs_index = obs_index
        self.obs_dim = obs.shape[1]
        self.act_dim = action.shape[1]
        self.size = n
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    @classmethod
    def load(cls, path: str | Path, seed: int = 0) -> MmapOfflineBuffer:
        path = Path(path)
        arrays = {k: np.load(path / f"{k}.npy", mmap_mode="r") for k in FILES}
        return cls(**arrays, seed=seed)

    def sample(self, n: int, device: str | torch.device = "cpu") -> Batch:
        # Mesma chamada do ReplayBuffer.sample: com a mesma semente, os mesmos índices.
        idx = self.rng.integers(0, self.size, size=n)
        rows = self.obs_index[idx]

        def t(x: np.ndarray) -> torch.Tensor:
            # Indexação avançada de um memmap já devolve uma cópia em RAM.
            return torch.as_tensor(np.asarray(x), device=device)

        return Batch(
            obs=t(self.obs[rows]),
            action=t(self.action[idx]),
            reward=t(self.reward[idx]),
            next_obs=t(self.obs[rows + 1]),
            terminated=t(self.terminated[idx]),
        )

    def arrays(self) -> dict[str, np.ndarray]:
        """Transições expandidas, no formato do `ReplayBuffer` (materializa tudo em RAM)."""
        return {
            "obs": np.asarray(self.obs[self.obs_index]),
            "action": np.asarray(self.action),
            "reward": np.asarray(self.reward),
            "next_obs": np.asarray(self.obs[self.obs_index + 1]),
            "terminated": np.asarray(self.terminated),
        }


def write_mmap_dataset(
    path: str | Path,
    episodes: Iterable[Episode],
    n_transitions: int,
    n_episodes: int,
    obs_dim: int,
    act_dim: int,
) -> np.ndarray:
    """Grava os episódios um a um em `.npy` pré-alocados, sem juntar tudo em memória.

    Escreve num diretório temporário e renomeia ao final, para que um processo nunca leia um
    dataset pela metade. Devolve os retornos por episódio.
    """
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    def open_npy(name: str, shape: tuple, dtype) -> np.ndarray:
        return np.lib.format.open_memmap(tmp / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)

    obs = open_npy("obs", (n_transitions + n_episodes, obs_dim), np.float32)
    action = open_npy("action", (n_transitions, act_dim), np.float32)
    reward = open_npy("reward", (n_transitions,), np.float32)
    terminated = open_npy("terminated", (n_transitions,), np.float32)
    obs_index = open_npy("obs_index", (n_transitions,), np.int64)

    returns = []
    i = row = 0  # próxima transição e próxima linha de `obs`
    for ep in episodes:
        t = len(ep.rewards)
        assert len(ep.observations) == t + 1, "episódio precisa de T+1 observações"
        obs[row : row + t + 1] = ep.observations
        action[i : i + t] = ep.actions
        reward[i : i + t] = ep.rewards
        terminated[i : i + t] = ep.terminations
        obs_index[i : i + t] = np.arange(row, row + t)
        returns.append(float(np.sum(ep.rewards, dtype=np.float64)))
        i += t
        row += t + 1
    if (i, len(returns)) != (n_transitions, n_episodes):
        shutil.rmtree(tmp)
        raise ValueError(
            f"esperado {n_transitions} transições em {n_episodes} episódios, "
            f"lido {i} em {len(returns)}"
        )
    for arr in (obs, action, reward, terminated, obs_index):
        arr.flush()
    del obs, action, reward, terminated, obs_index, arr

    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)
    return np.asarray(returns)
