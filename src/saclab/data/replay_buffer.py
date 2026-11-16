from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from saclab.core.batch import Batch


class ReplayBuffer:
    """Buffer circular em NumPy. Ao encher, sobrescreve as transições mais antigas."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, seed: int = 0):
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros((capacity, act_dim), dtype=np.float32)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.rng = np.random.default_rng(seed)
        self.ptr = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(self, obs, action, reward: float, next_obs, terminated: bool) -> None:
        i = self.ptr
        self.obs[i] = obs
        self.action[i] = action
        self.reward[i] = reward
        self.next_obs[i] = next_obs
        self.terminated[i] = float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int, device: str | torch.device = "cpu") -> Batch:
        idx = self.rng.integers(0, self.size, size=n)

        def t(x: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(x[idx], device=device)

        return Batch(
            obs=t(self.obs),
            action=t(self.action),
            reward=t(self.reward),
            next_obs=t(self.next_obs),
            terminated=t(self.terminated),
        )

    def arrays(self) -> dict[str, np.ndarray]:
        """Transições válidas em ordem cronológica."""
        if self.size < self.capacity:
            order = np.arange(self.size)
        else:
            order = (np.arange(self.capacity) + self.ptr) % self.capacity
        return {
            "obs": self.obs[order],
            "action": self.action[order],
            "reward": self.reward[order],
            "next_obs": self.next_obs[order],
            "terminated": self.terminated[order],
        }

    def state(self) -> dict:
        """Conteúdo bruto, ponteiro e gerador: retomar daqui reproduz as mesmas amostras."""
        n = self.size
        return {
            **{
                k: getattr(self, k)[:n].copy()
                for k in ("obs", "action", "reward", "next_obs", "terminated")
            },
            "ptr": self.ptr,
            "size": self.size,
            "rng": self.rng.bit_generator.state,
        }

    def restore(self, state: dict) -> None:
        n = state["size"]
        for k in ("obs", "action", "reward", "next_obs", "terminated"):
            getattr(self, k)[:n] = state[k]
        self.ptr, self.size = state["ptr"], n
        self.rng.bit_generator.state = state["rng"]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.arrays())

    @classmethod
    def from_arrays(
        cls, arrays: dict[str, np.ndarray], capacity: int | None = None, seed: int = 0
    ) -> ReplayBuffer:
        n, obs_dim = arrays["obs"].shape
        act_dim = arrays["action"].shape[1]
        buf = cls(max(capacity or n, n), obs_dim, act_dim, seed)
        for key in ("obs", "action", "reward", "next_obs", "terminated"):
            getattr(buf, key)[:n] = arrays[key]
        buf.size = n
        buf.ptr = n % buf.capacity
        return buf

    @classmethod
    def load(cls, path: str | Path, capacity: int | None = None, seed: int = 0) -> ReplayBuffer:
        with np.load(path) as data:
            return cls.from_arrays({k: data[k] for k in data.files}, capacity, seed)

    def merge(self, other: ReplayBuffer, seed: int = 0) -> ReplayBuffer:
        a, b = self.arrays(), other.arrays()
        merged = {k: np.concatenate([a[k], b[k]]) for k in a}
        return ReplayBuffer.from_arrays(merged, seed=seed)
