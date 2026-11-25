"""D_πo a partir de um dataset Minari (sucessor do D4RL), como no Apêndice G do paper."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from saclab.data.mmap_dataset import Episode, write_mmap_dataset
from saclab.data.replay_buffer import ReplayBuffer


def _open(dataset_id: str):
    import minari

    return minari.load_dataset(dataset_id, download=True)


def flatten_observations(space, observations) -> np.ndarray:
    """Achata observações Dict em lote, na ordem das chaves do espaço (igual a FlattenObservation)."""
    if isinstance(observations, dict):
        return np.concatenate(
            [np.asarray(observations[k]).reshape(len(observations[k]), -1) for k in space.spaces],
            axis=1,
        )
    return observations


def _obs_dim(space) -> int:
    from gymnasium.spaces import flatdim

    return flatdim(space)


def _episodes(dataset) -> Iterator[Episode]:
    """Episódios com a ação reescalada para [-1, 1], lidos um por vez do HDF5."""
    obs_space = dataset.observation_space
    space = dataset.action_space
    # O agente age em [-1, 1] (RescaleAction no EnvSpec); o dataset está nos limites físicos.
    low, high = space.low.astype(np.float64), space.high.astype(np.float64)
    for ep in dataset.iterate_episodes():
        yield Episode(
            observations=flatten_observations(obs_space, ep.observations),
            actions=2.0 * (ep.actions - low) / (high - low) - 1.0,
            rewards=ep.rewards,
            terminations=ep.terminations,
        )


def _stats(dataset_id: str, returns: np.ndarray, transitions: int, threshold: float) -> dict:
    return {
        "source": f"minari:{dataset_id}",
        "episodes": len(returns),
        "transitions": transitions,
        "return_mean": float(returns.mean()),
        "return_std": float(returns.std()),
        "success_rate": float(np.mean(returns >= threshold)),
        "scenarios": ["default"],
    }


def load_minari(
    dataset_id: str, success_threshold: float, seed: int = 0
) -> tuple[ReplayBuffer, dict]:
    obs, act, rew, nxt, term, returns = [], [], [], [], [], []
    for ep in _episodes(_open(dataset_id)):
        obs.append(ep.observations[:-1])
        nxt.append(ep.observations[1:])
        act.append(ep.actions)
        rew.append(ep.rewards)
        term.append(ep.terminations)
        returns.append(float(ep.rewards.sum()))

    arrays = {
        "obs": np.concatenate(obs),
        "action": np.concatenate(act),
        "reward": np.concatenate(rew),
        "next_obs": np.concatenate(nxt),
        "terminated": np.concatenate(term),
    }
    buffer = ReplayBuffer.from_arrays(arrays, seed=seed)
    return buffer, _stats(dataset_id, np.asarray(returns), len(buffer), success_threshold)


def convert_minari_mmap(dataset_id: str, path: Path, success_threshold: float) -> dict:
    """Converte para o formato `.npy`/mmap episódio por episódio (pico de RAM ~ 1 episódio)."""
    dataset = _open(dataset_id)
    returns = write_mmap_dataset(
        path,
        _episodes(dataset),
        n_transitions=dataset.total_steps,
        n_episodes=dataset.total_episodes,
        obs_dim=_obs_dim(dataset.observation_space),
        act_dim=dataset.action_space.shape[0],
    )
    return _stats(dataset_id, returns, int(dataset.total_steps), success_threshold)
