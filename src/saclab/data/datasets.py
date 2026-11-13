"""Datasets offline D_πo: transições de uma política comportamental, uma por fase do currículo."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from saclab.data.behavior import BehaviorPolicy
from saclab.data.mmap_dataset import MmapOfflineBuffer
from saclab.data.replay_buffer import ReplayBuffer

if TYPE_CHECKING:
    from saclab.envs.registry import EnvSpec
    from saclab.envs.scenarios import Scenario

DATASET_ROOT = Path("datasets")


def collect_dataset(
    spec: EnvSpec,
    policy: BehaviorPolicy,
    scenarios: Sequence[Scenario],
    n_episodes: int,
    seed: int = 0,
) -> tuple[ReplayBuffer, dict]:
    env = spec.make(scenarios, seed=seed)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    transitions: list[tuple] = []
    returns: list[float] = []
    obs, _ = env.reset(seed=seed)
    episode_return = 0.0
    while len(returns) < n_episodes:
        action = policy(obs)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        transitions.append((obs, action, reward, next_obs, terminated))
        episode_return += float(reward)
        obs = next_obs
        if terminated or truncated:
            returns.append(episode_return)
            episode_return = 0.0
            obs, _ = env.reset()
    env.close()

    buffer = ReplayBuffer(len(transitions), obs_dim, act_dim, seed=seed)
    for t in transitions:
        buffer.add(*t)
    stats = {
        "episodes": n_episodes,
        "transitions": len(transitions),
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "success_rate": float(np.mean(np.asarray(returns) >= spec.success_threshold)),
        "scenarios": [s.name for s in scenarios],
    }
    return buffer, stats


def dataset_path(
    spec: EnvSpec, phase: int | None, n_episodes: int, root: Path = DATASET_ROOT
) -> Path:
    if spec.offline_dataset is not None:
        source, _, name = spec.offline_dataset.rpartition(":")
        stem = f"{source or 'minari'}_{name.replace('/', '_')}"
        # Formato mmap: um diretório com os `.npy`, em vez de um `.npz`.
        return Path(root) / spec.key / (stem if spec.offline_mmap else f"{stem}.npz")
    tag = "all" if phase is None else f"phase{phase}"
    return Path(root) / spec.key / f"{tag}_{n_episodes}ep.npz"


def _meta_path(path: Path) -> Path:
    """Estatísticas do dataset, ao lado do `.npz` ou do diretório mmap."""
    return path.with_name(path.name.removesuffix(".npz") + ".json")


def load_or_collect(
    spec: EnvSpec,
    phase: int | None,
    n_episodes: int,
    root: Path = DATASET_ROOT,
    seed: int = 12345,
) -> ReplayBuffer | MmapOfflineBuffer:
    """Carrega o dataset do disco ou coleta com a semente fixa.

    A semente é fixa e independente da semente da execução: todas as variantes e
    sementes compartilham o mesmo D_πo, como o dataset da IA built-in no paper.
    """
    path = dataset_path(spec, phase, n_episodes, root)
    if spec.offline_mmap:
        return _load_or_convert_mmap(spec, path, seed)
    if path.exists():
        return ReplayBuffer.load(path, seed=seed)
    if spec.offline_dataset is not None and spec.offline_dataset.startswith("d4rl:"):
        from saclab.data.d4rl_dataset import load_d4rl

        buffer, stats = load_d4rl(
            spec.offline_dataset.removeprefix("d4rl:"), spec.success_threshold, seed
        )
    elif spec.offline_dataset is not None:
        from saclab.data.minari_dataset import load_minari

        buffer, stats = load_minari(spec.offline_dataset, spec.success_threshold, seed)
    elif spec.behavior_policy is not None:
        buffer, stats = collect_dataset(
            spec, spec.behavior_policy(seed), spec.phase_scenarios(phase), n_episodes, seed
        )
    else:
        raise ValueError(f"'{spec.key}' não tem política comportamental nem dataset offline")
    buffer.save(path)
    _meta_path(path).write_text(json.dumps(stats, indent=2))
    return buffer


def _load_or_convert_mmap(spec: EnvSpec, path: Path, seed: int) -> MmapOfflineBuffer:
    if not path.exists():
        if spec.offline_dataset is None or spec.offline_dataset.startswith("d4rl:"):
            raise ValueError(f"'{spec.key}': formato mmap só é suportado para datasets Minari")
        from saclab.data.minari_dataset import convert_minari_mmap

        stats = convert_minari_mmap(spec.offline_dataset, path, spec.success_threshold)
        _meta_path(path).write_text(json.dumps(stats, indent=2))
    return MmapOfflineBuffer.load(path, seed=seed)


def dataset_stats(
    spec: EnvSpec, phase: int | None, n_episodes: int, root: Path = DATASET_ROOT
) -> dict:
    meta = _meta_path(dataset_path(spec, phase, n_episodes, root))
    return json.loads(meta.read_text()) if meta.exists() else {}
