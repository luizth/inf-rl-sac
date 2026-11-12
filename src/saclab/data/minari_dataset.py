"""D_πo a partir de um dataset Minari (sucessor do D4RL), como no Apêndice G do paper."""

from __future__ import annotations

import numpy as np

from saclab.data.replay_buffer import ReplayBuffer


def load_minari(
    dataset_id: str, success_threshold: float, seed: int = 0
) -> tuple[ReplayBuffer, dict]:
    import minari

    dataset = minari.load_dataset(dataset_id, download=True)
    space = dataset.action_space
    # O agente age em [-1, 1] (RescaleAction no EnvSpec); o dataset está nos limites físicos.
    low, high = space.low.astype(np.float64), space.high.astype(np.float64)

    obs, act, rew, nxt, term, returns = [], [], [], [], [], []
    for ep in dataset.iterate_episodes():
        obs.append(ep.observations[:-1])
        nxt.append(ep.observations[1:])
        act.append(2.0 * (ep.actions - low) / (high - low) - 1.0)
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

    returns_arr = np.asarray(returns)
    stats = {
        "source": f"minari:{dataset_id}",
        "episodes": len(returns),
        "transitions": len(buffer),
        "return_mean": float(returns_arr.mean()),
        "return_std": float(returns_arr.std()),
        "success_rate": float(np.mean(returns_arr >= success_threshold)),
        "scenarios": ["default"],
    }
    return buffer, stats
