from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from saclab.core.agent import SACAgent
from saclab.envs.scenarios import ScenarioEnv


@dataclass
class EvalResult:
    return_mean: float
    return_std: float
    success_rate: float
    returns: list[float]
    scenarios: list[str]


def evaluate(
    agent: SACAgent,
    env: ScenarioEnv,
    episodes: int,
    success_threshold: float,
) -> EvalResult:
    """Política determinística a = tanh(μ(s)), cenários em rodízio para cobrir a distribuição inteira."""
    returns, names = [], []
    scenarios = env.scenarios
    for ep in range(episodes):
        env.set_scenarios([scenarios[ep % len(scenarios)]])
        obs, info = env.reset()
        done, total = False, 0.0
        while not done:
            obs, reward, terminated, truncated, info = env.step(agent.act(obs, deterministic=True))
            total += float(reward)
            done = terminated or truncated
        returns.append(total)
        names.append(info["scenario"])
    env.set_scenarios(scenarios)
    arr = np.asarray(returns)
    return EvalResult(
        return_mean=float(arr.mean()),
        return_std=float(arr.std()),
        success_rate=float(np.mean(arr >= success_threshold)),
        returns=returns,
        scenarios=names,
    )
