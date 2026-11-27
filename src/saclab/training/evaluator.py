from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from saclab.core.agent import SACAgent
from saclab.envs.maze import EpisodeTrace, MazeGeometry, split_xy_goal, summarize_traces
from saclab.envs.scenarios import ScenarioEnv


@dataclass
class EvalResult:
    return_mean: float
    return_std: float
    success_rate: float
    returns: list[float]
    scenarios: list[str]
    # Só com `maze`: trajetórias XY por episódio e as colunas de distância do eval.csv.
    traces: list[EpisodeTrace] = field(default_factory=list)
    goal_metrics: dict[str, float] = field(default_factory=dict)


def evaluate(
    agent: SACAgent,
    env: ScenarioEnv,
    episodes: int,
    success_threshold: float,
    maze: MazeGeometry | None = None,
) -> EvalResult:
    """Política determinística a = tanh(μ(s)), cenários em rodízio para cobrir a distribuição inteira.

    Com `maze`, registra também o XY do agente a cada passo (saclab.envs.maze).
    """
    returns, names, traces = [], [], []
    scenarios = env.scenarios
    for ep in range(episodes):
        env.set_scenarios([scenarios[ep % len(scenarios)]])
        obs, info = env.reset()
        xy = [split_xy_goal(obs)[0]] if maze is not None else None
        done, total = False, 0.0
        while not done:
            obs, reward, terminated, truncated, info = env.step(agent.act(obs, deterministic=True))
            total += float(reward)
            done = terminated or truncated
            if xy is not None:
                xy.append(split_xy_goal(obs)[0])
        returns.append(total)
        names.append(info["scenario"])
        if xy is not None:
            traces.append(
                EpisodeTrace(np.array(xy, dtype=np.float32), split_xy_goal(obs)[1].copy())
            )
    env.set_scenarios(scenarios)
    arr = np.asarray(returns)
    return EvalResult(
        return_mean=float(arr.mean()),
        return_std=float(arr.std()),
        success_rate=float(np.mean(arr >= success_threshold)),
        returns=returns,
        scenarios=names,
        traces=traces,
        goal_metrics=summarize_traces(traces, maze) if traces else {},
    )
