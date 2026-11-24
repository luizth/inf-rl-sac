"""Cenários e currículo.

No paper, um cenário é uma situação de jogo (1v1, escanteio...) e o currículo é uma
sequência de conjuntos de cenários com sobreposição. Aqui um cenário é um conjunto de
kwargs do gym.make (vento, gravidade...), o que preserva a mesma estrutura.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np


@dataclass(frozen=True)
class Scenario:
    name: str
    kwargs: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)


@dataclass(frozen=True)
class Curriculum:
    phases: tuple[tuple[Scenario, ...], ...]

    def __post_init__(self):
        for prev, cur in zip(self.phases, self.phases[1:], strict=False):
            if not {s.name for s in prev} & {s.name for s in cur}:
                # C^i ∩ C^{i-1} ≠ ∅ (Apêndice E.2): reaproveitar cenários mitiga esquecimento.
                raise ValueError("fases consecutivas precisam compartilhar ao menos um cenário")

    @property
    def n_phases(self) -> int:
        return len(self.phases)

    def final_phase(self) -> tuple[Scenario, ...]:
        return self.phases[-1]


class ScenarioEnv(gym.Env):
    """Env que sorteia um cenário do conjunto ativo a cada episódio.

    Mantém um env por cenário (criado sob demanda) para não reconstruir a física a cada reset.
    """

    metadata = {"render_modes": []}

    def __init__(
        self, make_fn: Callable[[Scenario], gym.Env], scenarios: Sequence[Scenario], seed: int = 0
    ):
        self._make_fn = make_fn
        self._envs: dict[str, gym.Env] = {}
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self.scenarios: tuple[Scenario, ...] = ()
        self.set_scenarios(scenarios)
        probe = self._env_for(self.scenarios[0])
        self.observation_space = probe.observation_space
        self.action_space = probe.action_space
        self.current: Scenario = self.scenarios[0]

    def set_scenarios(self, scenarios: Sequence[Scenario]) -> None:
        if not scenarios:
            raise ValueError("conjunto de cenários vazio")
        self.scenarios = tuple(scenarios)

    def _env_for(self, scenario: Scenario) -> gym.Env:
        if scenario.name not in self._envs:
            env = self._make_fn(scenario)
            env.reset(seed=self._seed + 7919 * len(self._envs))
            env.action_space.seed(self._seed + len(self._envs))
            self._envs[scenario.name] = env
        return self._envs[scenario.name]

    @property
    def env(self) -> gym.Env:
        return self._env_for(self.current)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.current = self.scenarios[self._rng.integers(len(self.scenarios))]
        obs, info = self.env.reset()
        info["scenario"] = self.current.name
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["scenario"] = self.current.name
        return obs, reward, terminated, truncated, info

    def rng_state(self) -> dict:
        """Estado de todos os geradores: sorteio de cenário, ruído de reset e amostragem de ações."""
        return {
            "rng": self._rng.bit_generator.state,
            "envs": {
                name: {
                    "env": env.unwrapped.np_random.bit_generator.state,
                    "action_space": env.action_space.np_random.bit_generator.state,
                }
                for name, env in self._envs.items()
            },
        }

    def set_rng_state(self, state: dict) -> None:
        self._rng.bit_generator.state = state["rng"]
        for name, s in state["envs"].items():
            env = self._env_for(next(sc for sc in self.scenarios if sc.name == name))
            env.unwrapped.np_random.bit_generator.state = s["env"]
            env.action_space.np_random.bit_generator.state = s["action_space"]

    def close(self):
        for env in self._envs.values():
            env.close()
        self._envs.clear()
