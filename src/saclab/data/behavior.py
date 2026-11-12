"""Políticas comportamentais π_o: o análogo da IA built-in do jogo.

São controladores hand-crafted propositalmente sub-ótimos (ganhos reduzidos e ruído).
Todas devolvem ações no intervalo normalizado [-1, 1].
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Protocol

import numpy as np


class BehaviorPolicy(Protocol):
    def __call__(self, obs: np.ndarray) -> np.ndarray: ...


class _NoisyPolicy:
    def __init__(self, noise: float, seed: int, random_prob: float = 0.0):
        self.noise = noise
        self.random_prob = random_prob
        self.rng = np.random.default_rng(seed)

    def _finish(self, action: np.ndarray) -> np.ndarray:
        if self.rng.random() < self.random_prob:
            return self.rng.uniform(-1, 1, action.shape).astype(np.float32)
        action = action + self.noise * self.rng.standard_normal(action.shape)
        return np.clip(action, -1.0, 1.0).astype(np.float32)


class RandomPolicy(_NoisyPolicy):
    def __init__(self, act_dim: int, seed: int = 0):
        super().__init__(0.0, seed)
        self.act_dim = act_dim

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.rng.uniform(-1, 1, self.act_dim).astype(np.float32)


class PendulumEnergySwingUp(_NoisyPolicy):
    """Injeta energia até a energia do topo e estabiliza com PD perto da vertical."""

    def __init__(
        self, noise: float = 0.8, energy_gain: float = 0.2, seed: int = 0, random_prob: float = 0.0
    ):
        super().__init__(noise, seed, random_prob)
        self.energy_gain = energy_gain

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        cos_t, sin_t, theta_dot = obs
        theta = np.arctan2(sin_t, cos_t)
        if cos_t > 0.85:
            torque = -(8.0 * theta + 1.5 * theta_dot)
        else:
            energy = 0.5 * theta_dot**2 / 3.0 + 5.0 * (cos_t - 1.0)
            torque = self.energy_gain * np.sign(theta_dot + 1e-6) * (0.0 - energy) * 2.0
        return self._finish(np.array([torque / 2.0]))


class MountainCarEnergyPump(_NoisyPolicy):
    """Empurra no sentido da velocidade para acumular energia até alcançar a bandeira."""

    def __init__(
        self, noise: float = 0.3, magnitude: float = 0.8, seed: int = 0, random_prob: float = 0.0
    ):
        super().__init__(noise, seed, random_prob)
        self.magnitude = magnitude

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        _, velocity = obs
        direction = 1.0 if velocity >= 0 else -1.0
        return self._finish(np.array([self.magnitude * direction]))


class LunarLanderHeuristic(_NoisyPolicy):
    """Heurística oficial do Gymnasium (lunar_lander.heuristic), modo contínuo, com ruído.

    Não observa o vento: perde desempenho nos cenários com vento e turbulência,
    como a IA built-in do paper nas situações mais complexas.
    """

    _CONTINUOUS = SimpleNamespace(unwrapped=SimpleNamespace(continuous=True))

    def __init__(self, noise: float = 0.2, seed: int = 0, random_prob: float = 0.0):
        super().__init__(noise, seed, random_prob)
        from gymnasium.envs.box2d.lunar_lander import heuristic

        self._heuristic = heuristic

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self._finish(np.asarray(self._heuristic(self._CONTINUOUS, obs), dtype=np.float64))


class AgentPolicy:
    """Usa um SACAgent treinado como π_o (protocolo D4RL 'medium' no MuJoCo)."""

    def __init__(self, agent, deterministic: bool = False):
        self.agent = agent
        self.deterministic = deterministic

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.agent.act(obs, deterministic=self.deterministic)
