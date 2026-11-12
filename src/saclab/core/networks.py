"""Redes do ator-crítico.

Ator: política gaussiana diagonal comprimida por tanh, π_θ(a|s).
Crítico: duas Q-networks independentes, Q_φ1 e Q_φ2 (clipped double-Q).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from saclab.config import NetworkConfig


def mlp(in_dim: int, out_dim: int, hidden_sizes: Sequence[int], layer_norm: bool) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for size in hidden_sizes:
        layers.append(nn.Linear(prev, size))
        if layer_norm:
            # LayerNorm antes da não-linearidade limita a escala das features e, com isso,
            # a extrapolação de Q para ações fora da distribuição dos dados (RLPD, Ball et al. 2023).
            layers.append(nn.LayerNorm(size))
        layers.append(nn.ReLU())
        prev = size
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class SquashedGaussianActor(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        net: NetworkConfig,
        log_std_bounds: tuple[float, float] = (-5.0, 2.0),
    ):
        super().__init__()
        self.act_dim = act_dim
        self.log_std_min, self.log_std_max = log_std_bounds
        self.body = mlp(obs_dim, 2 * act_dim, net.hidden_sizes, net.layer_norm)

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        mean, log_std = self.body(obs).chunk(2, dim=-1)
        # tanh + reescala em vez de clamp: mantém gradiente nos limites de log σ.
        log_std = torch.tanh(log_std)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (log_std + 1)
        return mean, log_std

    def sample(self, obs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Retorna ã ~ π(·|s) (reparametrizada), log π(ã|s) e a ação determinística tanh(μ)."""
        mean, log_std = self(obs)
        std = log_std.exp()
        u = mean + std * torch.randn_like(mean)
        action = torch.tanh(u)
        log_prob = gaussian_log_prob(u, mean, log_std) - tanh_log_det_jacobian(u)
        return action, log_prob, torch.tanh(mean)


def gaussian_log_prob(u: Tensor, mean: Tensor, log_std: Tensor) -> Tensor:
    z = (u - mean) / log_std.exp()
    return (-0.5 * z.pow(2) - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


def tanh_log_det_jacobian(u: Tensor) -> Tensor:
    # log(1 - tanh²(u)) = 2(log 2 - u - softplus(-2u)): forma estável, evita log(0) quando |u| é grande.
    return (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, net: NetworkConfig):
        super().__init__()
        self.body = mlp(obs_dim + act_dim, 1, net.hidden_sizes, net.layer_norm)

    def forward(self, obs: Tensor, action: Tensor) -> Tensor:
        return self.body(torch.cat([obs, action], dim=-1)).squeeze(-1)


class TwinCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, net: NetworkConfig):
        super().__init__()
        self.q1 = QNetwork(obs_dim, act_dim, net)
        self.q2 = QNetwork(obs_dim, act_dim, net)

    def forward(self, obs: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        return self.q1(obs, action), self.q2(obs, action)

    def min_q(self, obs: Tensor, action: Tensor) -> Tensor:
        # O mínimo das duas estimativas combate o viés de superestimação do max em Q-learning.
        q1, q2 = self(obs, action)
        return torch.min(q1, q2)
