"""Perdas do SAC: uma função pura por equação (ver docs/architecture/00-metodo.md)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from saclab.core.batch import Batch
from saclab.core.networks import SquashedGaussianActor, TwinCritic
from saclab.core.temperature import Temperature


@torch.no_grad()
def td_target(
    batch: Batch,
    actor: SquashedGaussianActor,
    critic_target: TwinCritic,
    alpha: Tensor,
    gamma: float,
    reward_shift: float = 0.0,
) -> Tensor:
    """y = (r + c) + γ (1 - d) [ min_i Q̄_i(s', ã') - α log π(ã'|s') ],  ã' ~ π(·|s').

    `c` (reward_shift) desloca a recompensa só no aprendizado; o padrão 0 é o SAC original.
    """
    next_action, next_log_prob, _ = actor.sample(batch.next_obs)
    soft_next_value = critic_target.min_q(batch.next_obs, next_action) - alpha * next_log_prob
    return batch.reward + reward_shift + gamma * (1.0 - batch.terminated) * soft_next_value


def critic_loss(
    critic: TwinCritic, batch: Batch, target: Tensor
) -> tuple[Tensor, dict[str, float]]:
    """L_Q = E[(Q_1(s,a) - y)²] + E[(Q_2(s,a) - y)²]."""
    q1, q2 = critic(batch.obs, batch.action)
    loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
    return loss, {"q_mean": q1.mean().item(), "target_mean": target.mean().item()}


def actor_loss(
    actor: SquashedGaussianActor,
    critic: TwinCritic,
    obs: Tensor,
    alpha: Tensor,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    """L_π = E[α log π(ã|s) - min_i Q_i(s, ã)]: minimizar L_π maximiza Q + α·H(π)."""
    action, log_prob, _ = actor.sample(obs)
    q = critic.min_q(obs, action)
    loss = (alpha * log_prob - q).mean()
    return loss, log_prob, {"entropy": -log_prob.mean().item()}


def temperature_loss(temperature: Temperature, log_prob: Tensor) -> Tensor:
    """L(α) = E[-α (log π(ã|s) + H̄)]: α sobe se a entropia cai abaixo do alvo H̄, e desce se passa."""
    return -(temperature.log_alpha.exp() * (log_prob.detach() + temperature.target_entropy)).mean()
