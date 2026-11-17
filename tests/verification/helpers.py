"""Utilitários compartilhados pela suíte de verificação (ver docs/verificacao.md)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from saclab.config import NetworkConfig
from saclab.core.networks import SquashedGaussianActor


def constant_actor(mu: float, log_std: float, act_dim: int = 1, obs_dim: int = 1):
    """Ator cuja saída não depende da observação: μ e log σ são controlados pelos vieses.

    O log σ passa pela reescala por tanh do ator; o viés é escolhido para que a saída
    seja exatamente `log_std`.
    """
    actor = SquashedGaussianActor(obs_dim, act_dim, NetworkConfig((4,)))
    lo, hi = actor.log_std_min, actor.log_std_max
    raw = float(np.arctanh(2 * (log_std - lo) / (hi - lo) - 1))
    with torch.no_grad():
        last = actor.body[-1]
        last.weight.zero_()
        last.bias[:act_dim] = mu
        last.bias[act_dim:] = raw
    return actor


class FixedQ(nn.Module):
    """Crítico substituto com Q(s, a) conhecido analiticamente (só depende de a)."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def min_q(self, obs, action):
        return self.fn(action)


def gauss_hermite(n: int = 150):
    """Nós e pesos para E_{ε~N(0,1)}[f(ε)] ≈ Σ w_i f(x_i)."""
    x, w = np.polynomial.hermite.hermgauss(n)
    return np.sqrt(2.0) * x, w / np.sqrt(np.pi)


@dataclass
class UpdateRecord:
    env_steps: int
    gradient_steps: int
    offline_steps: int
    in_burst: bool
    sampler: str
    batch_size: int
    online_part: int
    offline_part: int
    phase: int | None
    offline_source: object | None = None


@dataclass
class Recorder:
    updates: list[UpdateRecord] = field(default_factory=list)
    resets: list[dict] = field(default_factory=list)


def instrument(trainer) -> Recorder:
    """Envolve agent.update, ctx.train_offline e agent.reinitialize para registrar o regime de treino."""
    ctx = trainer.ctx
    agent = ctx.agent
    rec = Recorder()
    state = {"burst": False}

    original_update = agent.update

    def update(batch):
        s = ctx.sampler
        name = type(s).__name__
        on = getattr(s, "online_batch_size", getattr(s, "batch_size", None))
        off = getattr(s, "offline_batch_size", 0)
        rec.updates.append(
            UpdateRecord(
                env_steps=ctx.counters.env_steps,
                gradient_steps=ctx.counters.gradient_steps,
                offline_steps=ctx.counters.offline_steps,
                in_burst=state["burst"],
                sampler=name,
                batch_size=len(batch),
                online_part=on,
                offline_part=off,
                phase=ctx.phase,
                offline_source=getattr(s, "offline", None),
            )
        )
        return original_update(batch)

    agent.update = update

    original_offline = ctx.train_offline

    def train_offline(n):
        state["burst"] = True
        try:
            original_offline(n)
        finally:
            state["burst"] = False

    ctx.train_offline = train_offline

    original_reinit = agent.reinitialize

    def reinitialize(reset_temperature=False):
        before = {
            "actor": [p.detach().clone() for p in agent.actor.parameters()],
            "critic": [p.detach().clone() for p in agent.critic.parameters()],
            "log_alpha": agent.temperature.log_alpha.item(),
        }
        original_reinit(reset_temperature)
        after = {
            "actor": [p.detach().clone() for p in agent.actor.parameters()],
            "critic": [p.detach().clone() for p in agent.critic.parameters()],
            "target": [p.detach().clone() for p in agent.critic_target.parameters()],
            "log_alpha": agent.temperature.log_alpha.item(),
            "actor_opt_state": len(agent.actor_opt.state),
            "critic_opt_state": len(agent.critic_opt.state),
            "gradient_steps": ctx.counters.gradient_steps,
            "env_steps": ctx.counters.env_steps,
        }
        rec.resets.append({"before": before, "after": after})

    agent.reinitialize = reinitialize
    return rec
