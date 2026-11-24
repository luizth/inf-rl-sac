"""C7: fine-tuning com Replay across Experiments (Seção 3.7).

Passos do paper:
1. cenário de treino = apenas o cenário em que o agente falhou;
2. redes novas (não continua dos pesos anteriores);
3. cada batch = 50% do buffer anterior D_πi + 50% do buffer novo D_πi+1;
4. ao final, D_πi+1 ← D_πi ∪ D_πi+1.

A ablação (symmetric=False) adiciona as novas transições ao buffer anterior e amostra
uniformemente do buffer combinado, mantendo o mesmo agendamento de resets.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from saclab.config import Component, RunConfig
from saclab.core.agent import SACAgent
from saclab.data.replay_buffer import ReplayBuffer
from saclab.data.samplers import SymmetricSampler, UniformSampler
from saclab.envs.registry import EnvSpec, get_spec
from saclab.envs.scenarios import Scenario
from saclab.method.hooks import TrainingHook
from saclab.training.trainer import TrainingSummary

if TYPE_CHECKING:
    from saclab.training.context import TrainingContext


class ReplayAcrossExperimentsHook(TrainingHook):
    supports_checkpoint = False

    def __init__(self, previous_buffer: ReplayBuffer, symmetric: bool = True):
        self.previous = previous_buffer
        self.symmetric = symmetric

    def on_train_start(self, ctx: TrainingContext) -> None:
        b = ctx.cfg.train.batch_size
        if self.symmetric:
            ctx.sampler = SymmetricSampler(ctx.online_buffer, self.previous, b, b, ctx.agent.device)
            ctx.log_event("rae_symmetric", f"previous={len(self.previous)}")
        else:
            shared = ReplayBuffer.from_arrays(
                self.previous.arrays(),
                capacity=len(self.previous) + ctx.cfg.train.total_steps,
                seed=ctx.cfg.train.seed,
            )
            ctx.online_buffer = shared
            ctx.sampler = UniformSampler(shared, b, ctx.agent.device)
            ctx.log_event("rae_shared_buffer", f"previous={len(self.previous)}")


@dataclass
class FineTuneResult:
    agent: SACAgent
    buffer: ReplayBuffer
    summary: TrainingSummary


def finetune_config(base: RunConfig, total_steps: int, seed: int) -> RunConfig:
    """Mesmo agente e mesmo agendamento de resets; sem dados da IA built-in e sem currículo."""
    cfg = copy.deepcopy(base)
    cfg.variant = f"{base.variant}+finetune"
    cfg.train.total_steps = total_steps
    cfg.train.seed = seed
    cfg.method.components = cfg.method.components - {Component.OFFLINE_DATA, Component.CURRICULUM}
    return cfg


def finetune(
    previous_buffer: ReplayBuffer,
    cfg: RunConfig,
    scenario: Scenario,
    symmetric: bool = True,
    out_dir: str | Path | None = None,
    verbose: bool = False,
) -> FineTuneResult:
    from saclab.training.factory import build_trainer

    spec: EnvSpec = get_spec(cfg.env_key)
    trainer = build_trainer(
        cfg,
        out_dir=out_dir,
        verbose=verbose,
        extra_hooks=[ReplayAcrossExperimentsHook(previous_buffer, symmetric)],
    )
    trainer.ctx.env.set_scenarios([scenario])
    trainer.eval_env.set_scenarios([scenario])
    trainer.ctx.spec = spec
    summary = trainer.train()
    ctx = trainer.ctx
    merged = previous_buffer.merge(ctx.online_buffer) if symmetric else ctx.online_buffer
    return FineTuneResult(agent=ctx.agent, buffer=merged, summary=summary)
