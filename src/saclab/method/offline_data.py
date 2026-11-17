"""C4: dados offline com amostragem simétrica 50/50 (Seção 3.3, "Learning with offline data")."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from saclab.data.samplers import SymmetricSampler, TransitionSource, UniformSampler
from saclab.method.hooks import TrainingHook

if TYPE_CHECKING:
    from saclab.training.context import TrainingContext


class OfflineDataHook(TrainingHook):
    def __init__(
        self,
        dataset_provider: Callable[[int | None], TransitionSource],
        offline_batch_size: int,
        drop_after_first_reset: bool = True,
    ):
        self.dataset_provider = dataset_provider
        self.offline_batch_size = offline_batch_size
        self.drop_after_first_reset = drop_after_first_reset
        self.dataset: TransitionSource | None = None

    def on_train_start(self, ctx: TrainingContext) -> None:
        self._activate(ctx)

    def on_phase_change(self, ctx: TrainingContext, phase: int) -> None:
        # Cada fase do currículo tem seu próprio D_πo, coletado nos cenários da fase.
        self._activate(ctx)

    def on_reset(self, ctx: TrainingContext) -> None:
        # D_πo é sub-ótimo: depois do primeiro reset da fase o agente aprende só com os
        # próprios dados, para poder superar a política comportamental.
        if self.drop_after_first_reset and self.dataset is not None:
            self.dataset = None
            ctx.sampler = UniformSampler(
                ctx.online_buffer, ctx.cfg.train.batch_size, ctx.agent.device
            )
            ctx.log_event("offline_dropped", f"phase={ctx.phase}")

    def state_dict(self) -> dict:
        return {"rng": None if self.dataset is None else self.dataset.rng.bit_generator.state}

    def load_state_dict(self, ctx: TrainingContext, state: dict) -> None:
        if state["rng"] is None:
            self.dataset = None
            ctx.sampler = UniformSampler(
                ctx.online_buffer, ctx.cfg.train.batch_size, ctx.agent.device
            )
            return
        self._install(ctx)
        self.dataset.rng.bit_generator.state = state["rng"]

    def _activate(self, ctx: TrainingContext) -> None:
        self._install(ctx)
        ctx.log_event("offline_loaded", f"phase={ctx.phase} transitions={len(self.dataset)}")

    def _install(self, ctx: TrainingContext) -> None:
        self.dataset = self.dataset_provider(ctx.phase)
        # O conteúdo de D_πo é o mesmo em todas as execuções (semente de coleta fixa), mas a
        # sequência de índices amostrados precisa depender da semente da execução. Sem isso,
        # todas as sementes recebiam a mesma metade offline de cada batch (docs/verificacao.md).
        phase = -1 if ctx.phase is None else ctx.phase
        self.dataset.rng = np.random.default_rng([ctx.cfg.train.seed, phase + 1])
        ctx.sampler = SymmetricSampler(
            online=ctx.online_buffer,
            offline=self.dataset,
            online_batch_size=ctx.cfg.train.batch_size,
            offline_batch_size=self.offline_batch_size,
            device=ctx.agent.device,
        )
