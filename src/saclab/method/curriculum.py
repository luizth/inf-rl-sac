"""C6: currículo de cenários com avanço por taxa de sucesso (Seção 3.3 e Apêndice E.2)."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

from saclab.envs.scenarios import Curriculum
from saclab.method.hooks import TrainingHook

if TYPE_CHECKING:
    from saclab.training.context import EpisodeInfo, TrainingContext


class CurriculumHook(TrainingHook):
    supports_checkpoint = False

    def __init__(
        self,
        curriculum: Curriculum,
        threshold: float = 0.7,
        window: int = 20,
        max_steps_per_phase: int | None = None,
    ):
        self.curriculum = curriculum
        self.threshold = threshold
        self.window = window
        self.max_steps_per_phase = max_steps_per_phase
        self.successes: deque[bool] = deque(maxlen=window)
        self.phase_start = 0

    def on_train_start(self, ctx: TrainingContext) -> None:
        ctx.phase = 0
        ctx.env.set_scenarios(self.curriculum.phases[0])
        ctx.log_event("phase_change", "phase=0 reason=start")

    def on_episode_end(self, ctx: TrainingContext, episode: EpisodeInfo) -> None:
        if ctx.phase is None or ctx.phase >= self.curriculum.n_phases - 1:
            return
        self.successes.append(episode.success)
        full_window = len(self.successes) == self.window
        if full_window and sum(self.successes) / self.window >= self.threshold:
            self._advance(ctx, "threshold")
        elif (
            self.max_steps_per_phase is not None
            and ctx.counters.env_steps - self.phase_start >= self.max_steps_per_phase
        ):
            # Avanço forçado: com orçamento curto, uma variante lenta precisa ver a distribuição final.
            self._advance(ctx, "forced")

    def _advance(self, ctx: TrainingContext, reason: str) -> None:
        ctx.phase += 1
        ctx.env.set_scenarios(self.curriculum.phases[ctx.phase])
        self.successes.clear()
        self.phase_start = ctx.counters.env_steps
        ctx.log_event("phase_change", f"phase={ctx.phase} reason={reason}")
        ctx.emit("on_phase_change", phase=ctx.phase)
