"""Interface entre o Trainer e os componentes do método.

O Trainer emite eventos; cada componente do paper reage a um subconjunto deles e
altera o TrainingContext (sampler, agente, cenários). O SAC vanilla é o Trainer sem hooks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from saclab.core.agent import UpdateInfo
    from saclab.training.context import EpisodeInfo, TrainingContext, Transition


class TrainingHook:
    # Hooks com estado fora do TrainingContext precisam de state_dict/load_state_dict para
    # suportar checkpoint; os que não implementam isso marcam False e o Trainer recusa.
    supports_checkpoint: bool = True

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, ctx: TrainingContext, state: dict) -> None:
        """Chamado na retomada no lugar de on_train_start."""

    def on_train_start(self, ctx: TrainingContext) -> None:
        pass

    def on_env_step(self, ctx: TrainingContext, transition: Transition) -> None:
        pass

    def on_episode_end(self, ctx: TrainingContext, episode: EpisodeInfo) -> None:
        pass

    def after_update(self, ctx: TrainingContext, info: UpdateInfo) -> None:
        pass

    def on_reset(self, ctx: TrainingContext) -> None:
        pass

    def on_phase_change(self, ctx: TrainingContext, phase: int) -> None:
        pass
