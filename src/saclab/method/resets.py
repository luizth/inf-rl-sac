"""C2 + C3: hard resets periódicos seguidos de passos offline (Seção 3.3, "Replay ratio and hard reset")."""

from __future__ import annotations

from typing import TYPE_CHECKING

from saclab.method.hooks import TrainingHook

if TYPE_CHECKING:
    from saclab.core.agent import UpdateInfo
    from saclab.training.context import TrainingContext


class HardResetHook(TrainingHook):
    """A cada `interval` passos de gradiente online: reinicializa as redes e dá `offline_steps` updates.

    Reinicializar restaura a plasticidade perdida ao treinar muito tempo sobre dados
    não-estacionários (D'Oro et al. 2022). O burst offline reconstrói a política a partir do
    buffer antes de voltar a coletar dados, evitando episódios com uma política aleatória.
    """

    def __init__(
        self,
        interval: int,
        offline_steps: int = 0,
        reset_temperature: bool = False,
        notify_before_burst: bool = True,
    ):
        if interval <= 0:
            raise ValueError("interval precisa ser positivo")
        self.interval = interval
        self.offline_steps = offline_steps
        self.reset_temperature = reset_temperature
        self.notify_before_burst = notify_before_burst

    def after_update(self, ctx: TrainingContext, info: UpdateInfo) -> None:
        if ctx.counters.gradient_steps % self.interval != 0:
            return
        ctx.agent.reinitialize(reset_temperature=self.reset_temperature)
        ctx.counters.resets += 1
        ctx.log_event("reset", f"n={ctx.counters.resets}")
        if self.notify_before_burst:
            ctx.emit("on_reset")
        if self.offline_steps > 0:
            ctx.train_offline(self.offline_steps)
            ctx.log_event("offline_burst", f"steps={self.offline_steps}")
        if not self.notify_before_burst:
            ctx.emit("on_reset")
