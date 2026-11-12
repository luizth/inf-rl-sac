from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from saclab.core.agent import SACAgent, UpdateInfo
from saclab.data.replay_buffer import ReplayBuffer
from saclab.data.samplers import Sampler
from saclab.training.logger import RunLogger

if TYPE_CHECKING:
    from saclab.config import RunConfig
    from saclab.envs.registry import EnvSpec
    from saclab.envs.scenarios import ScenarioEnv
    from saclab.method.hooks import TrainingHook


@dataclass
class Counters:
    env_steps: int = 0
    gradient_steps: int = 0
    offline_steps: int = 0
    episodes: int = 0
    resets: int = 0


@dataclass
class Transition:
    obs: np.ndarray
    action: np.ndarray
    reward: float
    next_obs: np.ndarray
    terminated: bool
    truncated: bool


@dataclass
class EpisodeInfo:
    env_step: int
    episode_return: float
    length: int
    scenario: str
    success: bool


@dataclass
class TrainingContext:
    """Estado compartilhado entre o Trainer e os hooks do método."""

    agent: SACAgent
    env: ScenarioEnv
    online_buffer: ReplayBuffer
    sampler: Sampler
    cfg: RunConfig
    spec: EnvSpec
    logger: RunLogger
    hooks: list[TrainingHook] = field(default_factory=list)
    counters: Counters = field(default_factory=Counters)
    phase: int | None = None

    def emit(self, event: str, **kwargs: Any) -> None:
        for hook in self.hooks:
            getattr(hook, event)(self, **kwargs)

    def log_event(self, event: str, detail: str = "") -> None:
        self.logger.log_event(
            env_step=self.counters.env_steps,
            gradient_step=self.counters.gradient_steps,
            event=event,
            detail=detail,
        )

    def gradient_step(self) -> UpdateInfo:
        info = self.agent.update(self.sampler.sample())
        self.counters.gradient_steps += 1
        if self.counters.gradient_steps % self.cfg.train.log_updates_every == 0:
            self._log_update(info, kind="online")
        self.emit("after_update", info=info)
        return info

    def train_offline(self, n: int) -> None:
        """n updates sem interagir com o ambiente (C3).

        Não emite after_update: um burst não pode disparar outro reset.
        """
        for i in range(n):
            info = self.agent.update(self.sampler.sample())
            self.counters.offline_steps += 1
            if (i + 1) % self.cfg.train.log_updates_every == 0:
                self._log_update(info, kind="offline")

    def _log_update(self, info: UpdateInfo, kind: str) -> None:
        self.logger.log_update(
            env_step=self.counters.env_steps,
            gradient_step=self.counters.gradient_steps,
            offline_step=self.counters.offline_steps,
            kind=kind,
            **asdict(info),
        )
