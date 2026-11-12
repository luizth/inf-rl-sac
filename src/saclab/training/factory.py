from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from saclab.config import RunConfig
from saclab.core.agent import SACAgent
from saclab.data.replay_buffer import ReplayBuffer
from saclab.data.samplers import UniformSampler
from saclab.envs.registry import get_spec
from saclab.method.hooks import TrainingHook
from saclab.method.presets import build_hooks
from saclab.training.context import TrainingContext
from saclab.training.logger import RunLogger
from saclab.training.trainer import Trainer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_trainer(
    cfg: RunConfig,
    out_dir: str | Path | None = None,
    verbose: bool = False,
    extra_hooks: list[TrainingHook] | None = None,
) -> Trainer:
    """Único ponto que traduz uma RunConfig em objetos: ambiente, agente, buffer, sampler, hooks."""
    seed_everything(cfg.train.seed)
    spec = get_spec(cfg.env_key)
    env = spec.make(spec.scenarios, seed=cfg.train.seed)
    eval_env = spec.make(spec.scenarios, seed=cfg.train.seed + 10_000)
    env.action_space.seed(cfg.train.seed)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    agent = SACAgent(obs_dim, act_dim, cfg.sac, device=cfg.train.device)
    buffer_capacity = min(cfg.train.buffer_size, cfg.train.total_steps)
    online_buffer = ReplayBuffer(buffer_capacity, obs_dim, act_dim, seed=cfg.train.seed)

    ctx = TrainingContext(
        agent=agent,
        env=env,
        online_buffer=online_buffer,
        sampler=UniformSampler(online_buffer, cfg.train.batch_size, agent.device),
        cfg=cfg,
        spec=spec,
        logger=RunLogger(out_dir, verbose=verbose),
        hooks=build_hooks(cfg, spec) + list(extra_hooks or []),
    )
    return Trainer(ctx, eval_env)
