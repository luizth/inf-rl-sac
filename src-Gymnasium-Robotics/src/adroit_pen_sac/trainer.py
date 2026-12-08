from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import cast

import numpy as np
from saclab.config import Component, RunConfig
from saclab.core.agent import SACAgent
from saclab.data.replay_buffer import ReplayBuffer
from saclab.data.samplers import UniformSampler
from saclab.envs.registry import EnvSpec
from saclab.method.hooks import TrainingHook
from saclab.method.offline_data import OfflineDataHook
from saclab.method.resets import HardResetHook
from saclab.training.context import EpisodeInfo, TrainingContext
from saclab.training.evaluator import EvalResult
from saclab.training.factory import seed_everything
from saclab.training.logger import RunLogger
from saclab.training.trainer import Trainer

from adroit_pen_sac.env import (
    ACTION_DIM,
    ENV_ID,
    OBSERVATION_DIM,
    PenScenarioEnv,
    make_scenario_env,
)

PEN_SPEC = EnvSpec(
    key="adroit_pen",
    gym_id=ENV_ID,
    success_threshold=0.0,
    defaults={
        "total_steps": 100_000,
        "warmup_steps": 25_000,
        "eval_every": 5_000,
        "eval_episodes": 10,
        "reset_interval": 100_000,
        "offline_steps": 6_400,
        "offline_episodes": 0,
    },
)


def load_offline_buffer(path: str | Path) -> ReplayBuffer:
    buffer = ReplayBuffer.load(path)
    validate_offline_buffer(buffer)
    return buffer


def validate_offline_buffer(buffer: ReplayBuffer) -> None:
    if len(buffer) == 0:
        raise ValueError("o dataset offline está vazio")
    if buffer.obs_dim != OBSERVATION_DIM or buffer.act_dim != ACTION_DIM:
        raise ValueError(
            f"dataset incompatível: esperado obs_dim={OBSERVATION_DIM}, "
            f"act_dim={ACTION_DIM}; recebido obs_dim={buffer.obs_dim}, act_dim={buffer.act_dim}"
        )
    observations = buffer.obs[: buffer.size]
    actions = buffer.action[: buffer.size]
    next_observations = buffer.next_obs[: buffer.size]
    rewards = buffer.reward[: buffer.size]
    if not all(
        np.isfinite(values).all() for values in (observations, actions, next_observations, rewards)
    ):
        raise ValueError("o dataset offline contém valores não finitos")
    if np.any(actions < -1.00001) or np.any(actions > 1.00001):
        raise ValueError("as ações offline precisam estar normalizadas em [-1, 1]")


class PenTrainer(Trainer):
    def __init__(self, ctx: TrainingContext, eval_env: PenScenarioEnv):
        super().__init__(ctx, eval_env)
        self.eval_env = eval_env

    def _end_episode(self, episode_return: float, length: int, scenario: str) -> None:
        ctx = self.ctx
        ctx.counters.episodes += 1
        episode = EpisodeInfo(
            env_step=ctx.counters.env_steps,
            episode_return=episode_return,
            length=length,
            scenario=scenario,
            success=cast(PenScenarioEnv, ctx.env).episode_success,
        )
        ctx.logger.log_episode(**asdict(episode), phase=ctx.phase)
        ctx.emit("on_episode_end", episode=episode)

    def _evaluate(self) -> EvalResult:
        ctx = self.ctx
        scenarios = self.eval_env.scenarios
        returns: list[float] = []
        names: list[str] = []
        successes: list[bool] = []
        for episode_index in range(ctx.cfg.train.eval_episodes):
            scenario = scenarios[episode_index % len(scenarios)]
            self.eval_env.set_scenarios([scenario])
            observation, _ = self.eval_env.reset()
            done = False
            episode_return = 0.0
            episode_success = False
            while not done:
                (
                    observation,
                    reward,
                    terminated,
                    truncated,
                    info,
                ) = self.eval_env.step(ctx.agent.act(observation, deterministic=True))
                episode_return += float(reward)
                episode_success = episode_success or bool(info["episode_success"])
                done = terminated or truncated
            returns.append(episode_return)
            names.append(scenario.name)
            successes.append(episode_success)
        self.eval_env.set_scenarios(scenarios)
        returns_array = np.asarray(returns)
        result = EvalResult(
            return_mean=float(returns_array.mean()),
            return_std=float(returns_array.std()),
            success_rate=float(np.mean(successes)),
            returns=returns,
            scenarios=names,
        )
        ctx.logger.log_eval(
            env_step=ctx.counters.env_steps,
            gradient_step=ctx.counters.gradient_steps,
            offline_step=ctx.counters.offline_steps,
            return_mean=result.return_mean,
            return_std=result.return_std,
            success_rate=result.success_rate,
            phase=ctx.phase,
            wall_time_s=round(perf_counter() - self._start, 1),
        )
        self._write_progress(result)
        return result

    def _write_progress(self, result: EvalResult) -> None:
        ctx = self.ctx
        elapsed = perf_counter() - self._start
        rate = ctx.counters.env_steps / elapsed if elapsed > 0 else 0.0
        eta = (ctx.cfg.train.total_steps - ctx.counters.env_steps) / rate if rate > 0 else None
        progress = {
            "variant": ctx.cfg.variant,
            "seed": ctx.cfg.train.seed,
            "env_steps": ctx.counters.env_steps,
            "total_steps": ctx.cfg.train.total_steps,
            "gradient_steps": ctx.counters.gradient_steps,
            "offline_steps": ctx.counters.offline_steps,
            "return_mean": result.return_mean,
            "success_rate": result.success_rate,
            "elapsed_seconds": round(elapsed, 1),
            "eta_seconds": None if eta is None else round(eta, 1),
            "updated_at": datetime.now(UTC).isoformat(),
        }
        out_dir = ctx.logger.out_dir
        if out_dir is not None:
            path = out_dir / "progress.json"
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(progress, indent=2))
            os.replace(temporary, path)
        if ctx.logger.verbose:
            eta_text = "estimating" if eta is None else f"{eta / 3600:.1f}h"
            print(
                f"[progress] variant={progress['variant']} seed={progress['seed']} "
                f"env_steps={progress['env_steps']}/{progress['total_steps']} "
                f"gradient_steps={progress['gradient_steps']} "
                f"offline_steps={progress['offline_steps']} "
                f"return={progress['return_mean']:.2f} "
                f"success={progress['success_rate']:.1%} "
                f"elapsed={elapsed / 3600:.1f}h eta={eta_text}",
                flush=True,
            )


def build_trainer(
    cfg: RunConfig,
    out_dir: str | Path | None = None,
    verbose: bool = False,
    offline_buffer: ReplayBuffer | None = None,
) -> PenTrainer:
    seed_everything(cfg.train.seed)
    components = cfg.method.components
    if Component.OFFLINE_DATA in components:
        if offline_buffer is None:
            raise ValueError(
                "esta variante exige --offline-dataset com transições compatíveis; "
                "não há dataset Minari oficial de Pen no catálogo consultado"
            )
        validate_offline_buffer(offline_buffer)
    elif offline_buffer is not None:
        raise ValueError("offline_buffer só pode ser fornecido a variantes com offline_data")

    env = make_scenario_env(seed=cfg.train.seed)
    eval_env = make_scenario_env(seed=cfg.train.seed + 10_000)
    env.action_space.seed(cfg.train.seed)
    agent = SACAgent(OBSERVATION_DIM, ACTION_DIM, cfg.sac, device=cfg.train.device)
    online_buffer = ReplayBuffer(
        min(cfg.train.buffer_size, cfg.train.total_steps),
        OBSERVATION_DIM,
        ACTION_DIM,
        seed=cfg.train.seed,
    )
    hooks: list[TrainingHook] = []
    if Component.OFFLINE_DATA in components:

        def provide_offline_dataset(phase: int | None) -> ReplayBuffer:
            if phase is not None:
                raise ValueError("o ambiente Pen não define fases de currículo")
            if offline_buffer is None:
                raise RuntimeError("offline_buffer não foi configurado")
            return offline_buffer

        hooks.append(
            OfflineDataHook(
                dataset_provider=provide_offline_dataset,
                offline_batch_size=cfg.method.offline_batch_size or cfg.train.batch_size,
                drop_after_first_reset=cfg.method.drop_offline_after_first_reset,
            )
        )
    if Component.RESETS in components:
        hooks.append(
            HardResetHook(
                interval=cfg.method.reset_interval,
                offline_steps=(
                    cfg.method.offline_steps if Component.RESET_OFFLINE_STEPS in components else 0
                ),
                reset_temperature=cfg.method.reset_temperature,
                notify_before_burst=cfg.method.drop_before_burst,
            )
        )
    ctx = TrainingContext(
        agent=agent,
        env=env,
        online_buffer=online_buffer,
        sampler=UniformSampler(online_buffer, cfg.train.batch_size, agent.device),
        cfg=cfg,
        spec=PEN_SPEC,
        logger=RunLogger(out_dir, verbose=verbose),
        hooks=hooks,
    )
    return PenTrainer(ctx, eval_env)
