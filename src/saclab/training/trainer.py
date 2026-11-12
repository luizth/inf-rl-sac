from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from saclab.envs.scenarios import ScenarioEnv
from saclab.training.context import EpisodeInfo, TrainingContext, Transition
from saclab.training.evaluator import EvalResult, evaluate


@dataclass
class TrainingSummary:
    final_eval: dict
    env_steps: int
    gradient_steps: int
    offline_steps: int
    resets: int
    episodes: int
    wall_time_s: float


class Trainer:
    """Loop online do SAC. Toda lógica específica do método vive nos hooks."""

    def __init__(self, ctx: TrainingContext, eval_env: ScenarioEnv):
        self.ctx = ctx
        self.eval_env = eval_env
        self._start = time.perf_counter()

    def train(self) -> TrainingSummary:
        ctx, tcfg = self.ctx, self.ctx.cfg.train
        start = self._start = time.perf_counter()
        ctx.logger.log_config(ctx.cfg.to_dict())
        ctx.emit("on_train_start")
        self._evaluate()

        obs, info = ctx.env.reset(seed=tcfg.seed)
        episode_return, episode_len = 0.0, 0
        for _ in range(tcfg.total_steps):
            if ctx.counters.env_steps < tcfg.warmup_steps:
                action = ctx.env.action_space.sample()
            else:
                action = ctx.agent.act(obs)

            next_obs, reward, terminated, truncated, info = ctx.env.step(action)
            ctx.online_buffer.add(obs, action, reward, next_obs, terminated)
            ctx.counters.env_steps += 1
            episode_return += float(reward)
            episode_len += 1
            ctx.emit(
                "on_env_step",
                transition=Transition(obs, action, float(reward), next_obs, terminated, truncated),
            )
            obs = next_obs

            if ctx.counters.env_steps >= tcfg.warmup_steps:
                for _ in range(tcfg.replay_ratio):
                    ctx.gradient_step()

            if terminated or truncated:
                self._end_episode(episode_return, episode_len, info["scenario"])
                obs, info = ctx.env.reset()
                episode_return, episode_len = 0.0, 0

            if ctx.counters.env_steps % tcfg.eval_every == 0:
                self._evaluate()

        if ctx.counters.env_steps % tcfg.eval_every != 0:
            self._evaluate()
        final = ctx.logger.rows["eval"][-1]
        summary = TrainingSummary(
            final_eval=final,
            env_steps=ctx.counters.env_steps,
            gradient_steps=ctx.counters.gradient_steps,
            offline_steps=ctx.counters.offline_steps,
            resets=ctx.counters.resets,
            episodes=ctx.counters.episodes,
            wall_time_s=time.perf_counter() - start,
        )
        if tcfg.save_artifacts and ctx.logger.out_dir is not None:
            # Agente e buffer finais: ponto de partida do fine-tuning (C7).
            torch.save(ctx.agent.state_dict(), ctx.logger.out_dir / "agent.pt")
            ctx.online_buffer.save(ctx.logger.out_dir / "buffer.npz")
        ctx.logger.mark_done(asdict(summary))
        ctx.logger.close()
        ctx.env.close()
        self.eval_env.close()
        return summary

    def _end_episode(self, episode_return: float, length: int, scenario: str) -> None:
        ctx = self.ctx
        ctx.counters.episodes += 1
        episode = EpisodeInfo(
            env_step=ctx.counters.env_steps,
            episode_return=episode_return,
            length=length,
            scenario=scenario,
            success=episode_return >= ctx.spec.success_threshold,
        )
        ctx.logger.log_episode(**asdict(episode), phase=ctx.phase)
        ctx.emit("on_episode_end", episode=episode)

    def _evaluate(self) -> EvalResult:
        ctx = self.ctx
        result = evaluate(
            ctx.agent, self.eval_env, ctx.cfg.train.eval_episodes, ctx.spec.success_threshold
        )
        ctx.logger.log_eval(
            env_step=ctx.counters.env_steps,
            gradient_step=ctx.counters.gradient_steps,
            offline_step=ctx.counters.offline_steps,
            return_mean=result.return_mean,
            return_std=result.return_std,
            success_rate=result.success_rate,
            phase=ctx.phase,
            wall_time_s=round(time.perf_counter() - self._start, 1),
        )
        return result

    @staticmethod
    def returns_by_scenario(result: EvalResult) -> dict[str, float]:
        out: dict[str, list[float]] = {}
        for name, ret in zip(result.scenarios, result.returns, strict=True):
            out.setdefault(name, []).append(ret)
        return {k: float(np.mean(v)) for k, v in out.items()}
