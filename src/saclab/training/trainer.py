from __future__ import annotations

import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from saclab.envs.maze import split_xy_goal
from saclab.envs.scenarios import ScenarioEnv
from saclab.training.context import Counters, EpisodeInfo, TrainingContext, Transition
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
        self._maze = ctx.spec.maze
        self._reward_maze = self._maze if ctx.spec.goal_distance_reward else None
        self._start = time.perf_counter()

    def train(self) -> TrainingSummary:
        ctx, tcfg = self.ctx, self.ctx.cfg.train
        ckpt = self._checkpoint_path()
        state = torch.load(ckpt, weights_only=False) if ckpt and ckpt.exists() else None
        if state is None:
            self._start = time.perf_counter()
            ctx.logger.log_config(ctx.cfg.to_dict())
            ctx.emit("on_train_start")
            self._evaluate()
            obs, info = ctx.env.reset(seed=tcfg.seed)
        else:
            obs, info = self._resume(state)
        next_ckpt = self._next_checkpoint()

        episode_return, episode_len = 0.0, 0
        while ctx.counters.env_steps < tcfg.total_steps:
            if ctx.counters.env_steps < tcfg.warmup_steps:
                action = ctx.env.action_space.sample()
            else:
                action = ctx.agent.act(obs)

            next_obs, reward, terminated, truncated, info = ctx.env.step(action)
            train_reward = float(reward)
            if self._reward_maze is not None:
                xy, goal = split_xy_goal(next_obs)
                train_reward = float(self._reward_maze.distance_rewards(xy[None, :], goal)[0])
            ctx.online_buffer.add(obs, action, train_reward, next_obs, terminated)
            ctx.counters.env_steps += 1
            episode_return += float(reward)
            episode_len += 1
            ctx.emit(
                "on_env_step",
                transition=Transition(obs, action, train_reward, next_obs, terminated, truncated),
            )
            obs = next_obs

            if ctx.counters.env_steps >= tcfg.warmup_steps:
                for _ in range(tcfg.replay_ratio):
                    ctx.gradient_step()

            if terminated or truncated:
                self._end_episode(episode_return, episode_len, info["scenario"])
                if ckpt is not None and ctx.counters.env_steps >= next_ckpt:
                    # Antes do reset: retomar é só chamar env.reset() com os mesmos geradores.
                    self._save_checkpoint(ckpt)
                    next_ckpt = self._next_checkpoint()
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
            wall_time_s=time.perf_counter() - self._start,
        )
        if tcfg.save_artifacts and ctx.logger.out_dir is not None:
            # Agente e buffer finais: ponto de partida do fine-tuning (C7).
            torch.save(ctx.agent.state_dict(), ctx.logger.out_dir / "agent.pt")
            ctx.online_buffer.save(ctx.logger.out_dir / "buffer.npz")
        ctx.logger.mark_done(asdict(summary))
        if ckpt is not None:
            ckpt.unlink(missing_ok=True)
        ctx.logger.close()
        ctx.env.close()
        self.eval_env.close()
        return summary

    # --- checkpoint -------------------------------------------------------------------------
    # Tudo que influencia o resto da execução: pesos e otimizadores, buffer online, contadores,
    # estado dos hooks, geradores (ambientes, NumPy, PyTorch, Python) e linhas já registradas.
    # Gravado só no fim de episódio, para não precisar serializar o estado interno da física.

    def _checkpoint_path(self) -> Path | None:
        ctx = self.ctx
        if ctx.cfg.train.checkpoint_every <= 0 or ctx.logger.out_dir is None:
            return None
        unsupported = [type(h).__name__ for h in ctx.hooks if not h.supports_checkpoint]
        if unsupported:
            raise NotImplementedError(f"checkpoint não suportado com {unsupported}")
        return ctx.logger.out_dir / "checkpoint.pt"

    def _next_checkpoint(self) -> int:
        every = self.ctx.cfg.train.checkpoint_every or 1
        return (self.ctx.counters.env_steps // every + 1) * every

    def _save_checkpoint(self, path: Path) -> None:
        ctx = self.ctx
        state = {
            "agent": ctx.agent.training_state(),
            "online_buffer": ctx.online_buffer.state(),
            "counters": asdict(ctx.counters),
            "phase": ctx.phase,
            "hooks": [h.state_dict() for h in ctx.hooks],
            "env_rng": ctx.env.rng_state(),
            "eval_env_rng": self.eval_env.rng_state(),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "log_rows": ctx.logger.row_counts(),
            "eval_pending": ctx.counters.env_steps % ctx.cfg.train.eval_every == 0,
            "elapsed": time.perf_counter() - self._start,
        }
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)  # atômico: uma queda durante a escrita não corrompe o anterior

    def _resume(self, state: dict) -> tuple[np.ndarray, dict]:
        ctx = self.ctx
        ctx.agent.load_training_state(state["agent"])
        ctx.online_buffer.restore(state["online_buffer"])
        ctx.counters = Counters(**state["counters"])
        ctx.phase = state["phase"]
        for hook, hook_state in zip(ctx.hooks, state["hooks"], strict=True):
            hook.load_state_dict(ctx, hook_state)
        ctx.env.set_rng_state(state["env_rng"])
        self.eval_env.set_rng_state(state["eval_env_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        ctx.logger.restore(state["log_rows"])
        self._start = time.perf_counter() - state["elapsed"]
        print(f"[checkpoint] retomando de env_step={ctx.counters.env_steps}", flush=True)
        obs, info = ctx.env.reset()
        if state["eval_pending"]:
            self._evaluate()
        return obs, info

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
            ctx.agent,
            self.eval_env,
            ctx.cfg.train.eval_episodes,
            ctx.spec.success_threshold,
            maze=self._maze,
        )
        if self._reward_maze is not None:
            returns = [
                self._reward_maze.distance_rewards(trace.xy[1:], trace.goal).sum()
                for trace in result.traces
            ]
            result.goal_metrics.update(
                distance_return_mean=float(np.mean(returns)),
                distance_return_std=float(np.std(returns)),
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
            **result.goal_metrics,
        )
        if result.traces:
            ctx.logger.log_traces(ctx.counters.env_steps, result.traces)
        return result

    @staticmethod
    def returns_by_scenario(result: EvalResult) -> dict[str, float]:
        out: dict[str, list[float]] = {}
        for name, ret in zip(result.scenarios, result.returns, strict=True):
            out.setdefault(name, []).append(ret)
        return {k: float(np.mean(v)) for k, v in out.items()}
