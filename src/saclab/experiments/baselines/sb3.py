"""SAC do Stable-Baselines3; os hiperparâmetros vêm de um perfil de `method.presets`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from saclab.envs.registry import get_spec
from saclab.training.evaluator import evaluate
from saclab.training.logger import RunLogger


class _SB3Policy:
    def __init__(self, model):
        self.model = model

    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        action, _ = self.model.predict(obs, deterministic=deterministic)
        return action


def run_sb3_sac(
    env_key: str,
    seed: int,
    total_steps: int | None = None,
    out_dir: str | Path | None = None,
    hidden_sizes: tuple[int, ...] = (256, 256),
    lr: float = 3e-4,
    batch_size: int = 256,
    gamma: float = 0.99,
    verbose: bool = False,
) -> RunLogger:
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(1)
    spec = get_spec(env_key)
    d = spec.defaults
    total_steps = total_steps or d["total_steps"]
    env = spec.make(seed=seed)
    eval_env = spec.make(seed=seed + 10_000)
    logger = RunLogger(out_dir, verbose=verbose)
    logger.log_config(
        {
            "env_key": env_key,
            "variant": "sb3_sac",
            "library": "stable-baselines3",
            "train": {"seed": seed, "total_steps": total_steps, "warmup_steps": d["warmup_steps"]},
            "hidden_sizes": hidden_sizes,
            "lr": lr,
            "batch_size": batch_size,
            "gamma": gamma,
        }
    )

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=lr,
        buffer_size=total_steps,
        learning_starts=d["warmup_steps"],
        batch_size=batch_size,
        tau=0.005,
        gamma=gamma,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        policy_kwargs={"net_arch": list(hidden_sizes)},
        seed=seed,
        device="cpu",
        verbose=0,
    )
    policy = _SB3Policy(model)

    def log_eval(step: int) -> None:
        r = evaluate(policy, eval_env, d["eval_episodes"], spec.success_threshold)
        logger.log_eval(
            env_step=step,
            gradient_step=max(0, step - d["warmup_steps"]),
            offline_step=0,
            return_mean=r.return_mean,
            return_std=r.return_std,
            success_rate=r.success_rate,
            phase=None,
        )

    class EvalCallback(BaseCallback):
        def _on_step(self) -> bool:
            if self.num_timesteps % d["eval_every"] == 0:
                log_eval(self.num_timesteps)
            return True

    log_eval(0)
    model.learn(total_timesteps=total_steps, callback=EvalCallback())
    logger.mark_done({"env_steps": total_steps, "final_eval": logger.rows["eval"][-1]})
    logger.close()
    return logger
