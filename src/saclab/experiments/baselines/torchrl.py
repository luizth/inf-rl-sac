"""SAC com módulos e perda do TorchRL (SACLoss) sobre o mesmo loop de coleta do saclab.

Só a parte algorítmica (redes, perdas, atualização dos alvos) vem do TorchRL: assim a
comparação com o SAC nativo isola a implementação do algoritmo, não o ambiente ou o buffer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from saclab.data.replay_buffer import ReplayBuffer
from saclab.envs.registry import get_spec
from saclab.training.evaluator import evaluate
from saclab.training.factory import seed_everything
from saclab.training.logger import RunLogger


def _bounded_spec(act_dim: int):
    try:
        from torchrl.data import Bounded

        return Bounded(-1.0, 1.0, shape=(act_dim,))
    except ImportError:
        from torchrl.data import BoundedTensorSpec

        return BoundedTensorSpec(-1.0, 1.0, shape=(act_dim,))


def _exploration(deterministic: bool):
    from torchrl.envs.utils import ExplorationType, set_exploration_type

    if deterministic:
        mode = getattr(ExplorationType, "DETERMINISTIC", None) or ExplorationType.MODE
    else:
        mode = ExplorationType.RANDOM
    return set_exploration_type(mode)


class _TorchRLPolicy:
    def __init__(self, actor):
        self.actor = actor

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        from tensordict import TensorDict

        td = TensorDict({"observation": torch.as_tensor(obs, dtype=torch.float32)}, batch_size=[])
        with _exploration(deterministic):
            return self.actor(td)["action"].numpy()


def build_torchrl_sac(
    obs_dim: int, act_dim: int, hidden_sizes: tuple[int, ...], gamma: float = 0.99
):
    from tensordict.nn import TensorDictModule
    from torch import nn
    from torchrl.modules import (
        MLP,
        NormalParamExtractor,
        ProbabilisticActor,
        TanhNormal,
        ValueOperator,
    )
    from torchrl.objectives import SACLoss, SoftUpdate

    spec = _bounded_spec(act_dim)
    actor_net = nn.Sequential(
        MLP(
            in_features=obs_dim,
            out_features=2 * act_dim,
            num_cells=list(hidden_sizes),
            activation_class=nn.ReLU,
        ),
        NormalParamExtractor(),
    )
    actor = ProbabilisticActor(
        TensorDictModule(actor_net, in_keys=["observation"], out_keys=["loc", "scale"]),
        in_keys=["loc", "scale"],
        spec=spec,
        distribution_class=TanhNormal,
        distribution_kwargs={"low": -1.0, "high": 1.0},
        return_log_prob=False,
    )
    qvalue = ValueOperator(
        MLP(
            in_features=obs_dim + act_dim,
            out_features=1,
            num_cells=list(hidden_sizes),
            activation_class=nn.ReLU,
        ),
        in_keys=["observation", "action"],
    )
    loss = SACLoss(
        actor_network=actor,
        qvalue_network=qvalue,
        num_qvalue_nets=2,
        loss_function="l2",
        alpha_init=1.0,
        delay_qvalue=True,
        action_spec=spec,
    )
    loss.make_value_estimator(gamma=gamma)
    updater = SoftUpdate(loss, tau=0.005)
    return actor, loss, updater


def _to_tensordict(batch):
    from tensordict import TensorDict

    n = len(batch)
    term = batch.terminated.bool().unsqueeze(-1)
    return TensorDict(
        {
            "observation": batch.obs,
            "action": batch.action,
            "next": {
                "observation": batch.next_obs,
                "reward": batch.reward.unsqueeze(-1),
                "done": term,
                "terminated": term,
            },
        },
        batch_size=[n],
    )


def run_torchrl_sac(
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
    torch.set_num_threads(1)
    seed_everything(seed)
    spec = get_spec(env_key)
    d = spec.defaults
    total_steps = total_steps or d["total_steps"]
    env = spec.make(seed=seed)
    eval_env = spec.make(seed=seed + 10_000)
    env.action_space.seed(seed)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]

    actor, loss_module, updater = build_torchrl_sac(obs_dim, act_dim, hidden_sizes, gamma)
    params = dict(loss_module.named_parameters())
    groups = {
        "actor": [p for k, p in params.items() if k.startswith("actor_network_params")],
        "qvalue": [p for k, p in params.items() if k.startswith("qvalue_network_params")],
        "alpha": [p for k, p in params.items() if "log_alpha" in k],
    }
    opts = {k: torch.optim.Adam(v, lr=lr) for k, v in groups.items()}
    policy = _TorchRLPolicy(actor)
    buffer = ReplayBuffer(total_steps, obs_dim, act_dim, seed=seed)
    logger = RunLogger(out_dir, verbose=verbose)
    logger.log_config(
        {
            "env_key": env_key,
            "variant": "torchrl_sac",
            "library": "torchrl",
            "train": {"seed": seed, "total_steps": total_steps, "warmup_steps": d["warmup_steps"]},
            "hidden_sizes": hidden_sizes,
            "lr": lr,
            "batch_size": batch_size,
            "gamma": gamma,
        }
    )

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

    log_eval(0)
    obs, _ = env.reset(seed=seed)
    for step in range(1, total_steps + 1):
        if step <= d["warmup_steps"]:
            action = env.action_space.sample()
        else:
            action = policy.act(obs)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        buffer.add(obs, action, reward, next_obs, terminated)
        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset()
        if step >= d["warmup_steps"]:
            losses = loss_module(_to_tensordict(buffer.sample(batch_size)))
            total = losses["loss_actor"] + losses["loss_qvalue"] + losses["loss_alpha"]
            for opt in opts.values():
                opt.zero_grad()
            total.backward()
            for opt in opts.values():
                opt.step()
            updater.step()
        if step % d["eval_every"] == 0:
            log_eval(step)

    logger.mark_done({"env_steps": total_steps, "final_eval": logger.rows["eval"][-1]})
    logger.close()
    return logger
