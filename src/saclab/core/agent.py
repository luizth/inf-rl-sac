from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from saclab.config import SACConfig
from saclab.core import losses
from saclab.core.batch import Batch
from saclab.core.networks import SquashedGaussianActor, TwinCritic
from saclab.core.temperature import Temperature


@dataclass
class UpdateInfo:
    critic_loss: float
    actor_loss: float
    alpha_loss: float
    alpha: float
    entropy: float
    q_mean: float
    target_mean: float


class SACAgent:
    """Ator-crítico SAC. Recebe batches prontos: não sabe de onde os dados vêm."""

    def __init__(self, obs_dim: int, act_dim: int, cfg: SACConfig, device: str = "cpu"):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.cfg = cfg
        self.device = torch.device(device)
        target_entropy = cfg.target_entropy if cfg.target_entropy is not None else -float(act_dim)
        self.temperature = Temperature(cfg.init_alpha, target_entropy, cfg.autotune_alpha).to(
            self.device
        )
        self.alpha_opt = torch.optim.Adam([self.temperature.log_alpha], lr=cfg.alpha_lr)
        self._build_networks()

    def _build_networks(self) -> None:
        self.actor = SquashedGaussianActor(
            self.obs_dim, self.act_dim, self.cfg.actor_net, self.cfg.log_std_bounds
        ).to(self.device)
        self.critic = TwinCritic(self.obs_dim, self.act_dim, self.cfg.critic_net).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.critic_lr)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, _, mean_action = self.actor.sample(obs_t)
        chosen = mean_action if deterministic else action
        return chosen.squeeze(0).cpu().numpy()

    def update(self, batch: Batch) -> UpdateInfo:
        alpha = self.temperature.alpha

        target = losses.td_target(
            batch, self.actor, self.critic_target, alpha, self.cfg.gamma, self.cfg.reward_shift
        )
        q_loss, q_info = losses.critic_loss(self.critic, batch, target)
        self.critic_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        self.critic_opt.step()

        pi_loss, log_prob, pi_info = losses.actor_loss(self.actor, self.critic, batch.obs, alpha)
        self.actor_opt.zero_grad(set_to_none=True)
        pi_loss.backward()
        self.actor_opt.step()

        alpha_loss = torch.zeros(())
        if self.temperature.learnable:
            alpha_loss = losses.temperature_loss(self.temperature, log_prob)
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_opt.step()

        self.soft_update_targets()
        return UpdateInfo(
            critic_loss=q_loss.item(),
            actor_loss=pi_loss.item(),
            alpha_loss=alpha_loss.item(),
            alpha=self.temperature.alpha.item(),
            entropy=pi_info["entropy"],
            q_mean=q_info["q_mean"],
            target_mean=q_info["target_mean"],
        )

    @torch.no_grad()
    def soft_update_targets(self) -> None:
        """φ̄ ← τ φ + (1 - τ) φ̄."""
        for p, p_targ in zip(
            self.critic.parameters(), self.critic_target.parameters(), strict=True
        ):
            p_targ.lerp_(p, self.cfg.tau)

    def reinitialize(self, reset_temperature: bool = False) -> None:
        """Hard reset: pesos novos para ator e críticos, alvos copiados, otimizadores recriados.

        Os otimizadores também são recriados porque os momentos do Adam descrevem
        a geometria da perda dos pesos antigos.
        """
        self._build_networks()
        if reset_temperature:
            with torch.no_grad():
                self.temperature.log_alpha.fill_(np.log(self.cfg.init_alpha))
            self.alpha_opt = torch.optim.Adam([self.temperature.log_alpha], lr=self.cfg.alpha_lr)

    def state_dict(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.temperature.log_alpha.detach().clone(),
        }

    def training_state(self) -> dict:
        """Pesos e momentos dos otimizadores: o necessário para retomar o treino exatamente."""
        return {
            **self.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "alpha_opt": self.alpha_opt.state_dict(),
        }

    def load_training_state(self, state: dict) -> None:
        self.load_state_dict(state)
        self.actor_opt.load_state_dict(state["actor_opt"])
        self.critic_opt.load_state_dict(state["critic_opt"])
        self.alpha_opt.load_state_dict(state["alpha_opt"])

    def load_state_dict(self, state: dict) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.critic_target.load_state_dict(state["critic_target"])
        with torch.no_grad():
            self.temperature.log_alpha.copy_(state["log_alpha"])
