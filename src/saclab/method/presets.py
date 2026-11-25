"""Traduz (ambiente, variante) em RunConfig e lista de hooks."""

from __future__ import annotations

from functools import partial
from typing import Any, Literal

from saclab.config import (
    Component,
    MethodConfig,
    NetworkConfig,
    RunConfig,
    SACConfig,
    TrainConfig,
    apply_overrides,
)
from saclab.data.datasets import load_or_collect
from saclab.envs.registry import EnvSpec, get_spec
from saclab.method.components import resolve_variant
from saclab.method.curriculum import CurriculumHook
from saclab.method.hooks import TrainingHook
from saclab.method.offline_data import OfflineDataHook
from saclab.method.resets import HardResetHook

Profile = Literal["method", "paper", "table3", "validation"]

PROFILES: dict[str, dict[str, Any]] = {
    # Hiperparâmetros do paper (lr 5e-4, batch online + offline) com a rede padrão do SAC:
    # a rede de 5 camadas custa ~6x mais por update em CPU (ADR-17).
    "method": dict(hidden_sizes=(256, 256), lr=5e-4, batch_size=256),
    # Rede do paper: MLP de 5 camadas (4 ocultas de 256 + saída), ADR-08.
    "paper": dict(hidden_sizes=(256, 256, 256, 256), lr=5e-4, batch_size=256),
    # Tab. 3 completa: rede do paper, batches online e offline de 512 e γ = 0.997 (MuJoCo, ADR-19).
    "table3": dict(hidden_sizes=(256, 256, 256, 256), lr=5e-4, batch_size=512, gamma=0.997),
    # SAC "de livro" (Haarnoja et al. 2018), usado para validar contra SB3/TorchRL (E0).
    "validation": dict(hidden_sizes=(256, 256), lr=3e-4, batch_size=256),
}


def make_run_config(
    env_key: str,
    variant: str = "full",
    seed: int = 0,
    profile: Profile = "method",
    overrides: dict[str, Any] | None = None,
) -> RunConfig:
    spec = get_spec(env_key)
    components = resolve_variant(variant)
    p = PROFILES[profile]
    d = spec.defaults
    layer_norm = Component.LAYER_NORM in components
    net = partial(NetworkConfig, hidden_sizes=p["hidden_sizes"], layer_norm=layer_norm)
    cfg = RunConfig(
        env_key=env_key,
        variant=variant,
        sac=SACConfig(
            gamma=p.get("gamma", 0.99),
            actor_lr=p["lr"],
            critic_lr=p["lr"],
            alpha_lr=p["lr"],
            actor_net=net(),
            critic_net=net(),
            reward_shift=d.get("reward_shift", 0.0),
        ),
        train=TrainConfig(
            total_steps=d["total_steps"],
            warmup_steps=d["warmup_steps"],
            batch_size=p["batch_size"],
            eval_every=d["eval_every"],
            eval_episodes=d["eval_episodes"],
            seed=seed,
        ),
        method=MethodConfig(
            components=components,
            offline_batch_size=p["batch_size"],
            offline_episodes=d["offline_episodes"],
            reset_interval=d["reset_interval"],
            offline_steps=d["offline_steps"],
            max_steps_per_phase=d.get("max_steps_per_phase"),
        ),
    )
    if overrides:
        apply_overrides(cfg, overrides)
        if "method.offline_batch_size" not in overrides:
            # Amostragem simétrica (C4): o batch offline acompanha o online, a menos que seja
            # sobrescrito explicitamente. Sem isso, `train.batch_size=512` gerava 512/256.
            cfg.method.offline_batch_size = cfg.train.batch_size
    return cfg


def build_hooks(cfg: RunConfig, spec: EnvSpec) -> list[TrainingHook]:
    """Ordem fixa: o currículo define a fase antes de o dataset da fase ser carregado,
    e o OfflineDataHook precisa receber on_reset antes do burst do HardResetHook."""
    m = cfg.method
    hooks: list[TrainingHook] = []
    if m.has(Component.CURRICULUM) and spec.curriculum is not None:
        hooks.append(
            CurriculumHook(
                spec.curriculum, m.curriculum_threshold, m.curriculum_window, m.max_steps_per_phase
            )
        )
    if m.has(Component.OFFLINE_DATA):
        provider = partial(load_or_collect, spec, n_episodes=m.offline_episodes)
        hooks.append(
            OfflineDataHook(
                dataset_provider=lambda phase: provider(phase),
                offline_batch_size=m.offline_batch_size or cfg.train.batch_size,
                drop_after_first_reset=m.drop_offline_after_first_reset,
            )
        )
    if m.has(Component.RESETS):
        hooks.append(
            HardResetHook(
                interval=m.reset_interval,
                offline_steps=m.offline_steps if m.has(Component.RESET_OFFLINE_STEPS) else 0,
                reset_temperature=m.reset_temperature,
                notify_before_burst=m.drop_before_burst,
            )
        )
    return hooks
