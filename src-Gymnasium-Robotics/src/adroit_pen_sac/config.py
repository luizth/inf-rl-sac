from __future__ import annotations

from typing import Any, Literal

from saclab.config import Component, MethodConfig, NetworkConfig, RunConfig, SACConfig, TrainConfig

Variant = Literal["sac", "modified", "modified_no_layer_norm"]
VARIANTS: tuple[Variant, ...] = ("sac", "modified", "modified_no_layer_norm")
DEFAULT_VARIANTS: tuple[Variant, ...] = ("sac", "modified")
DEFAULT_TOTAL_STEPS = 100_000
HIDDEN_SIZES = (256, 256, 256, 256)
LEARNING_RATE = 5e-4
BATCH_SIZE = 512
WARMUP_STEPS = 25_000
RESET_INTERVAL = 100_000
OFFLINE_BURST_STEPS = 6_400


def make_run_config(
    variant: Variant,
    seed: int = 0,
    total_steps: int = DEFAULT_TOTAL_STEPS,
    overrides: dict[str, Any] | None = None,
) -> RunConfig:
    if variant not in VARIANTS:
        raise ValueError(f"variante desconhecida: {variant}")
    if total_steps <= 0:
        raise ValueError("total_steps precisa ser positivo")

    modified_components = frozenset(
        {
            Component.OFFLINE_DATA,
            Component.RESETS,
            Component.RESET_OFFLINE_STEPS,
        }
    )
    components_by_variant = {
        "sac": frozenset(),
        "modified": modified_components | {Component.LAYER_NORM},
        "modified_no_layer_norm": modified_components,
    }
    components = components_by_variant[variant]
    network = NetworkConfig(
        hidden_sizes=HIDDEN_SIZES,
        layer_norm=Component.LAYER_NORM in components,
    )
    cfg = RunConfig(
        env_key="adroit_pen",
        variant=variant,
        sac=SACConfig(
            gamma=0.997,
            tau=0.005,
            actor_lr=LEARNING_RATE,
            critic_lr=LEARNING_RATE,
            alpha_lr=LEARNING_RATE,
            init_alpha=1.0,
            autotune_alpha=True,
            actor_net=network,
            critic_net=NetworkConfig(
                hidden_sizes=HIDDEN_SIZES,
                layer_norm=Component.LAYER_NORM in components,
            ),
        ),
        train=TrainConfig(
            total_steps=total_steps,
            warmup_steps=min(WARMUP_STEPS, total_steps),
            batch_size=BATCH_SIZE,
            replay_ratio=1,
            buffer_size=1_000_000,
            eval_every=min(5_000, total_steps),
            eval_episodes=10,
            seed=seed,
            device="cpu",
            checkpoint_every=25_000,
        ),
        method=MethodConfig(
            components=components,
            offline_batch_size=BATCH_SIZE,
            offline_episodes=0,
            reset_interval=RESET_INTERVAL,
            offline_steps=OFFLINE_BURST_STEPS,
        ),
    )
    if overrides:
        from saclab.config import apply_overrides

        apply_overrides(cfg, overrides)
    return cfg
