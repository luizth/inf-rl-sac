from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from enum import StrEnum
from typing import Any


class Component(StrEnum):
    LAYER_NORM = "layer_norm"
    OFFLINE_DATA = "offline_data"
    RESETS = "resets"
    RESET_OFFLINE_STEPS = "reset_offline_steps"
    CURRICULUM = "curriculum"


@dataclass
class NetworkConfig:
    hidden_sizes: tuple[int, ...] = (256, 256)
    layer_norm: bool = False


@dataclass
class SACConfig:
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    init_alpha: float = 1.0
    autotune_alpha: bool = True
    target_entropy: float | None = None
    log_std_bounds: tuple[float, float] = (-5.0, 2.0)
    # Deslocamento da recompensa no alvo TD (r + c), aplicado igualmente a transições online e
    # offline; retornos registrados e avaliação usam a recompensa original. AntMaze: c = -1.
    reward_shift: float = 0.0
    actor_net: NetworkConfig = field(default_factory=NetworkConfig)
    critic_net: NetworkConfig = field(default_factory=NetworkConfig)


@dataclass
class TrainConfig:
    total_steps: int = 20_000
    warmup_steps: int = 1_000
    batch_size: int = 256
    replay_ratio: int = 1
    buffer_size: int = 1_000_000
    eval_every: int = 2_000
    eval_episodes: int = 10
    log_updates_every: int = 500
    seed: int = 0
    device: str = "cpu"
    save_artifacts: bool = False
    # Checkpoint a cada N passos de ambiente (0 = desligado), no fim do episódio seguinte.
    checkpoint_every: int = 0


@dataclass
class MethodConfig:
    components: frozenset[Component] = frozenset()
    offline_batch_size: int | None = None
    offline_episodes: int = 100
    drop_offline_after_first_reset: bool = True
    drop_before_burst: bool = True
    reset_interval: int = 5_000
    offline_steps: int = 2_000
    reset_temperature: bool = False
    curriculum_threshold: float = 0.7
    curriculum_window: int = 20
    max_steps_per_phase: int | None = None

    def has(self, component: Component) -> bool:
        return component in self.components


@dataclass
class RunConfig:
    env_key: str
    variant: str
    sac: SACConfig = field(default_factory=SACConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    method: MethodConfig = field(default_factory=MethodConfig)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["method"]["components"] = sorted(c.value for c in self.method.components)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunConfig:
        sac = dict(d["sac"])
        sac["actor_net"] = _build(NetworkConfig, sac["actor_net"])
        sac["critic_net"] = _build(NetworkConfig, sac["critic_net"])
        sac["log_std_bounds"] = tuple(sac["log_std_bounds"])
        method = dict(d["method"])
        method["components"] = frozenset(Component(c) for c in method["components"])
        return cls(
            env_key=d["env_key"],
            variant=d["variant"],
            sac=_build(SACConfig, sac),
            train=_build(TrainConfig, d["train"]),
            method=_build(MethodConfig, method),
        )


def _build(cls, values: dict[str, Any]):
    names = {f.name for f in fields(cls)}
    kwargs = {k: v for k, v in values.items() if k in names}
    if "hidden_sizes" in kwargs:
        kwargs["hidden_sizes"] = tuple(kwargs["hidden_sizes"])
    return cls(**kwargs)


def apply_overrides(cfg: Any, overrides: dict[str, Any]) -> None:
    """Aplica overrides no formato {"train.batch_size": 512, "sac.actor_net.hidden_sizes": (64,)}."""
    for dotted, value in overrides.items():
        *path, leaf = dotted.split(".")
        target = cfg
        for name in path:
            target = getattr(target, name)
        if not (is_dataclass(target) and hasattr(target, leaf)):
            raise KeyError(f"override desconhecido: {dotted}")
        setattr(target, leaf, value)
