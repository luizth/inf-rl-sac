from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from saclab.method.components import PAPER_VARIANTS

PAPER_ABLATION = tuple(PAPER_VARIANTS) + ("no_layernorm",)


@dataclass(frozen=True)
class RunSpec:
    experiment: str
    env_key: str
    variant: str
    seed: int
    profile: str = "method"
    overrides: dict[str, Any] = field(default_factory=dict, hash=False)

    def out_dir(self, root: str | Path = "runs") -> Path:
        return Path(root) / self.experiment / self.variant / f"seed_{self.seed}"


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    env_key: str
    variants: tuple[str, ...]
    seeds: tuple[int, ...] = (0, 1, 2)
    profile: str = "method"
    overrides: dict[str, Any] = field(default_factory=dict, hash=False)

    def expand(self) -> list[RunSpec]:
        # Sementes no laço externo: com execução parcial, todas as variantes têm a mesma cobertura.
        return [
            RunSpec(self.name, self.env_key, v, s, self.profile, dict(self.overrides))
            for s in self.seeds
            for v in self.variants
        ]
