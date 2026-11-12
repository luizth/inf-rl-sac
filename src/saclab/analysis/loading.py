from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def column(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.array([float(r[key]) if r[key] not in ("", "None") else np.nan for r in rows])


@dataclass
class RunGroup:
    """Uma variante: curvas de avaliação de todas as sementes numa grade comum de passos."""

    variant: str
    steps: np.ndarray
    values: np.ndarray
    seeds: list[int]
    events: list[list[dict[str, str]]] = field(default_factory=list)
    run_dirs: list[Path] = field(default_factory=list)

    @property
    def mean(self) -> np.ndarray:
        return np.nanmean(self.values, axis=0)

    @property
    def std(self) -> np.ndarray:
        return np.nanstd(self.values, axis=0)


def load_run(run_dir: Path, metric: str = "return_mean") -> tuple[np.ndarray, np.ndarray]:
    rows = read_csv(run_dir / "eval.csv")
    return column(rows, "env_step"), column(rows, metric)


def load_group(
    variant_dir: Path, metric: str = "return_mean", only_done: bool = True
) -> RunGroup | None:
    run_dirs = sorted(
        d
        for d in variant_dir.glob("seed_*")
        if d.is_dir() and (not only_done or (d / "done").exists())
    )
    if not run_dirs:
        return None
    curves = [load_run(d, metric) for d in run_dirs]
    grid = max((s for s, _ in curves), key=len)
    # Sementes podem ter grades ligeiramente diferentes (avaliação final extra): interpolar na maior.
    values = np.stack([np.interp(grid, s, v) for s, v in curves])
    return RunGroup(
        variant=variant_dir.name,
        steps=grid,
        values=values,
        seeds=[int(d.name.split("_")[1]) for d in run_dirs],
        events=[read_csv(d / "events.csv") for d in run_dirs],
        run_dirs=run_dirs,
    )


def load_experiment(
    path: str | Path,
    metric: str = "return_mean",
    variants: list[str] | None = None,
    only_done: bool = True,
) -> dict[str, RunGroup]:
    path = Path(path)
    meta = path / "experiment.json"
    order = json.loads(meta.read_text())["variants"] if meta.exists() else []
    found = sorted(d.name for d in path.iterdir() if d.is_dir() and d.name != "figures")
    names = variants or order + [n for n in found if n not in order]
    groups = {}
    for name in names:
        group = load_group(path / name, metric, only_done)
        if group is not None:
            groups[name] = group
    return groups
