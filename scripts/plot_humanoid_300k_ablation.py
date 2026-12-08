"""SAC, SAC+full, as ablações (ii) no_resets e (v) no_offline_steps, o SAC só com resets
(sac+resets+reset_offline_steps) e o SAC + LayerNorm (sac+layer_norm) no Humanoid, 300k passos.

    uv run python scripts/plot_humanoid_300k_ablation.py [--runs runs/ablation_humanoid_tab3_300k]

SAC e SAC+full vêm dos CSVs por semente em docs/figures/*_humanoid_tab3_300k/ (as execuções
brutas não estão no repo). Cada ablação vem das execuções em --runs, incluindo as que ainda não
terminaram (resultado preliminar), e nesse caso o eval_por_semente_<variante>.csv é refeito; sem
execuções em --runs, vem desse CSV, já gravado pelo script ou pelo `fila_treinos.py juntar`.
Gera docs/figures/ablation_humanoid_tab3_300k/curves.png e imprime a tabela do resumo.md.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
OUT = FIG / "ablation_humanoid_tab3_300k"
RESETS = (125_000, 225_000)  # 25k de warmup + 100k/200k passos de gradiente
FINAL_FROM = 270_000  # escore final = média das avaliações nos últimos 10% (270k–300k)

INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
VARIANTS = {  # ordem fixa: cor segue a variante
    "sac": ("SAC (vi)", "#52514e"),
    "full": ("SAC+full (i)", "#2a78d6"),
    "no_resets": ("sem resets (ii)", "#eb6834"),
    "no_offline_steps": ("sem passos offline (v)", "#1baf7a"),
    "sac+resets+reset_offline_steps": ("só resets (SAC + resets)", "#c42b8a"),
    "sac+layer_norm": ("SAC + LayerNorm", "#c79512"),
}
ABLATIONS = ("no_resets", "no_offline_steps", "sac+resets+reset_offline_steps", "sac+layer_norm")


def wide_csv(variant: str) -> Path:
    """Mesmo nome que o `fila_treinos.py juntar` usa: '+' vira '_mais_'."""
    return OUT / f"eval_por_semente_{variant.replace('+', '_mais_')}.csv"


def read_wide(path: Path) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    steps = np.array([float(r["env_step"]) for r in rows])
    seeds = [k for k in rows[0] if k.startswith("seed_")]
    return steps, {int(k[5:]): np.array([float(r[k]) for r in rows]) for k in seeds}


def read_runs(variant_dir: Path) -> tuple[np.ndarray, dict[int, np.ndarray], dict[int, bool]]:
    curves, done = {}, {}
    for d in sorted(variant_dir.glob("seed_*")):
        path = d / "eval.csv"
        if not path.exists():
            continue
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        seed = int(d.name[5:])
        curves[seed] = (
            np.array([float(r["env_step"]) for r in rows]),
            np.array([float(r["return_mean"]) for r in rows]),
        )
        done[seed] = (d / "done").exists()
    if not curves:
        return np.array([]), {}, {}
    # Grade comum de 5k em 5k até onde a semente mais atrasada chegou.
    last = min(s[-1] for s, _ in curves.values())
    grid = np.arange(0, last + 1, 5_000, dtype=float)
    return grid, {k: np.interp(grid, s, v) for k, (s, v) in curves.items()}, done


def write_wide(path: Path, steps: np.ndarray, curves: dict[int, np.ndarray]) -> None:
    seeds = sorted(curves)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["env_step", *[f"seed_{s}" for s in seeds]])
        for i, step in enumerate(steps):
            w.writerow([int(step), *[f"{curves[s][i]:.2f}" for s in seeds]])


def final_score(steps: np.ndarray, values: np.ndarray) -> float:
    return float(values[steps >= FINAL_FROM].mean()) if steps[-1] >= FINAL_FROM else float("nan")


def value_at(steps: np.ndarray, values: np.ndarray, step: int) -> float:
    return float(values[steps == step][0]) if step in steps else float("nan")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=str(ROOT / "runs" / "ablation_humanoid_tab3_300k"))
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    data: dict[str, tuple[np.ndarray, dict[int, np.ndarray]]] = {}
    status: dict[str, str] = {}
    for v in ("sac", "full"):
        data[v] = read_wide(FIG / f"{v}_humanoid_tab3_300k" / "eval_por_semente.csv")
        status[v] = "concluído"
    for v in ABLATIONS:
        steps, curves, done = read_runs(Path(args.runs) / v)
        if curves:
            write_wide(wide_csv(v), steps, curves)
            finished = all(done.values())
        elif wide_csv(v).exists():
            steps, curves = read_wide(wide_csv(v))
            finished = steps[-1] >= 300_000
        else:
            continue
        data[v] = (steps, curves)
        status[v] = "concluído" if finished else f"em andamento ({int(steps[-1]) // 1000}k)"

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_MUTED,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
        }
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=200)
    for x in RESETS:
        ax.axvline(x, color="#9a9992", ls=":", lw=1, zorder=1)
        ax.text(
            x,
            1.0,
            " reset",
            transform=ax.get_xaxis_transform(),
            color=INK_MUTED,
            fontsize=8,
            va="top",
        )
    ends = []
    for v, (label, color) in VARIANTS.items():
        if v not in data:
            continue
        steps, curves = data[v]
        vals = np.stack(list(curves.values()))
        mean, std = vals.mean(0), vals.std(0)
        ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.15, lw=0, zorder=2)
        ax.plot(steps, mean, color=color, lw=2, zorder=3, label=f"{label}, n={len(curves)}")
        ends.append([steps[-1], mean[-1], label, color])
    # Rótulos diretos no fim das linhas, afastados para não colidir.
    ends.sort(key=lambda e: e[1])
    gap = 0.045 * (ax.get_ylim()[1] - ax.get_ylim()[0])
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + gap)
    for x, y, label, _color in ends:
        ax.annotate(
            label.split(" (")[0],
            (x, y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=8,
        )
    ax.set_xlim(0, 300_000)
    ax.set_xticks(range(0, 300_001, 50_000), [f"{k}k" for k in range(0, 301, 50)])
    ax.set_xlabel("passos de ambiente")
    ax.set_ylabel("retorno de avaliação")
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.set_title(
        "Humanoid-v5, perfil table3: média ± dp entre sementes", color=INK, fontsize=11, loc="left"
    )
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", bbox_inches="tight")

    lines = [
        "| Variante | n | Status | 100k | 200k | 300k | Escore final (270k–300k) |",
        "|---|---|---|---|---|---|---|",
    ]
    for v, (label, _) in VARIANTS.items():
        if v not in data:
            continue
        steps, curves = data[v]
        columns = [
            [value_at(steps, c, step) for c in curves.values()]
            for step in (100_000, 200_000, 300_000)
        ] + [[final_score(steps, c) for c in curves.values()]]
        cells = []
        for col in columns:
            xs = np.array(col)
            cells.append("–" if np.isnan(xs).any() else f"{xs.mean():.0f} ± {xs.std():.0f}")
        lines.append(f"| {label} | {len(curves)} | {status[v]} | " + " | ".join(cells) + " |")
    # resumo.md tem notas escritas à mão abaixo da tabela: a tabela só é impressa, para colar lá.
    print("\n".join(lines))
    print(OUT / "curves.png")


if __name__ == "__main__":
    main()
