from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from saclab.analysis.loading import RunGroup, column, read_csv
from saclab.analysis.metrics import bootstrap_ci, final_scores, iqm

# Paleta categórica validada para daltonismo, em ordem fixa. A cor segue a variante (não a
# posição no gráfico), então a mesma variante tem a mesma cor em todas as figuras.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BASELINE_GRAY = "#52514e"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

VARIANT_COLORS = {
    "full": SERIES[0],
    "no_resets": SERIES[1],
    "no_offline": SERIES[2],
    "no_curriculum": SERIES[3],
    "no_offline_steps": SERIES[4],
    "no_layernorm": SERIES[6],
    "sac": BASELINE_GRAY,
}

VARIANT_LABELS = {
    "full": "(i) método completo",
    "no_resets": "(ii) sem RR alto e resets",
    "no_offline": "(iii) sem dados offline",
    "no_curriculum": "(iv) sem currículo",
    "no_offline_steps": "(v) sem passos offline no reset",
    "sac": "(vi) SAC",
    "no_layernorm": "sem LayerNorm",
    "sb3_sac": "SAC (Stable-Baselines3)",
    "torchrl_sac": "SAC (TorchRL)",
}

EVENT_STYLE = {"reset": ("#9a9992", ":"), "phase_change": ("#c3c2b7", "--")}


def color_for(variant: str, order: list[str]) -> str:
    """Cor fixa para as variantes do paper; as demais recebem, em ordem, as cores livres da figura."""
    if variant in VARIANT_COLORS:
        return VARIANT_COLORS[variant]
    used = {VARIANT_COLORS[v] for v in order if v in VARIANT_COLORS}
    free = [c for c in SERIES if c not in used]
    extra = [v for v in order if v not in VARIANT_COLORS]
    return free[extra.index(variant) % len(free)]


def label_for(variant: str) -> str:
    return VARIANT_LABELS.get(variant, variant)


def style_axes(ax: Axes, xlabel: str = "", ylabel: str = "", title: str = "") -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    ax.set_xlabel(xlabel, color=INK_MUTED, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_MUTED, fontsize=10)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left")


def _steps_formatter(ax: Axes) -> None:
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1000:g}k"))


def plot_learning_curves(
    groups: Mapping[str, RunGroup],
    ax: Axes | None = None,
    title: str = "",
    reference: float | None = None,
    reference_label: str = "π_o (política comportamental)",
    threshold: float | None = None,
    show_events: str | None = "full",
    ylabel: str = "retorno de avaliação",
    color_order: list[str] | None = None,
) -> Axes:
    """Média ± desvio padrão entre sementes. Marca resets e trocas de fase de uma variante.

    `color_order` é a lista completa de variantes do experimento: um subconjunto plotado
    mantém as cores que as variantes têm na figura completa.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    order = color_order or list(groups)
    for name, g in groups.items():
        c = color_for(name, order)
        lw = 2.4 if name in ("full", "sac") else 1.8
        ax.plot(
            g.steps, g.mean, color=c, linewidth=lw, label=f"{label_for(name)} (n={len(g.seeds)})"
        )
        ax.fill_between(g.steps, g.mean - g.std, g.mean + g.std, color=c, alpha=0.12, linewidth=0)
    if reference is not None:
        ax.axhline(reference, color=INK_MUTED, linestyle="--", linewidth=1.2, label=reference_label)
    if threshold is not None:
        ax.axhline(threshold, color=GRID, linestyle="-", linewidth=1.5, zorder=0)
    if show_events and show_events in groups and groups[show_events].events:
        for row in groups[show_events].events[0]:
            if row["event"] in EVENT_STYLE:
                color, ls = EVENT_STYLE[row["event"]]
                ax.axvline(float(row["env_step"]), color=color, linestyle=ls, linewidth=1, zorder=0)
    style_axes(ax, "passos de ambiente", ylabel, title)
    _steps_formatter(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    return ax


def plot_final_iqm(
    groups: Mapping[str, RunGroup],
    ax: Axes | None = None,
    last_frac: float = 0.1,
    title: str = "Desempenho final (IQM, IC 95%)",
) -> Axes:
    """Barras horizontais de IQM entre sementes com IC bootstrap: o painel direito da Fig. 3."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 0.5 + 0.45 * len(groups)))
    order = list(groups)
    names = list(reversed(order))
    for i, name in enumerate(names):
        scores = final_scores(groups[name], last_frac)
        center = iqm(scores)
        lo, hi = bootstrap_ci(scores)
        c = color_for(name, order)
        ax.barh(i, center, color=c, height=0.6)
        ax.errorbar(
            center, i, xerr=[[center - lo], [hi - center]], color=INK, capsize=3, linewidth=1
        )
        ax.text(hi, i, f"  {center:.0f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(names)), [label_for(n) for n in names], fontsize=9, color=INK)
    style_axes(ax, f"retorno (últimos {int(last_frac * 100)}% do treino)", "", title)
    ax.grid(axis="y", visible=False)
    return ax


def plot_ablation_panels(
    groups: Mapping[str, RunGroup],
    reference: float | None = None,
    full: str = "full",
    baseline: str = "sac",
    ncols: int = 3,
) -> Figure:
    """Pequenos múltiplos: cada ablação contra o método completo e o SAC, na mesma escala."""
    others = [n for n in groups if n not in (full, baseline)]
    nrows = int(np.ceil(len(others) / ncols)) or 1
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), sharey=True, squeeze=False
    )
    for ax, name in zip(axes.flat, others, strict=False):
        subset = {k: groups[k] for k in (full, name, baseline) if k in groups}
        plot_learning_curves(
            subset,
            ax=ax,
            title=label_for(name),
            reference=reference,
            show_events=name,
            color_order=list(groups),
        )
        ax.get_legend().remove()
    for ax in list(axes.flat)[len(others) :]:
        ax.set_visible(False)
    # Legenda comum só com as referências; cada painel nomeia sua variante no título.
    common = (label_for(full), label_for(baseline), "π_o")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    keep = [(h, lab) for h, lab in zip(handles, labels, strict=True) if lab.startswith(common)]
    fig.legend(
        [h for h, _ in keep],
        [lab for _, lab in keep],
        frameon=False,
        loc="upper center",
        ncol=len(keep),
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def plot_diagnostics(run_dir: str | Path) -> Figure:
    """Perdas, α, entropia e Q médio de uma execução: onde olhar quando algo diverge."""
    rows = read_csv(Path(run_dir) / "updates.csv")
    events = read_csv(Path(run_dir) / "events.csv")
    online = [r for r in rows if r["kind"] == "online"]
    x = column(online, "env_step")
    panels = [
        ("critic_loss", "perda do crítico"),
        ("actor_loss", "perda do ator"),
        ("q_mean", "Q médio"),
        ("alpha", "temperatura α"),
        ("entropy", "entropia da política"),
        ("target_mean", "alvo TD médio"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6))
    for ax, (key, title) in zip(axes.flat, panels, strict=True):
        ax.plot(x, column(online, key), color=SERIES[0], linewidth=1.5)
        for row in events:
            if row["event"] in EVENT_STYLE:
                color, ls = EVENT_STYLE[row["event"]]
                ax.axvline(float(row["env_step"]), color=color, linestyle=ls, linewidth=1)
        style_axes(ax, "passos de ambiente", "", title)
        _steps_formatter(ax)
    axes.flat[0].set_yscale("log")
    fig.tight_layout()
    return fig


def save(fig_or_ax, path: str | Path, dpi: int = 150) -> Path:
    fig = fig_or_ax.figure if isinstance(fig_or_ax, Axes) else fig_or_ax
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return path
