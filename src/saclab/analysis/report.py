from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from saclab.analysis.loading import RunGroup
from saclab.analysis.metrics import (
    auc,
    bootstrap_ci,
    final_scores,
    iqm,
    speedup,
    steps_to_threshold,
)
from saclab.analysis.plots import label_for


def summary_table(
    groups: Mapping[str, RunGroup],
    threshold: float,
    baseline: str = "sac",
    last_frac: float = 0.1,
) -> str:
    """Tabela Markdown: desempenho final, AUC, passos até o limiar e speedup vs. baseline."""
    header = (
        "| Variante | n | Final IQM [IC 95%] | Média ± dp | AUC | Passos até "
        f"{threshold:g} | Speedup vs {baseline} |\n|---|---|---|---|---|---|---|"
    )
    lines = [header]
    base = groups.get(baseline)
    for name, g in groups.items():
        scores = final_scores(g, last_frac)
        lo, hi = bootstrap_ci(scores)
        t = steps_to_threshold(g.steps, g.mean, threshold)
        sp = speedup(base, g, last_frac) if base is not None and name != baseline else float("nan")
        lines.append(
            f"| {label_for(name)} | {len(g.seeds)} | {iqm(scores):.1f} [{lo:.1f}, {hi:.1f}] | "
            f"{scores.mean():.1f} ± {scores.std():.1f} | {auc(g.steps, g.mean):.1f} | "
            f"{'—' if np.isnan(t) else f'{t / 1000:.0f}k'} | "
            f"{'—' if np.isnan(sp) else f'{sp:+.0%}'} |"
        )
    return "\n".join(lines)
