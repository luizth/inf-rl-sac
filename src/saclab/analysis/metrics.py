"""Métricas de agregação entre sementes e de eficiência amostral."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from saclab.analysis.loading import RunGroup


def iqm(x: np.ndarray) -> float:
    """Interquartile mean: média dos 50% centrais. Robusta a sementes outliers (Agarwal et al. 2021)."""
    x = np.sort(np.asarray(x, dtype=float).ravel())
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def bootstrap_ci(
    x: np.ndarray,
    stat: Callable[[np.ndarray], float] = iqm,
    n: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    samples = [stat(rng.choice(x, size=len(x), replace=True)) for _ in range(n)]
    return float(np.quantile(samples, alpha / 2)), float(np.quantile(samples, 1 - alpha / 2))


def final_scores(group: RunGroup, last_frac: float = 0.1) -> np.ndarray:
    """Por semente: média das avaliações nos últimos `last_frac` do orçamento."""
    cutoff = group.steps[-1] * (1 - last_frac)
    mask = group.steps >= cutoff
    return group.values[:, mask].mean(axis=1)


def auc(steps: np.ndarray, curve: np.ndarray) -> float:
    """Área sob a curva dividida pelo orçamento: o retorno médio ao longo do treino."""
    return float(np.trapezoid(curve, steps) / (steps[-1] - steps[0]))


def steps_to_threshold(steps: np.ndarray, curve: np.ndarray, threshold: float) -> float:
    """Primeiro passo em que a curva atinge o limiar; nan se nunca atinge."""
    hit = np.nonzero(curve >= threshold)[0]
    return float(steps[hit[0]]) if len(hit) else float("nan")


def speedup(baseline: RunGroup, method: RunGroup, last_frac: float = 0.1) -> float:
    """1 - passos(método)/passos(baseline) para atingir o desempenho final do baseline.

    É a métrica por trás de "trains agents 50% faster" no paper. nan se o método não atinge.
    """
    target = iqm(final_scores(baseline, last_frac))
    t_base = steps_to_threshold(baseline.steps, baseline.mean, target)
    t_method = steps_to_threshold(method.steps, method.mean, target)
    if np.isnan(t_method) or np.isnan(t_base) or t_base == 0:
        return float("nan")
    return 1.0 - t_method / t_base
