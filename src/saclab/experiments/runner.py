from __future__ import annotations

import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from saclab.experiments.spec import ExperimentSpec, RunSpec


def run_one(spec: RunSpec, root: str | Path = "runs", verbose: bool = False) -> Path:
    import torch

    from saclab.method.presets import make_run_config
    from saclab.training.factory import build_trainer

    # Redes pequenas não escalam com threads; o paralelismo vem dos processos (ADR-16).
    torch.set_num_threads(1)
    out = spec.out_dir(root)
    if (out / "done").exists():
        return out
    cfg = make_run_config(spec.env_key, spec.variant, spec.seed, spec.profile, spec.overrides)
    build_trainer(cfg, out_dir=out, verbose=verbose).train()
    return out


def _run_safely(spec: RunSpec, root: str) -> tuple[RunSpec, str | None, float]:
    start = time.perf_counter()
    try:
        run_one(spec, root)
        return spec, None, time.perf_counter() - start
    except Exception:
        return spec, traceback.format_exc(), time.perf_counter() - start


def run_experiment(
    spec: ExperimentSpec,
    workers: int | None = None,
    root: str | Path = "runs",
) -> list[Path]:
    runs = spec.expand()
    root = str(root)
    exp_dir = Path(root) / spec.name
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "experiment.json").write_text(
        json.dumps(
            {
                "name": spec.name,
                "env_key": spec.env_key,
                "variants": list(spec.variants),
                "seeds": list(spec.seeds),
                "profile": spec.profile,
                "overrides": spec.overrides,
            },
            indent=2,
            default=str,
        )
    )
    pending = [r for r in runs if not (r.out_dir(root) / "done").exists()]
    print(f"[{spec.name}] {len(runs)} execuções, {len(runs) - len(pending)} já concluídas")
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_safely, r, root) for r in pending]
        for i, fut in enumerate(as_completed(futures), 1):
            run, err, secs = fut.result()
            status = "ok" if err is None else "FALHOU"
            print(
                f"[{spec.name}] {i}/{len(pending)} {run.variant} seed={run.seed} {status} ({secs:.0f}s)"
            )
            if err is not None:
                failures.append((run, err))
                print(err)
    if failures:
        raise RuntimeError(f"{len(failures)} execuções falharam")
    return [r.out_dir(root) for r in runs]
