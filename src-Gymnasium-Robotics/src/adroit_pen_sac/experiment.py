from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from adroit_pen_sac.config import DEFAULT_VARIANTS, VARIANTS, Variant, make_run_config
from adroit_pen_sac.env import ACTION_DIM, ENV_ID, MAX_EPISODE_STEPS, OBSERVATION_DIM
from adroit_pen_sac.report import generate_report
from adroit_pen_sac.trainer import build_trainer, load_offline_buffer

DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_TOTAL_STEPS = 300_000
DEFAULT_NAME = "adroit_pen_300k_3seeds"
DEFAULT_DATASET_ID = "D4RL/pen/cloned-v2"
DEFAULT_OFFLINE_DATASET = Path("datasets/adroit_pen_cloned.npz")
DEFAULT_DATASET_METADATA = Path("datasets/minari/D4RL/pen/cloned-v2/data/metadata.json")
EVALUATION_EVERY = 5_000
EVALUATION_EPISODES = 10
DEFAULT_WORKERS = 3


def _atomic_json(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, sort_keys=True))
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_dataset_metadata(
    path: Path, dataset_id: str, transition_count: int
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"metadados Minari não encontrados: {path}")
    metadata = json.loads(path.read_text())
    if metadata.get("dataset_id") != dataset_id:
        raise ValueError(
            f"dataset_id dos metadados ({metadata.get('dataset_id')!r}) "
            f"não corresponde a {dataset_id!r}"
        )
    env_spec = json.loads(metadata["env_spec"])
    if env_spec.get("id") != ENV_ID:
        raise ValueError(f"dataset usa {env_spec.get('id')!r}, esperado {ENV_ID!r}")
    if env_spec.get("max_episode_steps") != MAX_EPISODE_STEPS:
        raise ValueError("limite de episódio do dataset diverge do ambiente instalado")
    if env_spec.get("kwargs", {}).get("reward_type") != "dense":
        raise ValueError("o experimento exige as demonstrações com recompensa densa")
    if metadata.get("total_steps") != transition_count:
        raise ValueError(
            f"metadados indicam {metadata.get('total_steps')} transições, "
            f"mas o buffer contém {transition_count}"
        )
    action_space = json.loads(metadata["action_space"])
    observation_space = json.loads(metadata["observation_space"])
    if action_space.get("shape") != [ACTION_DIM]:
        raise ValueError("dimensão de ação nos metadados Minari é incompatível")
    if observation_space.get("shape") != [OBSERVATION_DIM]:
        raise ValueError("dimensão de observação nos metadados Minari é incompatível")
    return metadata


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _check_run_config(run_dir: Path, expected: dict[str, Any]) -> bool:
    config_path = run_dir / "config.json"
    done_path = run_dir / "done"
    if not config_path.exists():
        if done_path.exists() or (run_dir / "checkpoint.pt").exists():
            raise RuntimeError(f"execução sem config.json consistente: {run_dir}")
        return False
    actual = json.loads(config_path.read_text())
    if actual != expected:
        raise RuntimeError(f"configuração diferente da execução existente: {run_dir}")
    return done_path.exists()


def _manifest_needs_update(path: Path, expected: dict[str, Any]) -> bool:
    if not path.exists():
        return True

    existing = json.loads(path.read_text())
    existing_variants = set(existing.get("variants", []))
    requested_variants = set(expected["variants"])
    existing_common = {key: value for key, value in existing.items() if key != "variants"}
    expected_common = {key: value for key, value in expected.items() if key != "variants"}
    if existing_common != expected_common or not existing_variants.issubset(requested_variants):
        raise RuntimeError(f"experimento existente tem configuração diferente: {path.parent}")
    return existing != expected


def _run_one(
    variant: str,
    seed: int,
    total_steps: int,
    dataset_path: str,
    dataset_hash: str,
    run_dir_string: str,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    run_dir = Path(run_dir_string)
    cfg = make_run_config(variant, seed=seed, total_steps=total_steps)
    expected_config = json.loads(json.dumps(cfg.to_dict()))
    if _check_run_config(run_dir, expected_config):
        return {
            "run_key": f"{variant}/seed_{seed}",
            "skipped": True,
            "summary": json.loads((run_dir / "done").read_text()),
        }

    checkpoint = run_dir / "checkpoint.pt"
    status = "retomando" if checkpoint.exists() else "iniciando"
    print(f"[run] {status} {variant}/seed_{seed}", flush=True)
    offline_buffer = None
    if variant in ("modified", "modified_no_layer_norm"):
        path = Path(dataset_path)
        if _sha256(path) != dataset_hash:
            raise RuntimeError(f"dataset offline mudou durante o experimento: {path}")
        offline_buffer = load_offline_buffer(path)
    started = perf_counter()
    summary = build_trainer(
        cfg,
        out_dir=run_dir,
        verbose=True,
        offline_buffer=offline_buffer,
    ).train()
    duration = perf_counter() - started
    result = summary.__dict__
    print(
        f"[run] concluída {variant}/seed_{seed}: steps={summary.env_steps:,} "
        f"return={summary.final_eval['return_mean']:.2f} "
        f"success={summary.final_eval['success_rate']:.1%} "
        f"elapsed={duration / 3600:.2f}h",
        flush=True,
    )
    return {"run_key": f"{variant}/seed_{seed}", "skipped": False, "summary": result}


def run_comparison(
    name: str,
    total_steps: int,
    seeds: tuple[int, ...],
    offline_dataset: str | Path,
    dataset_metadata: str | Path,
    dataset_id: str = DEFAULT_DATASET_ID,
    out_dir: str | Path = "runs/adroit_pen_300k_3seeds",
    report_dir: str | Path = "reports/adroit_pen_300k_3seeds",
    workers: int = DEFAULT_WORKERS,
    variants: tuple[Variant, ...] = DEFAULT_VARIANTS,
) -> Path:
    if total_steps <= 0:
        raise ValueError("total_steps precisa ser positivo")
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("a comparação exige pelo menos duas sementes distintas")
    if (
        not variants
        or len(set(variants)) != len(variants)
        or any(variant not in VARIANTS for variant in variants)
    ):
        raise ValueError(f"variantes inválidas; escolha entre {', '.join(VARIANTS)}")
    if not 1 <= workers <= 3:
        raise ValueError("workers precisa estar entre 1 e 3")

    dataset_path = Path(offline_dataset)
    metadata_path = Path(dataset_metadata)
    offline_buffer = load_offline_buffer(dataset_path)
    metadata = _validate_dataset_metadata(metadata_path, dataset_id, len(offline_buffer))
    dataset_hash = _sha256(dataset_path)
    transition_count = len(offline_buffer)
    del offline_buffer
    torch.set_num_threads(1)

    root = Path(out_dir)
    report_root = Path(report_dir)
    template = make_run_config("modified", seed=seeds[0], total_steps=total_steps)
    manifest = {
        "name": name,
        "env_id": ENV_ID,
        "gymnasium_robotics_version": "1.4.2",
        "reward_type": "dense",
        "total_steps_per_run": total_steps,
        "variants": list(variants),
        "seeds": list(seeds),
        "evaluation_every": template.train.eval_every,
        "evaluation_episodes": template.train.eval_episodes,
        "offline_dataset": {
            "id": dataset_id,
            "file": _display_path(dataset_path),
            "sha256": dataset_hash,
            "transitions": transition_count,
            "episodes": metadata["total_episodes"],
            "minari_version": metadata["minari_version"],
        },
        "run_config_template": template.to_dict(),
    }
    manifest_path = root / "experiment.json"
    manifest_changed = _manifest_needs_update(
        manifest_path, json.loads(json.dumps(manifest))
    )

    total_runs = len(variants) * len(seeds)
    completed: list[str] = []
    progress_path = root / "experiment_progress.json"
    print(
        f"[experiment] {name}: {total_runs} execuções, "
        f"{total_steps:,} passos por execução, sementes={seeds}, workers={workers}",
        flush=True,
    )
    print(
        f"[dataset] {dataset_id}: {transition_count:,} transições, sha256={dataset_hash}",
        flush=True,
    )

    pending: list[tuple[str, int, Path]] = []
    for seed in seeds:
        for variant in variants:
            run_dir = root / variant / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            cfg = make_run_config(variant, seed=seed, total_steps=total_steps)
            expected_config = json.loads(json.dumps(cfg.to_dict()))
            done = _check_run_config(run_dir, expected_config)
            run_key = f"{variant}/seed_{seed}"
            if done:
                print(f"[run] já concluída: {run_key}", flush=True)
                completed.append(run_key)
            else:
                pending.append((variant, seed, run_dir))

    if manifest_changed:
        _atomic_json(manifest_path, manifest)

    _atomic_json(
        progress_path,
        {
            "name": name,
            "status": "running",
            "completed_runs": completed,
            "total_runs": total_runs,
            "current_runs": [f"{variant}/seed_{seed}" for variant, seed, _ in pending[:workers]],
        },
    )
    futures = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for variant, seed, run_dir in pending:
            future = pool.submit(
                _run_one,
                variant,
                seed,
                total_steps,
                str(dataset_path),
                dataset_hash,
                str(run_dir),
            )
            futures[future] = f"{variant}/seed_{seed}"
        for future in as_completed(futures):
            result = future.result()
            completed.append(result["run_key"])
            active = [key for task, key in futures.items() if not task.done()]
            _atomic_json(
                progress_path,
                {
                    "name": name,
                    "status": "running",
                    "completed_runs": completed,
                    "total_runs": total_runs,
                    "current_runs": active,
                },
            )

    _atomic_json(
        progress_path,
        {
            "name": name,
            "status": "reporting",
            "completed_runs": completed,
            "total_runs": total_runs,
            "current_runs": [],
        },
    )
    report_path = generate_report(root, report_root)
    _atomic_json(
        progress_path,
        {
            "name": name,
            "status": "complete",
            "completed_runs": completed,
            "total_runs": total_runs,
            "current_runs": [],
            "report": _display_path(report_path),
        },
    )
    print(f"[report] criado: {report_path}", flush=True)
    return report_path
