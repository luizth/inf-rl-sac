from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sample_std(values: list[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def generate_report(experiment_dir: str | Path, report_dir: str | Path) -> Path:
    experiment_root = Path(experiment_dir)
    output = Path(report_dir)
    manifest_path = experiment_root / "experiment.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifesto do experimento não encontrado: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    variants = manifest["variants"]
    seeds = manifest["seeds"]
    total_steps = int(manifest["total_steps_per_run"])
    eval_every = int(manifest["evaluation_every"])
    expected_steps = list(range(0, total_steps + 1, eval_every))
    if expected_steps[-1] != total_steps:
        expected_steps.append(total_steps)

    curves: dict[str, dict[int, dict[int, dict[str, float]]]] = {}
    summaries: dict[str, dict[int, dict[str, Any]]] = {}
    for variant in variants:
        curves[variant] = {}
        summaries[variant] = {}
        for seed in seeds:
            run_dir = experiment_root / variant / f"seed_{seed}"
            done_path = run_dir / "done"
            eval_path = run_dir / "eval.csv"
            if not done_path.is_file() or not eval_path.is_file():
                raise RuntimeError(f"execução incompleta; relatório não foi gerado: {run_dir}")
            done = json.loads(done_path.read_text())
            if int(done["env_steps"]) != total_steps:
                raise RuntimeError(
                    f"{run_dir} terminou em {done['env_steps']} passos, esperado {total_steps}"
                )
            run_rows: dict[int, dict[str, float]] = {}
            for row in _read_csv(eval_path):
                step = int(row["env_step"])
                run_rows[step] = {
                    "return_mean": float(row["return_mean"]),
                    "return_std": float(row["return_std"]),
                    "success_rate": float(row["success_rate"]),
                }
            missing = sorted(set(expected_steps) - run_rows.keys())
            if missing:
                raise RuntimeError(f"avaliações ausentes em {run_dir}: {missing}")
            curves[variant][seed] = run_rows
            summaries[variant][seed] = {
                **run_rows[total_steps],
                "gradient_steps": int(done["gradient_steps"]),
                "offline_steps": int(done["offline_steps"]),
                "resets": int(done["resets"]),
                "wall_time_s": float(done["wall_time_s"]),
            }

    curve_rows: list[dict[str, Any]] = []
    for variant in variants:
        for step in expected_steps:
            returns = [curves[variant][seed][step]["return_mean"] for seed in seeds]
            success = [curves[variant][seed][step]["success_rate"] for seed in seeds]
            curve_rows.append(
                {
                    "env_steps": step,
                    "variant": variant,
                    "return_mean_across_seeds": mean(returns),
                    "return_sd_across_seeds": _sample_std(returns),
                    "success_rate_mean": mean(success),
                    "success_rate_sd": _sample_std(success),
                    "n_seeds": len(seeds),
                }
            )

    seed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for variant in variants:
        final_returns = [summaries[variant][seed]["return_mean"] for seed in seeds]
        final_success = [summaries[variant][seed]["success_rate"] for seed in seeds]
        total_wall_time = sum(summaries[variant][seed]["wall_time_s"] for seed in seeds)
        summary_rows.append(
            {
                "variant": variant,
                "n_seeds": len(seeds),
                "env_steps_per_seed": total_steps,
                "final_return_mean": mean(final_returns),
                "final_return_sd_across_seeds": _sample_std(final_returns),
                "final_success_rate_mean": mean(final_success),
                "final_success_rate_sd_across_seeds": _sample_std(final_success),
                "total_wall_time_s": total_wall_time,
            }
        )
        for seed in seeds:
            summary = summaries[variant][seed]
            seed_rows.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "env_steps": total_steps,
                    "final_return_mean": summary["return_mean"],
                    "final_return_std_within_eval": summary["return_std"],
                    "final_success_rate": summary["success_rate"],
                    "gradient_steps": summary["gradient_steps"],
                    "offline_steps": summary["offline_steps"],
                    "resets": summary["resets"],
                    "wall_time_s": summary["wall_time_s"],
                }
            )

    output.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output / "learning_curves.csv",
        [
            "env_steps",
            "variant",
            "return_mean_across_seeds",
            "return_sd_across_seeds",
            "success_rate_mean",
            "success_rate_sd",
            "n_seeds",
        ],
        curve_rows,
    )
    _write_csv(
        output / "seed_summary.csv",
        [
            "variant",
            "seed",
            "env_steps",
            "final_return_mean",
            "final_return_std_within_eval",
            "final_success_rate",
            "gradient_steps",
            "offline_steps",
            "resets",
            "wall_time_s",
        ],
        seed_rows,
    )
    _write_csv(
        output / "summary.csv",
        [
            "variant",
            "n_seeds",
            "env_steps_per_seed",
            "final_return_mean",
            "final_return_sd_across_seeds",
            "final_success_rate_mean",
            "final_success_rate_sd_across_seeds",
            "total_wall_time_s",
        ],
        summary_rows,
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for variant in variants:
        rows = [row for row in curve_rows if row["variant"] == variant]
        steps = np.asarray([row["env_steps"] for row in rows])
        returns = np.asarray([row["return_mean_across_seeds"] for row in rows])
        return_sd = np.asarray([row["return_sd_across_seeds"] for row in rows])
        success = np.asarray([row["success_rate_mean"] for row in rows])
        success_sd = np.asarray([row["success_rate_sd"] for row in rows])
        axes[0].plot(steps, returns, label=variant)
        axes[0].fill_between(steps, returns - return_sd, returns + return_sd, alpha=0.2)
        axes[1].plot(steps, success, label=variant)
        axes[1].fill_between(
            steps,
            np.maximum(0.0, success - success_sd),
            np.minimum(1.0, success + success_sd),
            alpha=0.2,
        )
    axes[0].set_ylabel("Retorno médio de avaliação")
    axes[0].set_title("AdroitHandPen-v1: média entre sementes (faixa ±1 SD)")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].set_xlabel("Passos de interação no treino")
    axes[1].set_ylabel("Taxa de sucesso")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output / "learning_curves.png", dpi=180)
    plt.close(figure)

    lines = [
        f"# Comparação SAC no {manifest['env_id']}",
        "",
        f"- Experimento: `{manifest['name']}`",
        f"- Ambiente/pacote: `{manifest['env_id']}` / Gymnasium-Robotics "
        f"`{manifest['gymnasium_robotics_version']}`; recompensa densa.",
        f"- Orçamento: {total_steps:,} passos por execução, "
        f"{len(seeds)} sementes ({', '.join(map(str, seeds))}) e "
        f"{len(variants) * len(seeds)} execuções.",
        f"- Avaliação: a cada {eval_every:,} passos, "
        f"{manifest['evaluation_episodes']} episódios por avaliação.",
        f"- Dataset offline: `{manifest['offline_dataset']['id']}` "
        f"({manifest['offline_dataset']['transitions']:,} transições; "
        f"Minari {manifest['offline_dataset']['minari_version']}).",
        f"- Arquivo efetivamente usado: `{manifest['offline_dataset']['file']}`.",
        f"- SHA-256 do arquivo: `{manifest['offline_dataset']['sha256']}`.",
        "- O sucesso é a ocorrência de `info['success']` em qualquer passo do episódio; "
        "não é inferido do retorno acumulado.",
        "",
        "## Parâmetros",
        "",
        "Todas as variantes usam rede 4×256, `gamma=0.997`, `tau=0.005`, "
        "learning rates `5e-4`, batch online 512, aquecimento 25 mil passos e "
        "avaliação com 10 episódios.",
        "",
    ]
    for variant in variants:
        if variant == "sac":
            description = "SAC tradicional, sem LayerNorm nem componentes offline/reset."
        elif variant == "modified":
            description = (
                "SAC modificado com LayerNorm, batch offline 512, reset a cada 100 mil "
                "atualizações e bursts de 6.400 atualizações."
            )
        elif variant == "modified_no_layer_norm":
            description = (
                "Mesmos componentes e parâmetros do SAC modificado, mas sem LayerNorm "
                "no ator e no crítico."
            )
        else:
            raise ValueError(f"variante desconhecida no relatório: {variant}")
        lines.append(f"- `{variant}`: {description}")
    lines.extend(
        [
            "- Currículo desativado por haver um único cenário.",
            "",
            "## Resultado final",
            "",
            "| Variante | Retorno final médio ± SD entre sementes | Sucesso médio ± SD | Tempo de treino somado |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in summary_rows:
        lines.append(
            f"| {row['variant']} | {row['final_return_mean']:.2f} ± "
            f"{row['final_return_sd_across_seeds']:.2f} | "
            f"{row['final_success_rate_mean']:.1%} ± "
            f"{row['final_success_rate_sd_across_seeds']:.1%} | "
            f"{row['total_wall_time_s'] / 3600:.2f} h |"
        )
    result_descriptions = []
    for row in summary_rows:
        result_descriptions.append(
            f"`{row['variant']}`: retorno {row['final_return_mean']:.2f}, "
            f"sucesso {row['final_success_rate_mean']:.1%}"
        )
    lines.extend(
        [
            "",
            f"Resultados descritivos com {len(seeds)} sementes: "
            + "; ".join(result_descriptions)
            + f". A comparação não permite inferência estatística robusta com apenas "
            f"{len(seeds)} sementes.",
            "",
            "A dispersão apresentada é o desvio-padrão amostral entre sementes. "
            "`final_return_std_within_eval` em `seed_summary.csv` registra separadamente "
            "a dispersão dos 10 episódios de avaliação dentro de cada execução.",
            "",
            "## Curvas de aprendizagem",
            "",
            "As linhas mostram a média entre sementes; a faixa sombreada representa ±1 desvio-padrão.",
            "",
            "![Curvas de retorno e sucesso](learning_curves.png)",
            "",
            "Dados agregados: [`learning_curves.csv`](learning_curves.csv). "
            "Resumo por semente: [`seed_summary.csv`](seed_summary.csv).",
            "",
        ]
    )
    report_path = output / "comparison.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
