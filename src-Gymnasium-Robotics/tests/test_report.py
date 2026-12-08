import csv
import json

from adroit_pen_sac.report import generate_report


def test_report_aggregates_three_seed_learning_curves(tmp_path):
    experiment_dir = tmp_path / "runs"
    report_dir = tmp_path / "report"
    seeds = [0, 1, 2]
    variants = ["sac", "modified", "modified_no_layer_norm"]
    manifest = {
        "name": "report-smoke",
        "env_id": "AdroitHandPen-v1",
        "gymnasium_robotics_version": "1.4.2",
        "total_steps_per_run": 2,
        "variants": variants,
        "seeds": seeds,
        "evaluation_every": 1,
        "evaluation_episodes": 1,
        "offline_dataset": {
            "id": "D4RL/pen/cloned-v2",
            "file": "offline.npz",
            "sha256": "test",
            "transitions": 500_000,
            "episodes": 3_736,
            "minari_version": "0.4.3",
        },
    }
    experiment_dir.mkdir()
    (experiment_dir / "experiment.json").write_text(json.dumps(manifest))

    for variant in variants:
        for seed in seeds:
            run_dir = experiment_dir / variant / f"seed_{seed}"
            run_dir.mkdir(parents=True)
            rows = [
                {
                    "env_step": step,
                    "return_mean": seed + step,
                    "return_std": 0.5,
                    "success_rate": seed / 2,
                }
                for step in range(3)
            ]
            with (run_dir / "eval.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            (run_dir / "done").write_text(
                json.dumps(
                    {
                        "env_steps": 2,
                        "gradient_steps": 2,
                        "offline_steps": 0,
                        "resets": 0,
                        "wall_time_s": 1.0,
                    }
                )
            )

    report_path = generate_report(experiment_dir, report_dir)

    assert report_path.is_file()
    report = report_path.read_text(encoding="utf-8")
    assert "Comparação SAC" in report
    assert "Tempo de treino somado" in report
    assert "Mesmos componentes e parâmetros do SAC modificado, mas sem LayerNorm" in report
    assert (report_dir / "learning_curves.png").is_file()
    with (report_dir / "learning_curves.csv").open(newline="") as file:
        curves = list(csv.DictReader(file))
    final_sac = next(row for row in curves if row["variant"] == "sac" and row["env_steps"] == "2")
    assert float(final_sac["return_mean_across_seeds"]) == 3.0
    assert float(final_sac["success_rate_mean"]) == 0.5
