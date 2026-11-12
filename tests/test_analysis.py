import json

import numpy as np
import pytest

from saclab.analysis import (
    auc,
    iqm,
    load_experiment,
    plot_ablation_panels,
    plot_final_iqm,
    plot_learning_curves,
    speedup,
    steps_to_threshold,
    summary_table,
)


def test_iqm_ignores_outer_quartiles():
    assert iqm(np.array([-1000, 1, 2, 3, 4, 1000, 2, 3])) == pytest.approx(2.5)


def test_auc_and_threshold():
    steps = np.array([0, 10, 20])
    assert auc(steps, np.array([0, 10, 20])) == pytest.approx(10)
    assert steps_to_threshold(steps, np.array([0, 5, 9]), 5) == 10
    assert np.isnan(steps_to_threshold(steps, np.array([0, 1, 2]), 5))


def write_run(root, variant, seed, curve):
    d = root / "exp" / variant / f"seed_{seed}"
    d.mkdir(parents=True)
    lines = ["env_step,gradient_step,offline_step,return_mean,return_std,success_rate,phase"]
    lines += [f"{i * 10},{i * 10},0,{v},0,0," for i, v in enumerate(curve)]
    (d / "eval.csv").write_text("\n".join(lines))
    (d / "events.csv").write_text("env_step,gradient_step,event,detail\n10,10,reset,n=1\n")
    (d / "done").write_text("{}")


def test_load_metrics_and_plots(tmp_path):
    for seed in range(3):
        write_run(tmp_path, "sac", seed, [0, 1, 2, 3, 4, 5])
        write_run(tmp_path, "full", seed, [0, 3, 5, 5, 5, 5])
        write_run(tmp_path, "no_offline", seed, [0, 1, 3, 5, 5, 5])
    (tmp_path / "exp" / "experiment.json").write_text(
        json.dumps({"variants": ["full", "no_offline", "sac"], "env_key": "pendulum"})
    )
    groups = load_experiment(tmp_path / "exp")
    assert list(groups) == ["full", "no_offline", "sac"]
    assert groups["full"].values.shape == (3, 6)
    assert speedup(groups["sac"], groups["full"]) == pytest.approx(0.6)
    table = summary_table(groups, threshold=5)
    assert "(i) método completo" in table and "+60%" in table
    plot_learning_curves(groups, reference=2.0, threshold=5)
    plot_final_iqm(groups)
    plot_ablation_panels(groups)
