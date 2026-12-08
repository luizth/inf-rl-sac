import json

import pytest

from adroit_pen_sac.experiment import _manifest_needs_update


def test_existing_manifest_can_be_extended_for_layer_norm_ablation(tmp_path):
    path = tmp_path / "experiment.json"
    previous = {
        "name": "adroit_pen_230k_2seeds",
        "total_steps_per_run": 230_000,
        "seeds": [0, 1],
        "variants": ["sac", "modified"],
    }
    path.write_text(json.dumps(previous))
    expected = {
        **previous,
        "variants": ["sac", "modified", "modified_no_layer_norm"],
    }

    assert _manifest_needs_update(path, expected)
    assert json.loads(path.read_text()) == previous


def test_existing_manifest_rejects_changed_run_parameters(tmp_path):
    path = tmp_path / "experiment.json"
    previous = {
        "name": "adroit_pen_230k_2seeds",
        "total_steps_per_run": 230_000,
        "seeds": [0, 1],
        "variants": ["sac", "modified"],
    }
    path.write_text(json.dumps(previous))
    expected = {**previous, "total_steps_per_run": 240_000}

    with pytest.raises(RuntimeError, match="configuração diferente"):
        _manifest_needs_update(path, expected)


def test_existing_manifest_rejects_dropping_an_already_recorded_variant(tmp_path):
    path = tmp_path / "experiment.json"
    previous = {
        "name": "adroit_pen_230k_2seeds",
        "total_steps_per_run": 230_000,
        "seeds": [0, 1],
        "variants": ["sac", "modified", "modified_no_layer_norm"],
    }
    path.write_text(json.dumps(previous))
    expected = {**previous, "variants": ["sac", "modified"]}

    with pytest.raises(RuntimeError, match="configuração diferente"):
        _manifest_needs_update(path, expected)
