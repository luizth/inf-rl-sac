import numpy as np
import pytest
from saclab.config import Component
from saclab.data.replay_buffer import ReplayBuffer

from adroit_pen_sac.config import make_run_config
from adroit_pen_sac.trainer import (
    build_trainer,
    load_offline_buffer,
    validate_offline_buffer,
)


def _tiny_config(variant: str):
    return make_run_config(
        variant,
        seed=3,
        total_steps=2,
        overrides={
            "sac.actor_net.hidden_sizes": (16,),
            "sac.critic_net.hidden_sizes": (16,),
            "train.warmup_steps": 1,
            "train.batch_size": 1,
            "train.buffer_size": 2,
            "train.eval_every": 2,
            "train.eval_episodes": 1,
            "train.log_updates_every": 100,
            "method.offline_batch_size": 1,
            "method.offline_steps": 0,
        },
    )


def _offline_buffer() -> ReplayBuffer:
    rng = np.random.default_rng(4)
    buffer = ReplayBuffer(4, 45, 24, seed=4)
    for _ in range(4):
        observation = rng.normal(size=45).astype(np.float32)
        buffer.add(
            observation,
            np.zeros(24, dtype=np.float32),
            0.0,
            observation.copy(),
            False,
        )
    return buffer


@pytest.mark.parametrize("variant", ["sac", "modified", "modified_no_layer_norm"])
def test_short_training_smoke(variant: str):
    kwargs = (
        {"offline_buffer": _offline_buffer()}
        if variant in ("modified", "modified_no_layer_norm")
        else {}
    )
    summary = build_trainer(_tiny_config(variant), **kwargs).train()
    assert summary.env_steps == 2
    assert summary.gradient_steps == 2
    assert 0.0 <= summary.final_eval["success_rate"] <= 1.0


def test_table3_parameters_and_method_components():
    sac_cfg = make_run_config("sac")
    modified_cfg = make_run_config("modified")
    ablated_cfg = make_run_config("modified_no_layer_norm")
    assert sac_cfg.sac.gamma == modified_cfg.sac.gamma == 0.997
    assert sac_cfg.sac.tau == modified_cfg.sac.tau == 0.005
    assert sac_cfg.sac.actor_lr == modified_cfg.sac.actor_lr == 5e-4
    assert sac_cfg.sac.critic_lr == sac_cfg.sac.alpha_lr == 5e-4
    assert sac_cfg.sac.init_alpha == 1.0
    assert sac_cfg.sac.autotune_alpha
    assert sac_cfg.sac.actor_net.hidden_sizes == (256, 256, 256, 256)
    assert sac_cfg.train.batch_size == modified_cfg.train.batch_size == 512
    assert sac_cfg.train.warmup_steps == modified_cfg.train.warmup_steps == 25_000
    assert modified_cfg.method.offline_batch_size == 512
    assert modified_cfg.method.reset_interval == 100_000
    assert modified_cfg.method.offline_steps == 6_400
    assert not sac_cfg.sac.actor_net.layer_norm
    assert modified_cfg.sac.actor_net.layer_norm
    assert modified_cfg.sac.critic_net.layer_norm
    assert not ablated_cfg.sac.actor_net.layer_norm
    assert not ablated_cfg.sac.critic_net.layer_norm
    assert ablated_cfg.method.components == modified_cfg.method.components - {
        Component.LAYER_NORM
    }
    assert ablated_cfg.method.offline_batch_size == modified_cfg.method.offline_batch_size
    assert ablated_cfg.method.reset_interval == modified_cfg.method.reset_interval
    assert ablated_cfg.method.offline_steps == modified_cfg.method.offline_steps
    assert modified_cfg.method.components == {
        Component.LAYER_NORM,
        Component.OFFLINE_DATA,
        Component.RESETS,
        Component.RESET_OFFLINE_STEPS,
    }


def test_modified_variant_requires_offline_dataset():
    with pytest.raises(ValueError, match="offline-dataset"):
        build_trainer(_tiny_config("modified"))


def test_offline_dataset_dimensions_and_action_bounds_are_checked():
    validate_offline_buffer(_offline_buffer())
    wrong_dimensions = ReplayBuffer(1, 44, 24)
    wrong_dimensions.add(np.zeros(44), np.zeros(24), 0.0, np.zeros(44), False)
    with pytest.raises(ValueError, match="dataset incompatível"):
        validate_offline_buffer(wrong_dimensions)

    invalid_actions = ReplayBuffer(1, 45, 24)
    invalid_actions.add(np.zeros(45), np.full(24, 1.1), 0.0, np.zeros(45), False)
    with pytest.raises(ValueError, match="normalizadas"):
        validate_offline_buffer(invalid_actions)


def test_offline_dataset_file_is_loaded_and_validated(tmp_path):
    path = tmp_path / "offline.npz"
    _offline_buffer().save(path)

    loaded = load_offline_buffer(path)

    assert len(loaded) == 4
    assert loaded.obs_dim == 45
    assert loaded.act_dim == 24
