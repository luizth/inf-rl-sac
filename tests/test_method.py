import pytest

from saclab.config import Component, RunConfig
from saclab.envs.registry import DEFAULT_SCENARIO, get_spec
from saclab.method.components import FULL_METHOD, PAPER_VARIANTS, resolve_variant
from saclab.method.fine_tuning import finetune, finetune_config
from saclab.method.presets import build_hooks, make_run_config
from saclab.training.factory import build_trainer

C = Component

TINY = {
    "train.total_steps": 600,
    "train.warmup_steps": 100,
    "train.eval_every": 300,
    "train.eval_episodes": 1,
    "train.batch_size": 16,
    "method.offline_batch_size": 16,
    "method.offline_episodes": 2,
    "method.reset_interval": 200,
    "method.offline_steps": 20,
    "sac.actor_net.hidden_sizes": (16,),
    "sac.critic_net.hidden_sizes": (16,),
}


@pytest.fixture(autouse=True)
def _datasets_in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_paper_variants_are_set_differences():
    assert PAPER_VARIANTS["sac"] == frozenset()
    assert PAPER_VARIANTS["no_resets"] == FULL_METHOD - {C.RESETS, C.RESET_OFFLINE_STEPS}
    assert resolve_variant("full-offline_data") == PAPER_VARIANTS["no_offline"]
    assert resolve_variant("sac+resets+layer_norm") == {C.RESETS, C.LAYER_NORM}


def test_burst_without_reset_is_dropped():
    assert C.RESET_OFFLINE_STEPS not in resolve_variant("full-resets")
    assert resolve_variant("sac+reset_offline_steps") == frozenset()


def test_invalid_variant():
    with pytest.raises(ValueError):
        resolve_variant("nope")
    with pytest.raises(ValueError):
        resolve_variant("sac+not_a_component")


def test_config_roundtrip_and_layer_norm_follows_component():
    cfg = make_run_config("pendulum", "full", overrides=TINY)
    assert cfg.sac.actor_net.layer_norm and cfg.sac.critic_net.layer_norm
    assert RunConfig.from_dict(cfg.to_dict()) == cfg
    assert not make_run_config("pendulum", "no_layernorm").sac.critic_net.layer_norm


def test_hook_order():
    cfg = make_run_config("lunarlander", "full", overrides=TINY)
    names = [type(h).__name__ for h in build_hooks(cfg, get_spec("lunarlander"))]
    assert names == ["CurriculumHook", "OfflineDataHook", "HardResetHook"]
    assert build_hooks(make_run_config("lunarlander", "sac"), get_spec("lunarlander")) == []


def events(trainer, name):
    return [e for e in trainer.ctx.logger.rows["events"] if e["event"] == name]


def test_full_method_on_pendulum_runs_resets_bursts_and_drops_offline_once():
    trainer = build_trainer(make_run_config("pendulum", "full", overrides=TINY))
    summary = trainer.train()
    assert summary.env_steps == 600
    assert summary.gradient_steps == 600 - 100 + 1
    assert summary.resets == 2
    assert summary.offline_steps == 2 * 20
    assert len(events(trainer, "offline_loaded")) == 1
    assert len(events(trainer, "offline_dropped")) == 1
    kinds = [e["event"] for e in trainer.ctx.logger.rows["events"]]
    assert kinds.index("offline_dropped") < kinds.index("offline_burst")


def test_no_offline_steps_variant_has_no_burst():
    summary = build_trainer(make_run_config("pendulum", "no_offline_steps", overrides=TINY)).train()
    assert summary.resets == 2 and summary.offline_steps == 0


def test_vanilla_sac_has_no_method_events():
    trainer = build_trainer(make_run_config("pendulum", "sac", overrides=TINY))
    summary = trainer.train()
    assert summary.resets == 0 and summary.offline_steps == 0
    assert trainer.ctx.logger.rows["events"] == []
    assert len(trainer.ctx.logger.rows["eval"]) == 3


def test_curriculum_advances_and_reloads_phase_dataset():
    overrides = {**TINY, "method.max_steps_per_phase": 150, "train.total_steps": 800}
    trainer = build_trainer(make_run_config("lunarlander", "full", overrides=overrides))
    trainer.train()
    phases = events(trainer, "phase_change")
    assert len(phases) >= 2
    assert trainer.ctx.phase >= 1
    assert len(events(trainer, "offline_loaded")) == len(phases)


def test_no_curriculum_trains_on_final_phase():
    trainer = build_trainer(make_run_config("lunarlander", "no_curriculum", overrides=TINY))
    trainer.train()
    assert trainer.ctx.phase is None
    assert {s.name for s in trainer.ctx.env.scenarios} == {
        s.name for s in get_spec("lunarlander").curriculum.final_phase()
    }


@pytest.mark.parametrize("symmetric", [True, False])
def test_finetune(symmetric):
    base = build_trainer(make_run_config("pendulum", "sac", overrides=TINY))
    base.train()
    previous = base.ctx.online_buffer
    cfg = finetune_config(
        make_run_config("pendulum", "full", overrides=TINY), total_steps=300, seed=1
    )
    result = finetune(previous, cfg, DEFAULT_SCENARIO, symmetric=symmetric)
    assert len(result.buffer) == len(previous) + 300
