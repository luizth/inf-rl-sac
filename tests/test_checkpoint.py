"""Checkpoint: interromper e retomar precisa dar exatamente a mesma execução."""

import csv

import pytest

from saclab.method.hooks import TrainingHook
from saclab.method.presets import make_run_config
from saclab.training.factory import build_trainer

CFG = {
    "train.total_steps": 1_200,
    "train.warmup_steps": 100,
    "train.eval_every": 300,
    "train.eval_episodes": 2,
    "train.batch_size": 16,
    "train.log_updates_every": 50,
    "method.offline_batch_size": 16,
    "method.offline_episodes": 2,
    "method.reset_interval": 300,
    "method.offline_steps": 20,
    "sac.actor_net.hidden_sizes": (16,),
    "sac.critic_net.hidden_sizes": (16,),
}


class Crash(TrainingHook):
    """Simula a queda do container num passo fixo, depois de um checkpoint."""

    def __init__(self, at: int | None):
        self.at = at

    def on_env_step(self, ctx, transition) -> None:
        if ctx.counters.env_steps == self.at:
            raise KeyboardInterrupt


def read(path):
    with open(path) as f:
        return [{k: v for k, v in row.items() if k != "wall_time_s"} for row in csv.DictReader(f)]


@pytest.mark.parametrize("variant", ["sac", "full"])
def test_resume_reproduces_uninterrupted_run(tmp_path, variant):
    ref_dir, cut_dir = tmp_path / "ref", tmp_path / "cut"
    build_trainer(make_run_config("pendulum", variant, overrides=CFG), ref_dir).train()

    cfg = make_run_config("pendulum", variant, overrides={**CFG, "train.checkpoint_every": 400})
    with pytest.raises(KeyboardInterrupt):
        build_trainer(cfg, cut_dir, extra_hooks=[Crash(at=950)]).train()
    assert (cut_dir / "checkpoint.pt").exists()
    build_trainer(cfg, cut_dir, extra_hooks=[Crash(at=None)]).train()

    assert not (cut_dir / "checkpoint.pt").exists()
    for stream in ("eval", "episodes", "updates", "events"):
        if (ref_dir / f"{stream}.csv").exists():
            assert read(cut_dir / f"{stream}.csv") == read(ref_dir / f"{stream}.csv"), stream
