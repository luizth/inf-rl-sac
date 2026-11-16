"""Verificação ponta a ponta (opcional, ~1–2 min): o SAC e o método aprendem no Pendulum-v1.

Roda só com SACLAB_SLOW=1. Ver docs/verificacao.md, Seção 6.
"""

from __future__ import annotations

import os

import pytest

from saclab.method.presets import make_run_config
from saclab.training.factory import build_trainer

pytestmark = pytest.mark.skipif(
    os.environ.get("SACLAB_SLOW") != "1", reason="defina SACLAB_SLOW=1 para rodar"
)


@pytest.mark.parametrize("variant", ["sac", "full"])
def test_learns_pendulum_swing_up(variant):
    overrides = {
        "train.total_steps": 8_000,
        "train.eval_every": 2_000,
        "train.eval_episodes": 5,
        "method.reset_interval": 4_000,
        "method.offline_steps": 1_000,
    }
    cfg = make_run_config("pendulum", variant, seed=0, profile="validation", overrides=overrides)
    trainer = build_trainer(cfg)
    summary = trainer.train()
    evals = [r["return_mean"] for r in trainer.ctx.logger.rows["eval"]]
    print(variant, [round(v) for v in evals], summary.wall_time_s)
    # Política aleatória ≈ -1200; o limiar de sucesso do ambiente é -200.
    assert evals[0] < -700
    assert summary.final_eval["return_mean"] > -300
