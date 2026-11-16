"""Invariantes do método de Sestini et al. (Seção 3.3 e 3.7) verificados durante o treino real.

O `instrument` registra, para cada passo de gradiente, os contadores, o sampler ativo,
a composição do batch e se o passo pertence a um burst offline. Os testes conferem o
regime de treino contra o texto do paper. Ver docs/verificacao.md, Seção 5.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from saclab.config import Component
from saclab.data.datasets import dataset_path, dataset_stats
from saclab.envs.registry import DEFAULT_SCENARIO, get_spec
from saclab.method.fine_tuning import finetune, finetune_config
from saclab.method.presets import make_run_config
from saclab.training.factory import build_trainer

from .helpers import instrument

C = Component
WARMUP, TOTAL, INTERVAL, BURST, BATCH = 100, 700, 200, 25, 16
TINY = {
    "train.total_steps": TOTAL,
    "train.warmup_steps": WARMUP,
    "train.eval_every": 350,
    "train.eval_episodes": 1,
    "train.batch_size": BATCH,
    "method.offline_batch_size": BATCH,
    "method.offline_episodes": 2,
    "method.reset_interval": INTERVAL,
    "method.offline_steps": BURST,
    "sac.actor_net.hidden_sizes": (16,),
    "sac.critic_net.hidden_sizes": (16,),
}


def run(env, variant, overrides=None, seed=0):
    trainer = build_trainer(
        make_run_config(env, variant, seed=seed, overrides={**TINY, **(overrides or {})})
    )
    rec = instrument(trainer)
    summary = trainer.train()
    return trainer, rec, summary


def events(trainer, name=None):
    rows = trainer.ctx.logger.rows["events"]
    return [e for e in rows if name is None or e["event"] == name]


# --------------------------------------------------------------------------- C1 + C2 + C3


@pytest.fixture(scope="module")
def full_pendulum(tmp_path_factory):
    import os

    cwd = os.getcwd()
    workdir = tmp_path_factory.mktemp("full")
    os.chdir(workdir)
    try:
        yield (*run("pendulum", "full"), workdir)
    finally:
        os.chdir(cwd)


def test_c1_replay_ratio_one(full_pendulum):
    """RR = 1: um passo de gradiente online por passo de ambiente após o warmup."""
    trainer, rec, summary, _ = full_pendulum
    online = [u for u in rec.updates if not u.in_burst]
    assert summary.gradient_steps == len(online) == TOTAL - WARMUP + 1
    # Exatamente um update online por passo de ambiente, e nenhum durante o warmup.
    steps = [u.env_steps for u in online]
    assert steps == list(range(WARMUP, TOTAL + 1))


def test_c2_hard_reset_schedule_and_scope(full_pendulum):
    """Reset a cada K passos de gradiente online; reinicializa *todos* os pesos do ator e dos críticos."""
    trainer, rec, summary, _ = full_pendulum
    k = summary.gradient_steps // INTERVAL
    assert summary.resets == k == len(rec.resets) == len(events(trainer, "reset"))
    assert [r["after"]["gradient_steps"] for r in rec.resets] == [
        INTERVAL * (i + 1) for i in range(k)
    ]
    for r in rec.resets:
        before, after = r["before"], r["after"]
        # Hard reset: todos os tensores mudam (não só as últimas camadas, como no soft reset).
        assert all(
            not torch.equal(b, a) for b, a in zip(before["actor"], after["actor"], strict=True)
        )
        assert all(
            not torch.equal(b, a) for b, a in zip(before["critic"], after["critic"], strict=True)
        )
        # Alvos copiados dos críticos novos, Adam sem momentos, α preservado (ADR-04).
        assert all(torch.equal(c, t) for c, t in zip(after["critic"], after["target"], strict=True))
        assert after["actor_opt_state"] == after["critic_opt_state"] == 0
        assert after["log_alpha"] == before["log_alpha"]


def test_c2_reinitialized_weights_follow_default_init_distribution(full_pendulum):
    """Pesos pós-reset vêm da inicialização padrão (Kaiming-uniforme, |w| ≤ 1/√fan_in)."""
    _, rec, _, _ = full_pendulum
    for r in rec.resets:
        for w in r["after"]["critic"]:
            if w.dim() == 2:
                assert w.abs().max() <= 1 / np.sqrt(w.shape[1]) + 1e-6


def test_c3_offline_burst_follows_each_reset_without_env_interaction(full_pendulum):
    """No reset, RR sobe para M/1: M updates sem nenhum passo de ambiente; depois RR volta a 1."""
    trainer, rec, summary, _ = full_pendulum
    burst = [u for u in rec.updates if u.in_burst]
    assert summary.offline_steps == len(burst) == BURST * summary.resets
    for i, r in enumerate(rec.resets):
        chunk = burst[i * BURST : (i + 1) * BURST]
        assert {u.env_steps for u in chunk} == {r["after"]["env_steps"]}
        assert {u.gradient_steps for u in chunk} == {r["after"]["gradient_steps"]}
    # Os passos do burst não contam para o intervalo de reset (ADR-06): nenhum reset em cascata.
    assert len({r["after"]["env_steps"] for r in rec.resets}) == len(rec.resets)


def test_c3_burst_does_not_add_data_to_online_buffer(full_pendulum):
    trainer, _, summary, _ = full_pendulum
    assert len(trainer.ctx.online_buffer) == summary.env_steps


# --------------------------------------------------------------------------- C4


def test_c4_symmetric_sampling_until_first_reset_then_online_only(full_pendulum):
    """50% D_π + 50% D_πo até o primeiro reset; D_πo removido antes do burst (ADR-05)."""
    trainer, rec, _, _ = full_pendulum
    first_reset = rec.resets[0]["after"]["gradient_steps"]
    for u in rec.updates:
        before_first_reset = not u.in_burst and u.gradient_steps < first_reset
        if before_first_reset:
            assert u.sampler == "SymmetricSampler"
            assert u.online_part == u.offline_part == BATCH and u.batch_size == 2 * BATCH
        else:
            assert u.sampler == "UniformSampler" and u.batch_size == BATCH
    assert len(events(trainer, "offline_loaded")) == 1
    assert len(events(trainer, "offline_dropped")) == 1


def test_c4_offline_dataset_is_fixed_and_from_behavior_policy(full_pendulum):
    trainer, rec, _, workdir = full_pendulum
    datasets = {id(u.offline_source) for u in rec.updates if u.offline_source is not None}
    assert len(datasets) == 1  # um único D_πo, nunca alimentado com dados online
    src = next(u.offline_source for u in rec.updates if u.offline_source is not None)
    spec = get_spec("pendulum")
    assert len(src) == 2 * 200  # 2 episódios × 200 passos (Pendulum trunca em 200)
    assert src.arrays()["terminated"].sum() == 0  # truncamento não vira término
    stats = dataset_stats(spec, None, 2, root=workdir / "datasets")
    assert stats["episodes"] == 2 and stats["transitions"] == len(src)


def test_c4_drop_after_burst_option_uses_offline_data_in_first_burst():
    trainer, rec, _ = run("pendulum", "full", {"method.drop_before_burst": False})
    burst = [u for u in rec.updates if u.in_burst]
    assert all(u.sampler == "SymmetricSampler" for u in burst[:BURST])
    assert all(u.sampler == "UniformSampler" for u in burst[BURST:])


def test_c4_offline_sampling_stream_depends_on_run_seed():
    """As sementes precisam de sequências de índices offline independentes (bug corrigido, ver relatório)."""
    picks = []
    for seed in (0, 1):
        trainer = build_trainer(make_run_config("pendulum", "full", seed=seed, overrides=TINY))
        trainer.ctx.emit("on_train_start")
        picks.append(trainer.ctx.sampler.offline.sample(64).obs.numpy())
    assert not np.array_equal(picks[0], picks[1])


def test_c4_offline_data_ablation_never_uses_symmetric_sampler():
    trainer, rec, _ = run("pendulum", "no_offline")
    assert {u.sampler for u in rec.updates} == {"UniformSampler"}
    assert events(trainer, "offline_loaded") == []


# --------------------------------------------------------------------------- C5


@pytest.mark.parametrize(
    "variant,expected", [("full", True), ("no_layernorm", False), ("sac", False)]
)
def test_c5_layer_norm_in_actor_and_both_critics(variant, expected):
    trainer = build_trainer(make_run_config("pendulum", variant, overrides=TINY))
    a = trainer.ctx.agent
    for net in (a.actor.body, a.critic.q1.body, a.critic.q2.body, a.critic_target.q1.body):
        has_ln = any(isinstance(m, torch.nn.LayerNorm) for m in net)
        assert has_ln == expected
    # Sem ensemble (diferente do RLPD): exatamente dois críticos.
    assert len(list(a.critic.children())) == 2


# --------------------------------------------------------------------------- C6


@pytest.fixture(scope="module")
def curriculum_run(tmp_path_factory):
    import os

    cwd = os.getcwd()
    workdir = tmp_path_factory.mktemp("curr")
    os.chdir(workdir)
    try:
        yield (
            *run(
                "lunarlander",
                "full",
                {
                    "train.total_steps": 1200,
                    "method.max_steps_per_phase": 250,
                    "method.reset_interval": 300,
                },
            ),
            workdir,
        )
    finally:
        os.chdir(cwd)


def test_c6_phases_monotone_and_training_scenarios_belong_to_phase(curriculum_run):
    trainer, _, _, _ = curriculum_run
    curriculum = get_spec("lunarlander").curriculum
    episodes = trainer.ctx.logger.rows["episodes"]
    phases = [e["phase"] for e in episodes]
    assert phases == sorted(phases) and phases[0] == 0
    assert max(phases) == curriculum.n_phases - 1
    for e in episodes:
        assert e["scenario"] in {s.name for s in curriculum.phases[e["phase"]]}


def test_c6_each_phase_loads_its_own_dataset_and_drops_it_after_its_first_reset(curriculum_run):
    trainer, rec, _, workdir = curriculum_run
    spec = get_spec("lunarlander")
    root = workdir / "datasets"
    loaded = events(trainer, "offline_loaded")
    dropped = events(trainer, "offline_dropped")
    n = spec.curriculum.n_phases
    assert [e["detail"].split()[0] for e in loaded] == [f"phase={p}" for p in range(n)]
    for p in range(n):
        assert dataset_path(spec, p, 2, root).exists()
        # D_πo da fase p coletado só nos cenários de C^p.
        assert dataset_stats(spec, p, 2, root)["scenarios"] == [
            s.name for s in spec.curriculum.phases[p]
        ]
        assert sum(e["detail"] == f"phase={p}" for e in dropped) <= 1
    # Cada fase usa um único dataset, e fases diferentes usam datasets diferentes.
    by_phase: dict = {}
    for u in rec.updates:
        if u.offline_source is not None:
            by_phase.setdefault(u.phase, set()).add(id(u.offline_source))
    assert all(len(v) == 1 for v in by_phase.values())
    assert len({next(iter(v)) for v in by_phase.values()}) == len(by_phase) == n


def test_c6_sampler_state_machine_per_phase(curriculum_run):
    """Em cada fase: simétrico até o primeiro reset *da fase*; depois só online até a próxima fase.

    Os registros guardam o contador antes do update; o reset g acontece depois do update
    registrado com g - 1, então pertence à fase p se g > início_p.
    """
    trainer, rec, _, _ = curriculum_run
    reset_steps = [r["after"]["gradient_steps"] for r in rec.resets]
    online = [u for u in rec.updates if not u.in_burst]
    start = {}
    for u in online:
        start.setdefault(u.phase, u.gradient_steps)
    assert len(start) == get_spec("lunarlander").curriculum.n_phases
    for u in online:
        reset_in_phase = any(start[u.phase] < g <= u.gradient_steps for g in reset_steps)
        expected = "UniformSampler" if reset_in_phase else "SymmetricSampler"
        assert u.sampler == expected, (u, reset_steps, start)


def test_c6_evaluation_always_on_final_phase_distribution(curriculum_run):
    trainer, _, _, _ = curriculum_run
    final = {s.name for s in get_spec("lunarlander").curriculum.final_phase()}
    assert {s.name for s in trainer.eval_env.scenarios} == final


def test_c6_threshold_advance_uses_success_window(monkeypatch):
    """Avanço por limiar: só quando a janela está cheia e a taxa de sucesso ≥ limiar."""
    from saclab.method.curriculum import CurriculumHook
    from saclab.training.context import EpisodeInfo

    class Ctx:
        phase = None

        class counters:
            env_steps = 0

        class env:
            @staticmethod
            def set_scenarios(s):
                Ctx.active = s

        @staticmethod
        def log_event(*a, **k):
            pass

        @staticmethod
        def emit(*a, **k):
            Ctx.emitted.append(a)

    Ctx.emitted = []
    hook = CurriculumHook(get_spec("lunarlander").curriculum, threshold=0.7, window=10)
    hook.on_train_start(Ctx)
    pattern = [True] * 6 + [False] * 3 + [True]  # 7/10 = 0.7 na 10ª
    for i, s in enumerate(pattern):
        hook.on_episode_end(Ctx, EpisodeInfo(i, 0.0, 1, "calm", s))
        assert Ctx.phase == (1 if i == 9 else 0)
    assert Ctx.emitted == [("on_phase_change",)]


# --------------------------------------------------------------------------- C7 (RaE)


@pytest.fixture(scope="module")
def base_buffer(tmp_path_factory):
    import os

    cwd = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("base"))
    try:
        trainer = build_trainer(make_run_config("pendulum", "sac", overrides=TINY))
        trainer.train()
        yield trainer.ctx.online_buffer
    finally:
        os.chdir(cwd)


@pytest.mark.parametrize("symmetric", [True, False])
def test_c7_replay_across_experiments(base_buffer, symmetric):
    previous_before = {k: v.copy() for k, v in base_buffer.arrays().items()}
    cfg = finetune_config(
        make_run_config("pendulum", "full", overrides=TINY), total_steps=500, seed=7
    )
    assert C.OFFLINE_DATA not in cfg.method.components and C.CURRICULUM not in cfg.method.components
    assert {C.RESETS, C.RESET_OFFLINE_STEPS, C.LAYER_NORM} <= cfg.method.components

    import saclab.training.factory as factory

    captured = {}
    real_build = factory.build_trainer

    def spying_build(*a, **k):
        t = real_build(*a, **k)
        captured["rec"] = instrument(t)
        captured["trainer"] = t
        return t

    factory.build_trainer = spying_build
    try:
        result = finetune(base_buffer, cfg, DEFAULT_SCENARIO, symmetric=symmetric)
    finally:
        factory.build_trainer = real_build

    rec, trainer = captured["rec"], captured["trainer"]
    assert result.summary.resets == (500 - WARMUP + 1) // INTERVAL >= 1
    if symmetric:
        # Passo 3: 50% D_πi + 50% D_πi+1 em todos os updates, inclusive depois dos resets e nos bursts.
        assert {u.sampler for u in rec.updates} == {"SymmetricSampler"}
        assert all(u.online_part == u.offline_part == BATCH for u in rec.updates)
        assert {id(u.offline_source) for u in rec.updates} == {id(base_buffer)}
    else:
        # Ablação: buffer compartilhado e amostragem uniforme.
        assert {u.sampler for u in rec.updates} == {"UniformSampler"}
        assert len(trainer.ctx.online_buffer) == len(base_buffer) + 500
    # Passo 4: D_πi+1 = D_πi ∪ D_πi+1, com D_πi intacto e na frente.
    assert len(result.buffer) == len(base_buffer) + 500
    merged = result.buffer.arrays()
    for k, v in previous_before.items():
        np.testing.assert_array_equal(base_buffer.arrays()[k], v)
        np.testing.assert_array_equal(merged[k][: len(v)], v)
    # Passo 1: só o cenário com falha.
    assert {e["scenario"] for e in trainer.ctx.logger.rows["episodes"]} == {DEFAULT_SCENARIO.name}


# --------------------------------------------------------------------------- Término vs. truncamento


def test_truncation_never_stored_as_termination():
    trainer, _, summary = run("pendulum", "sac")
    assert summary.episodes == TOTAL // 200
    assert trainer.ctx.online_buffer.arrays()["terminated"].sum() == 0


def test_real_termination_is_stored():
    trainer, _, summary = run("lunarlander", "sac", {"train.total_steps": 600})
    term = trainer.ctx.online_buffer.arrays()["terminated"]
    lengths = [e["length"] for e in trainer.ctx.logger.rows["episodes"]]
    # LunarLander termina (pouso/queda) antes de 1000 passos: cada episódio curto termina com d = 1.
    assert term.sum() == sum(1 for n in lengths if n < 1000) >= 1
