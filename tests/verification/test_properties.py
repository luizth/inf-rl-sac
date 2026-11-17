"""Property-based testing (Hypothesis) das estruturas de dados, do núcleo do SAC e da álgebra de variantes.

Ver docs/verificacao.md, Seção 4.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from saclab.analysis.metrics import iqm, speedup, steps_to_threshold
from saclab.config import Component, NetworkConfig, RunConfig, SACConfig
from saclab.core import losses
from saclab.core.agent import SACAgent
from saclab.core.networks import SquashedGaussianActor
from saclab.core.temperature import Temperature
from saclab.data.replay_buffer import ReplayBuffer
from saclab.data.samplers import SymmetricSampler, UniformSampler
from saclab.envs.scenarios import Curriculum, Scenario
from saclab.method.components import FULL_METHOD, NAMED_VARIANTS, resolve_variant
from saclab.method.presets import make_run_config

FAST = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
finite = st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False, width=32)


# --------------------------------------------------------------------------- ReplayBuffer (stateful)


class ReplayBufferMachine(RuleBasedStateMachine):
    """Modelo de referência: deque(maxlen=capacity) das transições, em ordem cronológica."""

    @initialize(capacity=st.integers(1, 12))
    def init(self, capacity):
        self.buf = ReplayBuffer(capacity, obs_dim=2, act_dim=1, seed=0)
        self.model: deque = deque(maxlen=capacity)
        self.counter = 0

    @rule(terminated=st.booleans())
    def add(self, terminated):
        i = float(self.counter)
        self.counter += 1
        self.buf.add([i, -i], [i / 10], i, [i + 1, -i - 1], terminated)
        self.model.append((i, terminated))

    @rule(n=st.integers(1, 20))
    def sample_only_stored_transitions(self, n):
        if not self.model:
            return
        b = self.buf.sample(n)
        stored = {r for r, _ in self.model}
        assert len(b) == n
        assert set(b.reward.tolist()) <= stored
        # Consistência entre colunas: cada linha é uma transição inteira, não uma mistura.
        assert torch.equal(b.obs[:, 0], b.reward) and torch.equal(b.next_obs[:, 0], b.reward + 1)
        assert torch.allclose(b.action[:, 0], b.reward / 10)

    @invariant()
    def matches_model(self):
        if not hasattr(self, "buf"):
            return
        assert len(self.buf) == len(self.model) <= self.buf.capacity
        arrays = self.buf.arrays()
        assert arrays["reward"].tolist() == [r for r, _ in self.model]
        assert arrays["terminated"].tolist() == [float(t) for _, t in self.model]


TestReplayBufferMachine = ReplayBufferMachine.TestCase
TestReplayBufferMachine.settings = settings(max_examples=60, stateful_step_count=40, deadline=None)


@FAST
@given(n=st.integers(1, 30), extra=st.integers(0, 10), seed=st.integers(0, 10))
def test_buffer_roundtrip_save_load_and_from_arrays(tmp_path_factory, n, extra, seed):
    buf = ReplayBuffer(n, 3, 2, seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(n + extra):  # pode dar a volta no anel
        buf.add(
            rng.normal(size=3),
            rng.uniform(-1, 1, 2),
            rng.normal(),
            rng.normal(size=3),
            rng.random() < 0.3,
        )
    path = tmp_path_factory.mktemp("buf") / "b.npz"
    buf.save(path)
    loaded = ReplayBuffer.load(path)
    for k, v in buf.arrays().items():
        np.testing.assert_array_equal(loaded.arrays()[k], v)
    grown = ReplayBuffer.from_arrays(buf.arrays(), capacity=n + 5)
    assert len(grown) == n and grown.capacity == n + 5 and grown.ptr == n


@FAST
@given(a=st.integers(1, 15), b=st.integers(1, 15))
def test_merge_is_ordered_union(a, b):
    x, y = ReplayBuffer(a, 1, 1), ReplayBuffer(b, 1, 1)
    for i in range(a):
        x.add([i], [0], i, [i], False)
    for j in range(b):
        y.add([j], [0], 100 + j, [j], True)
    m = x.merge(y)
    assert len(m) == a + b
    assert m.arrays()["reward"].tolist() == list(range(a)) + [100 + j for j in range(b)]
    assert m.arrays()["terminated"].tolist() == [0.0] * a + [1.0] * b
    # Os buffers de origem não são alterados (RaE não pode corromper D_πi).
    assert x.arrays()["reward"].tolist() == list(range(a)) and len(y) == b


# --------------------------------------------------------------------------- Samplers


@FAST
@given(
    n_online=st.integers(1, 50),
    n_offline=st.integers(1, 50),
    b_on=st.integers(1, 64),
    b_off=st.integers(1, 64),
    seed=st.integers(0, 1000),
)
def test_symmetric_sampler_composition_is_exact(n_online, n_offline, b_on, b_off, seed):
    """C4/C7: cada batch tem exatamente b_on transições online seguidas de b_off offline."""
    online, offline = (
        ReplayBuffer(n_online, 1, 1, seed=seed),
        ReplayBuffer(n_offline, 1, 1, seed=seed + 1),
    )
    for _i in range(n_online):
        online.add([1], [0], 1.0, [1], False)
    for _i in range(n_offline):
        offline.add([-1], [0], -1.0, [-1], False)
    b = SymmetricSampler(online, offline, b_on, b_off).sample()
    assert len(b) == b_on + b_off
    assert torch.all(b.reward[:b_on] == 1.0) and torch.all(b.reward[b_on:] == -1.0)


@FAST
@given(size=st.integers(1, 40), batch=st.integers(1, 128))
def test_uniform_sampler_never_reads_unwritten_slots(size, batch):
    buf = ReplayBuffer(64, 1, 1)
    for i in range(size):
        buf.add([i], [0], 1.0, [i], False)  # slots não escritos têm recompensa 0
    assert torch.all(UniformSampler(buf, batch).sample().reward == 1.0)


def test_uniform_sampler_is_statistically_uniform():
    """Teste χ² de uniformidade dos índices amostrados (20 bins, α = 0.001)."""
    buf = ReplayBuffer(20, 1, 1, seed=0)
    for i in range(20):
        buf.add([i], [0], float(i), [i], False)
    counts = np.bincount(buf.sample(200_000).reward.long().numpy(), minlength=20)
    expected = 200_000 / 20
    chi2 = ((counts - expected) ** 2 / expected).sum()
    assert chi2 < 43.82  # quantil 0.999 de χ²(19)


# --------------------------------------------------------------------------- Núcleo do SAC


@FAST
@given(
    obs=st.lists(st.lists(finite, min_size=3, max_size=3), min_size=1, max_size=16),
    seed=st.integers(0, 2**16),
    layer_norm=st.booleans(),
)
def test_actor_outputs_are_valid_for_any_finite_observation(obs, seed, layer_norm):
    torch.manual_seed(seed)
    actor = SquashedGaussianActor(3, 2, NetworkConfig((16,), layer_norm=layer_norm))
    o = torch.tensor(obs, dtype=torch.float32)
    action, log_prob, mean_action = actor.sample(o)
    mean, log_std = actor(o)
    assert action.shape == (len(obs), 2) and log_prob.shape == (len(obs),)
    assert torch.all(action.abs() <= 1) and torch.all(mean_action.abs() <= 1)
    assert torch.isfinite(log_prob).all()
    assert torch.all(log_std >= actor.log_std_min) and torch.all(log_std <= actor.log_std_max)
    assert torch.equal(mean_action, torch.tanh(mean))


@FAST
@given(tau=st.floats(0, 1), seed=st.integers(0, 1000))
def test_soft_update_is_convex_combination(tau, seed):
    torch.manual_seed(seed)
    net = NetworkConfig((8,))
    agent = SACAgent(2, 1, SACConfig(tau=tau, actor_net=net, critic_net=net))
    with torch.no_grad():
        for p in agent.critic_target.parameters():
            p.add_(torch.randn_like(p))
    t0 = [p.detach().clone() for p in agent.critic_target.parameters()]
    agent.soft_update_targets()
    for p, t, old in zip(
        agent.critic.parameters(), agent.critic_target.parameters(), t0, strict=True
    ):
        lo, hi = torch.minimum(p, old), torch.maximum(p, old)
        assert torch.all(t >= lo - 1e-6) and torch.all(t <= hi + 1e-6)
        assert torch.allclose(t, tau * p + (1 - tau) * old, atol=1e-6)


@FAST
@given(
    log_prob=st.lists(st.floats(-20, 20, width=32), min_size=1, max_size=32),
    target=st.floats(-6, 6),
    alpha=st.floats(1e-3, 10),
)
def test_temperature_moves_alpha_toward_target_entropy(log_prob, target, alpha):
    """Um passo de gradiente aumenta α se H < H̄ e diminui se H > H̄ (sinal de -(H - H̄))."""
    temp = Temperature(alpha, target)
    lp = torch.tensor(log_prob)
    losses.temperature_loss(temp, lp).backward()
    entropy = -lp.mean().item()
    grad = temp.log_alpha.grad.item()
    if abs(entropy - target) > 1e-4:
        # descida de gradiente: Δ log α = -lr·grad, então sinal(Δ) = sinal(H̄ - H)
        assert math.copysign(1, -grad) == math.copysign(1, target - entropy)


@FAST
@given(
    reward=st.lists(finite, min_size=4, max_size=4),
    gamma=st.floats(0, 0.999),
    alpha=st.floats(0, 5),
)
def test_td_target_is_affine_in_reward_and_exact_on_terminals(reward, gamma, alpha):
    from saclab.core.batch import Batch
    from saclab.core.networks import TwinCritic

    torch.manual_seed(0)
    actor, target = (
        SquashedGaussianActor(2, 1, NetworkConfig((8,))),
        TwinCritic(2, 1, NetworkConfig((8,))),
    )
    r = torch.tensor(reward)
    d = torch.tensor([1.0, 0.0, 1.0, 0.0])
    obs = torch.randn(4, 2)
    b0 = Batch(obs, torch.zeros(4, 1), torch.zeros(4), obs, d)
    b1 = Batch(obs, torch.zeros(4, 1), r, obs, d)
    torch.manual_seed(1)
    y0 = losses.td_target(b0, actor, target, torch.tensor(alpha), gamma)
    torch.manual_seed(1)
    y1 = losses.td_target(b1, actor, target, torch.tensor(alpha), gamma)
    assert torch.allclose(y1 - y0, r, atol=1e-3)
    assert torch.equal(y1[d == 1], r[d == 1])


# --------------------------------------------------------------------------- Variantes e configuração

components = st.sampled_from(list(Component))
ops = st.lists(st.tuples(st.sampled_from("+-"), components), max_size=8)


@FAST
@given(base=st.sampled_from(sorted(NAMED_VARIANTS)), ops=ops)
def test_variant_algebra_invariants(base, ops):
    expr = base + "".join(f"{op}{c.value}" for op, c in ops)
    result = resolve_variant(expr)
    assert result <= FULL_METHOD
    # Não existe burst offline sem reset (C3 ⇒ C2).
    assert Component.RESET_OFFLINE_STEPS not in result or Component.RESETS in result
    # Semântica de conjunto: aplicar as operações em ordem a partir da base.
    expected = set(NAMED_VARIANTS[base])
    for op, c in ops:
        (expected.add if op == "+" else expected.discard)(c)
    if Component.RESETS not in expected:
        expected.discard(Component.RESET_OFFLINE_STEPS)
    assert result == expected
    assert resolve_variant(expr) == result  # determinística


@FAST
@given(
    variant=st.sampled_from(sorted(NAMED_VARIANTS)),
    env=st.sampled_from(["pendulum", "mountaincar", "lunarlander"]),
    profile=st.sampled_from(["method", "paper", "validation"]),
    seed=st.integers(0, 100),
)
def test_run_config_roundtrip_and_symmetric_batch(variant, env, profile, seed):
    cfg = make_run_config(env, variant, seed=seed, profile=profile)
    assert RunConfig.from_dict(cfg.to_dict()) == cfg
    # Amostragem simétrica 50/50: batch offline = batch online (Tabela 3: 512/512).
    assert cfg.method.offline_batch_size == cfg.train.batch_size
    assert cfg.train.replay_ratio == 1  # C1
    ln = Component.LAYER_NORM in cfg.method.components
    assert cfg.sac.actor_net.layer_norm == cfg.sac.critic_net.layer_norm == ln


@FAST
@given(
    phases=st.lists(
        st.sets(st.sampled_from("abcdefg"), min_size=1, max_size=4), min_size=1, max_size=5
    )
)
def test_curriculum_rejects_phases_without_overlap(phases):
    """Apêndice E.2: C^i ∩ C^{i-1} ≠ ∅ para toda fase i ≥ 2."""
    ok = all(p & q for p, q in zip(phases, phases[1:], strict=False))
    built = tuple(tuple(Scenario(n) for n in sorted(p)) for p in phases)
    if ok:
        assert Curriculum(built).n_phases == len(phases)
    else:
        with pytest.raises(ValueError):
            Curriculum(built)


# --------------------------------------------------------------------------- Métricas


@FAST
@given(
    x=st.lists(st.floats(-1e6, 1e6), min_size=1, max_size=50),
    a=st.floats(0.1, 10),
    c=st.floats(-100, 100),
)
def test_iqm_properties(x, a, c):
    x = np.asarray(x)
    m = iqm(x)
    assert x.min() - 1e-6 <= m <= x.max() + 1e-6
    assert iqm(np.random.default_rng(0).permutation(x)) == pytest.approx(m)
    assert iqm(a * x + c) == pytest.approx(a * m + c, rel=1e-9, abs=1e-6 * (1 + abs(a * m + c)))


@FAST
@given(curve=st.lists(st.floats(-100, 100), min_size=2, max_size=30), thr=st.floats(-100, 100))
def test_steps_to_threshold_is_first_crossing(curve, thr):
    steps = np.arange(len(curve)) * 10.0
    c = np.asarray(curve)
    t = steps_to_threshold(steps, c, thr)
    if np.isnan(t):
        assert np.all(c < thr)
    else:
        i = int(t // 10)
        assert c[i] >= thr and np.all(c[:i] < thr)


def test_speedup_of_a_curve_against_itself_is_zero():
    from saclab.analysis.loading import RunGroup

    steps = np.arange(0, 110, 10.0)
    values = np.tile(np.linspace(0, 100, 11), (3, 1))
    g = RunGroup("x", steps, values, [0, 1, 2])
    assert speedup(g, g) == pytest.approx(0.0)


@FAST
@given(
    batch=st.integers(1, 2048),
    env=st.sampled_from(["pendulum", "lunarlander"]),
    profile=st.sampled_from(["method", "paper", "validation"]),
)
def test_batch_size_override_keeps_symmetric_sampling(batch, env, profile):
    """Mudar só o batch online (ex.: 512 do paper, ADR-09) precisa manter a proporção 50/50.

    Bug corrigido: o batch offline ficava no valor do perfil (256), gerando 512/256.
    """
    cfg = make_run_config(env, "full", profile=profile, overrides={"train.batch_size": batch})
    assert cfg.method.offline_batch_size == cfg.train.batch_size == batch
    # Um override explícito do batch offline continua sendo respeitado.
    cfg = make_run_config(
        env, "full", overrides={"train.batch_size": batch, "method.offline_batch_size": 7}
    )
    assert cfg.method.offline_batch_size == 7
