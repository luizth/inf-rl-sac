"""Verificação numérica: gradientes, estabilidade em ponto flutuante, quadratura e determinismo.

Ver docs/verificacao.md, Seção 3.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from saclab.analysis.metrics import auc, bootstrap_ci, iqm
from saclab.config import NetworkConfig, SACConfig
from saclab.core.agent import SACAgent
from saclab.core.batch import Batch
from saclab.core.networks import (
    SquashedGaussianActor,
    TwinCritic,
    gaussian_log_prob,
    tanh_log_det_jacobian,
)
from saclab.method.presets import make_run_config
from saclab.training.factory import build_trainer

from .helpers import constant_actor, gauss_hermite

TINY = {
    "train.total_steps": 400,
    "train.warmup_steps": 100,
    "train.eval_every": 200,
    "train.eval_episodes": 1,
    "train.batch_size": 16,
    "method.offline_batch_size": 16,
    "method.offline_episodes": 2,
    "method.reset_interval": 150,
    "method.offline_steps": 10,
    "sac.actor_net.hidden_sizes": (16,),
    "sac.critic_net.hidden_sizes": (16,),
}


# --------------------------------------------------------------------------- log-prob


def test_log_prob_gradcheck_float64():
    """∂ log π / ∂(μ, log σ, u) por diferenças finitas (torch.autograd.gradcheck)."""
    torch.manual_seed(0)
    mean = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    log_std = (torch.rand(5, 3, dtype=torch.float64) - 0.5).requires_grad_()
    u = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)

    def f(u, mean, log_std):
        return gaussian_log_prob(u, mean, log_std) - tanh_log_det_jacobian(u)

    assert torch.autograd.gradcheck(f, (u, mean, log_std), eps=1e-6, atol=1e-6)


def test_tanh_jacobian_stable_form_matches_float64_reference():
    """log(1 - tanh²u) em float32, com |u| até 40, contra a forma exata em float64."""
    u64 = torch.linspace(-40, 40, 4001, dtype=torch.float64)
    # Forma exata: log(1 - tanh² u) = log 4 - 2|u| - 2 log(1 + e^{-2|u|}).
    reference = math.log(4) - 2 * u64.abs() - 2 * torch.log1p(torch.exp(-2 * u64.abs()))
    got = tanh_log_det_jacobian(u64.float().unsqueeze(-1)).double()
    assert torch.isfinite(got).all()
    assert torch.allclose(got, reference, atol=1e-4, rtol=1e-5)
    # A forma ingênua em float32 colapsa: tanh(u) = ±1 exatamente para |u| ≳ 9.
    naive = torch.log(1 - torch.tanh(u64.float()).pow(2))
    assert torch.isinf(naive).any()
    # Com o ε da SpinningUp (log(1 - tanh² + 1e-6)) o erro chega a dezenas de nats.
    eps_naive = torch.log(1 - torch.tanh(u64.float()).pow(2) + 1e-6).double()
    assert (eps_naive - reference).abs().max() > 10


def test_actor_finite_log_prob_and_gradients_under_saturation():
    """Média pré-tanh enorme: a = ±1 em float32, mas log π e gradientes continuam finitos."""
    actor = constant_actor(30.0, -5.0, act_dim=2, obs_dim=3)
    for p in actor.parameters():
        p.requires_grad_(True)
    action, log_prob, mean_action = actor.sample(torch.randn(64, 3))
    assert torch.all(action.abs() <= 1) and torch.all(mean_action.abs() <= 1)
    assert torch.isfinite(log_prob).all()
    log_prob.mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in actor.parameters())


def test_policy_density_integrates_to_one():
    """∫_{-1}^{1} π(a) da = 1 com π(a) = N(atanh a; μ, σ) / (1 - a²), em 1D.

    Regra do trapézio no espaço da ação, com nós a = tanh(u) mais densos perto de ±1,
    onde a densidade de uma política larga se concentra.
    """
    for mu, sigma in [(0.0, 0.3), (1.5, 0.8), (-0.4, 2.5)]:
        u = np.linspace(-18, 18, 2_000_001)
        a = np.tanh(u)
        log_n = gaussian_log_prob(
            torch.tensor(u).unsqueeze(-1),
            torch.tensor([[mu]], dtype=torch.float64),
            torch.tensor([[math.log(sigma)]], dtype=torch.float64),
        ).numpy()
        log_j = tanh_log_det_jacobian(torch.tensor(u).unsqueeze(-1)).numpy()
        density = np.exp(log_n - log_j)
        assert np.trapezoid(density, a) == pytest.approx(1.0, abs=2e-3)


def test_monte_carlo_entropy_matches_quadrature():
    """H(π) = -E[log π(ã)] estimado pelo código vs. quadratura de Gauss–Hermite."""
    mu, sigma = 0.4, 0.7
    actor = constant_actor(mu, math.log(sigma))
    torch.manual_seed(0)
    _, log_prob, _ = actor.sample(torch.zeros(400_000, 1))
    x, w = gauss_hermite()
    u = mu + sigma * x
    log_p = (
        -0.5 * x**2
        - math.log(sigma)
        - 0.5 * math.log(2 * math.pi)
        - 2 * (math.log(2) - u - np.logaddexp(0, -2 * u))
    )
    h_quad = -float(np.sum(w * log_p))
    stderr = log_prob.std().item() / math.sqrt(len(log_prob))
    assert abs(-log_prob.mean().item() - h_quad) < 4 * stderr


def test_reparameterized_gradient_is_unbiased():
    """∇_μ E[tanh(μ + σε)] = E[1 - tanh²(u)] e ∇_{log σ} = E[(1 - tanh²u) σ ε].

    Gradiente pela amostra reparametrizada do ator (Monte Carlo) vs. quadratura.
    """
    mu, sigma = 0.3, 0.9
    actor = constant_actor(mu, math.log(sigma))
    last = actor.body[-1]
    n = 400_000
    torch.manual_seed(0)
    action, _, _ = actor.sample(torch.zeros(n, 1))
    action.mean().backward()
    x, w = gauss_hermite()
    u = mu + sigma * x
    sech2 = 1 - np.tanh(u) ** 2
    d_mu = float(np.sum(w * sech2))
    d_logstd = float(np.sum(w * sech2 * sigma * x))
    # O viés do log σ passa pela reescala por tanh: d log σ / d raw = (hi - lo)/2 · (1 - tanh² raw).
    lo, hi = actor.log_std_min, actor.log_std_max
    raw = last.bias[1].item()
    chain = 0.5 * (hi - lo) * (1 - math.tanh(raw) ** 2)
    assert last.bias.grad[0].item() == pytest.approx(d_mu, abs=3e-3)
    assert last.bias.grad[1].item() == pytest.approx(d_logstd * chain, abs=3e-3)


def test_log_std_always_within_bounds_for_extreme_inputs():
    actor = SquashedGaussianActor(3, 2, NetworkConfig((8,)), log_std_bounds=(-5.0, 2.0))
    for scale in (1e-3, 1.0, 1e3, 1e6):
        _, log_std = actor(torch.randn(256, 3) * scale)
        assert torch.all(log_std >= -5.0) and torch.all(log_std <= 2.0)


# --------------------------------------------------------------------------- Precisão do update


def _batch(n, obs, act, scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return Batch(
        torch.randn(n, obs, generator=g),
        torch.rand(n, act, generator=g) * 2 - 1,
        torch.randn(n, generator=g) * scale,
        torch.randn(n, obs, generator=g),
        torch.randint(0, 2, (n,), generator=g).float(),
    )


def test_float32_update_matches_float64_update(monkeypatch):
    """Um passo completo do SAC em float32 e em float64 a partir dos mesmos pesos e do mesmo ruído ε."""

    def shared_noise(seed):
        g = torch.Generator().manual_seed(seed)
        return lambda x: torch.randn(x.shape, generator=g).to(x.dtype)

    torch.manual_seed(0)
    cfg = SACConfig(actor_net=NetworkConfig((32,)), critic_net=NetworkConfig((32,)))
    a32 = SACAgent(4, 2, cfg)
    a64 = SACAgent(4, 2, cfg)
    a64.load_state_dict(a32.state_dict())
    for m in (a64.actor, a64.critic, a64.critic_target):
        m.double()
    a64.temperature.double()
    a64.actor_opt = torch.optim.Adam(a64.actor.parameters(), lr=cfg.actor_lr)
    a64.critic_opt = torch.optim.Adam(a64.critic.parameters(), lr=cfg.critic_lr)
    a64.alpha_opt = torch.optim.Adam([a64.temperature.log_alpha], lr=cfg.alpha_lr)
    b32 = _batch(128, 4, 2)
    b64 = Batch(
        *(t.double() for t in (b32.obs, b32.action, b32.reward, b32.next_obs, b32.terminated))
    )
    monkeypatch.setattr(torch, "randn_like", shared_noise(1))
    i32 = a32.update(b32)
    monkeypatch.setattr(torch, "randn_like", shared_noise(1))
    i64 = a64.update(b64)
    assert i32.critic_loss == pytest.approx(i64.critic_loss, rel=1e-4)
    assert i32.actor_loss == pytest.approx(i64.actor_loss, rel=1e-4, abs=1e-5)
    for p32, p64 in zip(a32.critic.parameters(), a64.critic.parameters(), strict=True):
        assert torch.allclose(p32.double(), p64, atol=1e-5)


@pytest.mark.parametrize("layer_norm", [False, True])
def test_long_update_sequence_stays_finite_with_large_rewards(layer_norm):
    torch.manual_seed(0)
    net = NetworkConfig((32, 32), layer_norm=layer_norm)
    agent = SACAgent(4, 2, SACConfig(actor_net=net, critic_net=net, actor_lr=5e-4, critic_lr=5e-4))
    for i in range(300):
        info = agent.update(_batch(64, 4, 2, scale=1e3, seed=i))
        assert all(math.isfinite(v) for v in vars(info).values())
    assert all(torch.isfinite(p).all() for p in agent.critic.parameters())


def test_layer_norm_bounds_q_extrapolation_on_out_of_distribution_inputs():
    """Com LN, |Q| em entradas 1e3× fora da escala cresce no máximo como o peso da saída;
    sem LN, cresce linearmente com a escala (motivação de C5, RLPD)."""
    torch.manual_seed(0)
    ln = TwinCritic(4, 2, NetworkConfig((64, 64), layer_norm=True))
    plain = TwinCritic(4, 2, NetworkConfig((64, 64), layer_norm=False))
    obs, act = torch.randn(256, 4), torch.rand(256, 2) * 2 - 1
    with torch.no_grad():
        q_ln_in, q_ln_out = ln.min_q(obs, act).abs().max(), ln.min_q(obs * 1e3, act).abs().max()
        q_pl_in, q_pl_out = (
            plain.min_q(obs, act).abs().max(),
            plain.min_q(obs * 1e3, act).abs().max(),
        )
        bound = max(
            q.body[-1].weight.abs().sum() + q.body[-1].bias.abs() for q in (ln.q1, ln.q2)
        ).item()
    # Saída de LN + ReLU: cada feature limitada por √d·|γ| + |β| = √64 com γ=1, β=0.
    assert q_ln_out <= bound * math.sqrt(64) + 1e-4
    assert q_ln_out / q_ln_in < 10
    assert q_pl_out / q_pl_in > 100


# --------------------------------------------------------------------------- Determinismo


def _train(variant, seed, env="pendulum"):
    trainer = build_trainer(make_run_config(env, variant, seed=seed, overrides=TINY))
    summary = trainer.train()
    return trainer, summary


@pytest.mark.parametrize("variant", ["sac", "full"])
def test_training_is_bitwise_reproducible_for_a_fixed_seed(variant):
    t1, s1 = _train(variant, seed=3)
    t2, s2 = _train(variant, seed=3)
    assert [r["return_mean"] for r in t1.ctx.logger.rows["eval"]] == [
        r["return_mean"] for r in t2.ctx.logger.rows["eval"]
    ]
    for p, q in zip(t1.ctx.agent.actor.parameters(), t2.ctx.agent.actor.parameters(), strict=True):
        assert torch.equal(p, q)
    assert np.array_equal(
        t1.ctx.online_buffer.arrays()["obs"], t2.ctx.online_buffer.arrays()["obs"]
    )
    assert (s1.resets, s1.offline_steps) == (s2.resets, s2.offline_steps)


def test_different_seeds_produce_different_runs():
    t1, _ = _train("sac", seed=0)
    t2, _ = _train("sac", seed=1)
    assert not np.array_equal(
        t1.ctx.online_buffer.arrays()["action"], t2.ctx.online_buffer.arrays()["action"]
    )


# --------------------------------------------------------------------------- Métricas


def test_iqm_matches_reference_trimmed_mean():
    """IQM = média aparada de 25% (scipy.stats.trim_mean(x, 0.25), usada pelo rliable)."""
    rng = np.random.default_rng(0)
    for n in range(1, 40):
        x = rng.standard_normal(n)
        cut = int(0.25 * n)
        reference = np.sort(x)[cut : n - cut].mean()
        assert iqm(x) == pytest.approx(reference)


def test_auc_trapezoid_exact_for_linear_curve_and_bootstrap_on_constant():
    steps = np.linspace(0, 100, 11)
    assert auc(steps, 3 * steps + 1) == pytest.approx(3 * 50 + 1)
    lo, hi = bootstrap_ci(np.full(7, 2.5))
    assert lo == hi == pytest.approx(2.5)
