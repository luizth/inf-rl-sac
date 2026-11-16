"""Verificação matemática e algorítmica do SAC (Apêndice A do paper, Eqs. 1–6).

Cada teste compara o código com uma derivação independente: fórmula fechada,
quadratura ou ponto fixo analítico. Ver docs/verificacao.md, Seção 2.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from saclab.config import NetworkConfig, SACConfig
from saclab.core import losses
from saclab.core.agent import SACAgent
from saclab.core.batch import Batch
from saclab.core.networks import SquashedGaussianActor, TwinCritic
from saclab.core.temperature import Temperature

from .helpers import FixedQ, constant_actor, gauss_hermite

OBS, ACT, B = 3, 2, 64
SMALL = NetworkConfig((16,))


def batch(n=B, obs=OBS, act=ACT, terminated=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    term = (
        torch.randint(0, 2, (n,), generator=g).float()
        if terminated is None
        else torch.full((n,), float(terminated))
    )
    return Batch(
        obs=torch.randn(n, obs, generator=g),
        action=torch.rand(n, act, generator=g) * 2 - 1,
        reward=torch.randn(n, generator=g),
        next_obs=torch.randn(n, obs, generator=g),
        terminated=term,
    )


# --------------------------------------------------------------------------- Eq. (4)


def test_td_target_matches_independent_float64_reference_with_mixed_termination():
    """Eq. (4): y = r + γ(1-d)(min_i Q̄_i(s', ã') - α log π(ã'|s')), d ∈ {0,1} misturado."""
    torch.manual_seed(0)
    actor = SquashedGaussianActor(OBS, ACT, SMALL)
    target = TwinCritic(OBS, ACT, SMALL)
    b = batch()
    alpha, gamma = torch.tensor(0.37), 0.97
    torch.manual_seed(11)
    y = losses.td_target(b, actor, target, alpha, gamma)

    # Referência: reamostra a mesma ã' e recalcula log π pela fórmula da densidade transformada.
    torch.manual_seed(11)
    with torch.no_grad():
        mean, log_std = actor(b.next_obs)
        eps = torch.randn_like(mean)
    u = (mean + log_std.exp() * eps).double()
    a2 = torch.tanh(u)
    logp = (
        torch.distributions.Normal(mean.double(), log_std.exp().double()).log_prob(u)
        - torch.log1p(-a2.pow(2))
    ).sum(-1)
    with torch.no_grad():
        q1, q2 = target(b.next_obs, a2.float())
    q_min = torch.minimum(q1, q2).double()
    expected = b.reward.double() + gamma * (1 - b.terminated.double()) * (q_min - 0.37 * logp)
    assert torch.allclose(y.double(), expected, atol=1e-4)
    # Transições terminais: alvo = recompensa, independentemente de s'.
    term = b.terminated.bool()
    assert term.any() and (~term).any()
    assert torch.equal(y[term], b.reward[term])


def test_td_target_uses_target_network_and_not_online_critic():
    torch.manual_seed(0)
    agent = SACAgent(OBS, ACT, SACConfig(actor_net=SMALL, critic_net=SMALL))
    b = batch(terminated=0.0)
    torch.manual_seed(3)
    y0 = losses.td_target(b, agent.actor, agent.critic_target, agent.temperature.alpha, 0.99)
    with torch.no_grad():
        for p in agent.critic.parameters():
            p.add_(1.0)  # perturba só o crítico online
    torch.manual_seed(3)
    y1 = losses.td_target(b, agent.actor, agent.critic_target, agent.temperature.alpha, 0.99)
    assert torch.equal(y0, y1)
    assert not y0.requires_grad


def test_entropy_bonus_sign_is_plus_alpha_entropy():
    """Eq. (1) do paper escreve r - αH; o correto (e implementado) é r + αH.

    ∂y/∂α = -γ(1-d) log π(ã'|s'): em média, igual a +γ·H > 0 quando a entropia é positiva.
    """
    torch.manual_seed(0)
    actor = constant_actor(0.0, math.log(0.8), act_dim=1, obs_dim=1)  # H > 0 (σ grande)
    zero_q = TwinCritic(1, 1, SMALL)
    with torch.no_grad():
        for q in (zero_q.q1, zero_q.q2):
            q.body[-1].weight.zero_()
            q.body[-1].bias.zero_()
    n = 20_000
    b = Batch(
        torch.zeros(n, 1), torch.zeros(n, 1), torch.zeros(n), torch.zeros(n, 1), torch.zeros(n)
    )
    gamma = 0.9
    torch.manual_seed(1)
    y_lo = losses.td_target(b, actor, zero_q, torch.tensor(0.1), gamma).mean()
    torch.manual_seed(1)
    y_hi = losses.td_target(b, actor, zero_q, torch.tensor(0.5), gamma).mean()
    entropy = _entropy_quadrature(0.0, 0.8)
    assert entropy > 0
    assert y_hi > y_lo
    assert (y_hi - y_lo).item() == pytest.approx(gamma * 0.4 * entropy, rel=0.03)


# --------------------------------------------------------------------------- Eq. (3)


def test_critic_loss_value_and_gradient_match_closed_form():
    """Eq. (3): L = mean((Q1-y)²) + mean((Q2-y)²); ∂L/∂Q_i = 2(Q_i - y)/N."""
    torch.manual_seed(0)
    critic = TwinCritic(OBS, ACT, SMALL)
    b = batch()
    y = torch.randn(B)
    loss, info = losses.critic_loss(critic, b, y)
    q1, q2 = critic(b.obs, b.action)
    assert loss.item() == pytest.approx(
        ((q1 - y) ** 2).mean().item() + ((q2 - y) ** 2).mean().item(), rel=1e-6
    )
    q1d, q2d = q1.detach().requires_grad_(), q2.detach().requires_grad_()
    (F.mse_loss(q1d, y) + F.mse_loss(q2d, y)).backward()
    assert torch.allclose(q1d.grad, 2 * (q1d.detach() - y) / B)
    assert torch.allclose(q2d.grad, 2 * (q2d.detach() - y) / B)
    assert info["target_mean"] == pytest.approx(y.mean().item(), rel=1e-6)


def test_clipped_double_q_takes_elementwise_minimum():
    torch.manual_seed(0)
    critic = TwinCritic(OBS, ACT, SMALL)
    b = batch()
    q1, q2 = critic(b.obs, b.action)
    m = critic.min_q(b.obs, b.action)
    assert torch.all(m <= q1) and torch.all(m <= q2)
    assert torch.all((m == q1) | (m == q2))
    # As duas Q-networks são inicializadas de forma independente (Apêndice E.1).
    assert any(
        not torch.equal(a, c)
        for a, c in zip(critic.q1.parameters(), critic.q2.parameters(), strict=True)
    )


# --------------------------------------------------------------------------- Eq. (5)


def _log_z(q_fn, alpha, grid=200_001):
    a = np.linspace(-1.0, 1.0, grid)
    return float(np.log(np.trapezoid(np.exp(q_fn(a) / alpha), a)))


def _kl_to_boltzmann(mu, sigma, q_fn, alpha, log_z):
    """KL(π_θ || π*) com π* ∝ exp(Q/α), integrado no espaço u (antes do tanh).

    Aceita arrays de μ e σ (broadcast) para a busca em grade do ótimo da família.
    """
    x, w = gauss_hermite()
    mu, sigma = np.asarray(mu, dtype=float)[..., None], np.asarray(sigma, dtype=float)[..., None]
    u = mu + sigma * x
    a = np.tanh(u)
    log_p = (
        -0.5 * x**2
        - np.log(sigma)
        - 0.5 * np.log(2 * np.pi)
        - 2 * (np.log(2) - u - np.logaddexp(0, -2 * u))
    )
    log_pstar = q_fn(a) / alpha - log_z
    out = np.sum(w * (log_p - log_pstar), axis=-1)
    return float(out) if out.ndim == 0 else out


@pytest.mark.parametrize("mu,sigma", [(0.0, 0.5), (0.8, 0.2), (-1.2, 1.1)])
def test_actor_loss_equals_alpha_kl_to_boltzmann_policy_minus_log_partition(mu, sigma):
    """Eq. (5) ⇔ L_π = α·KL(π_θ || exp(Q/α)/Z) - α log Z (melhoria de política do SAC).

    A identidade vale para qualquer θ; verificamos com Monte Carlo (código) contra quadratura.
    """
    alpha, c, k = 0.5, 0.3, 4.0

    def q_np(a):
        return -k * (a - c) ** 2

    critic = FixedQ(lambda a: (-k * (a - c) ** 2).sum(-1))
    actor = constant_actor(mu, math.log(sigma))
    n = 400_000
    obs = torch.zeros(n, 1)
    torch.manual_seed(0)
    loss, _, _ = losses.actor_loss(actor, critic, obs, torch.tensor(alpha))
    # Erro-padrão do estimador de Monte Carlo, com as mesmas amostras.
    torch.manual_seed(0)
    with torch.no_grad():
        a, logp, _ = actor.sample(obs)
        per_sample = alpha * logp - critic.min_q(obs, a)
    assert loss.item() == pytest.approx(per_sample.mean().item(), rel=1e-5)
    stderr = per_sample.std().item() / math.sqrt(n)
    log_z = _log_z(q_np, alpha)
    expected = alpha * _kl_to_boltzmann(mu, sigma, q_np, alpha, log_z) - alpha * log_z
    assert abs(loss.item() - expected) < 4 * stderr
    # Cota inferior da melhoria de política: L_π ≥ -α log Z.
    assert loss.item() >= -alpha * log_z - 4 * stderr


def test_actor_gradient_descent_converges_to_boltzmann_policy():
    """Minimizar Eq. (5) leva π_θ ao membro da família tanh-gaussiana mais próximo de π* ∝ exp(Q/α).

    π* não pertence à família, então o KL mínimo não é zero: ele é calculado por busca em
    grade com quadratura e comparado com o KL do ator treinado.
    """
    alpha, c, k = 0.5, 0.3, 4.0

    def q_np(a):
        return -k * (a - c) ** 2

    critic = FixedQ(lambda a: (-k * (a - c) ** 2).sum(-1))
    torch.manual_seed(0)
    actor = SquashedGaussianActor(1, 1, NetworkConfig((16,)))
    opt = torch.optim.Adam(actor.parameters(), lr=3e-3)
    obs = torch.zeros(512, 1)
    for _ in range(1500):
        loss, _, _ = losses.actor_loss(actor, critic, obs, torch.tensor(alpha))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        mean, log_std = actor(torch.zeros(1, 1))
    log_z = _log_z(q_np, alpha)
    mus, sigmas = np.meshgrid(np.linspace(-1, 1, 201), np.exp(np.linspace(-3, 0.5, 201)))
    kl_min = _kl_to_boltzmann(mus, sigmas, q_np, alpha, log_z).min()
    kl0 = _kl_to_boltzmann(0.0, 1.0, q_np, alpha, log_z)
    kl = _kl_to_boltzmann(mean.item(), log_std.exp().item(), q_np, alpha, log_z)
    assert kl0 > 0.1
    assert kl == pytest.approx(kl_min, abs=2e-3)


# --------------------------------------------------------------------------- Temperatura


def test_temperature_gradient_matches_closed_form():
    """L(α) = E[-α(log π + H̄)] ⇒ ∂L/∂log α = -α·(E[log π] + H̄)."""
    temp = Temperature(init_alpha=0.7, target_entropy=-2.0)
    log_prob = torch.randn(B) * 3
    losses.temperature_loss(temp, log_prob).backward()
    expected = -0.7 * (log_prob.mean() + (-2.0))
    assert temp.log_alpha.grad.item() == pytest.approx(expected.item(), rel=1e-5)


def test_temperature_is_stationary_at_target_entropy():
    temp = Temperature(init_alpha=0.3, target_entropy=-1.0)
    log_prob = torch.full((B,), 1.0)  # entropia = -E[log π] = -1 = alvo
    losses.temperature_loss(temp, log_prob).backward()
    assert temp.log_alpha.grad.item() == pytest.approx(0.0, abs=1e-7)


def test_default_target_entropy_is_minus_action_dim():
    for act in (1, 3, 6):
        assert SACAgent(2, act, SACConfig()).temperature.target_entropy == -float(act)


def test_temperature_loss_does_not_backprop_into_actor():
    actor = SquashedGaussianActor(OBS, ACT, SMALL)
    _, log_prob, _ = actor.sample(torch.randn(B, OBS))
    temp = Temperature(1.0, -ACT)
    losses.temperature_loss(temp, log_prob).backward()
    assert all(p.grad is None for p in actor.parameters())


# --------------------------------------------------------------------------- Eq. (6)


@pytest.mark.parametrize("tau", [0.0, 0.005, 0.3, 1.0])
def test_soft_update_k_steps_closed_form(tau):
    """Eq. (6) corrigida: φ̄_k = φ + (1-τ)^k (φ̄_0 - φ) com φ fixo."""
    torch.manual_seed(0)
    agent = SACAgent(OBS, ACT, SACConfig(tau=tau, actor_net=SMALL, critic_net=SMALL))
    with torch.no_grad():
        for p in agent.critic_target.parameters():
            p.copy_(torch.randn_like(p))
    t0 = [p.detach().clone() for p in agent.critic_target.parameters()]
    k = 7
    for _ in range(k):
        agent.soft_update_targets()
    for p, t, t_init in zip(
        agent.critic.parameters(), agent.critic_target.parameters(), t0, strict=True
    ):
        assert torch.allclose(t, p + (1 - tau) ** k * (t_init - p), atol=1e-6)


def test_soft_update_preserves_fixed_point_unlike_literal_paper_eq6():
    """Se φ̄ = φ, a EMA mantém φ̄ = φ. A Eq. (6) literal (ρφ̄ - (1-ρ)φ) daria (2ρ-1)φ."""
    torch.manual_seed(0)
    agent = SACAgent(OBS, ACT, SACConfig(tau=0.005, actor_net=SMALL, critic_net=SMALL))
    agent.soft_update_targets()
    for p, t in zip(agent.critic.parameters(), agent.critic_target.parameters(), strict=True):
        assert torch.allclose(p, t)
    rho = 1 - 0.005
    p = next(agent.critic.parameters())
    literal = rho * p - (1 - rho) * p
    assert not torch.allclose(literal, p)


# --------------------------------------------------------------------------- Ordem do update


def test_update_order_critic_then_actor_then_alpha_then_target():
    """Algoritmo 1 do SAC: crítico → ator (com o crítico já atualizado) → α → alvos.

    O α usado no alvo e na perda do ator é o valor *antes* do passo da temperatura.
    """
    torch.manual_seed(0)
    agent = SACAgent(OBS, ACT, SACConfig(actor_net=SMALL, critic_net=SMALL, tau=0.1))
    log: list[tuple] = []
    orig_td, orig_actor, orig_temp = losses.td_target, losses.actor_loss, losses.temperature_loss
    critic_snapshots = []

    def td(*a, **k):
        log.append(("td", float(a[3])))
        return orig_td(*a, **k)

    def act(actor, critic, obs, alpha):
        log.append(("actor", float(alpha)))
        critic_snapshots.append([p.detach().clone() for p in critic.parameters()])
        return orig_actor(actor, critic, obs, alpha)

    def temp(*a, **k):
        log.append(("alpha", None))
        return orig_temp(*a, **k)

    before = [p.detach().clone() for p in agent.critic.parameters()]
    alpha0 = agent.temperature.alpha.item()
    try:
        losses.td_target, losses.actor_loss, losses.temperature_loss = td, act, temp
        agent.update(batch(terminated=0.0))
    finally:
        losses.td_target, losses.actor_loss, losses.temperature_loss = (
            orig_td,
            orig_actor,
            orig_temp,
        )
    assert [e[0] for e in log] == ["td", "actor", "alpha"]
    assert log[0][1] == pytest.approx(alpha0) and log[1][1] == pytest.approx(alpha0)
    # O ator viu o crítico já atualizado (pesos diferentes dos de antes do update).
    assert any(not torch.equal(a, b) for a, b in zip(before, critic_snapshots[0], strict=True))
    assert agent.temperature.alpha.item() != pytest.approx(alpha0)


def test_actor_step_does_not_modify_critic_and_critic_step_does_not_modify_actor():
    torch.manual_seed(0)
    cfg = SACConfig(actor_net=SMALL, critic_net=SMALL, critic_lr=0.0, tau=0.0)
    agent = SACAgent(OBS, ACT, cfg)
    critic0 = [p.detach().clone() for p in agent.critic.parameters()]
    actor0 = [p.detach().clone() for p in agent.actor.parameters()]
    agent.update(batch(terminated=0.0))
    assert all(torch.equal(a, p) for a, p in zip(critic0, agent.critic.parameters(), strict=True))
    assert any(not torch.equal(a, p) for a, p in zip(actor0, agent.actor.parameters(), strict=True))

    cfg = SACConfig(actor_net=SMALL, critic_net=SMALL, actor_lr=0.0, tau=0.0)
    agent = SACAgent(OBS, ACT, cfg)
    actor0 = [p.detach().clone() for p in agent.actor.parameters()]
    agent.update(batch(terminated=0.0))
    assert all(torch.equal(a, p) for a, p in zip(actor0, agent.actor.parameters(), strict=True))


def test_fixed_temperature_is_not_updated():
    agent = SACAgent(OBS, ACT, SACConfig(autotune_alpha=False, init_alpha=0.2))
    info = agent.update(batch())
    assert info.alpha == pytest.approx(0.2) and info.alpha_loss == 0.0


# --------------------------------------------------------------------------- Avaliação de política


def _entropy_quadrature(mu: float, sigma: float) -> float:
    x, w = gauss_hermite()
    u = mu + sigma * x
    log_p = (
        -0.5 * x**2
        - np.log(sigma)
        - 0.5 * np.log(2 * np.pi)
        - 2 * (np.log(2) - u - np.logaddexp(0, -2 * u))
    )
    return float(-np.sum(w * log_p))


@pytest.mark.parametrize("terminal", [False, True])
def test_soft_policy_evaluation_converges_to_analytic_fixed_point(terminal):
    """Bellman suave com π fixa num MDP de um estado e recompensa constante r:

    Q* = (r + γ·α·H(π)) / (1-γ)   (contínuo),     Q* = r   (sempre terminal).
    Iteramos só Eq. (3)/(4)/(6) e comparamos com a solução analítica.
    """
    torch.manual_seed(0)
    r, alpha, gamma, mu, sigma = 1.0, 0.3, 0.8, 0.2, 0.6
    cfg = SACConfig(tau=0.05, critic_lr=3e-3, critic_net=NetworkConfig((32,)))
    agent = SACAgent(1, 1, cfg)
    actor = constant_actor(mu, math.log(sigma))
    n = 256
    b = Batch(
        obs=torch.zeros(n, 1),
        action=torch.rand(n, 1) * 2 - 1,
        reward=torch.full((n,), r),
        next_obs=torch.zeros(n, 1),
        terminated=torch.full((n,), float(terminal)),
    )
    for _ in range(3000):
        y = losses.td_target(b, actor, agent.critic_target, torch.tensor(alpha), gamma)
        loss, _ = losses.critic_loss(agent.critic, b, y)
        agent.critic_opt.zero_grad()
        loss.backward()
        agent.critic_opt.step()
        agent.soft_update_targets()
    q_star = r if terminal else (r + gamma * alpha * _entropy_quadrature(mu, sigma)) / (1 - gamma)
    with torch.no_grad():
        q1, q2 = agent.critic(b.obs, b.action)
    assert q1.mean().item() == pytest.approx(q_star, rel=0.02)
    assert q2.mean().item() == pytest.approx(q_star, rel=0.02)
