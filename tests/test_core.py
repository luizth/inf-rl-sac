import math

import numpy as np
import pytest
import torch

from saclab.config import NetworkConfig, SACConfig
from saclab.core import losses
from saclab.core.agent import SACAgent
from saclab.core.batch import Batch
from saclab.core.networks import SquashedGaussianActor, TwinCritic, mlp

OBS, ACT, B = 3, 2, 32


def random_batch(n=B, terminated=0.0):
    return Batch(
        obs=torch.randn(n, OBS),
        action=torch.rand(n, ACT) * 2 - 1,
        reward=torch.randn(n),
        next_obs=torch.randn(n, OBS),
        terminated=torch.full((n,), terminated),
    )


def test_mlp_layer_norm_placement():
    net = mlp(4, 1, (8, 8), layer_norm=True)
    kinds = [type(m).__name__ for m in net]
    assert kinds == ["Linear", "LayerNorm", "ReLU", "Linear", "LayerNorm", "ReLU", "Linear"]
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in mlp(4, 1, (8,), layer_norm=False))


def test_actor_sample_bounds_and_log_prob_matches_torch():
    torch.manual_seed(0)
    actor = SquashedGaussianActor(OBS, ACT, NetworkConfig((16,)))
    obs = torch.randn(64, OBS)
    action, log_prob, mean_action = actor.sample(obs)
    assert action.shape == (64, ACT) and log_prob.shape == (64,)
    assert action.abs().max() < 1 and mean_action.abs().max() < 1

    torch.manual_seed(1)
    action, log_prob, _ = actor.sample(obs)
    torch.manual_seed(1)
    mean, log_std = actor(obs)
    dist = torch.distributions.TransformedDistribution(
        torch.distributions.Normal(mean, log_std.exp()),
        [torch.distributions.transforms.TanhTransform(cache_size=1)],
    )
    expected = dist.log_prob(action).sum(-1)
    assert torch.allclose(log_prob, expected, atol=1e-3)


def test_log_std_bounds():
    actor = SquashedGaussianActor(OBS, ACT, NetworkConfig((16,)), log_std_bounds=(-5.0, 2.0))
    with torch.no_grad():
        actor.body[-1].bias.fill_(100.0)
    _, log_std = actor(torch.randn(4, OBS))
    assert torch.all(log_std <= 2.0) and torch.all(log_std >= -5.0)


def test_td_target_masks_bootstrap_on_termination():
    actor = SquashedGaussianActor(OBS, ACT, NetworkConfig((16,)))
    critic = TwinCritic(OBS, ACT, NetworkConfig((16,)))
    batch = random_batch(terminated=1.0)
    y = losses.td_target(batch, actor, critic, torch.tensor(0.2), gamma=0.99)
    assert torch.allclose(y, batch.reward)


def test_td_target_formula():
    torch.manual_seed(0)
    actor = SquashedGaussianActor(OBS, ACT, NetworkConfig((16,)))
    critic = TwinCritic(OBS, ACT, NetworkConfig((16,)))
    batch = random_batch()
    alpha, gamma = torch.tensor(0.3), 0.9
    torch.manual_seed(5)
    y = losses.td_target(batch, actor, critic, alpha, gamma)
    torch.manual_seed(5)
    with torch.no_grad():
        a2, logp2, _ = actor.sample(batch.next_obs)
        q1, q2 = critic(batch.next_obs, a2)
        expected = batch.reward + gamma * (torch.min(q1, q2) - alpha * logp2)
    assert torch.allclose(y, expected)
    assert not y.requires_grad


def test_actor_loss_gradient_does_not_require_target():
    actor = SquashedGaussianActor(OBS, ACT, NetworkConfig((16,)))
    critic = TwinCritic(OBS, ACT, NetworkConfig((16,)))
    loss, log_prob, info = losses.actor_loss(actor, critic, torch.randn(B, OBS), torch.tensor(0.1))
    loss.backward()
    assert all(p.grad is not None for p in actor.parameters())
    assert info["entropy"] == pytest.approx(-log_prob.mean().item())


def test_temperature_increases_when_entropy_below_target():
    agent = SACAgent(OBS, ACT, SACConfig(alpha_lr=0.1))
    low_entropy_log_prob = torch.full((B,), 10.0)
    for _ in range(10):
        loss = losses.temperature_loss(agent.temperature, low_entropy_log_prob)
        agent.alpha_opt.zero_grad()
        loss.backward()
        agent.alpha_opt.step()
    assert agent.temperature.alpha.item() > 1.0
    agent2 = SACAgent(OBS, ACT, SACConfig(alpha_lr=0.1))
    for _ in range(10):
        loss = losses.temperature_loss(agent2.temperature, torch.full((B,), -10.0))
        agent2.alpha_opt.zero_grad()
        loss.backward()
        agent2.alpha_opt.step()
    assert agent2.temperature.alpha.item() < 1.0


def test_agent_update_and_soft_update():
    torch.manual_seed(0)
    cfg = SACConfig(tau=0.5, actor_net=NetworkConfig((16,)), critic_net=NetworkConfig((16,)))
    agent = SACAgent(OBS, ACT, cfg)
    before = [p.clone() for p in agent.critic_target.parameters()]
    info = agent.update(random_batch())
    assert math.isfinite(info.critic_loss) and math.isfinite(info.actor_loss)
    for b, p, t in zip(
        before, agent.critic.parameters(), agent.critic_target.parameters(), strict=True
    ):
        assert torch.allclose(t, 0.5 * b + 0.5 * p, atol=1e-6)


def test_reinitialize_changes_weights_and_resets_targets():
    agent = SACAgent(
        OBS, ACT, SACConfig(actor_net=NetworkConfig((16,)), critic_net=NetworkConfig((16,)))
    )
    agent.update(random_batch())
    old_actor = [p.clone() for p in agent.actor.parameters()]
    log_alpha = agent.temperature.log_alpha.item()
    agent.reinitialize()
    assert any(
        not torch.equal(a, b) for a, b in zip(old_actor, agent.actor.parameters(), strict=True)
    )
    for p, t in zip(agent.critic.parameters(), agent.critic_target.parameters(), strict=True):
        assert torch.equal(p, t)
    assert agent.temperature.log_alpha.item() == log_alpha
    agent.reinitialize(reset_temperature=True)
    assert agent.temperature.log_alpha.item() == pytest.approx(0.0)


def test_act_shapes():
    agent = SACAgent(OBS, ACT, SACConfig())
    a = agent.act(np.zeros(OBS, dtype=np.float32))
    assert a.shape == (ACT,) and np.all(np.abs(a) <= 1)
    assert np.allclose(agent.act(np.zeros(OBS), True), agent.act(np.zeros(OBS), True))
