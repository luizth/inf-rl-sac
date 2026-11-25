"""AntMaze: a observação Dict é achatada igual no ambiente e no dataset do Minari."""

import gymnasium as gym
import numpy as np
import pytest

pytest.importorskip("gymnasium_robotics")

from saclab.data.minari_dataset import flatten_observations  # noqa: E402
from saclab.envs.registry import get_spec  # noqa: E402


def test_env_obs_is_flat_and_actions_in_unit_box():
    env = get_spec("antmaze_medium").make(seed=0)
    assert env.observation_space.shape == (31,)
    assert np.all(env.action_space.low == -1) and np.all(env.action_space.high == 1)


def test_flatten_matches_flatten_observation_wrapper():
    inner = get_spec("antmaze_medium").make_single().env.env  # sem RescaleAction e Flatten
    space = inner.observation_space
    obs, _ = inner.reset(seed=0)
    batch = {k: np.stack([v, v]) for k, v in obs.items()}
    flat = flatten_observations(space, batch)
    np.testing.assert_allclose(flat[0], gym.spaces.flatten(space, obs))


def test_reward_shift_reaches_config_and_shifts_td_target():
    import torch

    from saclab.config import NetworkConfig
    from saclab.core import losses
    from saclab.core.batch import Batch
    from saclab.core.networks import SquashedGaussianActor, TwinCritic
    from saclab.method.presets import make_run_config

    assert make_run_config("antmaze_medium", "full", profile="table3").sac.reward_shift == -1.0
    assert make_run_config("hopper", "full", profile="table3").sac.reward_shift == 0.0

    torch.manual_seed(0)
    net = NetworkConfig((16,))
    actor, critic = SquashedGaussianActor(3, 2, net), TwinCritic(3, 2, net)
    n = 4
    batch = Batch(
        obs=torch.randn(n, 3),
        action=torch.rand(n, 2) * 2 - 1,
        reward=torch.rand(n),
        next_obs=torch.randn(n, 3),
        terminated=torch.tensor([0.0, 1.0, 0.0, 1.0]),
    )
    alpha = torch.tensor(0.1)
    torch.manual_seed(1)
    y0 = losses.td_target(batch, actor, critic, alpha, 0.99)
    torch.manual_seed(1)
    y1 = losses.td_target(batch, actor, critic, alpha, 0.99, reward_shift=-1.0)
    torch.testing.assert_close(y1, y0 - 1.0)
