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
