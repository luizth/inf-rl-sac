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


def test_maze_map_is_the_official_eval_map():
    from saclab.envs.registry import ANTMAZE_MEDIUM_EVAL_MAP

    minari = pytest.importorskip("minari")
    try:
        ds = minari.load_dataset("D4RL/antmaze/medium-diverse-v2")
    except Exception:
        pytest.skip("dataset D4RL/antmaze/medium-diverse-v2 não baixado")
    import json

    ev = ds.storage.metadata["eval_env_spec"]
    ev = json.loads(ev) if isinstance(ev, str) else ev
    assert ev["kwargs"]["maze_map"] == ANTMAZE_MEDIUM_EVAL_MAP


def test_start_and_goal_are_fixed():
    env = get_spec("antmaze_medium").make_single().env.env
    starts, goals = [], []
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        starts.append(obs["achieved_goal"])
        goals.append(obs["desired_goal"])
    # Só o ruído de posição do Gymnasium-Robotics (±0,25 célula, célula = 4).
    assert np.ptp(starts, axis=0).max() < 2.0 and np.ptp(goals, axis=0).max() < 2.0
    assert np.linalg.norm(np.mean(goals, 0) - np.mean(starts, 0)) > 20


def test_umaze_spec_matches_official_eval_protocol():
    from saclab.envs.registry import ANTMAZE_UMAZE_EVAL_MAP

    env = get_spec("antmaze_umaze").make(seed=0)
    assert env.observation_space.shape == (31,)
    inner = get_spec("antmaze_umaze").make_single().env.env
    assert inner.spec.max_episode_steps == 700
    starts, goals = [], []
    for seed in range(5):
        obs, _ = inner.reset(seed=seed)
        starts.append(obs["achieved_goal"])
        goals.append(obs["desired_goal"])
    # Pontas do U (célula = 4, origem no centro do mapa 5x5): início em (3, 1), objetivo em (1, 1).
    np.testing.assert_allclose(np.mean(starts, 0), [-4.0, -4.0], atol=1.5)
    np.testing.assert_allclose(np.mean(goals, 0), [-4.0, 4.0], atol=1.5)

    minari = pytest.importorskip("minari")
    try:
        ds = minari.load_dataset("D4RL/antmaze/umaze-diverse-v2")
    except Exception:
        pytest.skip("dataset D4RL/antmaze/umaze-diverse-v2 não baixado")
    import json

    spec = ds.storage.metadata["env_spec"]
    spec = json.loads(spec) if isinstance(spec, str) else spec
    walls = [[int(c == 1) for c in row] for row in ANTMAZE_UMAZE_EVAL_MAP]
    assert (
        spec["kwargs"]["maze_map"] == walls
    )  # mesmas paredes do labirinto em que o dataset foi gerado
    assert spec["max_episode_steps"] == 700
    # O 1º episódio do dataset começa na célula de início do D4RL, a mesma do env.
    np.testing.assert_allclose(ds[0].observations["achieved_goal"][0], np.mean(starts, 0), atol=1.5)
