import numpy as np

from adroit_pen_sac.env import ACTION_DIM, ENV_ID, MAX_EPISODE_STEPS, OBSERVATION_DIM, make_pen_env


def test_pen_environment_spaces_reset_and_step():
    env = make_pen_env()
    try:
        observation, _ = env.reset(seed=7)
        assert env.spec.id == ENV_ID
        assert env.observation_space.shape == (OBSERVATION_DIM,)
        assert env.action_space.shape == (ACTION_DIM,)
        assert env.action_space.low.min() == -1.0
        assert env.action_space.high.max() == 1.0
        assert env.observation_space.contains(observation)

        observation, reward, terminated, truncated, info = env.step(
            np.zeros(ACTION_DIM, dtype=np.float32)
        )
        assert env.observation_space.contains(observation)
        assert np.isfinite(reward)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info["success"], (bool, np.bool_))
        assert info["episode_success"] is False
    finally:
        env.close()


def test_pen_episode_uses_official_time_limit():
    env = make_pen_env()
    try:
        env.reset(seed=11)
        steps = 0
        for _ in range(MAX_EPISODE_STEPS):
            steps += 1
            _, _, terminated, truncated, _ = env.step(np.zeros(ACTION_DIM, dtype=np.float32))
            if terminated or truncated:
                break
        assert steps == MAX_EPISODE_STEPS
        assert not terminated
        assert truncated
    finally:
        env.close()
