from __future__ import annotations

from typing import cast

import gymnasium as gym
import gymnasium_robotics
from saclab.envs.registry import DEFAULT_SCENARIO
from saclab.envs.scenarios import Scenario, ScenarioEnv

ENV_ID = "AdroitHandPen-v1"
OBSERVATION_DIM = 45
ACTION_DIM = 24
MAX_EPISODE_STEPS = 200

gym.register_envs(gymnasium_robotics)


class PenSuccessTracker(gym.Wrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.episode_success = False

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self.episode_success = False
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if "success" not in info:
            raise RuntimeError(f"{ENV_ID} não retornou o campo esperado info['success']")
        self.episode_success = self.episode_success or bool(info["success"])
        return (
            observation,
            reward,
            terminated,
            truncated,
            {**info, "episode_success": self.episode_success},
        )


class PenScenarioEnv(ScenarioEnv):
    @property
    def episode_success(self) -> bool:
        return cast(PenSuccessTracker, self.env).episode_success


def make_pen_env(render_mode: str | None = None) -> PenSuccessTracker:
    kwargs = {} if render_mode is None else {"render_mode": render_mode}
    return PenSuccessTracker(gym.make(ENV_ID, **kwargs))


def make_scenario_env(seed: int = 0) -> PenScenarioEnv:
    def make_for_scenario(scenario: Scenario) -> gym.Env:
        if scenario.name != DEFAULT_SCENARIO.name or scenario.kwargs:
            raise ValueError("Adroit Pen só suporta o cenário padrão neste harness")
        return make_pen_env()

    return PenScenarioEnv(
        make_fn=make_for_scenario,
        scenarios=(DEFAULT_SCENARIO,),
        seed=seed,
    )
