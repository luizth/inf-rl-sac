from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import FlattenObservation, RescaleAction

from saclab.data.behavior import (
    BehaviorPolicy,
    LunarLanderHeuristic,
    MountainCarEnergyPump,
    PendulumEnergySwingUp,
)
from saclab.envs.maze import MazeGeometry
from saclab.envs.scenarios import Curriculum, Scenario, ScenarioEnv

DEFAULT_SCENARIO = Scenario("default")


@dataclass(frozen=True)
class EnvSpec:
    key: str
    gym_id: str
    success_threshold: float
    base_kwargs: dict[str, Any] = field(default_factory=dict)
    behavior_policy: Callable[[int], BehaviorPolicy] | None = None
    # Dataset pronto para D_πo: id Minari ou "d4rl:<arquivo>"; tem precedência sobre `behavior_policy`.
    offline_dataset: str | None = None
    # Grava D_πo como `.npy` lidos com mmap (MmapOfflineBuffer), em vez de `.npz` em RAM.
    # Para datasets grandes: o page cache é compartilhado entre os workers.
    offline_mmap: bool = False
    curriculum: Curriculum | None = None
    # Módulo que registra o ambiente no Gymnasium (ex.: "gymnasium_robotics"), importado sob demanda.
    gym_module: str | None = None
    # Observação achatada começa por XY do agente e XY do objetivo (AntMaze): liga as métricas de
    # distância e as trajetórias da avaliação (saclab.envs.maze).
    goal_in_obs: bool = False
    defaults: dict[str, Any] = field(default_factory=dict)
    goal_distance_reward: bool = False

    @property
    def maze(self) -> MazeGeometry | None:
        if not self.goal_in_obs:
            return None
        return MazeGeometry(self.base_kwargs["maze_map"])

    @property
    def scenarios(self) -> tuple[Scenario, ...]:
        """Distribuição de avaliação: a fase final do currículo, ou o ambiente padrão."""
        return self.curriculum.final_phase() if self.curriculum else (DEFAULT_SCENARIO,)

    def phase_scenarios(self, phase: int | None) -> tuple[Scenario, ...]:
        if self.curriculum is None or phase is None:
            return self.scenarios
        return self.curriculum.phases[phase]

    def make_single(self, scenario: Scenario = DEFAULT_SCENARIO) -> gym.Env:
        if self.gym_module is not None:
            gym.register_envs(importlib.import_module(self.gym_module))
        env = gym.make(self.gym_id, **{**self.base_kwargs, **scenario.kwargs})
        # Observação Dict (ex.: AntMaze: observation, achieved_goal, desired_goal) vira um vetor,
        # na ordem das chaves do espaço; o carregador do Minari achata o dataset na mesma ordem.
        if isinstance(env.observation_space, gym.spaces.Dict):
            env = FlattenObservation(env)
        # O agente sempre age em [-1, 1]; os limites físicos ficam encapsulados no env.
        ones = np.ones(env.action_space.shape, dtype=np.float32)
        return RescaleAction(env, -ones, ones)

    def make(self, scenarios: Sequence[Scenario] | None = None, seed: int = 0) -> ScenarioEnv:
        return ScenarioEnv(self.make_single, scenarios or self.scenarios, seed=seed)


_WIND = {"enable_wind": True}
LUNAR_SCENARIOS = {
    "calm": Scenario("calm", {}),
    "breeze": Scenario("breeze", {**_WIND, "wind_power": 5.0, "turbulence_power": 0.5}),
    "windy": Scenario("windy", {**_WIND, "wind_power": 10.0, "turbulence_power": 1.0}),
    "gusty": Scenario("gusty", {**_WIND, "wind_power": 15.0, "turbulence_power": 1.5}),
    "heavy": Scenario(
        "heavy", {**_WIND, "gravity": -11.5, "wind_power": 10.0, "turbulence_power": 1.0}
    ),
    "storm": Scenario("storm", {**_WIND, "wind_power": 20.0, "turbulence_power": 2.0}),
    # Fora do currículo e acima da faixa documentada do Gymnasium (vento <= 20): o agente principal
    # generaliza para `storm`, mas falha aqui. É o "cenário em que o agente falha" do fine-tuning.
    "gale": Scenario("gale", {**_WIND, "wind_power": 40.0, "turbulence_power": 3.0}),
}
_L = LUNAR_SCENARIOS
LUNAR_CURRICULUM = Curriculum(
    phases=(
        (_L["calm"],),
        (_L["calm"], _L["breeze"], _L["windy"]),
        (_L["calm"], _L["breeze"], _L["windy"], _L["gusty"], _L["heavy"]),
    )
)


_R, _G = "r", "g"
ANTMAZE_MEDIUM_EVAL_MAP = [
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, _R, 0, 1, 1, 0, 0, 1],
    [1, 0, 0, 1, 0, 0, 0, 1],
    [1, 1, 0, 0, 0, 1, 1, 1],
    [1, 0, 0, 1, 0, 0, 0, 1],
    [1, 0, 1, 0, 0, 1, 0, 1],
    [1, 0, 0, 0, 1, 0, _G, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
]
# Desvio declarado: as paredes são as do `env_spec` do D4RL/antmaze/umaze-diverse-v2 (corredor na
# coluna 3), não as do `eval_env_spec`, que espelha o labirinto (corredor na coluna 1) e deixa o dataset
# fora do caminho até o objetivo (todos os U-Maze do Minari têm esse problema; medium e large não).
# Início e objetivo nas pontas do U, como no U_MAZE_TEST do D4RL: o 1º episódio do dataset começa em
# (3, 1), a célula R do D4RL com o eixo y invertido no Gymnasium-Robotics.
ANTMAZE_UMAZE_EVAL_MAP = [
    [1, 1, 1, 1, 1],
    [1, _G, 0, 0, 1],
    [1, 1, 1, 0, 1],
    [1, _R, 0, 0, 1],
    [1, 1, 1, 1, 1],
]


ENV_SPECS: dict[str, EnvSpec] = {
    "pendulum": EnvSpec(
        key="pendulum",
        gym_id="Pendulum-v1",
        success_threshold=-200.0,
        behavior_policy=lambda seed: PendulumEnergySwingUp(noise=0.8, energy_gain=0.2, seed=seed),
        defaults=dict(
            total_steps=20_000,
            warmup_steps=1_000,
            eval_every=1_000,
            eval_episodes=10,
            reset_interval=5_000,
            offline_steps=2_000,
            offline_episodes=50,
        ),
    ),
    "mountaincar": EnvSpec(
        key="mountaincar",
        gym_id="MountainCarContinuous-v0",
        success_threshold=90.0,
        behavior_policy=lambda seed: MountainCarEnergyPump(
            noise=0.3, magnitude=0.4, random_prob=0.6, seed=seed
        ),
        defaults=dict(
            total_steps=50_000,
            warmup_steps=5_000,
            eval_every=2_500,
            eval_episodes=5,
            reset_interval=12_500,
            offline_steps=3_200,
            offline_episodes=50,
        ),
    ),
    "lunarlander": EnvSpec(
        key="lunarlander",
        gym_id="LunarLander-v3",
        base_kwargs={"continuous": True},
        success_threshold=200.0,
        behavior_policy=lambda seed: LunarLanderHeuristic(noise=0.3, random_prob=0.2, seed=seed),
        curriculum=LUNAR_CURRICULUM,
        defaults=dict(
            total_steps=100_000,
            warmup_steps=5_000,
            eval_every=5_000,
            eval_episodes=10,
            reset_interval=25_000,
            offline_steps=6_400,
            offline_episodes=100,
            max_steps_per_phase=33_000,
        ),
    ),
    # Apêndice G (Tab. 4): 100k amostras, D_πo = Minari "medium", sem currículo.
    # Hiperparâmetros do método vêm da Tab. 3; os específicos do futebol (repetição de ação,
    # 300 passos por episódio, currículo) não se aplicam ao MuJoCo (ADR-19).
    "hopper": EnvSpec(
        key="hopper",
        gym_id="Hopper-v5",
        success_threshold=1_000.0,
        offline_dataset="mujoco/hopper/medium-v0",
        defaults=dict(
            total_steps=100_000,
            warmup_steps=25_000,
            eval_every=5_000,
            eval_episodes=10,
            reset_interval=100_000,
            offline_steps=6_400,
            offline_episodes=0,
        ),
    ),
    # Mesmo protocolo com o D4RL medium v2 original, que o paper cita (retorno 1422 contra 2818 do
    # Minari). O D4RL foi gerado no Hopper-v3 (mujoco-py); as 11 observações coincidem com o v5.
    "hopper_d4rl": EnvSpec(
        key="hopper_d4rl",
        gym_id="Hopper-v5",
        success_threshold=1_000.0,
        offline_dataset="d4rl:hopper_medium-v2",
        defaults=dict(
            total_steps=100_000,
            warmup_steps=25_000,
            eval_every=5_000,
            eval_episodes=10,
            reset_interval=100_000,
            offline_steps=6_400,
            offline_episodes=0,
        ),
    ),
    # Mesmo corpo do Humanoid (348 dims de observação, 17 de ação), outra tarefa: levantar do chão,
    # sem término antecipado (todo episódio tem 1000 passos). Separa "alta dimensão" de algo
    # específico do Humanoid. Mesmo protocolo da entrada "humanoid"; D_πo é o Minari medium.
    "humanoidstandup": EnvSpec(
        key="humanoidstandup",
        gym_id="HumanoidStandup-v5",
        success_threshold=100_000.0,  # só para "passos até limiar"
        offline_dataset="mujoco/humanoidstandup/medium-v0",
        offline_mmap=True,
        defaults=dict(
            total_steps=100_000,
            warmup_steps=25_000,
            eval_every=5_000,
            eval_episodes=10,
            reset_interval=100_000,
            offline_steps=6_400,
            offline_episodes=0,
        ),
    ),
    # Tab. 4, linha Humanoid. O D4RL não tem Humanoid: D_πo é o Minari medium (999k transições,
    # 348 dims). Em float32 no ReplayBuffer seriam 2,8 GB por processo; o mmap divide o dataset
    # entre os workers (docs/handoff/humanoid-hetzner.md, seção 2).
    "humanoid": EnvSpec(
        key="humanoid",
        gym_id="Humanoid-v5",
        success_threshold=5_000.0,  # só para "passos até limiar"; não entra na Tab. 4
        offline_dataset="mujoco/humanoid/medium-v0",
        offline_mmap=True,
        defaults=dict(
            total_steps=100_000,
            warmup_steps=25_000,
            eval_every=5_000,
            eval_episodes=10,
            reset_interval=100_000,
            offline_steps=6_400,
            offline_episodes=0,
        ),
    ),
    # Variante para docs/sac-humanoid.md: o protocolo do TD7, que o paper cita para a Tab. 4, usa os
    # ambientes Gym v4. No v4 o custo de contato é nulo (cfrc_ext zerado) e a observação tem 376 dims.
    # Sem D_πo: serve só ao SAC.
    "humanoid_v4": EnvSpec(
        key="humanoid_v4",
        gym_id="Humanoid-v4",
        success_threshold=5_000.0,
        defaults=dict(
            total_steps=100_000,
            warmup_steps=25_000,
            eval_every=5_000,
            eval_episodes=10,
            reset_interval=100_000,
            offline_steps=6_400,
            offline_episodes=0,
        ),
    ),
    # Teste da hipótese do Apêndice G sobre o Humanoid (docs/antmaze.md): mesmo corpo do Ant,
    # horizonte longo e recompensa esparsa (1 ao chegar ao objetivo, que encerra o episódio).
    # O dataset foi gerado no AntMaze v4 (observação de 27 + 2 + 2 dims), então o env também é v4.
    # Desvio declarado: no AntMaze não há dataset "medium" de qualidade; "medium" é o tamanho do
    # labirinto, e o medium-diverse vem de um agente que chega ao objetivo em > 80% dos episódios.
    "antmaze_medium": EnvSpec(
        key="antmaze_medium",
        gym_id="AntMaze_Medium_Diverse_GR-v4",
        gym_module="gymnasium_robotics",
        # Protocolo oficial: início "r" e objetivo "g" fixos, em cantos opostos. É o BIG_MAZE_TEST
        # do D4RL e o `eval_env_spec` do próprio dataset Minari (tests/test_antmaze.py). O dataset
        # diverse, com início e objetivo variados, é usado inteiro: o objetivo está na observação.
        base_kwargs={"continuing_task": False, "maze_map": ANTMAZE_MEDIUM_EVAL_MAP},
        goal_in_obs=True,
        success_threshold=1.0,  # retorno 1 = chegou ao objetivo
        offline_dataset="D4RL/antmaze/medium-diverse-v2",
        defaults=dict(
            total_steps=300_000,  # 1º reset em 125k; com 100k nenhum reset acontece
            warmup_steps=25_000,
            eval_every=5_000,
            eval_episodes=10,
            reset_interval=100_000,
            offline_steps=6_400,
            offline_episodes=0,
            # Desvio declarado: r - 1 no alvo TD (convenção do IQL/CQL no AntMaze). Como o objetivo
            # é a única terminação, o retorno vira uma transformação afim crescente do original e
            # a política ótima não muda. Com r em [0, 1], o Q ficava dominado pelo bônus de
            # entropia (q_mean ~ 20-30 na 1ª execução em 100k, contra o máximo real de 1).
            reward_shift=-1.0,
        ),
    ),
    # Labirinto menor do piloto (docs/handoff/antmaze-umaze.md): mesmo protocolo do antmaze_medium,
    # com as paredes do dataset umaze-diverse e o limite de 700 passos do AntMaze_UMaze-v4.
    "antmaze_umaze": EnvSpec(
        key="antmaze_umaze",
        gym_id="AntMaze_UMaze-v4",
        gym_module="gymnasium_robotics",
        base_kwargs={
            "continuing_task": False,
            "maze_map": ANTMAZE_UMAZE_EVAL_MAP,
            "max_episode_steps": 700,  # igual ao registro do Gymnasium-Robotics e ao do dataset
        },
        goal_in_obs=True,
        success_threshold=1.0,
        # Mesmo desvio declarado do antmaze_medium: "umaze" é o tamanho do labirinto, não a
        # qualidade do dataset. O diverse é usado inteiro.
        offline_dataset="D4RL/antmaze/umaze-diverse-v2",
        defaults=dict(
            total_steps=300_000,
            warmup_steps=25_000,
            eval_every=5_000,
            eval_episodes=10,
            reset_interval=100_000,
            offline_steps=6_400,
            offline_episodes=0,
            reward_shift=-1.0,  # mesmo desvio declarado do antmaze_medium
        ),
    ),
    "halfcheetah": EnvSpec(
        key="halfcheetah",
        gym_id="HalfCheetah-v5",
        success_threshold=3_000.0,
        defaults=dict(
            total_steps=100_000,
            warmup_steps=5_000,
            eval_every=5_000,
            eval_episodes=10,
            reset_interval=25_000,
            offline_steps=6_400,
            offline_episodes=100,
        ),
    ),
}

# Nova tarefa para SAC online: troca a recompensa de treino pela distância em células, sem shift.
_umaze = ENV_SPECS["antmaze_umaze"]
ENV_SPECS["antmaze_umaze_distance"] = replace(
    _umaze,
    key="antmaze_umaze_distance",
    offline_dataset=None,
    defaults={**_umaze.defaults, "reward_shift": 0.0},
    goal_distance_reward=True,
)


def get_spec(key: str) -> EnvSpec:
    try:
        return ENV_SPECS[key]
    except KeyError as e:
        raise KeyError(f"ambiente desconhecido '{key}'. Disponíveis: {sorted(ENV_SPECS)}") from e
