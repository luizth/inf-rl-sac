# 4. Código (C4 nível 4): design das classes

Este nível fixa nomes, assinaturas e responsabilidades. A implementação deve seguir estas interfaces. Mudanças de interface atualizam este documento.

## 4.1 Árvore de módulos

```text
src/saclab/
├── config.py                 # Component, NetworkConfig, SACConfig, TrainConfig, MethodConfig, RunConfig
├── core/                     # SAC puro: só importa config.py
│   ├── batch.py              # Batch (contrato de entrada do agente)
│   ├── networks.py           # mlp(), SquashedGaussianActor, QNetwork, TwinCritic
│   ├── losses.py             # td_target(), critic_loss(), actor_loss(), temperature_loss()
│   ├── temperature.py        # Temperature
│   └── agent.py              # SACAgent, UpdateInfo
├── data/
│   ├── replay_buffer.py      # ReplayBuffer
│   ├── samplers.py           # Sampler, UniformSampler, SymmetricSampler
│   ├── behavior.py           # BehaviorPolicy e heurísticas sub-ótimas
│   └── datasets.py           # collect_dataset(), load_or_collect()
├── envs/
│   ├── scenarios.py          # Scenario, Curriculum, ScenarioEnv
│   └── registry.py           # EnvSpec, ENV_SPECS, get_spec()
├── method/
│   ├── components.py         # FULL_METHOD, PAPER_VARIANTS, resolve_variant()
│   ├── hooks.py              # TrainingHook (interface)
│   ├── offline_data.py       # OfflineDataHook          (C4)
│   ├── resets.py             # HardResetHook            (C2 + C3)
│   ├── curriculum.py         # CurriculumHook           (C6)
│   ├── fine_tuning.py        # ReplayAcrossExperimentsHook, finetune()  (C7)
│   └── presets.py            # make_run_config(), build_hooks()
├── training/
│   ├── context.py            # TrainingContext, Counters
│   ├── trainer.py            # Trainer
│   ├── evaluator.py          # evaluate(), EvalResult
│   ├── logger.py             # RunLogger
│   └── factory.py            # build_trainer()
├── experiments/
│   ├── spec.py               # RunSpec, ExperimentSpec
│   ├── runner.py             # run_one(), run_experiment()
│   └── baselines/
│       ├── sb3.py            # run_sb3_sac()
│       └── torchrl.py        # run_torchrl_sac()
├── analysis/
│   ├── loading.py            # RunGroup, load_experiment()
│   ├── metrics.py            # iqm, bootstrap_ci, auc, steps_to_threshold, speedup
│   ├── plots.py              # plot_learning_curves, plot_final_iqm, plot_diagnostics
│   └── report.py             # summary_table()
└── cli.py                    # saclab train | collect | ablation | baseline | plot
```

## 4.2 Diagrama de classes

```mermaid
classDiagram
    direction LR

    class SACAgent {
        +actor: SquashedGaussianActor
        +critic: TwinCritic
        +critic_target: TwinCritic
        +temperature: Temperature
        +act(obs, deterministic) ndarray
        +update(batch) UpdateInfo
        +reinitialize(reset_temperature)
        +soft_update_targets()
    }
    class SquashedGaussianActor {
        +forward(obs) mean, log_std
        +sample(obs) action, log_prob, mean_action
    }
    class TwinCritic {
        +q1: QNetwork
        +q2: QNetwork
        +forward(obs, act) q1, q2
        +min_q(obs, act) Tensor
    }
    class QNetwork {
        +forward(obs, act) Tensor
    }
    class Temperature {
        +log_alpha: Parameter
        +target_entropy: float
        +learnable: bool
        +alpha Tensor
    }
    SACAgent *-- SquashedGaussianActor
    SACAgent *-- TwinCritic : critic, critic_target
    SACAgent *-- Temperature
    TwinCritic *-- QNetwork

    class Batch {
        +obs, action, reward, next_obs, terminated
        +concat(other) Batch
    }
    class ReplayBuffer {
        +add(obs, action, reward, next_obs, terminated)
        +sample(n, device) Batch
        +save(path) / load(path)
        +merge(other) ReplayBuffer
    }
    class Sampler {
        <<interface>>
        +sample() Batch
    }
    class UniformSampler
    class SymmetricSampler {
        +online: ReplayBuffer
        +offline: ReplayBuffer
    }
    Sampler <|.. UniformSampler
    Sampler <|.. SymmetricSampler
    UniformSampler o-- ReplayBuffer
    SymmetricSampler o-- ReplayBuffer
    Sampler ..> Batch

    class TrainingHook {
        <<interface>>
        +on_train_start(ctx)
        +on_env_step(ctx, transition)
        +on_episode_end(ctx, episode)
        +after_update(ctx, info)
        +on_reset(ctx)
        +on_phase_change(ctx, phase)
    }
    class OfflineDataHook
    class HardResetHook
    class CurriculumHook
    TrainingHook <|-- OfflineDataHook
    TrainingHook <|-- HardResetHook
    TrainingHook <|-- CurriculumHook

    class TrainingContext {
        +agent: SACAgent
        +env: ScenarioEnv
        +online_buffer: ReplayBuffer
        +sampler: Sampler
        +counters: Counters
        +phase: int
        +emit(event, **kw)
        +gradient_step() UpdateInfo
        +train_offline(n)
    }
    class Trainer {
        +ctx: TrainingContext
        +train() TrainingSummary
    }
    Trainer *-- TrainingContext
    TrainingContext o-- SACAgent
    TrainingContext o-- Sampler
    TrainingContext o-- "0..*" TrainingHook
    TrainingContext o-- RunLogger

    class EnvSpec {
        +key, gym_id, base_kwargs
        +curriculum: Curriculum
        +success_threshold: float
        +behavior_policy() BehaviorPolicy
        +defaults: dict
        +make(scenarios, seed) ScenarioEnv
    }
    class Curriculum {
        +phases: list~list~Scenario~~
        +threshold: float
        +final_phase() list~Scenario~
    }
    class ScenarioEnv {
        +set_scenarios(scenarios)
        +reset(seed) obs, info
        +step(action)
    }
    EnvSpec o-- Curriculum
    EnvSpec ..> ScenarioEnv
    CurriculumHook ..> ScenarioEnv : set_scenarios
    OfflineDataHook ..> SymmetricSampler : cria
    HardResetHook ..> SACAgent : reinitialize
```

## 4.3 Assinaturas e contratos

### `config.py`

```python
@dataclass
class NetworkConfig:
    hidden_sizes: tuple[int, ...] = (256, 256)
    layer_norm: bool = False                      # C5

@dataclass
class SACConfig:
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    init_alpha: float = 1.0
    autotune_alpha: bool = True
    target_entropy: float | None = None           # None → -dim(A)
    log_std_bounds: tuple[float, float] = (-5.0, 2.0)
    actor_net: NetworkConfig = NetworkConfig()
    critic_net: NetworkConfig = NetworkConfig()

@dataclass
class TrainConfig:
    total_steps: int
    warmup_steps: int                              # ações aleatórias iniciais
    batch_size: int = 256                          # batch online
    replay_ratio: int = 1                          # C1
    buffer_size: int = 1_000_000
    eval_every: int = 5_000
    eval_episodes: int = 10
    log_updates_every: int = 500
    seed: int = 0
    device: str = "cpu"

@dataclass
class MethodConfig:
    components: frozenset[Component] = frozenset()
    offline_batch_size: int | None = None          # None → igual ao batch online (50/50)
    offline_episodes: int = 100
    drop_offline_after_first_reset: bool = True
    reset_interval: int = 20_000                   # em passos de gradiente online
    offline_steps: int = 6_400                     # C3
    reset_temperature: bool = False
    curriculum_window: int = 20                    # episódios na média de sucesso
    max_steps_per_phase: int | None = None         # avanço forçado (orçamento pequeno)

@dataclass
class RunConfig:
    env_key: str
    variant: str
    sac: SACConfig
    train: TrainConfig
    method: MethodConfig
    def to_dict(self) -> dict: ...
    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig": ...
```

### `core/`

```python
def mlp(in_dim: int, out_dim: int, hidden_sizes: Sequence[int], layer_norm: bool) -> nn.Sequential
    # Linear → [LayerNorm] → ReLU por camada oculta; última camada linear sem ativação.

class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim, act_dim, net: NetworkConfig, log_std_bounds): ...
    def forward(self, obs) -> tuple[Tensor, Tensor]                 # mean, log_std
    def sample(self, obs) -> tuple[Tensor, Tensor, Tensor]          # ã (rsample+tanh), log π(ã|s), tanh(mean)

class QNetwork(nn.Module):
    def forward(self, obs, action) -> Tensor                        # [B]

class TwinCritic(nn.Module):
    def forward(self, obs, action) -> tuple[Tensor, Tensor]
    def min_q(self, obs, action) -> Tensor                          # clipped double-Q

class Temperature(nn.Module):
    def __init__(self, init_alpha: float, target_entropy: float, learnable: bool): ...
    @property
    def alpha(self) -> Tensor                                       # exp(log_alpha), sem gradiente

# losses.py: funções puras, uma por equação de 00-metodo.md
def td_target(batch, actor, critic_target, alpha, gamma) -> Tensor          # Eq. 4, sob no_grad
def critic_loss(critic, batch, target) -> tuple[Tensor, dict]               # Eq. 3
def actor_loss(actor, critic, obs, alpha) -> tuple[Tensor, Tensor, dict]    # Eq. 5 → (loss, log_prob, info)
def temperature_loss(temperature, log_prob) -> Tensor                       # SAC v2

@dataclass
class UpdateInfo:
    critic_loss: float; actor_loss: float; alpha_loss: float
    alpha: float; entropy: float; q_mean: float; target_mean: float

class SACAgent:
    def __init__(self, obs_dim: int, act_dim: int, cfg: SACConfig, device: str = "cpu"): ...
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray
    def update(self, batch: Batch) -> UpdateInfo
        # 1) y ← td_target; 2) passo do crítico; 3) passo do ator; 4) passo de α; 5) soft update
    def reinitialize(self, reset_temperature: bool = False) -> None
        # hard reset (C2): novos pesos para ator e críticos, alvos copiados, otimizadores recriados
    def soft_update_targets(self) -> None
```

Contratos do núcleo:

- `act()` e `update()` trabalham com ações em `[-1, 1]`. O ambiente é envolvido por `RescaleAction` no `EnvSpec`, então o agente nunca vê limites específicos do ambiente.
- `update()` não amostra dados. Recebe um `Batch` pronto. Por isso o mesmo agente serve para SAC vanilla, amostragem simétrica e passos offline.
- `reinitialize()` usa o gerador global do torch. A semente da execução determina também os pesos pós-reset.

### `core/batch.py` e `data/`

`Batch` fica em `core/` porque é o contrato de entrada de `SACAgent.update()`; assim `core` não depende de `data`.

```python
@dataclass(frozen=True)
class Batch:
    obs: Tensor; action: Tensor; reward: Tensor; next_obs: Tensor; terminated: Tensor
    def concat(self, other: "Batch") -> "Batch"
    def __len__(self) -> int

class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int, seed: int = 0): ...
    def add(self, obs, action, reward, next_obs, terminated) -> None
    def sample(self, n: int, device: str = "cpu") -> Batch
    def __len__(self) -> int
    def save(self, path: Path) -> None
    @classmethod
    def load(cls, path: Path, capacity: int | None = None, seed: int = 0) -> "ReplayBuffer"
    def merge(self, other: "ReplayBuffer") -> "ReplayBuffer"        # C7: D_{πi} ∪ D_{πi+1}

class Sampler(Protocol):
    def sample(self) -> Batch

class UniformSampler:     # SAC vanilla
    def __init__(self, buffer: ReplayBuffer, batch_size: int, device: str): ...

class SymmetricSampler:   # C4 e C7
    def __init__(self, online: ReplayBuffer, offline: ReplayBuffer,
                 online_batch_size: int, offline_batch_size: int, device: str): ...
    # sample() = online.sample(n_on).concat(offline.sample(n_off))

class BehaviorPolicy(Protocol):
    def __call__(self, obs: np.ndarray) -> np.ndarray                   # ação em [-1, 1]

def collect_dataset(spec: EnvSpec, policy: BehaviorPolicy, scenarios: list[Scenario],
                    n_episodes: int, seed: int) -> tuple[ReplayBuffer, dict]
def load_or_collect(spec: EnvSpec, phase: int | None, n_episodes: int,
                    root: Path = Path("datasets"), seed: int = 12345) -> ReplayBuffer
```

### `envs/`

```python
@dataclass(frozen=True)
class Scenario:
    name: str
    kwargs: dict                                    # repassado ao gym.make

@dataclass(frozen=True)
class Curriculum:
    phases: tuple[tuple[Scenario, ...], ...]        # C^1, C^2, ..., com sobreposição
    threshold: float = 0.9
    def final_phase(self) -> tuple[Scenario, ...]

class ScenarioEnv(gym.Env):
    # Um env por cenário, criado sob demanda e reutilizado.
    # A cada reset sorteia um cenário do conjunto ativo; info["scenario"] identifica o sorteado.
    def set_scenarios(self, scenarios: Sequence[Scenario]) -> None

@dataclass(frozen=True)
class EnvSpec:
    key: str
    gym_id: str
    base_kwargs: dict
    max_episode_steps: int
    success_threshold: float                        # retorno do episódio que conta como sucesso
    base_kwargs: dict
    behavior_policy: Callable[[int], BehaviorPolicy] | None   # π_o(seed)
    curriculum: Curriculum | None
    defaults: dict                                  # orçamento, warmup, reset_interval, offline_steps...
    scenarios: tuple[Scenario, ...]                 # propriedade: fase final (distribuição de avaliação)
    def phase_scenarios(self, phase: int | None) -> tuple[Scenario, ...]
    def make_single(self, scenario: Scenario) -> gym.Env                # gym.make + RescaleAction(-1, 1)
    def make(self, scenarios: Sequence[Scenario] | None = None, seed: int = 0) -> ScenarioEnv

ENV_SPECS: dict[str, EnvSpec]
def get_spec(key: str) -> EnvSpec
```

### `method/`

```python
class Component(StrEnum):
    LAYER_NORM = "layer_norm"                       # C5
    OFFLINE_DATA = "offline_data"                   # C4
    RESETS = "resets"                               # C2
    RESET_OFFLINE_STEPS = "reset_offline_steps"     # C3 (exige RESETS)
    CURRICULUM = "curriculum"                       # C6

FULL_METHOD: frozenset[Component]
PAPER_VARIANTS: dict[str, frozenset[Component]]     # full, no_resets, no_offline, no_curriculum, no_offline_steps, sac
def resolve_variant(name: str) -> frozenset[Component]
    # Aceita nomes de PAPER_VARIANTS e expressões "full-offline_data", "sac+resets+layer_norm".

class TrainingHook:                                 # todos os métodos são no-op por padrão
    def on_train_start(self, ctx) -> None
    def on_env_step(self, ctx, transition) -> None
    def on_episode_end(self, ctx, episode: EpisodeInfo) -> None
    def after_update(self, ctx, info: UpdateInfo) -> None
    def on_reset(self, ctx) -> None
    def on_phase_change(self, ctx, phase: int) -> None

class OfflineDataHook(TrainingHook):
    def __init__(self, dataset_provider: Callable[[int | None], ReplayBuffer],
                 offline_batch_size: int, drop_after_first_reset: bool): ...

class HardResetHook(TrainingHook):
    def __init__(self, interval: int, offline_steps: int, reset_temperature: bool): ...

class CurriculumHook(TrainingHook):
    def __init__(self, curriculum: Curriculum, window: int, max_steps_per_phase: int | None): ...

def make_run_config(env_key: str, variant: str, seed: int = 0, **overrides) -> RunConfig
def build_hooks(cfg: RunConfig, spec: EnvSpec) -> list[TrainingHook]

def finetune(previous_buffer: ReplayBuffer, spec: EnvSpec, scenario: Scenario,
             cfg: RunConfig, symmetric: bool = True, out_dir: Path | None = None
             ) -> tuple[SACAgent, ReplayBuffer]
```

### `training/`

```python
@dataclass
class Counters:
    env_steps: int = 0
    gradient_steps: int = 0                         # só updates online (base do reset_interval)
    offline_steps: int = 0                          # updates dos bursts C3
    episodes: int = 0
    resets: int = 0

class TrainingContext:
    agent: SACAgent; env: ScenarioEnv; online_buffer: ReplayBuffer; sampler: Sampler
    cfg: RunConfig; spec: EnvSpec; logger: RunLogger; hooks: list[TrainingHook]
    counters: Counters; phase: int
    def emit(self, event: str, **kwargs) -> None           # chama hook.<event>(self, **kwargs) e loga
    def gradient_step(self) -> UpdateInfo                   # sample → update → counters → after_update
    def train_offline(self, n: int) -> None                 # n updates sem env.step e sem after_update

class Trainer:
    def __init__(self, ctx: TrainingContext, eval_env: ScenarioEnv): ...
    def train(self) -> TrainingSummary

def evaluate(agent, env, episodes: int, success_threshold: float) -> EvalResult

class RunLogger:
    def __init__(self, out_dir: Path | None): ...           # None → só memória (notebook)
    def log_config(self, cfg: RunConfig) -> None
    def log_eval(self, **row) -> None
    def log_episode(self, **row) -> None
    def log_update(self, **row) -> None
    def log_event(self, **row) -> None
    def close(self) -> None

def build_trainer(cfg: RunConfig, out_dir: Path | None = None) -> Trainer
```

Contratos do motor de treino:

- `train_offline()` **não** dispara `after_update`. Sem essa regra, um burst de C3 poderia disparar outro reset recursivamente.
- `gradient_steps` conta só updates online, então `reset_interval` tem a semântica do paper ("a cada $10^5$ passos de gradiente" com RR = 1).
- A ordem dos hooks é fixa em `build_hooks`: `CurriculumHook`, `OfflineDataHook`, `HardResetHook`. O `OfflineDataHook` recebe `on_reset` antes do burst porque o `HardResetHook` emite o evento antes de chamar `train_offline`.

### `experiments/` e `analysis/`

```python
@dataclass(frozen=True)
class RunSpec:
    experiment: str; env_key: str; variant: str; seed: int; overrides: dict
    def out_dir(self, root: Path) -> Path

@dataclass(frozen=True)
class ExperimentSpec:
    name: str; env_key: str; variants: tuple[str, ...]; seeds: tuple[int, ...]; overrides: dict
    def expand(self) -> list[RunSpec]

def run_one(spec: RunSpec, root: Path = Path("runs")) -> Path
def run_experiment(spec: ExperimentSpec, workers: int = 4, root: Path = Path("runs")) -> list[Path]

def run_sb3_sac(env_key: str, seed: int, total_steps: int, out_dir: Path, **hp) -> Path
def run_torchrl_sac(env_key: str, seed: int, total_steps: int, out_dir: Path, **hp) -> Path

@dataclass
class RunGroup:
    variant: str
    steps: np.ndarray            # [T] grade comum
    values: np.ndarray           # [S, T] uma linha por semente
    events: list[dict]
def load_experiment(path: Path, metric: str = "return_mean") -> dict[str, RunGroup]

def iqm(x: np.ndarray) -> float
def bootstrap_ci(x: np.ndarray, stat=iqm, n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]
def auc(steps: np.ndarray, curve: np.ndarray) -> float               # área normalizada pelo orçamento
def steps_to_threshold(steps: np.ndarray, curve: np.ndarray, threshold: float) -> float
def speedup(baseline: RunGroup, method: RunGroup, threshold: float) -> float

def plot_learning_curves(groups, ax=None, show_events: bool = True, title: str = "") -> Axes
def plot_final_iqm(groups, ax=None, last_frac: float = 0.1) -> Axes
def plot_diagnostics(run_dir: Path) -> Figure
def summary_table(groups, threshold: float) -> str                  # Markdown
```

## 4.4 Exemplo de uso esperado (API)

```python
from saclab.method.presets import make_run_config
from saclab.training.factory import build_trainer

cfg = make_run_config("lunarlander", variant="full", seed=0)
trainer = build_trainer(cfg, out_dir="runs/demo/full/seed_0")
summary = trainer.train()

cfg_ablation = make_run_config("lunarlander", variant="full-offline_data", seed=0)   # (iii)
cfg_additive = make_run_config("lunarlander", variant="sac+resets", seed=0)          # SAC + C2
```

```bash
uv run saclab ablation --env lunarlander --variants paper --seeds 0 1 2 --workers 4
uv run saclab plot runs/lunarlander_ablation
```
