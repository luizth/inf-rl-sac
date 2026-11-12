"""Gera notebooks/01_sac_passo_a_passo.ipynb a partir das células abaixo.

Manter o notebook como código Python facilita revisão em diff; rode
`uv run python scripts/build_notebook.py` e depois execute o notebook.
"""

from pathlib import Path

import nbformat as nbf

cells: list[tuple[str, str]] = []


def md(text: str) -> None:
    cells.append(("md", text.strip()))


def code(text: str) -> None:
    cells.append(("code", text.strip()))


md(r"""
# SAC passo a passo e reprodução do método de Sestini et al. (RLJ 2026)

Este notebook monta o **Soft Actor-Critic** peça por peça, treina um agente, adiciona os componentes do método *Human-Like Goalkeeping in a Realistic Football Simulation: a Sample-Efficient RL Approach* e analisa a ablação.

**Roteiro**

1. SAC peça por peça: ambiente, ator, crítico, buffer, alvo TD, perdas, temperatura, atualização.
2. Um loop de treino explícito em ~30 linhas, e o mesmo loop via `Trainer`.
3. Componentes do método: política comportamental e dados offline, amostragem simétrica, LayerNorm, hard reset com passos offline, currículo.
4. Ablação: variantes como conjuntos de componentes, curvas, IQM, speedup.
5. Validação do SAC nativo contra Stable-Baselines3 e TorchRL.
6. Fine-tuning por amostragem simétrica (Replay across Experiments).

A especificação completa está em [`docs/architecture/`](../docs/architecture/README.md).
""")

code(r"""
import inspect
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import Markdown, display

torch.set_num_threads(1)
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT)  # runs/ e datasets/ ficam na raiz do projeto
RUNS = ROOT / "runs"


def show(obj):
    # Exibe o código-fonte: o notebook mostra a implementação real, não uma cópia.
    display(Markdown(f"```python\n{inspect.getsource(obj)}\n```"))
""")

md(r"""
## 1. SAC peça por peça

### 1.1 Ambiente

`EnvSpec` encapsula o ambiente Gymnasium e envolve as ações em `RescaleAction(-1, 1)`. O agente sempre age em $[-1, 1]$, e os limites físicos ficam no ambiente.
""")

code(r"""
from saclab.envs import get_spec

spec = get_spec("pendulum")
env = spec.make(seed=0)
obs, info = env.reset(seed=0)
print("observação:", env.observation_space)
print("ação:", env.action_space)
print("obs inicial:", obs, "| cenário:", info["scenario"])
""")

md(r"""
### 1.2 Ator: política gaussiana comprimida por `tanh`

$\pi_\theta(a|s)$: a rede produz $\mu(s)$ e $\log\sigma(s)$. A ação é $\tilde a = \tanh(\mu + \sigma\epsilon)$, com $\epsilon \sim \mathcal N(0, I)$.

- **Reparametrização**: o ruído entra como entrada, então $\nabla_\theta$ atravessa a amostra.
- **Correção do Jacobiano**: $\log\pi(\tilde a|s) = \log\mathcal N(u;\mu,\sigma) - \sum_j \log(1-\tanh^2 u_j)$.
""")

code(r"""
from saclab.config import NetworkConfig
from saclab.core.networks import SquashedGaussianActor, TwinCritic, mlp

show(SquashedGaussianActor.sample)
actor = SquashedGaussianActor(obs_dim=3, act_dim=1, net=NetworkConfig((64, 64)))
o = torch.as_tensor(obs, dtype=torch.float32).repeat(5, 1)
a, logp, mean_a = actor.sample(o)
print("5 amostras para o mesmo estado:", a.squeeze().detach().numpy().round(3))
print("log π(ã|s):", logp.detach().numpy().round(3))
print("ação determinística tanh(μ):", mean_a[0].item())
""")

md(r"""
### 1.3 Crítico: duas Q-networks

$Q_{\phi_1}, Q_{\phi_2}$ são treinadas independentemente. O alvo e o ator usam $\min(Q_1, Q_2)$, o que reduz o viés de superestimação.
""")

code(r"""
show(TwinCritic.min_q)
critic = TwinCritic(3, 1, NetworkConfig((64, 64)))
q1, q2 = critic(o, a.detach())
print("Q1:", q1.detach().numpy().round(3))
print("Q2:", q2.detach().numpy().round(3))
""")

md(r"""
### 1.4 Replay buffer

Off-policy: as transições $(s, a, r, s', d)$ ficam num buffer circular e o treino amostra batches uniformes. $d=1$ só em término real; truncamento por tempo não zera o bootstrap.
""")

code(r"""
from saclab.data.replay_buffer import ReplayBuffer

buffer = ReplayBuffer(capacity=10_000, obs_dim=3, act_dim=1, seed=0)
obs, _ = env.reset(seed=0)
for _ in range(1_000):
    action = env.action_space.sample()
    next_obs, reward, terminated, truncated, _ = env.step(action)
    buffer.add(obs, action, reward, next_obs, terminated)
    obs = next_obs if not (terminated or truncated) else env.reset()[0]

batch = buffer.sample(256)
print(len(buffer), "transições | batch:", {k: tuple(v.shape) for k, v in vars(batch).items()})
""")

md(r"""
### 1.5 Alvo TD, perda do crítico, objetivo do ator e temperatura

Cada equação é uma função pura em `saclab/core/losses.py`.

**Alvo TD** (*soft* Bellman backup):

$$y = r + \gamma(1-d)\big(\min_i Q_{\bar\phi_i}(s', \tilde a') - \alpha\log\pi(\tilde a'|s')\big)$$

O termo $-\alpha\log\pi$ é o **bônus de entropia**: o valor de um estado inclui a entropia futura da política.
""")

code(r"""
from saclab.core import losses

show(losses.td_target)
show(losses.critic_loss)
""")

md(r"""
**Objetivo do ator.** O SAC maximiza $\mathbb E[\min_i Q_i(s,\tilde a) - \alpha\log\pi(\tilde a|s)]$, ou seja, $Q$ mais $\alpha$ vezes a entropia. O código minimiza o negativo.

**Temperatura.** $\alpha$ é ajustado para manter a entropia perto de $\bar{\mathcal H} = -\dim\mathcal A$: sobe quando a política fica determinística demais e desce quando fica aleatória demais.
""")

code(r"""
show(losses.actor_loss)
show(losses.temperature_loss)
""")

md(r"""
### 1.6 Uma atualização do SAC

`SACAgent.update(batch)`: (1) alvo TD sem gradiente, (2) passo do crítico, (3) passo do ator, (4) passo de $\alpha$, (5) média móvel dos alvos $\bar\phi \leftarrow \tau\phi + (1-\tau)\bar\phi$.

O agente **não amostra dados**: recebe um `Batch` pronto. Isso permite trocar a origem dos dados (uniforme, simétrica, offline) sem tocar no SAC.
""")

code(r"""
from saclab.config import SACConfig
from saclab.core.agent import SACAgent

show(SACAgent.update)
agent = SACAgent(3, 1, SACConfig())
for _ in range(3):
    print(agent.update(buffer.sample(256)))
""")

md(r"""
## 2. Loop de treino

### 2.1 Loop explícito

O SAC completo em ~20 linhas: warmup com ações aleatórias, uma atualização por passo de ambiente (replay ratio = 1) e avaliação determinística periódica.
""")

code(r"""
from saclab.training.evaluator import evaluate
from saclab.training.factory import seed_everything

seed_everything(0)
env, eval_env = spec.make(seed=0), spec.make(seed=100)
agent = SACAgent(3, 1, SACConfig())
buffer = ReplayBuffer(15_000, 3, 1, seed=0)
curve = []

obs, _ = env.reset(seed=0)
for step in range(1, 12_001):
    action = env.action_space.sample() if step <= 1_000 else agent.act(obs)
    next_obs, reward, terminated, truncated, _ = env.step(action)
    buffer.add(obs, action, reward, next_obs, terminated)
    obs = next_obs if not (terminated or truncated) else env.reset()[0]
    if step >= 1_000:
        agent.update(buffer.sample(256))
    if step % 1_000 == 0:
        curve.append((step, evaluate(agent, eval_env, 5, spec.success_threshold).return_mean))

steps, returns = zip(*curve)
plt.figure(figsize=(6, 3))
plt.plot(steps, returns, color="#2a78d6", linewidth=2)
plt.xlabel("passos de ambiente"); plt.ylabel("retorno de avaliação"); plt.title("SAC no Pendulum-v1", loc="left")
plt.grid(color="#e4e3df"); plt.show()
""")

md(r"""
### 2.2 O mesmo loop via `Trainer`

O `Trainer` executa o mesmo loop, mais logging e eventos para os hooks. `make_run_config(env, variante)` monta a configuração e `build_trainer` monta os objetos. A variante `sac` não tem hooks: é o loop acima.
""")

code(r"""
from saclab.method.presets import make_run_config
from saclab.training.factory import build_trainer

cfg = make_run_config("pendulum", "sac", seed=0, profile="validation",
                      overrides={"train.total_steps": 12_000, "train.eval_episodes": 5})
summary = build_trainer(cfg).train()
summary
""")

md(r"""
## 3. Componentes do método

| # | Componente | Implementação |
|---|---|---|
| C1 | Replay ratio 1 | `TrainConfig.replay_ratio` |
| C2 | Hard reset periódico | `HardResetHook` |
| C3 | Passos offline no reset | `HardResetHook(offline_steps=M)` |
| C4 | Dados offline + amostragem simétrica 50/50, descartados no 1º reset da fase | `OfflineDataHook` + `SymmetricSampler` |
| C5 | LayerNorm em ator e crítico | `NetworkConfig.layer_norm` |
| C6 | Currículo de cenários | `CurriculumHook` + `Curriculum` |
| C7 | Fine-tuning com Replay across Experiments | `finetune()` |

Os hooks reagem a eventos do `Trainer` (`on_train_start`, `after_update`, `on_reset`, `on_phase_change`, `on_episode_end`) e alteram o `TrainingContext`.
""")

md(r"""
### 3.1 Política comportamental e dados offline (C4)

No paper, $\pi_o$ é a IA built-in do goleiro. Aqui é a heurística oficial do `LunarLander` com ruído. Ela não compensa o vento, então piora nas fases mais difíceis do currículo, como a IA built-in nas situações complexas.
""")

code(r"""
from saclab.data.datasets import dataset_stats, load_or_collect

lunar = get_spec("lunarlander")
for phase in [0, 1, 2]:
    data = load_or_collect(lunar, phase, n_episodes=lunar.defaults["offline_episodes"])
    s = dataset_stats(lunar, phase, lunar.defaults["offline_episodes"])
    print(f"fase {phase}: cenários={s['scenarios']}  transições={len(data)}  "
          f"retorno π_o={s['return_mean']:.0f} ± {s['return_std']:.0f}  sucesso={s['success_rate']:.0%}")
""")

md(r"""
**Amostragem simétrica.** Cada batch tem metade das transições do buffer online e metade do dataset. A proporção fixa mantém os dados offline relevantes mesmo quando o buffer online fica muito maior.
""")

code(r"""
from saclab.data.samplers import SymmetricSampler

show(SymmetricSampler)
online = ReplayBuffer(1_000, 8, 2)
sampler = SymmetricSampler(online, data, online_batch_size=4, offline_batch_size=4)
print("buffer online vazio → batch inteiro offline:", len(sampler.sample()))
""")

md(r"""
### 3.2 LayerNorm (C5)

Normaliza as ativações ocultas antes da ReLU. Limita a escala das features e, com isso, a extrapolação de $Q$ para ações fora dos dados, que é o risco de treinar com dados de outra política.
""")

code(r"""
print(mlp(8, 1, (256, 256, 256, 256), layer_norm=True))
""")

md(r"""
### 3.3 Hard reset e passos offline (C2 + C3)

A cada `reset_interval` passos de gradiente: reinicializa ator e críticos (inclusive alvos e otimizadores), notifica `on_reset` (o `OfflineDataHook` descarta $\mathcal D_{\pi_o}$ no primeiro reset da fase) e dá `offline_steps` atualizações **sem interagir com o ambiente**.

- **Por que resetar**: redes treinadas por muito tempo em dados não-estacionários perdem plasticidade.
- **Por que os passos offline**: sem eles o agente coletaria episódios com uma política aleatória logo após o reset.
""")

code(r"""
from saclab.method.offline_data import OfflineDataHook
from saclab.method.resets import HardResetHook

show(HardResetHook.after_update)
show(OfflineDataHook.on_reset)
""")

md(r"""
### 3.4 Currículo (C6)

Fases com sobreposição de cenários ($C^i \cap C^{i-1} \neq \emptyset$). A fase avança quando a taxa de sucesso nos últimos episódios passa do limiar, ou é forçada após um número máximo de passos (ADR-12).
""")

code(r"""
for i, phase in enumerate(lunar.curriculum.phases):
    print(f"fase {i}: " + ", ".join(f"{s.name}{s.kwargs or ''}" for s in phase))
""")

md(r"""
### 3.5 Variantes como conjuntos de componentes

A ablação é aritmética de conjuntos: `full-offline_data` remove C4, `sac+resets` adiciona só C2. As seis variantes do paper são presets nomeados.
""")

code(r"""
from saclab.method.components import NAMED_VARIANTS, resolve_variant

for name, comps in NAMED_VARIANTS.items():
    print(f"{name:18s} {sorted(c.value for c in comps)}")
print("sac+resets+reset_offline_steps →", sorted(c.value for c in resolve_variant("sac+resets+reset_offline_steps")))
""")

md(r"""
### 3.6 Uma execução curta do método completo

Orçamento reduzido para ver os eventos: carga do dataset, resets, descarte do dataset, bursts offline e trocas de fase.
""")

code(r"""
cfg = make_run_config("lunarlander", "full", seed=0, overrides={
    "train.total_steps": 6_000, "train.warmup_steps": 1_000, "train.eval_every": 3_000,
    "train.eval_episodes": 2, "method.reset_interval": 2_000, "method.offline_steps": 500,
    "method.max_steps_per_phase": 2_000, "method.offline_episodes": 100,
})
trainer = build_trainer(cfg)
summary = trainer.train()
for e in trainer.ctx.logger.rows["events"]:
    print(f"step {e['env_step']:>5}  grad {e['gradient_step']:>5}  {e['event']:15s} {e['detail']}")
summary
""")

md(r"""
## 4. Ablação

Os experimentos completos rodam fora do notebook, em processos paralelos (`scripts/reproduce.sh`), porque somam horas de CPU. O notebook carrega os resultados de `runs/` e faz a análise.

```bash
uv run saclab ablation --env lunarlander --name e1_lunarlander --variants paper --seeds 0 1 2 --workers 4
```

**Métricas**

- **Curva de aprendizado**: média ± desvio entre sementes.
- **Final**: IQM das sementes, sobre a média dos últimos 10% do treino.
- **AUC**: retorno médio ao longo do treino, uma medida de eficiência amostral.
- **Speedup**: $1 - t_{\text{variante}}/t_{\text{SAC}}$, em que $t$ é o passo em que a curva atinge o desempenho final do SAC. É a métrica do "50% mais rápido" do paper.
""")

code(r"""
from saclab.analysis import (load_experiment, plot_ablation_panels, plot_diagnostics,
                             plot_final_iqm, plot_learning_curves, summary_table)
from saclab.data.datasets import dataset_stats


def analyze(name, env_key, panels=True):
    path = RUNS / name
    if not path.exists():
        print(f"{path} não existe: rode o experimento primeiro (scripts/reproduce.sh)")
        return None
    groups = load_experiment(path)
    spec = get_spec(env_key)
    phase = spec.curriculum.n_phases - 1 if spec.curriculum else None
    pi_o = dataset_stats(spec, phase, spec.defaults["offline_episodes"]).get("return_mean")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [1.6, 1]})
    plot_learning_curves(groups, ax=axes[0], title=name, reference=pi_o, threshold=spec.success_threshold)
    plot_final_iqm(groups, ax=axes[1])
    fig.tight_layout(); plt.show()
    if panels and "full" in groups and len(groups) > 3:
        plot_ablation_panels(groups, reference=pi_o); plt.show()
    display(Markdown(summary_table(groups, spec.success_threshold)))
    return groups
""")

md(r"""
### 4.1 E1: ablação do paper no LunarLander (Fig. 3)

Variantes (i)–(vi) do paper, mais `no_layernorm`. A linha tracejada é $\pi_o$ na distribuição de avaliação (fase final). As linhas verticais marcam resets (pontilhadas) e trocas de fase (tracejadas) da variante destacada.
""")

code(r"""
e1 = analyze("e1_lunarlander", "lunarlander")
""")

md(r"""
### 4.2 Diagnóstico de uma execução

Perdas, $Q$ médio, $\alpha$ e entropia ao longo do treino. Os resets aparecem como descontinuidades: o $Q$ médio volta a zero e é reconstruído durante o burst offline.
""")

code(r"""
run = RUNS / "e1_lunarlander" / "full" / "seed_0"
if run.exists():
    plot_diagnostics(run); plt.show()
""")

md(r"""
### 4.3 E2: dados offline em exploração difícil (MountainCar)

Recompensa esparsa: o SAC precisa encontrar a bandeira por acaso. Os dados de $\pi_o$ contêm trajetórias que chegam lá.
""")

code(r"""
e2 = analyze("e2_mountaincar", "mountaincar", panels=False)
""")

md(r"""
### 4.4 E3: ablação aditiva (Pendulum)

Cada componente adicionado sozinho ao SAC, para separar o efeito individual do efeito combinado.
""")

code(r"""
e3 = analyze("e3_pendulum_additive", "pendulum", panels=False)
""")

md(r"""
## 5. E0: SAC nativo vs Stable-Baselines3 vs TorchRL

Mesmos hiperparâmetros (2×256, lr 3e-4, batch 256, $\tau$ = 0,005, $\gamma$ = 0,99, $\alpha$ automático). Curvas sobrepostas indicam que a implementação nativa está correta.
""")

code(r"""
e0 = analyze("e0_pendulum", "pendulum", panels=False)
""")

md(r"""
## 6. Fine-tuning com Replay across Experiments (C7)

Cenário `gale` (vento 40, turbulência 3), fora do currículo, no papel do "cenário em que o agente falha": o agente principal tem ~37% de sucesso nele. Duas estratégias com o mesmo orçamento:

- **Simétrica (paper)**: redes novas, batch 50% buffer anterior + 50% buffer novo.
- **Buffer compartilhado (ablação)**: redes novas, novas transições anexadas ao buffer anterior, amostragem uniforme.
""")

code(r"""
import json

ft = RUNS / "e4_finetune"
if ft.exists():
    groups = load_experiment(ft)
    plot_learning_curves(groups, title="Fine-tuning no cenário gale", threshold=200, show_events=None)
    plt.show()
    display(Markdown(summary_table(groups, 200, baseline="shared")))
    results = ft / "cross_eval.json"
    if results.exists():
        display(json.loads(results.read_text()))
else:
    print("rode: uv run saclab finetune runs/e1_lunarlander/full/seed_0")
""")


def build(path: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
        for kind, src in cells
    ]
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)
    print(f"{path}: {len(cells)} células")


if __name__ == "__main__":
    build(Path(__file__).resolve().parents[1] / "notebooks" / "01_sac_passo_a_passo.ipynb")
