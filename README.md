# saclab

Implementação do **Soft Actor-Critic** em PyTorch e reprodução do método sample-efficient de

> Sestini, Bergdahl, Barrette-LaPierre, Fuchs, Chen, Zinno, Jones, Gisslén. *Human-Like Goalkeeping in a Realistic Football Simulation: a Sample-Efficient Reinforcement Learning Approach.* Reinforcement Learning Journal, 2026. [RLJ](https://rlj.cs.umass.edu/2026/papers/Paper148.html) · [arXiv 2510.23216](https://arxiv.org/abs/2510.23216)

## O método em uma frase

SAC com replay ratio 1, mais quatro adições:

1. dados de uma política sub-ótima com amostragem simétrica 50/50, descartados após o primeiro reset;
2. LayerNorm;
3. *hard resets* periódicos, cada um seguido de 6.400 passos de gradiente offline;
4. currículo de cenários.

Para ajustes pontuais, o paper propõe fine-tuning com *Replay across Experiments*.

Cada adição é um componente plugável. Uma variante é um conjunto de componentes, então a ablação funciona por remoção (`full-offline_data`) e por adição (`sac+resets`).

## Onde está cada conceito do SAC

| Conceito | Código |
|---|---|
| Ator $\pi_\theta$ (gaussiana + `tanh`, reparametrização, correção do Jacobiano) | [`core/networks.py`](src/saclab/core/networks.py) `SquashedGaussianActor` |
| Crítico duplo $Q_{\phi_1}, Q_{\phi_2}$ e `min_q` | [`core/networks.py`](src/saclab/core/networks.py) `TwinCritic` |
| Alvo TD com bônus de entropia | [`core/losses.py`](src/saclab/core/losses.py) `td_target` |
| Perda do crítico | [`core/losses.py`](src/saclab/core/losses.py) `critic_loss` |
| Objetivo do ator ($Q + \alpha\mathcal H$) | [`core/losses.py`](src/saclab/core/losses.py) `actor_loss` |
| Temperatura $\alpha$ automática | [`core/temperature.py`](src/saclab/core/temperature.py), `temperature_loss` |
| Passo de atualização e alvos suaves | [`core/agent.py`](src/saclab/core/agent.py) `SACAgent.update` |
| Replay buffer | [`data/replay_buffer.py`](src/saclab/data/replay_buffer.py) |
| Composição do batch (uniforme / simétrica) | [`data/samplers.py`](src/saclab/data/samplers.py) |

| Componente do paper | Código |
|---|---|
| Dados offline + amostragem simétrica (C4) | [`method/offline_data.py`](src/saclab/method/offline_data.py) |
| Hard reset + passos offline (C2, C3) | [`method/resets.py`](src/saclab/method/resets.py) |
| Currículo (C6) | [`method/curriculum.py`](src/saclab/method/curriculum.py), [`envs/scenarios.py`](src/saclab/envs/scenarios.py) |
| LayerNorm (C5) | [`core/networks.py`](src/saclab/core/networks.py) `mlp(layer_norm=True)` |
| Fine-tuning RaE (C7) | [`method/fine_tuning.py`](src/saclab/method/fine_tuning.py) |
| Variantes / ablação | [`method/components.py`](src/saclab/method/components.py) |

## Documentação

- [Arquitetura (C4)](docs/architecture/README.md): especificação do método, contexto, containers, componentes, design das classes, protocolo experimental e decisões (ADRs).
- [Notebook passo-a-passo](notebooks/01_sac_passo_a_passo.ipynb): o SAC montado peça por peça, os componentes do método e a análise da ablação.
- [Perfis canônicos](docs/perfis-canonicos.md): hiperparâmetros do SAC e do SAC+full derivados da Tab. 3 (perfil `table3`), para usar em qualquer benchmark.
- [Resultados](docs/resultados.md): resultados dos experimentos E0–E4 e da Tab. 4 no MuJoCo (Hopper e Humanoid).
- [Resultados do Humanoid](docs/resultados-humanoid.md): SAC e SAC+full em 100k e 300k passos contra o paper, tempo de treinamento e índice.
- [SAC no Humanoid](docs/sac-humanoid.md): investigação da diferença do SAC na Tab. 4 (modificações M1–M7 e testes em 300k).
- [Figuras](docs/figures/README.md): índice das figuras e curvas por semente.
- [Verificação](docs/sac-verificacao.md): testes de consistência matemática, numérica e de invariantes do SAC e do método, com os bugs encontrados e corrigidos.
- [Referências do projeto](docs/references.md), incluindo artigos, bibliotecas e conjuntos de dados.

## Ambiente

```bash
uv sync --all-extras     # torch, numpy, gymnasium[box2d,mujoco], matplotlib + SB3/TorchRL + Minari + jupyter/pytest
```

```bash
uv run pytest
```

## Uso

```bash
uv run saclab train --env lunarlander --variant full --seed 0
```

```bash
uv run saclab ablation --env lunarlander --variants paper --seeds 0 1 2 --workers 4
```

```bash
uv run saclab ablation --env pendulum --variants sac sac+resets sac+offline_data+layer_norm full
```

```bash
uv run saclab baseline --env pendulum --lib sb3 --name e0_pendulum
```

```bash
uv run saclab plot runs/lunarlander_ablation
```

```bash
./scripts/reproduce.sh   # todos os experimentos (E0–E4); retoma de onde parou
```

Tab. 4 no Humanoid (perfil `table3`; o dataset Minari é baixado na primeira execução):

```bash
bash scripts/tab4_humanoid.sh   # SAC e SAC+full, 100k passos, 5 sementes
```

```bash
bash scripts/sac_humanoid.sh sac_humanoid_tab3_300k "0 1 2 3 4" 2 train.total_steps=300000   # SAC em 300k; 2 workers por causa da memória
```

API Python:

```python
from saclab.method.presets import make_run_config
from saclab.training.factory import build_trainer

cfg = make_run_config("lunarlander", variant="full-offline_data", seed=0)
summary = build_trainer(cfg, out_dir="runs/demo/no_offline/seed_0", verbose=True).train()
```

## Estrutura

```text
src/saclab/
├── config.py     # Component e dataclasses de configuração
├── core/         # SAC: redes, perdas (alvo TD, ator, temperatura), agente
├── data/         # replay buffer, samplers, datasets offline, políticas comportamentais
├── envs/         # registro de ambientes, cenários, currículo
├── method/       # componentes do paper como hooks + variantes
├── training/     # trainer, contexto, avaliação, logging
├── experiments/  # executor de ablações, fine-tuning, baselines SB3/TorchRL
└── analysis/     # métricas (IQM, AUC, speedup) e gráficos
notebooks/        # passo-a-passo
docs/             # arquitetura, resultados, figuras e texto do paper
scripts/          # reproduce.sh, Tab. 4 no Humanoid, gerador do notebook
```
