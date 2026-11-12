# saclab

Implementação educativa do **Soft Actor-Critic** em PyTorch e reprodução do método sample-efficient de

> Sestini et al. *Human-Like Goalkeeping in a Realistic Football Simulation: a Sample-Efficient Reinforcement Learning Approach.* Reinforcement Learning Journal, 2026. [RLJ](https://rlj.cs.umass.edu/2026/papers/Paper148.html) · [arXiv 2510.23216](https://arxiv.org/abs/2510.23216)

O método adiciona ao SAC dados offline com amostragem simétrica, LayerNorm, hard resets com passos offline e currículo de cenários. O projeto implementa cada adição como um componente plugável, para ablação por remoção e por adição, e compara o SAC nativo com Stable-Baselines3 e TorchRL.

## Documentação

- [Arquitetura (C4)](docs/architecture/README.md): especificação do método, contexto, containers, componentes, design das classes, protocolo experimental e decisões.

## Ambiente

```bash
uv sync                  # núcleo: torch, numpy, gymnasium, matplotlib + grupo dev (jupyter, pytest)
```

```bash
uv sync --all-extras     # inclui SB3 e TorchRL para comparação
```

## Estrutura

```text
src/saclab/
├── core/         # SAC: redes, perdas (alvo TD, ator, temperatura), agente
├── data/         # replay buffer, samplers (uniforme, simétrico), datasets offline, políticas comportamentais
├── envs/         # registro de ambientes, cenários, currículo
├── method/       # componentes do paper como hooks + presets de variantes
├── training/     # trainer, contexto, avaliação, logging
├── experiments/  # executor de ablações, baselines SB3/TorchRL
└── analysis/     # métricas (IQM, AUC, speedup) e gráficos
notebooks/        # passo-a-passo de treino e ablação
docs/             # arquitetura e texto do paper
```
