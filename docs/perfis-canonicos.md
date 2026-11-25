# Perfis canônicos: SAC e SAC+full

Este documento define um perfil único de hiperparâmetros para o SAC e para o SAC+full (método completo), usado em qualquer benchmark. O perfil é derivado da Tab. 3 do paper. Ele separa o que é fixo (o algoritmo) do que muda por benchmark (orçamento, dataset, currículo).

**No código, o perfil canônico é o perfil `table3`** (`--profile table3`, em [`method/presets.py`](../src/saclab/method/presets.py)), junto com uma entrada do ambiente no registro ([`envs/registry.py`](../src/saclab/envs/registry.py)) que siga a seção "Parâmetros de cada benchmark". A decisão está no [ADR-20](architecture/06-decisoes.md#adr-20-perfil-canônico-de-sac-e-sacfull-fidelidade-à-tab-3).

## SAC canônico

Regra: a Tab. 3 sem os componentes do método e sem o que é específico do futebol.

| Parâmetro | Valor | Origem |
|---|---|---|
| Rede do ator e do crítico | 5 camadas: 4 ocultas de 256 e a saída ([ADR-08](architecture/06-decisoes.md#adr-08-mlp-de-5-camadas--4-camadas-ocultas--saída-interpretação)), **sem LayerNorm** | Tab. 3 |
| Otimizador | Adam, lr 5e-4 (ator, crítico e α), β₁ = 0,9, β₂ = 0,999 | Tab. 3 |
| Batch | 512 | Tab. 3 ("online batch size") |
| γ | 0,997 | Tab. 3 |
| Replay ratio | 1 | Tab. 3 |
| Ações aleatórias iniciais | 25.000, sem passos de gradiente | Tab. 3 (ver seção "Warmup") |
| Buffer | 10⁷ na Tab. 3; **1M no código** | Ver "Ressalvas" |
| τ | 0,005 | Padrão do SAC (Haarnoja et al., 2018) |
| α | automático, valor inicial 1,0, entropia-alvo −dim(A) | Padrão do SAC |

O que sai da Tab. 3, e por quê:

- **LayerNorm, batch offline, resets, passos offline, currículo e demonstrações** são componentes do método e ficam no SAC+full. É a ablação (vi) do paper, "standard SAC". No Humanoid, tirar o LayerNorm não muda o SAC (M7 em [`resultados-humanoid.md`](resultados-humanoid.md), p = 0,33).
- **Repetição de ação (5) e 300 passos por episódio** são do futebol. Nos benchmarks vale o padrão do ambiente, por exemplo 1.000 passos no MuJoCo.

## SAC+full canônico

É o SAC canônico mais os componentes do método, também nos valores da Tab. 3.

| Componente | Valor | Origem |
|---|---|---|
| LayerNorm (C5) | No ator e no crítico, antes de cada ReLU oculta | Tab. 3 e Seção 3.3 |
| Dados offline $\mathcal D_{\pi_o}$ (C4) | O dataset *medium* do benchmark, inteiro: D4RL quando existe, Minari quando não | Seção 3.3; Apêndice G ("D4RL medium") |
| Amostragem simétrica (C4) | Cada batch: 512 do buffer do agente + 512 de $\mathcal D_{\pi_o}$, desde o 1º passo de gradiente | Seção 3.3 e Tab. 3 |
| Descarte de $\mathcal D_{\pi_o}$ | Após o 1º reset (por fase, quando há currículo), antes da rajada offline | Seção 3.3; [ADR-05](architecture/06-decisoes.md#adr-05-descarte-do-dataset-offline-antes-do-burst-lacuna-do-paper) |
| Hard reset (C2) | A cada 100.000 passos de gradiente; reinicializa o ator e o crítico por completo | Seção 3.3 e Tab. 3 |
| Rajada offline (C3) | 6.400 passos de gradiente após cada reset, sem interação, só com o buffer do agente | Seção 3.3 e Tab. 3 |
| Temperatura α no reset | Não é reinicializada | Lacuna do paper; padrão do código |
| Currículo (C6) | Só onde o benchmark tiver fases | Seção 3.3 |

### O que é $\mathcal D_{\pi_o}$ e a amostragem simétrica

No paper, $\mathcal D_{\pi_o}$ é um conjunto de N transições coletadas rodando a IA embutida do jogo ($\pi_o$), uma política sub-ótima. Há um conjunto por fase de currículo, e a recompensa é a mesma do agente. Seguindo o RLPD (Ball et al., 2023), cada batch tem 50% de transições do buffer do agente ($\mathcal D_\pi$) e 50% de $\mathcal D_{\pi_o}$. Como $\pi_o$ é sub-ótima, $\mathcal D_{\pi_o}$ é removido após o 1º reset da fase, para o agente poder superá-la.

Nos benchmarks, o dataset *medium* faz o papel de $\mathcal D_{\pi_o}$: também vem de uma política sub-ótima fixa. O paper chama esse componente de "learning with offline data", não de warmup. O componente fica ativo desde o 1º passo de gradiente até o 1º reset.

## Warmup: as 25k ações aleatórias

A única menção no paper é a linha "Random initial actions: 25,000" da Tab. 3. O texto deixa várias perguntas em aberto, e a leitura adotada segue a convenção do SAC e o protocolo do TD7 (Fujimoto et al., 2024), que o paper cita para a Tab. 4 e que também não treina antes de 25k passos.

| Pergunta | Paper | Leitura adotada (código) |
|---|---|---|
| Vale para o SAC e para o SAC+full? | A Tab. 3 lista como parâmetro geral | Vale para os dois |
| Há passos de gradiente durante essas ações? | Não diz | Não: só coleta ([`trainer.py`](../src/saclab/training/trainer.py)) |
| Usa $\mathcal D_{\pi_o}$ nesse período? | Não diz | Não, porque não há treino |
| Esses passos contam para o intervalo de reset? | O reset é em "gradient steps" | Não contam |
| Repete a cada fase de currículo? | Não diz | Não, só no início do treino |

Relação com os demais componentes:

- As 25k transições aleatórias vão para o buffer do agente. No 1º passo de gradiente, a metade online do batch sai inteiramente delas, e a outra metade sai de $\mathcal D_{\pi_o}$. Com o treino, os dados da própria política vão diluindo as transições aleatórias.
- Com replay ratio 1, o número de passos de gradiente é o orçamento menos 25k. O 1º reset cai em 25k + 100k = 125k passos de ambiente.
- Treinar com $\mathcal D_{\pi_o}$ durante o warmup não está no paper. Se for testado, é um desvio declarado (uma ablação), não o perfil canônico.

## Parâmetros de cada benchmark

Ficam no registro do ambiente, fora do perfil.

| Parâmetro | Valor canônico | Varia por benchmark? |
|---|---|---|
| `total_steps` | Orçamento do benchmark (Tab. 4: 100k) | Sim |
| `offline_dataset` | D4RL *medium* quando existe; Minari `mujoco/<env>/medium-v0` quando não | Sim |
| Currículo | Fases do benchmark, se houver | Sim |
| `warmup_steps` | 25.000 | Não |
| `reset_interval` | 100.000 | Não |
| `offline_steps` | 6.400 | Não |
| `offline_episodes` | 0 (dataset inteiro) | Não |
| `eval_every` / `eval_episodes` | 5.000 / 10 | Não |

Entradas atuais no registro:

| Ambiente | Dataset | Segue o perfil? |
|---|---|---|
| `hopper` | Minari `mujoco/hopper/medium-v0` | Sim |
| `hopper_d4rl` | D4RL `hopper-medium-v2` (o que o paper cita) | Sim |
| `humanoid` | Minari `mujoco/humanoid/medium-v0` (o D4RL não tem Humanoid), em mmap | Sim |
| `humanoid_v4` | Sem dataset; só para o SAC | Só o SAC |
| `halfcheetah` | Sem dataset; warmup 5k, reset 25k | **Não**: precisa de dataset e dos valores acima antes de entrar numa comparação |
| `pendulum`, `mountaincar`, `lunarlander` | $\pi_o$ heurística, coletada pelo código | Não: usam o perfil `method` (E0–E4, [ADR-17](architecture/06-decisoes.md#adr-17-rede-2256-nos-experimentos-adaptação-de-custo-medida)) |

## Protocolo de avaliação

- Avaliação a cada 5.000 passos de ambiente, com 10 episódios e política determinística (média da gaussiana).
- Escore final por semente: média das avaliações nos últimos 10% do orçamento.
- 5 sementes por variante.
- Agregação: IQM com IC 95% por bootstrap e média ± desvio padrão.

## Execução

```bash
uv run saclab ablation --env hopper_d4rl --variants full sac --profile table3 --seeds 0 1 2 3 4 --workers 4
```

Num benchmark novo, crie a entrada no registro com os valores da seção "Parâmetros de cada benchmark" e use `--profile table3`.

## Ressalvas

1. **Com orçamento abaixo de 125k passos, nenhum reset acontece.** Nesse caso $\mathcal D_{\pi_o}$ nunca é descartado e o SAC+full é, na prática, SAC + $\mathcal D_{\pi_o}$ + LayerNorm. É o caso de toda a Tab. 4 em 100k, e o relatório precisa dizer isso. Escalar o intervalo de reset pelo orçamento seria um desvio declarado.
2. **Custo.** A rede de 5 camadas custa cerca de 6× mais por update em CPU do que a 2×256 ([ADR-17](architecture/06-decisoes.md#adr-17-rede-2256-nos-experimentos-adaptação-de-custo-medida)). O SAC+full custa de 1,4× a 2× o SAC ([`resultados-humanoid.md`](resultados-humanoid.md)).
3. **Buffer.** O código usa 1M, contra 10⁷ da Tab. 3. Com orçamento de até 1M de passos o buffer nunca enche, então o resultado é o mesmo. Para orçamentos maiores, use `--set train.buffer_size=10000000`.

## Aderência do código e dos experimentos

| Ponto | Implementação | Situação |
|---|---|---|
| $\mathcal D_{\pi_o}$ fixo e igual em todas as execuções | `load_or_collect`, semente de coleta fixa ([`datasets.py`](../src/saclab/data/datasets.py)) | Fiel |
| Amostragem 512 + 512 | `SymmetricSampler` ([`samplers.py`](../src/saclab/data/samplers.py)) | Fiel |
| Descarte após o 1º reset, antes da rajada | `OfflineDataHook.on_reset` e `HardResetHook` ([`offline_data.py`](../src/saclab/method/offline_data.py), [`resets.py`](../src/saclab/method/resets.py)) | Fiel |
| Truncamento por limite de tempo não é terminal | D4RL separa `timeouts` de `terminals`; Minari usa `terminations` | Fiel |
| Sequência de amostragem offline depende da semente | Corrigida em 16/11/2026 (Bug 1 em [`verificacao.md`](verificacao.md)) | Fiel desde a correção |

| Experimento | Segue o perfil? | Pendência |
|---|---|---|
| Hopper 100k (Minari e D4RL) | Sim, sem resets | Rodou antes da correção do Bug 1: repetir as 10 execuções do SAC+full (5 por dataset) para ter a dispersão entre sementes correta. O SAC não usa $\mathcal D_{\pi_o}$ e não é afetado |
| Humanoid 100k | Sim, sem resets | A 1ª execução (549 ± 54) é anterior à correção; o número válido é 632 ± 72 |
| Humanoid 300k | Sim, com resets em 125k e 225k | Nenhuma. É o único experimento com resets e descarte de $\mathcal D_{\pi_o}$ |
