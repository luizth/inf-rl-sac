# 2. Containers (C4 nível 2)

`saclab` é um pacote Python com dois pontos de entrada (CLI e notebook) e dois repositórios em disco. Os "containers" abaixo são as unidades com responsabilidade e fronteira próprias. Cada uma corresponde a um subpacote de `src/saclab/`.

## Containers

| Container | Subpacote | Responsabilidade | Depende de |
|---|---|---|---|
| **CLI** | `saclab/cli.py` | Comandos `train`, `collect`, `ablation`, `baseline`, `plot`. Só converte argumentos em chamadas da API. | Runner, Análise |
| **Notebook** | `notebooks/` | Passo-a-passo didático: monta o SAC peça por peça, treina, roda uma ablação reduzida e plota. | Todos os subpacotes via API |
| **Núcleo do agente (SAC)** | `saclab/core` | Redes ator-crítico, perdas do SAC, temperatura, `SACAgent` (agir, atualizar, reinicializar). Não conhece ambientes, buffers nem o método. | PyTorch |
| **Dados** | `saclab/data` | Replay buffer, `Batch`, samplers (uniforme, simétrico), datasets offline, políticas comportamentais e coleta. | NumPy, PyTorch, Ambientes |
| **Componentes do método** | `saclab/method` | Os componentes do paper como *hooks* de treino: dados offline, hard reset + passos offline, currículo, fine-tuning. Mais os presets de variantes. | Núcleo, Dados, Ambientes |
| **Ambientes** | `saclab/envs` | Registro de ambientes (`EnvSpec`), cenários e fases de currículo, critério de sucesso, wrappers. | Gymnasium |
| **Motor de treino** | `saclab/training` | Loop online (`Trainer`), avaliação, contexto compartilhado com os hooks, logging de métricas e eventos. | Núcleo, Dados, Ambientes, Método (via interface) |
| **Executor de experimentos** | `saclab/experiments` | Expande uma especificação (ambiente × variantes × sementes) em execuções, distribui entre processos e grava em `runs/`. Inclui adaptadores de SB3/TorchRL. | Motor de treino, Método |
| **Análise e visualização** | `saclab/analysis` | Carrega `runs/`, agrega sementes, calcula IQM, AUC e passos até o limiar, e gera as figuras. | NumPy, Matplotlib |
| **Run store** | `runs/` | Uma pasta por execução: `config.json`, `eval.csv`, `episodes.csv`, `updates.csv`, `events.csv`. | — |
| **Dataset store** | `datasets/` | Datasets offline em `.npz`, chaveados por ambiente, fase e política comportamental. | — |

## Diagrama

```mermaid
C4Container
    title saclab — Diagrama de Containers

    Person(user, "Pesquisador / estudante")

    Container_Boundary(saclab, "saclab") {
        Container(cli, "CLI", "Python argparse", "train / collect / ablation / baseline / plot")
        Container(nb, "Notebook", "Jupyter", "Passo-a-passo de treino e ablação")
        Container(core, "Núcleo do agente", "PyTorch", "Ator, críticos, perdas, temperatura, SACAgent")
        Container(data, "Dados", "NumPy/PyTorch", "ReplayBuffer, samplers, datasets offline, políticas comportamentais")
        Container(method, "Componentes do método", "Python", "Hooks: OfflineData, HardReset, Curriculum; presets de variantes; fine-tuning")
        Container(envs, "Ambientes", "Gymnasium", "EnvSpec, cenários, fases, critério de sucesso")
        Container(training, "Motor de treino", "Python", "Trainer, Evaluator, TrainingContext, RunLogger")
        Container(exps, "Executor de experimentos", "multiprocessing", "ExperimentSpec → RunSpec → processos; adaptadores SB3/TorchRL")
        Container(analysis, "Análise e visualização", "NumPy/Matplotlib", "Agregação, métricas, figuras")
    }

    ContainerDb(runs, "Run store", "CSV/JSON", "runs/<exp>/<variante>/seed_<k>/")
    ContainerDb(ds, "Dataset store", "NPZ", "datasets/<env>/<fase>.npz")
    System_Ext(gym, "Gymnasium")
    System_Ext(refs, "SB3 / TorchRL")

    Rel(user, cli, "Executa")
    Rel(user, nb, "Executa")
    Rel(cli, exps, "Dispara experimentos")
    Rel(cli, analysis, "Gera figuras")
    Rel(nb, training, "Treina")
    Rel(nb, analysis, "Plota")
    Rel(exps, training, "Cria e roda Trainer por execução")
    Rel(exps, refs, "Roda baselines")
    Rel(training, core, "agent.act / agent.update")
    Rel(training, data, "Armazena e amostra transições")
    Rel(training, method, "Notifica eventos (hooks)")
    Rel(training, envs, "reset/step")
    Rel(method, core, "agent.reinitialize")
    Rel(method, data, "Troca o sampler")
    Rel(data, ds, "Lê/escreve datasets")
    Rel(envs, gym, "gym.make")
    Rel(training, runs, "Escreve métricas")
    Rel(analysis, runs, "Lê métricas")
```

## Regra de dependência

As dependências apontam **para dentro**: `core` é a camada mais interna e não importa nenhum outro subpacote do projeto. `method` depende de `core`, `data` e `envs`, mas `core` não sabe que `method` existe. O `Trainer` conhece o método apenas pela interface `TrainingHook`.

Consequência: o SAC vanilla é exatamente o `Trainer` sem hooks e com redes sem LayerNorm. Cada componente do paper é adicionado ou removido sem tocar no núcleo.

```text
cli, notebook
     │
experiments ──► analysis
     │
  training ──► method ──► data ──► envs
     │            │         │
     └────────────┴────► core (PyTorch)
```
