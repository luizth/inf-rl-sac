# 3. Componentes (C4 nível 3)

Este nível detalha os quatro blocos pedidos: **código base do agente** (núcleo + dados), **componentes específicos do método**, **executor de experimentos** (motor de treino + runner) e **visualização de resultados**.

---

## 3.1 Código base do agente: `core` + `data`

A separação segue os conceitos do SAC: cada conceito tem um único lugar no código.

| Conceito do SAC | Onde está | Componente |
|---|---|---|
| Ator $\pi_\theta$ (gaussiana com `tanh`) | `core/networks.py` | `SquashedGaussianActor` |
| Crítico $Q_{\phi_1}, Q_{\phi_2}$ | `core/networks.py` | `QNetwork`, `TwinCritic` |
| Críticos-alvo $Q_{\bar\phi}$ | `core/agent.py` | `SACAgent.critic_target` + `soft_update` |
| Alvo TD $y$ | `core/losses.py` | `td_target()` |
| Perda do crítico | `core/losses.py` | `critic_loss()` |
| Objetivo do ator (Q + entropia) | `core/losses.py` | `actor_loss()` |
| Bônus de entropia / temperatura $\alpha$ | `core/temperature.py`, `core/losses.py` | `Temperature`, `temperature_loss()` |
| Passo de atualização (ordem crítico → ator → α → alvos) | `core/agent.py` | `SACAgent.update()` |
| Replay buffer | `data/replay_buffer.py` | `ReplayBuffer` |
| Composição do batch | `data/samplers.py` | `UniformSampler`, `SymmetricSampler` |

**Decisão central.** As perdas são **funções puras** de tensores: recebem redes e um `Batch` e devolvem `(loss, info)`. O `SACAgent` só orquestra otimizadores e a ordem das atualizações. Assim cada equação de [00-metodo.md](00-metodo.md) corresponde a uma função testável isoladamente.

```mermaid
C4Component
    title Código base do agente (core + data)

    Container_Boundary(core, "core") {
        Component(nets, "networks", "nn.Module", "MLP(layer_norm), SquashedGaussianActor, QNetwork, TwinCritic")
        Component(losses, "losses", "funções puras", "td_target, critic_loss, actor_loss, temperature_loss")
        Component(temp, "Temperature", "nn.Module", "log α aprendido ou fixo; entropia alvo")
        Component(agent, "SACAgent", "classe", "act(), update(batch), reinitialize(), state_dict()")
    }
    Container_Boundary(data, "data") {
        Component(batch, "Batch", "dataclass", "obs, action, reward, next_obs, terminated")
        Component(buffer, "ReplayBuffer", "NumPy ring buffer", "add(), sample(n), save/load, merge")
        Component(sampler, "Sampler", "Protocol", "UniformSampler | SymmetricSampler(online, offline)")
        Component(dataset, "OfflineDataset", "funções", "collect_dataset(), load_or_collect()")
        Component(behavior, "BehaviorPolicy", "Protocol", "heurísticas sub-ótimas, política aleatória, agente congelado")
    }

    Rel(agent, nets, "contém")
    Rel(agent, losses, "chama")
    Rel(agent, temp, "contém")
    Rel(losses, nets, "avalia")
    Rel(sampler, buffer, "amostra de")
    Rel(sampler, batch, "produz")
    Rel(agent, batch, "consome")
    Rel(dataset, behavior, "executa")
    Rel(dataset, buffer, "preenche")
```

### Fluxo de uma atualização do SAC

```mermaid
sequenceDiagram
    participant T as Trainer
    participant S as Sampler
    participant A as SACAgent
    participant L as losses
    T->>S: sample(batch_size)
    S-->>T: Batch
    T->>A: update(batch)
    A->>L: td_target(batch, actor, critic_target, α, γ)
    Note right of L: y = r + γ(1−d)(min Q̄(s',ã') − α log π(ã'|s'))<br/>sem gradiente
    A->>L: critic_loss(critic, batch, y)
    A->>A: critic_opt.step()
    A->>L: actor_loss(actor, critic, batch.obs, α)
    Note right of L: E[α log π(ã|s) − min Q(s,ã)]
    A->>A: actor_opt.step()
    A->>L: temperature_loss(temperature, log π, H̄)
    A->>A: alpha_opt.step()
    A->>A: soft_update(critic_target ← critic, τ)
    A-->>T: UpdateInfo (perdas, Q médio, entropia, α)
```

---

## 3.2 Componentes específicos do método: `method`

Cada componente do paper é um **hook de treino**: um objeto que reage a eventos do `Trainer` e altera o estado compartilhado (`TrainingContext`). LayerNorm (C5) é a exceção: é uma propriedade da arquitetura, decidida na construção das redes.

| Componente do paper | Implementação | Eventos que consome | Efeito no contexto |
|---|---|---|---|
| C1 Replay ratio | `TrainConfig.replay_ratio` | — (o `Trainer` lê) | Número de `update()` por passo de ambiente |
| C2 Hard reset | `HardResetHook` | `after_update` | `agent.reinitialize()` a cada `reset_interval` passos de gradiente; emite `on_reset` |
| C3 Passos offline no reset | `HardResetHook(offline_steps=M)` | `after_update` | Depois do reset chama `ctx.train_offline(M)`, sem `env.step` |
| C4 Dados offline + amostragem simétrica | `OfflineDataHook` | `on_train_start`, `on_reset`, `on_phase_change` | Troca `ctx.sampler` entre `SymmetricSampler` e `UniformSampler`; descarta o dataset no 1º reset da fase |
| C5 LayerNorm | `NetworkConfig.layer_norm` | — | `MLP` insere `LayerNorm` antes de cada ReLU |
| C6 Currículo | `CurriculumHook` + `Curriculum` | `on_episode_end` | Mede a taxa de sucesso, avança a fase em `ScenarioEnv` e emite `on_phase_change` |
| C7 Fine-tuning (RaE) | `finetune()` em `method/fine_tuning.py` | — (procedimento) | Agente novo e `SymmetricSampler(buffer_anterior, buffer_novo)`; une os buffers no fim |

### Variantes e ablação

`method/presets.py` define o conjunto `Component` e a função `build_variant(components)`:

- **SAC vanilla** = `{}`
- **Método completo** = `{LAYER_NORM, OFFLINE_DATA, RESETS, RESET_OFFLINE_STEPS, CURRICULUM}`
- **Ablação por remoção** = `FULL - {c}`, por exemplo `FULL - {OFFLINE_DATA}` = variante (iii)
- **Ablação por adição** = `{c}`, por exemplo `{RESETS}` = SAC + resets

As seis variantes do paper (i)–(vi) são presets nomeados. A extra `no_layernorm` isola C5, que o paper não ablou.

```mermaid
C4Component
    title Componentes do método (method)

    Container_Boundary(method, "method") {
        Component(hook, "TrainingHook", "classe base", "on_train_start, on_env_step, on_episode_end, after_update, on_reset, on_phase_change")
        Component(off, "OfflineDataHook", "C4", "Amostragem simétrica 50/50; descarte no 1º reset da fase")
        Component(rst, "HardResetHook", "C2 + C3", "Reinicializa a cada K passos de gradiente; M passos offline")
        Component(cur, "CurriculumHook", "C6", "Taxa de sucesso → avanço de fase")
        Component(ft, "finetune", "C7", "RaE: agente novo + buffer anterior")
        Component(presets, "presets", "Component, build_variant", "Conjunto de componentes → RunConfig + hooks")
    }
    Container(training, "Motor de treino", "TrainingContext")
    Container(core, "SACAgent")
    Container(data, "Samplers / datasets")
    Container(envs, "ScenarioEnv / Curriculum")

    Rel(off, hook, "herda")
    Rel(rst, hook, "herda")
    Rel(cur, hook, "herda")
    Rel(presets, off, "instancia")
    Rel(presets, rst, "instancia")
    Rel(presets, cur, "instancia")
    Rel(rst, core, "reinitialize()")
    Rel(rst, training, "train_offline(M), emit(on_reset)")
    Rel(off, data, "SymmetricSampler / UniformSampler")
    Rel(cur, envs, "set_phase(i)")
    Rel(cur, training, "emit(on_phase_change)")
    Rel(ft, data, "SymmetricSampler(buffer_anterior, buffer_novo)")
```

### Interação entre componentes num reset

A ordem importa. O `OfflineDataHook` precisa reagir ao reset **antes** dos passos offline, para que estes usem só o buffer do agente ("train using the current buffer").

```mermaid
sequenceDiagram
    participant T as Trainer
    participant R as HardResetHook
    participant A as SACAgent
    participant C as TrainingContext
    participant O as OfflineDataHook
    T->>R: after_update(ctx)
    alt gradient_steps % K == 0
        R->>A: reinitialize()  (ator, críticos, alvos, otimizadores)
        R->>C: emit("on_reset")
        C->>O: on_reset(ctx)
        alt primeiro reset da fase
            O->>C: ctx.sampler = UniformSampler(online)
        end
        R->>C: train_offline(M)   (M updates, sem env.step)
        C->>A: update(sampler.sample()) × M
    end
```

---

## 3.3 Executor de experimentos: `training` + `experiments`

| Componente | Responsabilidade |
|---|---|
| `Trainer` | Loop online: ação (aleatória no warmup), `env.step`, armazenamento, `replay_ratio` updates, avaliação periódica, despacho de eventos. Não contém lógica do método. |
| `TrainingContext` | Estado mutável compartilhado com os hooks: agente, buffer online, sampler atual, ambiente, contadores (`env_steps`, `gradient_steps`, `offline_steps`), fase, logger. Métodos `emit(evento)` e `train_offline(n)`. |
| `Evaluator` | Episódios determinísticos (ação = `tanh(μ)`) num ambiente separado; devolve retorno médio, desvio e taxa de sucesso. |
| `RunLogger` | Grava CSVs incrementais e `config.json`. Registra eventos (reset, troca de fase, descarte de dataset) para marcá-los nos gráficos. |
| `build_trainer(run_config)` | *Factory*: monta ambiente, agente, buffer, sampler e hooks a partir da configuração. É o único ponto que traduz componentes em objetos. |
| `ExperimentSpec` / `RunSpec` | Descrevem ambiente × variantes × sementes × orçamento. `expand()` gera uma `RunSpec` por execução. |
| `run_experiment()` | Executa as `RunSpec` em um `ProcessPoolExecutor` (1 thread de torch por processo), pula execuções já concluídas e permite retomar. |
| `baselines.sb3` / `baselines.torchrl` | Treinam o SAC das bibliotecas com os mesmos hiperparâmetros e gravam `eval.csv` no mesmo formato. |

```mermaid
C4Component
    title Executor de experimentos (training + experiments)

    Container_Boundary(exps, "experiments") {
        Component(spec, "ExperimentSpec", "dataclass", "env, variants, seeds, overrides")
        Component(runner, "run_experiment", "ProcessPool", "expande, paraleliza, retoma")
        Component(bl, "baselines", "adaptadores", "SB3 SAC, TorchRL SAC → eval.csv")
    }
    Container_Boundary(training, "training") {
        Component(factory, "build_trainer", "factory", "RunConfig → Trainer pronto")
        Component(trainer, "Trainer", "loop", "online + replay ratio + avaliação")
        Component(ctx, "TrainingContext", "estado", "agente, buffer, sampler, contadores, emit, train_offline")
        Component(eval, "Evaluator", "função/classe", "avaliação determinística")
        Component(logger, "RunLogger", "CSV/JSON", "métricas e eventos")
    }
    ContainerDb(runs, "runs/")

    Rel(spec, runner, "entrada")
    Rel(runner, factory, "por RunSpec")
    Rel(factory, trainer, "cria")
    Rel(trainer, ctx, "possui")
    Rel(trainer, eval, "chama a cada eval_every")
    Rel(trainer, logger, "escreve")
    Rel(logger, runs, "grava")
    Rel(bl, runs, "grava")
```

### Layout de uma execução

```text
runs/<experimento>/<variante>/seed_<k>/
├── config.json      # RunConfig completo (reprodutibilidade)
├── eval.csv         # env_step, gradient_step, return_mean, return_std, success_rate, phase
├── episodes.csv     # env_step, episode_return, episode_length, success, phase, scenario
├── updates.csv      # gradient_step, critic_loss, actor_loss, alpha, entropy, q_mean (amostrado)
├── events.csv       # env_step, gradient_step, event (reset | phase_change | offline_dropped), detail
└── done             # marcador de conclusão (permite retomar)
```

---

## 3.4 Visualização de resultados: `analysis`

| Componente | Responsabilidade |
|---|---|
| `load_experiment(path)` | Lê `runs/<exp>/` e devolve `{variante: RunGroup}`, com curvas interpoladas numa grade comum de `env_step` (matriz sementes × pontos). |
| `metrics` | `iqm()`, `mean_std()`, `bootstrap_ci()`, `auc()` (eficiência amostral), `steps_to_threshold()`, `speedup()` (o "X% mais rápido" do paper). |
| `plots` | `plot_learning_curves()` (média ± desvio, marcadores de reset e fase), `plot_final_iqm()` (barras como na Fig. 3 do paper), `plot_sample_efficiency()`, `plot_training_diagnostics()` (perdas, α, Q médio). |
| `report` | Tabela-resumo em Markdown (desempenho final, AUC, passos até o limiar) para colar no README. |

```mermaid
C4Component
    title Visualização de resultados (analysis)

    ContainerDb(runs, "runs/")
    Container_Boundary(analysis, "analysis") {
        Component(load, "load_experiment", "I/O", "CSV → RunGroup (sementes × pontos)")
        Component(met, "metrics", "NumPy", "IQM, IC bootstrap, AUC, passos até limiar, speedup")
        Component(plots, "plots", "Matplotlib", "curvas, barras IQM, diagnósticos")
        Component(report, "report", "Markdown", "tabela-resumo")
    }
    Rel(load, runs, "lê")
    Rel(met, load, "usa")
    Rel(plots, met, "usa")
    Rel(report, met, "usa")
```
