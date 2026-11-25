# 6. Decisões de arquitetura (ADRs)

Formato curto: **contexto → decisão → consequência**. Decisões marcadas *(lacuna do paper)* preenchem algo que o paper não especifica.

---

### ADR-01: Componentes do método como hooks, não como flags no agente

**Contexto.** A ablação exige ligar e desligar componentes sem duplicar código e sem poluir o SAC com `if`s.
**Decisão.** O `SACAgent` implementa só o SAC. Cada componente que muda o regime de treino (C2, C3, C4, C6) é um `TrainingHook` que reage a eventos do `Trainer`. LayerNorm (C5) é uma opção da arquitetura.
**Consequência.** SAC vanilla = `Trainer` sem hooks. Uma ablação é uma lista de hooks diferente. O núcleo continua legível como implementação de referência do SAC.

### ADR-02: Perdas como funções puras

**Contexto.** O objetivo é didático: o alvo TD, o bônus de entropia e o objetivo do ator precisam ser fáceis de achar.
**Decisão.** `core/losses.py` tem uma função por equação, sem estado. O agente só orquestra otimizadores.
**Consequência.** Cada equação tem teste unitário próprio, e o notebook chama as funções diretamente.

### ADR-03: Temperatura com ajuste automático *(lacuna do paper)*

**Contexto.** O paper trata $\alpha$ como hiperparâmetro e não informa o valor.
**Decisão.** Ajuste automático do SAC v2, com $\bar{\mathcal H} = -\dim\mathcal A$ e $\alpha_0 = 1$. O valor fixo fica disponível em `SACConfig.autotune_alpha=False`.
**Consequência.** Menos um hiperparâmetro por ambiente. Também é o padrão do SB3 e do TorchRL, o que facilita E0.

### ADR-04: Escopo do hard reset *(lacuna parcial)*

**Contexto.** O paper diz "hard resets of both the policy and value function networks". Não menciona alvos, otimizadores nem temperatura.
**Decisão.** O reset reinicializa ator e críticos, copia os críticos para os alvos e recria os otimizadores (os momentos do Adam pertencem aos pesos antigos). A temperatura é **mantida** por padrão (`reset_temperature=False`).
**Consequência.** Segue D'Oro et al. (2022), que o paper cita como base. Manter $\alpha$ evita um pico de exploração aleatória após cada reset.

### ADR-05: Descarte do dataset offline antes do burst *(lacuna do paper)*

**Contexto.** O paper remove $\mathcal D_{\pi_o}$ "after the first reset in each curriculum phase" e diz que o burst treina "using the current buffer". Não diz se o burst do primeiro reset ainda usa $\mathcal D_{\pi_o}$.
**Decisão.** O `HardResetHook` emite `on_reset` **antes** do burst. No primeiro reset da fase, o `OfflineDataHook` troca o sampler para só-online, e o burst usa o buffer do agente.
**Consequência.** Leitura literal de "current buffer". A alternativa (burst com dados offline e descarte depois) fica disponível trocando a ordem no `HardResetHook` (`drop_before_burst=False`).

### ADR-06: `reset_interval` conta só passos de gradiente online

**Contexto.** Se os passos do burst contassem, o intervalo efetivo dependeria de `offline_steps`, e um burst poderia disparar outro reset.
**Decisão.** `Counters.gradient_steps` conta só updates online. `train_offline()` não dispara `after_update`.
**Consequência.** Com RR = 1, "reset a cada K passos de gradiente" é o mesmo que "a cada K passos de ambiente após o warmup". É a leitura natural da Tabela 3.

### ADR-07: Escala dos hiperparâmetros para orçamentos pequenos *(adaptação)*

**Contexto.** O paper usa 600k passos, reset a cada 100k e 6.400 passos offline. O apêndice MuJoCo usa 100k passos e não informa o intervalo de reset; com intervalo de 100k, nenhum reset aconteceria.
**Decisão.** `reset_interval = orçamento / 4` (3 resets por execução) e `offline_steps = min(6400, reset_interval / 2)`, com valores por ambiente em `EnvSpec.defaults`.
**Consequência.** Preserva a estrutura (vários ciclos reset → burst → online) dentro do orçamento. A sensibilidade a esses valores pode ser estudada com `overrides`.

### ADR-08: "MLP de 5 camadas" = 4 camadas ocultas + saída *(interpretação)*

**Contexto.** "5-layer MLPs, all layers with a size of 256 … the last layer of the policy outputs the mean and standard deviation".
**Decisão.** 5 camadas lineares no total: 4 ocultas de 256 e a camada de saída. LayerNorm antes de cada ReLU oculta.
**Consequência.** `hidden_sizes=(256, 256, 256, 256)` no perfil `paper`. Os experimentos usam o perfil `method` (ADR-17).

### ADR-09: Batch 256 + 256 em vez de 512 + 512 *(adaptação de custo)*

**Contexto.** Batches de 1.024 com redes de 5 camadas tornam as ablações caras em CPU.
**Decisão.** Batch online 256 e offline 256 por padrão. A proporção 50/50, que é o que define a amostragem simétrica, é preservada.
**Consequência.** Cerca de metade do custo por update. O valor do paper fica disponível por `overrides`.

### ADR-10: Ambientes Gymnasium com heurísticas como $\pi_o$

**Contexto.** O jogo e a IA built-in não são públicos.
**Decisão.** Controladores heurísticos com ruído fazem o papel de $\pi_o$ ([05-experimentos.md](05-experimentos.md)). O LunarLander é o ambiente principal porque tem uma heurística oficial e parâmetros físicos (vento, gravidade) que formam cenários naturais para o currículo.
**Consequência.** Todos os componentes, inclusive currículo e fine-tuning, são exercitados num ambiente que treina em minutos.

### ADR-11: $\gamma = 0.99$ e sem action repeat

**Contexto.** O paper usa $\gamma = 0.997$ com action repeat 5, o que corresponde a um horizonte efetivo próprio do jogo.
**Decisão.** Valores padrão dos benchmarks Gymnasium: $\gamma = 0.99$, sem repetição de ação.
**Consequência.** Comparável com SB3, TorchRL e a literatura dos ambientes.

### ADR-12: Currículo por limiar, com avanço forçado

**Contexto.** O paper avança de fase por limiar de sucesso (0,9). Com orçamento pequeno, uma variante lenta poderia nunca sair da fase 1.
**Decisão.** Limiar de 0,7 sobre os últimos 20 episódios, ou avanço forçado após `orçamento / 3` passos na fase. O motivo do avanço é registrado em `events.csv`.
**Consequência.** Toda execução vê a distribuição final. O avanço forçado é visível nos gráficos.

### ADR-13: SAC vanilla com a mesma rede do método

**Contexto.** Em (vi), o paper compara com "standard SAC" sem detalhar a rede.
**Decisão.** Nas ablações, `sac` usa a mesma profundidade e largura do método, sem LN e sem hooks. O SAC "de livro" (2×256) é usado só na validação contra bibliotecas (E0).
**Consequência.** A diferença `full` vs `sac` mede apenas os componentes, não a capacidade da rede.

### ADR-14: Término vs. truncamento

**Contexto.** O Gymnasium separa `terminated` (estado terminal) de `truncated` (limite de tempo).
**Decisão.** O buffer armazena só `terminated` como $d$. O bootstrap continua em truncamentos.
**Consequência.** Evita o viés clássico em Pendulum e MountainCar, que só terminam por tempo ou sucesso.

### ADR-15: Dependências e ambiente

**Decisão.** `uv` gerencia o projeto, com `.python-version` em 3.13 e `requires-python >= 3.11`. O núcleo depende só de `torch`, `numpy`, `gymnasium[box2d,mujoco]` e `matplotlib`. SB3 e TorchRL ficam no extra `baselines`. Jupyter, pytest e ruff ficam no grupo `dev`. O torch vem do PyPI, que é CPU no macOS e Windows e CUDA no Linux. Não há pandas: CSV via `csv` e agregação via NumPy.
**Consequência.** `uv sync --all-extras` instala tudo. Quem não precisa das bibliotecas de referência usa só `uv sync`.

### ADR-16: Paralelismo por processos, um thread de torch cada

**Contexto.** Redes pequenas não aproveitam bem vários threads, e ablações são *embarrassingly parallel*.
**Decisão.** `run_experiment` usa `ProcessPoolExecutor` com `torch.set_num_threads(1)` em cada worker. Execuções concluídas (arquivo `done`) são puladas.
**Consequência.** Aceleração quase linear com o número de núcleos, e experimentos interrompidos podem ser retomados.

### ADR-17: Rede 2×256 nos experimentos *(adaptação de custo, medida)*

**Contexto.** Medição neste ambiente (CPU, 1 thread por processo): 9 ms por update com 2×256 e batch 256, contra 54 ms com a rede do paper (4×256 + LN) e batch 512. Com a rede do paper, uma execução de 100k passos no LunarLander leva ~1,5 h, e o E1 completo (7 variantes × 3 sementes) passaria de 8 h em 4 núcleos.
**Decisão.** O perfil `method` (padrão de E1–E4) usa a rede padrão do SAC, 2×256, com LayerNorm conforme a variante, e mantém os demais hiperparâmetros do paper: lr 5e-4, batch online + batch offline e replay ratio 1. A rede do paper fica no perfil `paper` (`--profile paper`).
**Consequência.** A comparação entre variantes continua isolando os componentes (ADR-13), porque todas usam a mesma rede. O efeito da profundidade da rede não é estudado aqui.

### ADR-18: Cenário e orçamento do fine-tuning (E4) *(corrigido após a primeira execução)*

**Contexto.** A primeira execução do E4 usou `storm` (vento 20), com 30k passos. Isso teve dois problemas:

- O agente principal generaliza para `storm`, com 225 de retorno e 80% de sucesso. Logo, não havia "cenário em que o agente falha".
- Com 5k passos de aquecimento, o reset agendado em 25k passos de gradiente cai no passo de ambiente 30k, que é o último. A avaliação final media um agente recém-reinicializado.

**Decisão.**

- O E4 usa `gale` (vento 40, turbulência 3), acima da faixa documentada do Gymnasium. Nele o agente principal tem 37% de sucesso, próximo do "Failed scenario 1" do paper, com 28,4%. O cenário foi escolhido por sondagem do agente principal (semente 0, a melhor das três, como no paper) em cinco candidatos fora do currículo.
- O orçamento passa a ser de 100k passos, igual ao do treino principal.
  - Uma segunda execução, com 40k passos (40% do treino principal; o paper usa 33%), terminou com as duas estratégias ainda subindo e abaixo do agente base. Redes reinicializadas precisam de cerca de 65k passos para chegar a 200 mesmo no treino principal (E1).
  - No paper, 200k passos de fine-tuning são muitos passos em termos absolutos. Aqui, 33% do orçamento não basta para uma rede nova.

**Consequência.** O E4 mede o que o paper mede: a recuperação de um cenário em que o agente falha.

- A execução com `storm` fica em `runs/e4_finetune_storm30k` e não é reportada.
- A execução com 40k passos fica em `runs/e4_finetune_gale40k` e é reportada como resultado intermediário.

### ADR-19: Reprodução da Tab. 4 (MuJoCo, Apêndice G) *(fidelidade à Tab. 3)*

**Contexto.** O Apêndice G informa só o orçamento (100k amostras), a fonte de $\mathcal D_{\pi_o}$ ("D4RL medium") e a ausência de currículo. Os demais hiperparâmetros não são dados para o MuJoCo. O D4RL original não tem Humanoid; o Minari, seu sucessor, tem `mujoco/<env>/medium-v0` para os quatro ambientes, gerados nos ambientes `-v5` do Gymnasium.
**Decisão.**

- $\mathcal D_{\pi_o}$ = Minari `mujoco/<env>/medium-v0`, convertido uma vez para `datasets/<env>/minari_*.npz`. As ações são reescaladas para $[-1, 1]$.
- Perfil `table3`: todos os hiperparâmetros de algoritmo da Tab. 3. Rede de 5 camadas de 256 com LayerNorm (ADR-08), batches online e offline de 512, lr 5e-4, γ = 0,997, 25k ações aleatórias iniciais, reset a cada 100k passos de gradiente, 6.400 passos offline.
- Não se aplicam: repetição de ação (5), 300 passos por episódio e currículo, que são do futebol. Os episódios do MuJoCo seguem o padrão de 1.000 passos.
- O SAC de referência usa o mesmo perfil, sem componentes do método (sem LayerNorm), como na ablação (vi).
- 5 sementes, como no paper.

**Consequência.** Com 25k passos de aquecimento e 100k de orçamento, há 75k passos de gradiente, abaixo do intervalo de reset de 100k. Nenhum reset acontece, e $\mathcal D_{\pi_o}$ nunca é descartado. Na prática, o método completo vira SAC + dados offline simétricos + LayerNorm. Se os autores usaram outro intervalo no MuJoCo, o texto não diz.

### ADR-20: Perfil canônico de SAC e SAC+full *(fidelidade à Tab. 3)*

**Contexto.** O repositório acumulou vários perfis e modificações do SAC e do SAC+full: `method`, `paper`, `table3`, `validation` e as modificações M1–M7 do Humanoid. Para comparar benchmarks entre si, é preciso um perfil único, que não mude de um ambiente para outro.
**Decisão.**

- O perfil canônico é o perfil `table3` (ADR-19). O nome no código não muda.
- SAC canônico: a Tab. 3 sem os componentes do método e sem o que é específico do futebol. Rede de 5 camadas de 256 sem LayerNorm, lr 5e-4, batch 512, γ = 0,997, replay ratio 1 e 25k ações aleatórias iniciais sem passos de gradiente.
- SAC+full canônico: o SAC canônico com LayerNorm, amostragem simétrica 512 + 512 com o dataset *medium* do benchmark (D4RL quando existe, Minari quando não), reset a cada 100k passos de gradiente, 6.400 passos offline e descarte do dataset após o 1º reset.
- Orçamento, dataset e currículo ficam no registro de cada ambiente. Warmup, intervalo de reset, passos offline e protocolo de avaliação são fixos.

**Consequência.** Definição completa, leitura do warmup (lacuna do paper) e aderência dos experimentos em [`perfis-canonicos.md`](../perfis-canonicos.md). Com orçamento abaixo de 125k passos, nenhum reset acontece. O buffer do código (1M) difere da Tab. 3 (10⁷) sem efeito em orçamentos de até 1M de passos.
