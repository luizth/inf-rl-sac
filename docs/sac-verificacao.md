# Relatório de verificação do SAC e do método de Sestini et al. (RLJ 2026)

Este relatório documenta as verificações feitas no código de `saclab` para comprovar a consistência:

- do **SAC** (Apêndice A do paper, Eqs. 1–6);
- dos **componentes do método** (Seções 3.3 e 3.7: C1–C7 em [00-metodo.md](architecture/00-metodo.md)).

Foram três tipos de verificação:

1. **Matemática e algorítmica:** cada equação comparada com uma derivação independente (fórmula fechada, quadratura ou ponto fixo analítico).
2. **Numérica:** gradientes, estabilidade em ponto flutuante, precisão float32 × float64, determinismo.
3. **Property-based e invariantes:** propriedades sobre entradas geradas pelo Hypothesis, e invariantes do regime de treino do paper verificadas durante treinos reais e instrumentados.

**Resultado:**

- 78 testes novos em `tests/verification/`, mais 2 testes ponta a ponta opcionais.
- Todos passam, junto com os 34 testes existentes (112 no total).
- Dois bugs encontrados e corrigidos (Seção 1).
- O núcleo do SAC não tinha erros.

```bash
uv run pytest                                                      # suíte completa (~1 min)
```

```bash
SACLAB_SLOW=1 uv run pytest tests/verification/test_end_to_end.py  # treino real no Pendulum (~3 min)
```

| Arquivo | Testes | Seção |
|---|---|---|
| `tests/verification/test_math_sac.py` | 23 | 2 |
| `tests/verification/test_numerical.py` | 16 | 3 |
| `tests/verification/test_properties.py` | 17 (Hypothesis, incl. máquina de estados) | 4 |
| `tests/verification/test_method_invariants.py` | 22 | 5 |
| `tests/verification/test_end_to_end.py` | 2 (opcionais) | 6 |
| `tests/verification/helpers.py` | instrumentação e utilitários | — |

---

## 1. Bugs encontrados e corrigidos

### Bug 1: todas as sementes amostravam a mesma sequência de índices de $\mathcal D_{\pi_o}$

**Onde.** [`method/offline_data.py`](../src/saclab/method/offline_data.py), `OfflineDataHook._activate`.

**Causa.** `load_or_collect` carrega o dataset com `seed=12345`. Essa semente fixa é intencional: o conteúdo de $\mathcal D_{\pi_o}$ deve ser o mesmo em todas as execuções, como o dataset da IA built-in no paper. Mas a semente também inicializava o gerador que escolhe os índices do batch. Resultado: a metade offline de cada batch tinha os mesmos índices, na mesma ordem, em todas as sementes, até o primeiro reset de cada fase.

**Por que importa.** As sementes deixam de ser réplicas independentes numa das fontes de aleatoriedade do método. A variância entre sementes das variantes com dados offline tende a ser subestimada, e os intervalos de confiança também.

**Detectado por.** `test_c4_offline_sampling_stream_depends_on_run_seed`. Antes da correção, os índices das sementes 0 e 1 eram idênticos.

**Correção.** O conteúdo do dataset continua fixo. A sequência de amostragem passa a ser semeada por `(semente da execução, fase)`:

```python
phase = -1 if ctx.phase is None else ctx.phase
self.dataset.rng = np.random.default_rng([ctx.cfg.train.seed, phase + 1])
```

A reprodutibilidade bit a bit para uma mesma semente continua garantida (`test_training_is_bitwise_reproducible_for_a_fixed_seed`).

**Impacto nos resultados publicados.** Os experimentos E1–E3 de [resultados.md](resultados.md) foram gerados antes da correção. As curvas médias não devem mudar de forma sistemática, porque o dataset, a inicialização das redes, o ambiente e os dados online já diferiam entre sementes. Mas a dispersão entre sementes das variantes com `offline_data` pode estar subestimada. Para intervalos rigorosos, rode `./scripts/reproduce.sh` de novo, depois de apagar `runs/e1_*`, `runs/e2_*` e `runs/e3_*`. E0 (sem dados offline) e E4 (RaE, cujo buffer anterior já era carregado com a semente da execução) não são afetados.

### Bug 2: `--set train.batch_size=…` quebrava a amostragem simétrica 50/50

**Onde.** [`method/presets.py`](../src/saclab/method/presets.py), `make_run_config`.

**Causa.** `offline_batch_size` era fixado com o batch do perfil (256) **antes** de os overrides serem aplicados. O ADR-09 indica `overrides` como o caminho para usar o batch do paper (512 + 512). Mas `--set train.batch_size=512` produzia batches 512 online + 256 offline, ou seja, 67%/33%, sem nenhum aviso.

**Detectado por.** `test_batch_size_override_keeps_symmetric_sampling` (Hypothesis). O contraexemplo mínimo foi `batch=1`.

**Correção.** Depois dos overrides, o batch offline acompanha o online, a menos que `method.offline_batch_size` tenha sido sobrescrito explicitamente.

**Impacto nos resultados publicados.** Nenhum. Nenhum experimento de `scripts/reproduce.sh` sobrescreve o batch.

---

## 2. Verificação matemática e algorítmica (`test_math_sac.py`)

O ponto de partida são as equações do Apêndice A, com as duas correções de sinal já registradas em [00-metodo.md](architecture/00-metodo.md): Eq. 1 com $+\alpha\mathcal H$ e Eq. 6 com soma. Os testes confirmam que o código implementa a forma correta e que a forma literal do paper estaria errada.

### 2.1 Alvo TD (Eq. 4) e perda do crítico (Eq. 3)

| Verificação | Método | Resultado |
|---|---|---|
| $y = r + \gamma(1-d)(\min_i \bar Q_i(s',\tilde a') - \alpha\log\pi(\tilde a'\mid s'))$ com $d$ misturado no mesmo batch | Referência independente em float64, recalculando $\log\pi$ pela densidade transformada `Normal.log_prob(u) − log1p(−tanh²u)` | igual (tol. 1e-4) |
| Transições terminais: $y = r$ exatamente, qualquer que seja $s'$ | Igualdade exata | ✔ |
| O alvo usa a rede-alvo $\bar Q$, não o crítico online, e não carrega gradiente | Perturba o crítico online e verifica que $y$ não muda | ✔ |
| Sinal do bônus de entropia: $\partial y/\partial\alpha = +\gamma\,\mathcal H(\pi)$ | Ator com $\mu, \sigma$ fixos, $Q \equiv 0$; $\mathcal H$ por quadratura de Gauss–Hermite | erro relativo < 3%; refuta $r - \alpha\mathcal H$ |
| $\mathcal L_Q$ e $\partial\mathcal L_Q/\partial Q_i = 2(Q_i - y)/N$ | Fórmula fechada | ✔ |
| Clipped double-Q: $\min$ elemento a elemento; $Q_1$ e $Q_2$ inicializadas independentemente | Comparação direta | ✔ |

### 2.2 Objetivo do ator (Eq. 5) como projeção na política de Boltzmann

A verificação mais forte do ator usa a identidade da melhoria de política do SAC:

$$
\mathcal L_\pi(\theta) = \mathbb E\big[\alpha\log\pi_\theta(\tilde a) - Q(\tilde a)\big] = \alpha\,\mathrm{KL}\big(\pi_\theta \,\|\, \pi^*\big) - \alpha\log Z, \qquad \pi^* = \frac{e^{Q/\alpha}}{Z}.
$$

Num bandit contínuo com $Q(a) = -4(a - 0.3)^2$ e $\alpha = 0.5$:

- $\log Z$ foi calculado por regra do trapézio em $[-1, 1]$.
- O KL foi calculado por quadratura de Gauss–Hermite no espaço pré-`tanh`.
- O lado esquerdo foi calculado pelo código (`losses.actor_loss`, Monte Carlo com 400k amostras).

| $(\mu, \sigma)$ | `actor_loss` (MC) | $\alpha\,\mathrm{KL} - \alpha\log Z$ (quadratura) | Erro-padrão MC |
|---|---|---|---|
| (0.0, 0.5) | 0.8078 | 0.8041 | 0.0018 |
| (0.8, 0.2) | 0.9370 | 0.9387 | 0.0008 |
| (−1.2, 1.1) | 4.3278 | 4.3196 | 0.0047 |

Todos os desvios ficam abaixo de 4 erros-padrão, e a cota $\mathcal L_\pi \ge -\alpha\log Z$ é respeitada.

**Convergência.** Minimizando a Eq. 5 com Adam, o ator chega a $(\mu, \sigma) = (0.313, 0.286)$, com $\mathrm{KL} = 0.0221$. Uma busca em grade com quadratura dá o ótimo da família tanh-gaussiana em $(0.320, 0.282)$, com $\mathrm{KL}_{\min} = 0.0214$. O KL inicial era 2.735. Ou seja, o gradiente reparametrizado do código leva o ator ao membro da família mais próximo de $\pi^*$.

### 2.3 Temperatura

| Verificação | Resultado |
|---|---|
| $\partial\mathcal L(\alpha)/\partial\log\alpha = -\alpha(\mathbb E[\log\pi] + \bar{\mathcal H})$ | igual à fórmula fechada (rel. 1e-5) |
| Gradiente nulo quando $\mathcal H = \bar{\mathcal H}$ | ✔ |
| $\bar{\mathcal H} = -\dim\mathcal A$ por padrão | ✔ para $\dim\mathcal A \in \{1, 3, 6\}$ |
| A perda de $\alpha$ não propaga gradiente para o ator (`log_prob.detach()`) | ✔ |
| $\alpha$ fixo (`autotune_alpha=False`) não é atualizado | ✔ |

### 2.4 Atualização suave (Eq. 6)

- Com o crítico fixo, $k$ atualizações dão $\bar\phi_k = \phi + (1-\tau)^k(\bar\phi_0 - \phi)$, para $\tau \in \{0, 0.005, 0.3, 1\}$.
- Se $\bar\phi = \phi$, a EMA preserva $\bar\phi = \phi$. A Eq. 6 literal do paper, $\rho\bar\phi - (1-\rho)\phi$, daria $(2\rho - 1)\phi$. O teste confirma a divergência da forma literal.

### 2.5 Ordem do passo de atualização

O teste intercepta as funções de perda durante `SACAgent.update` e confirma a ordem do Algoritmo 1 do SAC:

1. alvo e crítico;
2. ator, avaliado com o crítico **já atualizado**;
3. $\alpha$;
4. alvos.

O $\alpha$ usado no alvo e no ator é o valor **anterior** ao passo da temperatura. Com `critic_lr = 0`, o passo do ator não altera o crítico, mesmo que a perda do ator propague gradiente até ele. Com `actor_lr = 0`, o passo do crítico não altera o ator.

### 2.6 Avaliação de política suave: ponto fixo analítico

Num MDP de um estado com recompensa constante $r = 1$, política fixa ($\mu = 0.2$, $\sigma = 0.6$), $\alpha = 0.3$ e $\gamma = 0.8$, a equação de Bellman suave tem solução fechada:

$$
Q^* = \frac{r + \gamma\,\alpha\,\mathcal H(\pi)}{1-\gamma}.
$$

O teste itera só as Eqs. 3, 4 e 6 do código e compara com essa solução.

| Caso | $\mathcal H(\pi)$ (quadratura) | $Q^*$ analítico | $Q_1$ aprendido | $Q_2$ aprendido |
|---|---|---|---|---|
| contínuo ($d = 0$) | 0.5632 | 5.6759 | 5.6761 | 5.6780 |
| sempre terminal ($d = 1$) | — | 1.0000 | 1.0000 | 1.0000 |

---

## 3. Verificação numérica (`test_numerical.py`)

| Verificação | Método | Resultado |
|---|---|---|
| Gradientes de $\log\pi$ em relação a $u$, $\mu$ e $\log\sigma$ | `torch.autograd.gradcheck` em float64 | ✔ |
| Forma estável $\log(1-\tanh^2 u) = 2(\log 2 - u - \mathrm{softplus}(-2u))$ em float32, com $\lvert u\rvert \le 40$ | Contra a forma exata em float64 | erro máx. 6.5e-6 |
| Forma ingênua $\log(1-\tanh^2 u)$ em float32 | — | `-inf` em 3.100 de 4.001 pontos |
| Forma com $\varepsilon = 10^{-6}$ (SpinningUp) | — | erro de até 64,8 nats |
| Saturação: $\mu = 30$, ação = ±1 em float32 | — | $\log\pi$ e gradientes finitos |
| $\int_{-1}^{1}\pi(a)\,da = 1$ | Trapézio com nós $a = \tanh(u)$, inclusive $\sigma = 2.5$ | erro < 2e-3 |
| Entropia: MC do código × quadratura | Gauss–Hermite | < 4 erros-padrão |
| Gradiente reparametrizado não enviesado: $\nabla_\mu\mathbb E[\tanh u]$ e $\nabla_{\log\sigma}$, incluindo a regra da cadeia da reescala `tanh` de $\log\sigma$ | MC com 400k amostras × quadratura | erro < 3e-3 |
| $\log\sigma$ dentro de $[-5, 2]$ para entradas de escala $10^{-3}$ a $10^{6}$ | — | ✔ |
| Passo completo do SAC em float32 × float64, com os mesmos pesos e o mesmo $\varepsilon$ | — | perdas com rel. 1e-4; pesos com 1e-5 |
| 300 updates com recompensas de escala $10^3$, com e sem LayerNorm | — | tudo finito |
| C5: LayerNorm limita a extrapolação de $Q$ fora da distribuição | $\lvert Q\rvert$ com entradas $10^3\times$ maiores | razão 0,98× com LN, 721× sem LN; cota teórica $\sqrt{d}\,\lVert w\rVert_1$ respeitada |
| Reprodutibilidade | Duas execuções com a mesma semente (`sac` e `full`) | avaliações, pesos e buffer idênticos bit a bit; sementes diferentes divergem |
| IQM | Média aparada de 25% (`scipy.stats.trim_mean(x, 0.25)`, usada pelo rliable), para $n = 1..39$ | ✔ |
| AUC | Curva linear | exato |
| IC bootstrap | Dados constantes | degenerado no valor |

---

## 4. Property-based testing (`test_properties.py`, Hypothesis)

Hypothesis gera centenas de entradas por propriedade e reduz cada falha a um contraexemplo mínimo. Foi assim que o Bug 2 apareceu.

| Propriedade | Gerador |
|---|---|
| **ReplayBuffer, máquina de estados.** Depois de qualquer sequência de `add` e `sample`, `arrays()` é igual a um `deque(maxlen=capacity)` de referência, na ordem cronológica. `len ≤ capacity`. Amostras só contêm transições armazenadas, com as colunas consistentes (linha inteira, sem mistura). | capacidade 1–12, 40 passos |
| `save`/`load`/`from_arrays` preservam tudo, inclusive depois de o anel dar a volta. | tamanhos e sementes |
| `merge` é a união ordenada e não altera os buffers de origem. É o passo 4 do RaE. | tamanhos |
| `SymmetricSampler`: exatamente $b_{on}$ transições online seguidas de $b_{off}$ offline. | $b_{on}, b_{off} \in [1, 64]$ |
| `UniformSampler` nunca lê posições não escritas. | — |
| `UniformSampler` é uniforme. | teste $\chi^2$, 200k amostras, $\alpha = 0.001$ |
| Ator, para qualquer observação finita (±1e3), com ou sem LN: $\lvert a\rvert \le 1$, $\log\pi$ finito, $\log\sigma$ dentro dos limites, ação determinística $= \tanh\mu$. | listas de floats |
| A atualização suave é combinação convexa para todo $\tau \in [0, 1]$. | $\tau$, sementes |
| Um passo de gradiente move $\alpha$ na direção de $\bar{\mathcal H} - \mathcal H$. | $\log\pi \in [-20, 20]$, $\bar{\mathcal H}$, $\alpha$ |
| $y$ é afim em $r$, com coeficiente 1, e exato nos terminais. | $r$, $\gamma$, $\alpha$ |
| Álgebra das variantes: `resolve_variant` equivale a operações de conjunto, o resultado está contido em `FULL_METHOD`, e C3 implica C2 (não há burst sem reset). | expressões aleatórias de `+`/`-` |
| `RunConfig` sobrevive a `to_dict`/`from_dict`. RR = 1. Batch offline = batch online. LN igual no ator e no crítico. | variante × ambiente × perfil |
| Override de `train.batch_size` mantém 50/50 (**Bug 2**). | batch 1–2048 |
| Currículo rejeita fases consecutivas sem interseção ($C^i \cap C^{i-1} \neq \emptyset$, Apêndice E.2). | sequências de conjuntos |
| IQM: fica entre o mínimo e o máximo, não depende da ordem e é equivariante a $ax + c$. `steps_to_threshold` devolve o primeiro cruzamento. `speedup(g, g) = 0`. | floats |

---

## 5. Invariantes do método do paper (`test_method_invariants.py`)

Estes testes rodam **treinos reais**, em escala mínima, com o `Trainer`, os hooks e os ambientes Gymnasium de verdade. O agente é instrumentado por `helpers.instrument`, que intercepta:

- `agent.update`: registra contadores, sampler ativo, composição do batch, fase e se o passo pertence a um burst;
- `ctx.train_offline`: marca os passos de burst;
- `agent.reinitialize`: guarda os pesos antes e depois de cada reset.

Configuração do Pendulum `full`: 700 passos, warmup de 100, reset a cada 200 passos de gradiente, burst de 25 passos e batch de 16 + 16.

| Componente | Invariante verificada | Referência no paper |
|---|---|---|
| **C1** | Um update online por passo de ambiente, a partir do fim do warmup: `gradient_steps = T − warmup + 1`. Nenhum update durante o warmup. | "replay ratio of 1" |
| **C2** | Os resets acontecem exatamente em $g \in \{K, 2K, \dots\}$ passos de gradiente online. **Todos** os tensores do ator e dos dois críticos mudam (hard reset, não soft). Os alvos são copiados dos críticos novos. O Adam começa sem momentos. $\alpha$ é preservado (ADR-04). Os pesos novos seguem a inicialização padrão ($\lvert w\rvert \le 1/\sqrt{\text{fan\_in}}$). | "hard resets of both the policy and value function networks" |
| **C3** | Cada reset é seguido de exatamente $M$ updates sem nenhum passo de ambiente (RR momentâneo de $M/1$). Depois, RR volta a 1. Os passos do burst não contam para o intervalo de reset, então não há reset em cascata (ADR-06). O burst não adiciona dados ao buffer. | "increase the replay ratio to 6.4 × 10³ … without allowing other online environment interactions" |
| **C4** | Até o primeiro reset, todo update usa 50% de $\mathcal D_\pi$ e 50% de $\mathcal D_{\pi_o}$. Depois, só $\mathcal D_\pi$. O descarte acontece **antes** do burst (ADR-05). A opção `drop_before_burst=False` inverte isso. $\mathcal D_{\pi_o}$ é único, fixo, nunca recebe dados online e guarda truncamento como $d = 0$. A ablação `no_offline` nunca usa amostragem simétrica. A sequência de amostragem depende da semente (**Bug 1**). | "sample 50% … from Dπ and the remaining 50% from Dπo"; "remove Dπo after the first reset" |
| **C5** | LayerNorm no ator, nos dois críticos e nos alvos, conforme a variante. Exatamente dois críticos, sem ensemble. | "unlike RLPD, we do not employ an ensemble" |
| **C6** | Fases monotônicas, terminando na última. Todo episódio de treino usa um cenário da fase corrente. Cada fase carrega **seu próprio** $\mathcal D_{\pi_o}$, coletado só nos cenários de $C^i$, e o descarta no máximo uma vez. **Máquina de estados por fase:** simétrico até o primeiro reset da fase e só online depois, até a próxima fase. A avaliação usa sempre a distribuição da fase final. O avanço por limiar só ocorre com a janela cheia e taxa ≥ limiar. | "remove Dπo after the first reset in each of the curriculum phases"; Apêndice E.2 |
| **C7 (RaE)** | `finetune_config` remove dados offline e currículo e mantém resets, burst e LN. **Simétrico:** todos os updates, inclusive depois dos resets e nos bursts, usam 50% do buffer anterior $\mathcal D_{\pi_i}$ e 50% do novo. **Ablação:** buffer compartilhado e amostragem uniforme. Nos dois casos, o resultado é $\mathcal D_{\pi_i} \cup \mathcal D_{\pi_{i+1}}$ com $\mathcal D_{\pi_i}$ intacto e na frente. O treino usa só o cenário com falha. | Seção 3.7, passos 1–4; Seção 4.3 |
| Término × truncamento | Pendulum (só trunca): nenhum $d = 1$ no buffer. LunarLander: cada episódio que termina antes do limite grava $d = 1$. | Eq. 3–4, $d$ = "episode is terminated" |

---

## 6. Verificação ponta a ponta (`test_end_to_end.py`, opcional)

Treino real no Pendulum-v1, com o perfil `validation`, 8k passos e semente 0. Retorno médio da avaliação determinística a cada 2k passos:

| Variante | 0 | 2k | 4k | 6k | 8k |
|---|---|---|---|---|---|
| `sac` | −1419 | −1526 | −417 | −99 | **−141** |
| `full` (reset em ~5k passos de ambiente) | −1564 | −1303 | −151 | −264 | **−144** |

As duas variantes resolvem a tarefa (limiar de sucesso −200). A validação contra SB3 e TorchRL, em escala maior, já está em [resultados.md, E0](resultados.md).

---

## 7. Observações sem correção

Estes pontos não são bugs, ou não foram alterados para não mudar resultados já publicados:

1. **Erros de sinal no paper (Eqs. 1 e 6).** Já documentados em [00-metodo.md](architecture/00-metodo.md). O código usa a forma correta, e as Seções 2.1 e 2.4 comprovam isso numericamente.
2. **`speedup` mistura agregadores.** O alvo é o IQM dos escores finais do baseline, mas o cruzamento é medido na curva **média** entre sementes. Com $n = 3$, IQM = mediana. Se uma semente do baseline for muito ruim, a curva média pode nunca atingir o alvo, e o speedup vira `nan`. Usar o IQM por passo nas duas pontas seria mais consistente, mas isso mudaria números de [resultados.md](resultados.md).
3. **Cache de datasets sem impressão digital da política.** `dataset_path` depende só do ambiente, da fase e do número de episódios. Se os parâmetros de $\pi_o$ em `envs/registry.py` mudarem, um `datasets/` antigo é reaproveitado sem aviso. Ao recalibrar $\pi_o$, apague `datasets/`.
4. **Gradientes desnecessários no crítico.** `actor_loss` propaga gradiente até os parâmetros do crítico. O resultado continua correto, porque `critic_opt.zero_grad(set_to_none=True)` limpa esses gradientes antes do próximo `backward`, e o teste da Seção 2.5 confirma que o crítico não muda no passo do ator. O custo é só computacional.

---

## 8. Arquivos alterados

| Arquivo | Mudança |
|---|---|
| `src/saclab/method/offline_data.py` | Correção do Bug 1 |
| `src/saclab/method/presets.py` | Correção do Bug 2 |
| `tests/verification/*` | Suíte de verificação (este relatório) |
| `tests/__init__.py`, `tests/verification/__init__.py` | Pacotes de teste, para importar `helpers` |
| `pyproject.toml`, `uv.lock` | `hypothesis` no grupo `dev` |
| `README.md` | Link para este relatório |

---

## 9. Pontos em aberto

Os resultados E1–E3 em `docs/resultados.md` foram gerados antes da correção do bug das sementes e ainda não foram refeitos (em 16 de novembro de 2026). Se quiser intervalos de confiança confiáveis para as variantes com dados offline, é preciso rodá-los de novo.
