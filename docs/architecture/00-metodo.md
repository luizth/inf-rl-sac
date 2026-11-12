# 0. Especificação do método

Fonte: Sestini, Bergdahl, Barrette-LaPierre, Fuchs, Chen, Zinno, Jones, Gisslén. *Human-Like Goalkeeping in a Realistic Football Simulation: a Sample-Efficient Reinforcement Learning Approach*. Reinforcement Learning Journal, 2026 ([RLJ](https://rlj.cs.umass.edu/2026/papers/Paper148.html), [arXiv 2510.23216](https://arxiv.org/abs/2510.23216)). O texto extraído do PDF está em [`docs/paper/sestini2026_text.txt`](../paper/sestini2026_text.txt).

Este documento é o contrato entre o paper e o código. Cada item marcado **[paper]** é fiel ao texto; cada item marcado **[decisão]** preenche uma lacuna do paper e está registrado em [06-decisoes.md](06-decisoes.md).

---

## 0.1 Ideia central

O método é **SAC + quatro modificações** que atacam dois gargalos de eficiência amostral:

1. **Aproveitar dados pré-coletados** de uma política sub-ótima existente (a IA *built-in* do jogo) para acelerar o início do treino.
2. **Aumentar a plasticidade das redes** com *hard resets* periódicos, seguidos de uma fase de otimização puramente offline.

O paper não introduz uma nova função de perda. Todas as equações de perda são as do SAC. As contribuições estão no **regime de treino**: de onde vêm os batches, quando as redes são reinicializadas, quantos passos de gradiente são dados por passo de ambiente e em que ordem os cenários são apresentados.

---

## 0.2 SAC base (Apêndice A do paper)

Objetivo de máxima entropia (o agente maximiza retorno + entropia):

$$
J(\pi) = \mathbb{E}_{\tau \sim \pi}\Big[\sum_{t=0}^{\infty} \gamma^t \big(r_t + \alpha\,\mathcal{H}(\pi(\cdot \mid s_t))\big)\Big]
$$

> O paper escreve $r_t - \alpha \mathcal{H}$ na Eq. (1). É um erro de sinal: a Eq. (2) do próprio paper usa $-\alpha \log \pi$, que equivale a $+\alpha\mathcal{H}$ em esperança. O código usa a forma correta acima.

**Alvo TD** (Eq. 4) com *clipped double-Q*, termo de entropia e máscara de término:

$$
y(r, s', d) = r + \gamma (1-d)\Big(\min_{i=1,2} Q_{\bar\phi_i}(s', \tilde a') - \alpha \log \pi_\theta(\tilde a' \mid s')\Big), \qquad \tilde a' \sim \pi_\theta(\cdot \mid s')
$$

**Perda do crítico** (Eq. 3), regressão MSE para cada $Q_i$:

$$
\mathcal{L}_Q(\phi_i) = \mathbb{E}_{(s,a,r,s',d)\sim\mathcal{B}}\big[(Q_{\phi_i}(s,a) - y)^2\big], \quad i = 1, 2
$$

**Perda do ator** (Eq. 5). O paper escreve como maximização; o código minimiza o negativo:

$$
\mathcal{L}_\pi(\theta) = \mathbb{E}_{s\sim\mathcal{B},\ \tilde a \sim \pi_\theta}\big[\alpha \log \pi_\theta(\tilde a \mid s) - \min_{i=1,2} Q_{\phi_i}(s, \tilde a)\big]
$$

$\tilde a$ é amostrado com o *reparameterization trick* ($\tilde a = \tanh(\mu_\theta(s) + \sigma_\theta(s)\odot\epsilon)$, $\epsilon\sim\mathcal N(0, I)$), que permite gradiente através da amostra.

**Correção do log-prob pelo `tanh`**, necessária porque a ação é limitada:

$$
\log \pi(\tilde a \mid s) = \log \mathcal N(u; \mu, \sigma) - \sum_j \log\big(1 - \tanh^2(u_j)\big), \quad \tilde a = \tanh(u)
$$

**Temperatura** **[decisão]**. O paper trata $\alpha$ como hiperparâmetro e não informa seu valor. Usamos o ajuste automático do SAC v2 (Haarnoja et al., 2018b), com $\bar{\mathcal H} = -\dim(\mathcal A)$. O valor fixo continua disponível por configuração.

$$
\mathcal{L}(\alpha) = \mathbb{E}_{\tilde a\sim\pi}\big[-\alpha\,(\log\pi(\tilde a\mid s) + \bar{\mathcal H})\big]
$$

**Atualização suave dos alvos** (Eq. 6):

$$
\bar\phi_i \leftarrow \tau\,\phi_i + (1-\tau)\,\bar\phi_i
$$

> A Eq. (6) do paper tem um sinal de subtração no lugar da soma. O código usa a média móvel exponencial padrão.

**Término vs. truncamento.** $d=1$ apenas quando o episódio termina num estado terminal (`terminated`). O fim por limite de tempo (`truncated`) não zera o bootstrap. Misturar os dois enviesa $Q$ para baixo.

---

## 0.3 Componentes adicionados pelo método

| # | Componente | Descrição no paper | Parâmetros [paper] |
|---|---|---|---|
| C1 | **Replay ratio 1** | Um passo de gradiente por passo de ambiente. | RR = 1 |
| C2 | **Hard reset** | Reinicializa **todos** os parâmetros do ator e dos críticos (não só as últimas camadas, como no *soft reset* do SR-SPR/BBF). | a cada $10^5$ passos de gradiente |
| C3 | **Passos offline no reset** | No momento do reset o RR sobe para $6.4\times10^3$: são dados 6.400 passos de gradiente sobre o buffer atual, **sem interação com o ambiente**. Depois o treino online volta a RR = 1. | 6.400 passos |
| C4 | **Dados offline + amostragem simétrica** | Dataset $\mathcal D_{\pi_o}$ de transições da IA built-in. Cada batch tem 50% do buffer online $\mathcal D_\pi$ e 50% de $\mathcal D_{\pi_o}$ (como no RLPD). $\mathcal D_{\pi_o}$ é **removido após o primeiro reset de cada fase do currículo**, porque é sub-ótimo. | batch online 512 + batch offline 512; 1.000 episódios por fase |
| C5 | **Layer normalization** | LayerNorm nas camadas ocultas do ator e dos críticos, para mitigar a superestimação catastrófica de $Q$ fora da distribuição. **Sem ensemble** de Q-networks (diferente do RLPD). | ator e crítico: 5 camadas × 256, ReLU, LayerNorm |
| C6 | **Currículo de cenários** | Cenários divididos em $N$ fases. Cada fase reaproveita parte dos cenários da anterior ($C^i\cap C^{i-1}\neq\emptyset$). A fase avança quando a taxa de sucesso média atinge um limiar. Cada fase tem seu próprio $\mathcal D_{\pi_o}$. | N = 3; limiar 0.90; [11, 18, 25] cenários |
| C7 | **Fine-tuning por amostragem simétrica (RaE)** | Para um cenário em que o agente falha: redes novas, treino só no cenário novo, batch 50% do buffer anterior $\mathcal D_{\pi_i}$ + 50% do buffer novo $\mathcal D_{\pi_{i+1}}$. Ao final os buffers são unidos. | 200k passos por iteração |

### Pseudocódigo (reconstruído a partir da Seção 3.3)

```text
inicializa π_θ, Q_φ1, Q_φ2, alvos Q̄ ← Q
D_π ← ∅                         # buffer online
D_πo ← dataset da fase 1          # C4
para t = 1..T:
    a ← aleatória se t ≤ warmup senão a ~ π_θ(·|s)
    executa a, armazena (s, a, r, s', d) em D_π
    repete RR vezes:                                    # C1
        B ← amostra(D_π, D_πo)                          # C4: 50/50 ou só D_π
        atualiza crítico, ator, α, alvos  (SAC)
        g ← g + 1
        se g mod K_reset = 0:                           # C2
            reinicializa θ, φ1, φ2, φ̄ e otimizadores
            se primeiro reset da fase: D_πo ← ∅         # C4
            repete M_offline vezes:                     # C3
                B ← amostra(D_π, D_πo); atualiza SAC
    se fim de episódio: registra sucesso                # C6
        se taxa de sucesso ≥ limiar: avança fase, D_πo ← dataset da nova fase
```

### Hiperparâmetros (Tabela 3 do paper)

| Parâmetro | Valor |
|---|---|
| Batch online / offline | 512 / 512 |
| Buffer | $10^7$ |
| Action repetitions | 5 |
| Max timesteps por episódio | 300 |
| $\gamma$ | 0.997 |
| Otimizador | Adam ($\beta_1 = 0.9$, $\beta_2 = 0.999$), lr $5\times10^{-4}$ |
| Replay ratio | 1 |
| Fases do currículo | 3 |
| Reset interval | 100.000 passos de gradiente |
| Offline steps | 6.400 |
| Ações aleatórias iniciais | 25.000 |
| Episódios de demonstração por fase | 1.000 |
| Redes $\pi$ e $Q$ | 5 camadas, largura 256, LayerNorm |
| Treino total | 600.000 passos |

Não informados: $\tau$, $\alpha$ / entropia alvo, *clamp* de $\log\sigma$. Ver [06-decisoes.md](06-decisoes.md).

---

## 0.4 Ablações do paper (Seção 4.3)

| Variante | Componentes ativos | Resultado reportado |
|---|---|---|
| (i) Método completo | C1–C6 | Melhor desempenho, atingido mais cedo e com menor variância. |
| (ii) Sem RR alto e resets | C1, C4, C5, C6 | Queda forte. Os resets são "fundamentais". |
| (iii) Sem dados offline | C1–C3, C5, C6 | Mesmo desempenho assintótico; início muito mais lento. |
| (iv) Sem currículo (só a fase final) | C1–C5 | Média parecida, maior variância. |
| (v) Sem passos offline no reset | C1, C2, C4–C6 | Média parecida, treino mais instável. |
| (vi) SAC padrão | — | Iguala a IA built-in só após 4 dias (vs. < 1 dia do método). |
| Fine-tuning sem amostragem simétrica | C7 sem 50/50 | Mais lento e pior que com amostragem simétrica. |

Resultado agregado: o método treina **~50% mais rápido** que o SAC.

## 0.5 Resultados em MuJoCo (Apêndice G)

Orçamento de 100k amostras, datasets D4RL *medium* como dados offline, sem currículo.

| Tarefa | SAC | Método |
|---|---|---|
| Hopper | 1830.02 ± 479.80 | 1911.12 ± 409.40 |
| HalfCheetah | 1401.39 ± 140.15 | 4552.16 ± 129.32 |
| Ant | 1253.02 ± 36.27 | 1767.12 ± 425.99 |
| Humanoid | 2059.02 ± 555.02 | 604.83 ± 48.03 |

O método perde em Humanoid. Os autores atribuem a perda à combinação de hard resets com otimização de RR alto em tarefas de alta dimensão.

---

## 0.6 Mapeamento para Gymnasium (escopo desta reprodução)

O ambiente do paper (EA SPORTS FC 25) não é público. A reprodução preserva a **estrutura** de cada componente em ambientes baratos:

| Elemento do paper | Equivalente nesta reprodução |
|---|---|
| IA built-in do goleiro ($\pi_o$) | Controlador heurístico do ambiente: o `heuristic` oficial do LunarLander, bombeamento de energia no MountainCar, swing-up por energia no Pendulum. Ruído é injetado para torná-lo sub-ótimo. |
| Cenários do jogo | Parâmetros físicos do ambiente: vento, turbulência e gravidade no LunarLander. |
| Fases do currículo | Conjuntos crescentes de cenários com sobreposição entre fases. |
| Avaliação quantitativa independente | Avaliação determinística (ação = média) na distribuição de cenários da fase final. |
| "Cenário em que o agente falha" (fine-tuning) | Cenário fora do currículo, por exemplo vento forte. |
| D4RL medium (MuJoCo) | Dataset gerado por um SAC parcialmente treinado (~1/3 do desempenho), seguindo o protocolo de construção do D4RL. Opcional. |

Ambientes, orçamentos e protocolo estão em [05-experimentos.md](05-experimentos.md).
