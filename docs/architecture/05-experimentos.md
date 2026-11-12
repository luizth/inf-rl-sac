# 5. Protocolo experimental

## 5.1 Princípios

- **Ambientes baratos primeiro.** Todo experimento principal roda em CPU. O MuJoCo é opcional e fica por último.
- **Mesmo orçamento de interação para todas as variantes.** A comparação é por passos de ambiente, como no paper. Os passos offline (C3) não consomem ambiente, mas são reportados como custo computacional.
- **Sementes independentes.** Cada variante usa as mesmas sementes. O dataset offline é coletado com uma semente fixa e compartilhado entre variantes e sementes, como o dataset da IA built-in no paper.
- **Avaliação separada do treino.** Política determinística (`tanh(μ)`), ambiente de avaliação separado, distribuição de cenários da fase final. É o equivalente à "automatic quantitative evaluation" do paper, independente do currículo.

## 5.2 Ambientes e configuração por ambiente

| Chave | Gymnasium | Papel | Orçamento | Warmup | Reset interval | Offline steps | Currículo | Sucesso |
|---|---|---|---|---|---|---|---|---|
| `pendulum` | `Pendulum-v1` | Sanidade, ablação aditiva barata | 20k | 1k | 5k | 2.000 | — | retorno ≥ −200 |
| `mountaincar` | `MountainCarContinuous-v0` | Exploração com recompensa esparsa: teste do valor dos dados offline | 50k | 5k | 12,5k | 3.200 | — | retorno ≥ 90 |
| `lunarlander` | `LunarLander-v3` (`continuous=True`) | **Reprodução principal**: todos os componentes, incluindo currículo e fine-tuning | 100k | 5k | 25k | 6.400 | 3 fases | retorno ≥ 200 |
| `hopper` | `Hopper-v5` | Apêndice G (opcional) | 100k | 5k | 25k | 6.400 | — | — |
| `halfcheetah` | `HalfCheetah-v5` | Apêndice G (opcional) | 100k | 5k | 25k | 6.400 | — | — |

Regra de escala: o paper faz cerca de 6 resets em 600k passos. Aqui o intervalo é `orçamento / 4`, o que dá 3 resets por execução. O burst offline mantém o valor do paper (6.400) quando cabe no intervalo e é reduzido nos ambientes curtos.

### Currículo do LunarLander (análogo aos cenários do jogo)

| Cenário | Parâmetros |
|---|---|
| `calm` | sem vento |
| `breeze` | `wind_power=5`, `turbulence_power=0.5` |
| `windy` | `wind_power=10`, `turbulence_power=1.0` |
| `gusty` | `wind_power=15`, `turbulence_power=1.5` |
| `heavy` | `gravity=-11.5`, `wind_power=10`, `turbulence_power=1.0` |
| `storm` (fora do currículo: teste de generalização) | `wind_power=20`, `turbulence_power=2.0` |
| `gale` (fora do currículo: fine-tuning) | `wind_power=40`, `turbulence_power=3.0` |

| Fase | Cenários | Sobreposição com a anterior |
|---|---|---|
| 1 | `calm` | — |
| 2 | `calm`, `breeze`, `windy` | `calm` |
| 3 (final) | `calm`, `breeze`, `windy`, `gusty`, `heavy` | `calm`, `breeze`, `windy` |

A fase avança quando a taxa de sucesso nos últimos 20 episódios atinge 0,7, ou quando a fase atinge `orçamento / 3` passos (avanço forçado, ver ADR-12). A variante (iv) treina desde o início na fase 3, que contém os cenários fáceis, como no paper.

### Políticas comportamentais $\pi_o$ (análogo da IA built-in)

| Ambiente | $\pi_o$ | Como fica sub-ótima | Retorno de $\pi_o$ (sucesso) |
|---|---|---|---|
| Pendulum | Swing-up por energia + PD no topo | Ganho de energia 0,2 e ruído gaussiano σ = 0,8 | −461 (10%) |
| MountainCar | Bombeamento de energia (empurra no sentido da velocidade) | Magnitude 0,4, ruído 0,3 e ação aleatória com p = 0,6. Chega à bandeira, mas gasta energia | 84 (16%) |
| LunarLander | `heuristic()` oficial do Gymnasium | Ruído 0,3 e ação aleatória com p = 0,2. Não compensa o vento | fase 1: 128 (32%) · fase 2: 118 (25%) · fase 3: 75 (16%) |
| MuJoCo | SAC parcialmente treinado, parado em ~1/3 do desempenho (protocolo D4RL *medium*) | Por construção | — |

A calibração mira o nível *medium*: bem melhor que aleatório, claramente abaixo do ótimo. A heurística do LunarLander sem degradação atinge ~270 em todas as fases, perto do teto do SAC, e não deixaria espaço para o agente superá-la, que é o objetivo do paper ao descartar $\mathcal D_{\pi_o}$.

## 5.3 Experimentos

| ID | Pergunta | Ambiente | Variantes | Sementes |
|---|---|---|---|---|
| **E0** | A implementação nativa do SAC está correta? | `pendulum`, `lunarlander` | `sac` (nativo, 2×256) vs SB3 vs TorchRL, mesmos hiperparâmetros | 3 |
| **E1** | Reprodução da ablação do paper (Fig. 3) | `lunarlander` | (i) `full`, (ii) `no_resets`, (iii) `no_offline`, (iv) `no_curriculum`, (v) `no_offline_steps`, (vi) `sac`, mais `no_layernorm` | 5 (mínimo 3) |
| **E2** | Dados offline resolvem exploração difícil? | `mountaincar` | `sac`, `sac+offline_data+layer_norm`, `full` | 5 |
| **E3** | Ablação aditiva: quanto cada componente adiciona sozinho? | `pendulum` | `sac`, `sac+layer_norm`, `sac+resets`, `sac+resets+reset_offline_steps`, `sac+offline_data`, `full` | 5 |
| **E4** | Fine-tuning por amostragem simétrica (Fig. 4 e Tab. 2) | `lunarlander`, cenário `gale` (100k passos) | `finetune(symmetric=True)` vs `finetune(symmetric=False)` (buffer compartilhado, amostragem uniforme) | 3 |
| **E5** (opcional) | Generalização para MuJoCo 100k (Tab. 4) | `hopper`, `halfcheetah` | `sac`, `full` | 3 |

## 5.4 Hiperparâmetros comuns

| Parâmetro | E0 (validação) | E1–E5 (método) | Paper |
|---|---|---|---|
| Rede ator / crítico | 2×256, sem LN | 2×256 (perfil `method`, ADR-17); 4×256 no perfil `paper` | 5 camadas × 256 |
| LayerNorm | não | conforme a variante (C5) | sim |
| Batch online / offline | 256 / — | 256 / 256 | 512 / 512 |
| lr (ator, crítico, α) | 3e-4 | 5e-4 | 5e-4 |
| $\gamma$ | 0,99 | 0,99 | 0,997 (com action repeat 5) |
| $\tau$ | 0,005 | 0,005 | não informado |
| $\alpha$ | auto, $\bar{\mathcal H} = -\dim\mathcal A$ | auto | não informado |
| Replay ratio | 1 | 1 | 1 |

O SAC vanilla de E1–E5 usa a mesma rede e os mesmos hiperparâmetros do método, sem LayerNorm. Assim a diferença entre variantes vem só dos componentes. O SAC "de livro" (2×256) aparece apenas em E0.

## 5.5 Métricas

| Métrica | Definição | Corresponde a |
|---|---|---|
| Curva de aprendizado | Retorno médio de avaliação vs. passos de ambiente; média ± desvio entre sementes; marcadores de reset e troca de fase | Fig. 3 (esquerda) |
| Desempenho final | IQM entre sementes da média dos últimos 10% das avaliações, com IC bootstrap de 95% | Fig. 3 (direita) |
| AUC | Área sob a curva normalizada pelo orçamento: eficiência amostral numa só escala | — |
| Passos até o limiar | Primeiro passo em que a curva média cruza o limiar de sucesso | "outperforms built-in AI in less than one day" |
| Speedup | 1 − passos(método) / passos(SAC) para atingir o desempenho final do SAC | "50% faster" |
| Desempenho de $\pi_o$ | Retorno médio da política comportamental: linha horizontal nos gráficos | "Built-in AI" na Fig. 1 |
| Custo computacional | Total de passos de gradiente (online + offline) e tempo de parede | Fig. 1 (inferior esquerda) |

## 5.6 Critérios de sucesso da reprodução

A reprodução é considerada bem-sucedida, em escala reduzida, se em E1:

1. `full` atinge o limiar de sucesso em menos passos que `sac` (speedup > 0).
2. `no_offline` é mais lento no início que `full` e se aproxima dele no final.
3. `no_resets` termina abaixo de `full`.
4. `no_offline_steps` mostra quedas pós-reset mais profundas, ou maior variância, que `full`.
5. `full` supera o desempenho de $\pi_o$.

Resultados que contradigam o paper são reportados como tal, com a hipótese mais provável (escala, ambiente, hiperparâmetros).
