# Resultados

Este documento traz os resultados dos experimentos definidos em [05-experimentos.md](architecture/05-experimentos.md).

- **Escala:** reduzida. Rede 2×256 (ADR-17), 100k passos no LunarLander, 3 sementes e CPU.
- **Estatísticas:** IQM entre sementes com IC bootstrap de 95%. Com n = 3, o IQM equivale à mediana e os intervalos são largos, então as diferenças pequenas não são conclusivas.
- **Reprodução:**

  ```bash
  ./scripts/reproduce.sh
  ```

- **Figuras:** a cópia versionada fica em `docs/figures/`. As figuras originais ficam em `runs/<experimento>/figures/`.

## E0 — Validação do SAC nativo

Este experimento compara o SAC nativo com duas bibliotecas no Pendulum-v1, com 20k passos e os mesmos hiperparâmetros: perfil `validation`, rede 2×256 sem LayerNorm, lr 3e-4, batch 256, $\tau$ = 0,005 e $\alpha$ automático.

- **SB3:** a biblioteca inteira, com laço, buffer e perdas próprios.
- **TorchRL:** só o `SACLoss` e o `SoftUpdate` da biblioteca, rodando sobre o laço e o buffer deste projeto. Isola a conferência das perdas.

![E0](figures/e0/curves.png)

| Implementação | Final IQM [IC 95%] | Média ± dp | AUC | Passos até −200 |
|---|---|---|---|---|
| SAC nativo (`saclab`) | −125.0 [−137.5, −116.1] | −125.0 ± 9.1 | −378 | 5k |
| Stable-Baselines3 | −126.6 [−138.1, −116.9] | −126.6 ± 8.7 | −381 | 9k |
| TorchRL | −127.6 [−136.4, −119.8] | −127.6 ± 6.8 | −369 | 4k |

**A implementação nativa está correta.** As três curvas se sobrepõem a partir de 9k passos. Os intervalos finais praticamente coincidem, e o AUC difere em menos de 3%.

A diferença em "passos até −200" vem de uma única avaliação. A curva média do SB3 fica logo abaixo do limiar em 5k passos e o cruza em 9k. É ruído de 3 sementes, não uma diferença de algoritmo.

## E1 — Ablação do paper no LunarLander

Este é o análogo da Fig. 3 do paper. O ambiente tem três fases de currículo e vento crescente (`calm/breeze` → `windy/gusty` → `heavy/storm`). O limiar de sucesso é 200. A política comportamental $\pi_o$ obtém 75 na fase final.

![Curvas de aprendizado](figures/e1/curves.png)

Na figura acima:

- As linhas tracejadas marcam as trocas de fase do currículo.
- As linhas pontilhadas marcam os resets, a cada 25k passos de gradiente. Como o aquecimento é de 5k passos, eles caem nos passos de ambiente 30k, 55k e 80k.
- A linha tracejada escura é o retorno de $\pi_o$.
- O sombreado mostra ±1 desvio padrão entre as sementes.

![Painéis de ablação](figures/e1/ablation_panels.png)

| Variante | Final IQM [IC 95%] | Média ± dp | AUC | Passos até 200 | Passos até $\pi_o$ (75) | Speedup vs SAC |
|---|---|---|---|---|---|---|
| (i) método completo | **195.7** [189.4, 202.4] | 195.7 ± 5.3 | 95.4 | **65k** | **15k** | +83% |
| (ii) sem RR alto e resets | 172.0 [141.9, 215.1] | 172.0 ± 31.2 | **107.6** | 85k | 15k | +83% |
| (iii) sem dados offline | 145.4 [110.6, 195.0] | 145.4 ± 36.0 | 48.9 | — | 45k | +50% |
| (iv) sem currículo | 187.4 [163.5, 204.3] | 187.4 ± 17.4 | 73.5 | — | 15k | +83% |
| (v) sem passos offline no reset | 191.7 [175.9, 222.0] | 191.7 ± 21.4 | 18.8 | 90k | 15k | +83% |
| (vi) SAC | 83.0 [−8.2, 217.9] | 83.0 ± 97.4 | −8.3 | — | 90k | — |
| sem LayerNorm (extra) | 213.2 [191.3, 230.4] | 213.2 ± 16.3 | 94.7 | 20k | 15k | +78% |

O speedup mede quanto antes cada variante atinge o desempenho final do SAC, que é 83. Esse alvo é baixo, por isso quase todas as variantes saturam no mesmo valor.

**Queda pós-reset.** A tabela mostra o retorno médio entre as sementes na última avaliação antes de cada reset e na primeira depois dele, já após a rajada offline.

| Variante | Reset 1 (25k → 30k) | Reset 2 (50k → 55k) | Reset 3 (75k → 80k) |
|---|---|---|---|
| (i) método completo | 106 → −11 | 159 → 70 | 219 → 92 |
| (iv) sem currículo | 144 → −37 | 127 → −35 | 191 → 28 |
| (v) sem passos offline no reset | 106 → **−288** | 134 → **−258** | 164 → **−487** |
| sem LayerNorm | 169 → −66 | 183 → −13 | 183 → −16 |

**Custo.** Todas as variantes fazem 95k passos de gradiente online. As variantes com reset e passos offline somam mais 19,2k passos offline (3 × 6.400). O tempo de parede vai de 1.064 s no SAC a 2.016 s em `no_resets`, numa única thread de CPU.

### Critérios de sucesso (05-experimentos.md §5.6)

| # | Critério | Resultado |
|---|---|---|
| 1 | `full` atinge o limiar antes de `sac` | **Atendido.** `full` chega a 200 em 65k passos. `sac` não chega em 100k. `full` atinge o nível de $\pi_o$ em 15k passos, contra 90k do `sac`: 6× menos interação. |
| 2 | `no_offline` mais lento no início e próximo no final | **Atendido no início.** O AUC é metade do de `full` (49 contra 95). A variante atinge $\pi_o$ em 45k passos, contra 15k. No final ainda está abaixo (145 contra 196). |
| 3 | `no_resets` termina abaixo de `full` | **Inconclusivo.** A média é menor (172 contra 196) e o desvio é 6× maior (31 contra 5), mas os intervalos se sobrepõem. O AUC de `no_resets` é o maior de todos. |
| 4 | `no_offline_steps` com quedas pós-reset mais profundas | **Atendido com folga.** Sem a rajada offline, o agente reinicializado cai para −260 a −490 a cada reset. Com a rajada, o retorno não cai abaixo de −11. |
| 5 | `full` supera $\pi_o$ | **Atendido.** 196 contra 75. A variante cruza o nível de $\pi_o$ em 15k passos e não volta abaixo dele, exceto na queda do primeiro reset. |

### Leitura

**Os dados offline são o componente dominante.** Isso concorda com o paper. Sem $\mathcal D_{\pi_o}$:

- O AUC cai pela metade.
- O agente leva 3× mais passos para alcançar $\pi_o$.
- O desempenho final é o pior entre as variantes do método.

A amostragem simétrica entrega ao crítico transições com retorno positivo desde o passo zero. Uma exploração aleatória no LunarLander com vento leva dezenas de milhares de passos para encontrá-las.

**O método completo é muito mais eficiente que o SAC vanilla.** Isso também concorda com o paper. A diferença é a maior da tabela:

| Métrica | Método completo | SAC |
|---|---|---|
| AUC | 95 | −8 |
| Retorno final | 196 | 83 |
| Desvio entre sementes | 5 | 97 |

O desvio baixo do método é relevante: o paper motiva o método justamente pela estabilidade entre execuções.

**A rajada offline no reset (C3) é necessária para a estabilidade.** Isso concorda com o paper. O paper relata que (v) tem média parecida com (i), mas desvio maior e, às vezes, supera (i). Aqui a média final também é parecida (192 contra 196), e o desvio é 4× maior (21 contra 5). O efeito na curva é mais forte que no paper:

- Sem a rajada, cada reset derruba o agente para um desempenho pior que o aleatório, e o AUC cai de 95 para 19.
- Com 6.400 passos offline sobre o buffer, o agente reinicializado volta ao nível de $\pi_o$ ou acima dele na avaliação seguinte.

**Os resets em si não trazem ganho neste orçamento.** Isso diverge do paper, que chama o componente de (ii) de "fundamental". Aqui `no_resets` tem o maior AUC e um desempenho final estatisticamente indistinguível de `full`.

- **Hipótese.** O paper atribui o ganho à plasticidade: os resets impedem a rede de ficar presa em ótimos locais (D'Oro et al., 2022). A perda de plasticidade e o viés de primazia se acumulam ao longo de muitos passos de gradiente. O paper treina de 18 a 24 h com uma rede de 5 camadas. Com 100k passos e 2×256, a plasticidade ainda não se esgotou, e cada reset custa uma queda transitória sem retorno compensatório.
- **Como testar.** O próximo passo seria rodar 300k+ passos ou usar o perfil `paper` (4×256).

**O currículo estabiliza, mas não muda a média.** Isso concorda com o paper. O paper relata que (iv) tem desempenho parecido com (i), mas desvio maior e pico alcançado mais tarde, porque misturar cenários fáceis e difíceis desde o início torna o treino ruidoso. Aqui:

| Métrica | `no_curriculum` | `full` |
|---|---|---|
| Retorno final | 187 | 196 |
| Desvio entre sementes | 17 | 5 |
| AUC | 74 | 95 |

Além disso, `no_curriculum` nunca cruza 200 na curva média. Como treina direto na fase mais difícil, a queda pós-reset também é maior.

**LayerNorm não ajuda aqui.** O paper usa LayerNorm "para mitigar a superestimação catastrófica", seguindo o RLPD, mas não o ablaciona isoladamente. A variante extra `no_layernorm` tem o maior retorno final (213), alcança 200 já em 20k passos e tem AUC igual ao de `full`.

- **Hipótese.** A superestimação que o LayerNorm contém vem de extrapolar Q para ações fora da distribuição do batch offline. Ela cresce com a profundidade da rede e com o replay ratio. Numa rede 2×256 com RR = 1 e $\pi_o$ ruidosa, que cobre bem o espaço de ações, o problema não aparece, e a normalização apenas muda a dinâmica de otimização.
- **Evidência.** O LayerNorm aparece também no E3, isolado, sobre o SAC.

### Resumo do E1

Quatro dos cinco critérios foram atendidos e um ficou inconclusivo:

- Atendidos: speedup sobre o SAC, ganho dos dados offline, papel da rajada offline e superação de $\pi_o$.
- Inconclusivo: o ganho dos resets.

Estes resultados estão alinhados com o paper:

- os dados offline dominam o início;
- currículo e rajada offline reduzem a variância sem mudar muito a média;
- o método completo é o mais estável (dp 5, contra 17–97 das demais variantes do paper).

A divergência está nos resets e no LayerNorm. São justamente os dois componentes cujo efeito depende de treino longo e de rede profunda, que este projeto reduziu.

## E2 — Dados offline e exploração difícil (MountainCarContinuous)

O MountainCarContinuous tem recompensa esparsa: +100 ao alcançar a bandeira, menos uma penalidade quadrática por energia gasta. É o teste mais direto do papel de $\mathcal D_{\pi_o}$ na exploração. O limiar é 90. $\pi_o$ obtém 84, com 16% de sucesso.

Neste ambiente o orçamento é de 50k passos, com resets a cada 12,5k passos de gradiente (passos de ambiente 17,5k, 30k e 42,5k).

![E2](figures/e2/curves.png)

| Variante | Final IQM [IC 95%] | Média ± dp | AUC | Sementes que alcançam a bandeira (sucesso ≥ 50%) | Primeiro sucesso ≥ 50% |
|---|---|---|---|---|---|
| (vi) SAC | 0.0 [0.0, 0.0] | 0.0 ± 0.0 | −0.1 | 0/3 | — |
| SAC + dados offline + LayerNorm | **73.5** [31.0, 94.8] | 73.5 ± 30.0 | 22.3 | **3/3** | 12,5k / 17,5k / 27,5k |
| (i) método completo | 41.1 [−1.2, 62.7] | 41.1 ± 29.9 | **24.3** | **3/3** | 12,5k / 25k / 27,5k |

**Sem dados offline, o SAC não sai do lugar.** As 3 sementes convergem para a política "não acelerar", com retorno 0. É o ótimo local clássico do MountainCar: a exploração gaussiana nunca encontra a bandeira, e a penalidade de energia empurra a ação para zero.

**Com $\mathcal D_{\pi_o}$, todas as sementes resolvem.** As transições de $\pi_o$ que chegam à bandeira propagam o +100 pelo crítico via alvo TD desde o primeiro batch. O agente supera $\pi_o$: as três sementes de `sac+offline_data+layer_norm` terminam entre 94 e 95, acima dos 84 de $\pi_o$.

Este é o resultado mais nítido do projeto e confirma o argumento central do paper: dados de uma política sub-ótima resolvem a exploração e depois podem ser descartados.

**Os resets custam caro aqui.** `full` tem AUC parecido, mas desempenho final menor. Em uma das sementes, o agente estava em 94 com 100% de sucesso antes do terceiro reset, em 42,5k. Depois do reset, ele cai para 55 e, em seguida, converge para "não acelerar", terminando em −2,5. As outras duas terminam em 93 e 94.

A explicação provável é o descarte de $\mathcal D_{\pi_o}$ no primeiro reset. Depois dele, a rede nova depende só do buffer online. Nesse buffer, as transições que alcançam a bandeira são minoria, e os 3.200 passos offline nem sempre bastam para reconstruir o caminho.

## E3 — Ablação aditiva no Pendulum

Aqui a pergunta é o que cada componente adiciona sozinho ao SAC. O ambiente é o Pendulum-v1, com 20k passos e resets a cada 5k passos de gradiente (passos de ambiente 6k, 11k e 16k). $\pi_o$ obtém −461.

![E3](figures/e3/ablation_panels.png)

| Variante | Final IQM [IC 95%] | Média ± dp | AUC | Retorno na última avaliação (média) |
|---|---|---|---|---|
| (vi) SAC | −125.8 [−138.5, −119.1] | −125.8 ± 9.0 | −367 | −126 |
| SAC + LayerNorm | −159.6 [−191.3, −137.0] | −159.6 ± 23.1 | **−338** | −151 |
| SAC + resets | −310.4 [−342.1, −252.3] | −310.4 ± 41.2 | −783 | −141 |
| SAC + resets + passos offline no reset | −130.2 [−141.0, −118.1] | −130.2 ± 9.4 | −429 | −131 |
| SAC + dados offline + LayerNorm | −135.9 [−145.3, −124.7] | −135.9 ± 8.5 | −348 | −134 |
| (i) método completo | −134.6 [−149.0, −118.9] | −134.6 ± 12.3 | −380 | −147 |

**O Pendulum tem efeito teto.** O SAC vanilla resolve o problema em 4k passos, e todas as variantes cruzam −200 na mesma avaliação. Não sobra eficiência amostral para nenhum componente melhorar. Por isso as diferenças finais ficam dentro do ruído, com uma exceção, discutida abaixo.

**Os resets sozinhos são destrutivos.** `sac+resets` cai para cerca de −1.300 a cada reset e leva de 3k a 4k passos para voltar. O IQM final de −310 reflete essa recuperação: os últimos 10% das avaliações incluem a queda do reset em 16k. Na última avaliação, a variante já voltou a −141.

**A rajada offline (C3) anula quase todo esse custo.** Com 2.000 passos offline após cada reset, a queda vai de cerca de −1.300 para −390 a −780. A recuperação ocorre na avaliação seguinte, e o desempenho final volta ao do SAC (−130 contra −126).

Este é o isolamento mais limpo de C3 nos experimentos. Ele mostra a mesma coisa que o E1: resets só são viáveis acompanhados da rajada offline.

**LayerNorm e dados offline aceleram um pouco o início.** `sac+layer_norm` e `sac+offline_data+layer_norm` têm os melhores AUCs (−338 e −348, contra −367 do SAC). A diferença vem dos primeiros 4k passos: em 3k passos, as duas variantes já estão em −460 e −630, enquanto o SAC está em −920. O efeito é pequeno porque o problema é fácil.

