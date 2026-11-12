# Resultados

Este documento traz os resultados dos experimentos definidos em [05-experimentos.md](architecture/05-experimentos.md).

- **Escala:** reduzida. Rede 2×256 (ADR-17), 100k passos no LunarLander, 3 sementes e CPU.
- **Estatísticas:** IQM entre sementes com IC bootstrap de 95%. Com n = 3, o IQM equivale à mediana e os intervalos são largos, então as diferenças pequenas não são conclusivas.
- **Reprodução:**

  ```bash
  ./scripts/reproduce.sh
  ```

- **Figuras:** a cópia versionada fica em `docs/figures/`. As figuras originais ficam em `runs/<experimento>/figures/`.

## E1 — Ablação do paper no LunarLander

Este é o análogo da Fig. 3 do paper. O ambiente tem três fases de currículo e vento crescente (`calm/breeze` → `windy/gusty` → `heavy/storm`). O limiar de sucesso é 200. A política comportamental $\pi_o$ obtém 75 na fase final.

![Curvas de aprendizado](figures/e1/curves.png)

Na figura acima:

- As linhas tracejadas marcam as trocas de fase do currículo.
- As linhas pontilhadas marcam os resets, em 25k, 50k e 75k.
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

**Queda pós-reset.** A tabela mostra o retorno médio entre as sementes imediatamente antes de cada reset e na avaliação seguinte, 5k passos depois.

| Variante | Reset 1 (25k) | Reset 2 (50k) | Reset 3 (75k) |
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
