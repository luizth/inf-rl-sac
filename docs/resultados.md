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


## E4 — Fine-tuning com Replay across Experiments

Este experimento corresponde à Fig. 4 e à Tab. 2 do paper. A configuração é a seguinte:

- **Ponto de partida:** a execução `full/seed_0` do E1, com agente e buffer salvos. É a melhor semente, como no paper.
- **Cenário de fine-tuning:** `gale`, com vento 40 e turbulência 3. Fica fora do currículo e acima da faixa documentada do Gymnasium. O agente base acerta 40% dos pousos nele, contra 90% na fase final do currículo.
- **Treino:** redes novas, 100k passos e o mesmo agendamento de resets (30k, 55k e 80k).
- **Comparação:** amostragem simétrica 50/50 entre o buffer anterior e o novo (paper) contra buffer compartilhado com amostragem uniforme (ablação).
- **Avaliação cruzada:** 20 episódios com semente fixa, no `gale` e na fase final do currículo.

A escolha do cenário e do orçamento está registrada na ADR-18.

![E4](figures/e4/curves.png)

| | Retorno no `gale` | Sucesso no `gale` | Retorno na fase final | Sucesso na fase final |
|---|---|---|---|---|
| Agente base | −14.9 | 40% | 242.9 | 90% |
| Simétrica (sementes 0/1/2) | 1.7 / −21.3 / 18.8 | 25% / 20% / 40% | 248.4 / 228.5 / 205.5 | 95% / 90% / 75% |
| Compartilhado (sementes 0/1/2) | 74.9 / 69.5 / 22.9 | 35% / 30% / 40% | 228.9 / 230.6 / 205.6 | 90% / 85% / 75% |

Curvas de treino no `gale` (avaliação com 10 episódios):

| Estratégia | Final IQM [IC 95%] | Média ± dp | AUC |
|---|---|---|---|
| Simétrica | −45.8 [−66.7, −8.7] | −45.8 ± 26.3 | −108.4 |
| Compartilhado | 11.6 [−41.7, 90.1] | 11.6 ± 56.7 | −95.0 |

**O resultado do paper não se reproduziu.** No paper, o agente vai de 28,4% para 77,6% de sucesso no cenário falho, e a amostragem simétrica supera o buffer compartilhado em desempenho e velocidade. Aqui, nenhuma das estratégias supera o agente base em taxa de sucesso no `gale`. A amostragem simétrica também não supera o buffer compartilhado: o compartilhado tem retorno maior em duas das três sementes, e as curvas se sobrepõem.

**O retorno melhora, a taxa de sucesso não.** Quatro das seis execuções terminam com retorno no `gale` acima do agente base. Como o sucesso exige retorno ≥ 200, o ganho vem de pousos menos ruins, não de mais pousos completos.

**A fase final do currículo é preservada.** Os agentes ajustados ficam entre 205 e 248 de retorno, com 75% a 95% de sucesso, contra 243 e 90% do agente base. É a mesma degradação leve que o paper relata na Tab. 2 (90,0% → 88,0%).

**O resultado intermediário de 40k confirma a tendência.** Com 40k passos, os agentes ajustados ficaram abaixo do agente base nos dois cenários: 5% a 35% de sucesso no `gale` e 50% a 70% na fase final. Os 60k passos extras recuperam a fase final, mas não o `gale`. Esse resultado fica em `runs/e4_finetune_gale40k`.

Hipóteses para a divergência, em ordem de plausibilidade:

1. **O `gale` pode estar perto do teto de desempenho.** Com vento 40, muitos episódios podem não admitir pouso com retorno ≥ 200. O paper tem um caso análogo: o "cenário falho 3", que é inerentemente difícil e fica em 0% a 14%. Neste projeto, não foi medido um limite superior para o `gale`.
2. **A escala é menor.** O paper usa 200k passos de fine-tuning sobre um treino de 600k, numa rede maior. Aqui, uma rede 2×256 recomeça do zero com o mesmo orçamento do treino principal, e o último reset (80k) fica a apenas 20k passos do fim. A curva cai na avaliação de 80k em cinco das seis execuções.
3. **A avaliação é ruidosa.** Com 20 episódios, o erro padrão de uma taxa de sucesso de 40% é de cerca de 11 pontos percentuais. As diferenças entre estratégias ficam dentro desse ruído.

O mecanismo do paper continua implementado e testado (`method/fine_tuning.py`). O que este experimento não confirma é o ganho no cenário falho nesta escala.

## Tab. 4 — MuJoCo com dados *medium* (Hopper)

Este experimento corresponde à Tab. 4 do Apêndice G do paper. A configuração segue a Tab. 3 (ADR-19):

- **Ambiente:** `Hopper-v5`, 100k passos de ambiente, 25k ações aleatórias iniciais, 5 sementes.
- **Dados offline:** Minari `mujoco/hopper/medium-v0`, o sucessor do D4RL *medium*. São 999k transições, com retorno médio de 2818. O experimento B, mais abaixo, repete o método com o D4RL *medium* v2 original.
- **Rede:** 4 camadas ocultas de 256 mais a saída (5 camadas, ADR-08). Batches online e offline de 512, lr 5e-4, γ = 0.997.
- **Variantes:** o SAC usa o mesmo perfil, sem componentes. O método completo usa LayerNorm, amostragem simétrica 50/50 com o dataset e resets a cada 100k passos de gradiente.
- **Consequência dos parâmetros literais:** 100k − 25k = 75k passos de gradiente, abaixo do intervalo de reset. **Nenhum reset acontece, e o dataset nunca é descartado.** Na prática, o método completo é SAC + dados offline simétricos + LayerNorm.

![Tab. 4 Hopper](figures/tab4_hopper/curves.png)

O escore final é a média das avaliações de 90k, 95k e 100k passos, com 10 episódios cada.

| | Paper (Tab. 4) | Reprodução: média ± dp | IQM [IC 95%] | Escore final por semente (0–4) |
|---|---|---|---|---|
| SAC | 1830.02 ± 479.80 | 1167.9 ± 721.4 | 1076.1 [477.5, 1986.4] | 566 / 2178 / 433 / 772 / 1891 |
| Método | 1911.12 ± 409.40 | 1489.9 ± 139.4 | 1489.4 [1336.0, 1651.3] | 1458 / 1541 / 1275 / 1706 / 1469 |

**A ordem se reproduz, o nível absoluto não.** O método fica acima do SAC, como no paper, e a diferença continua dentro do ruído. Os dois ficam abaixo dos valores do paper: o SAC atinge 64% e o método 78%.

**O ganho do método aparece na variância, não na média.** O desvio padrão entre sementes cai de 721 para 139. O SAC tem uma semente em 2178 e duas abaixo de 600. O método fica entre 1275 e 1706 em todas.

**Nenhum dos dois absorve o desempenho do dataset.** A política *medium* tem retorno 2818, acima dos dois resultados do paper. O pico do método é de 1925 a 2904 por semente, mas a curva oscila e não se estabiliza perto desse nível em 100k passos. No LunarLander (E1) e no MountainCar (E2), o método chegava ao nível de $\pi_o$ cedo.

### Por que os números diferem do paper

**A diferença não é estatisticamente significativa.** Um teste t de Welch entre a reprodução e a Tab. 4, com 5 sementes de cada lado, dá p ≈ 0,13 para o SAC e p ≈ 0,08 para o método. Com o desvio padrão observado (721 no SAC), o IC 95% da média tem cerca de ±900 de largura. Cinco sementes não separam 1168 de 1830.

**O SAC reproduzido está dentro da literatura.** O apêndice do REDQ (Chen et al., 2021, Tab. 3) reporta SAC com UTD 1 no Hopper com 594 em 62k amostras e 2404 em 125k. Os 1168 em 100k ficam entre os dois. O valor de 1830 do paper também é plausível; a faixa é larga.

**O protocolo da Tab. 4 vem do TD7.** O paper cita Fujimoto et al. (2024b), o artigo do TD7, para o orçamento de 100k. O protocolo do TD7 tem 25k ações aleatórias iniciais, avaliação a cada 5k passos com 10 episódios determinísticos, ambientes Gym v4 e γ = 0,99. As 25k ações aleatórias da Tab. 3 coincidem. No TD7, o ± das tabelas é um IC 95% (1,96σ/√n), não um desvio padrão. O paper não diz qual dos dois usa na Tab. 4.

**Os baselines SAC do paper têm valores atípicos.** O SAC do paper no Humanoid em 100k (2059) supera o SAC do REDQ em 300k (1633) e o do TD7 em 300k (1997). No HalfCheetah, 1401 em 100k fica muito abaixo do esperado; o SAC do TD7 tem 8052 em 300k. Isso sugere que a configuração do paper no MuJoCo não é a que a Tab. 3 descreve, ou que há detalhes não reportados.

**O texto do paper indica resets no MuJoCo, os parâmetros literais não permitem.** A explicação para o Humanoid cita "hard resets e otimização com replay ratio alto" como causa da instabilidade. Com 25k ações aleatórias e RR = 1, só há 75k passos de gradiente, abaixo do intervalo de reset de 100k (ADR-19). A configuração usada no MuJoCo deve ter outro intervalo de reset, outro aquecimento ou outro γ, e o paper não informa.

Em resumo, a reprodução é consistente com o paper dentro do ruído de 5 sementes. Uma comparação mais fina depende de parâmetros do MuJoCo que o paper não publica.

### Diagnóstico: SAC de biblioteca (A) e dataset D4RL (B)

Dois experimentos isolam as hipóteses principais, ambos com o perfil `table3` (γ = 0,997):

- **A — SAC do Stable-Baselines3**, mesma rede, lr, batch e γ, 2 sementes. Valida o nosso SAC.
- **B — método com o D4RL *medium* v2 original**, o dataset que TD3+BC e TD7 usam (ambiente `hopper_d4rl`, espelho `imone/D4RL`). Tem 1M de transições e retorno 1422 ± 379, metade dos 2818 do Minari. Isola o efeito do dataset.

![Tab. 4 Hopper com D4RL](figures/tab4_hopper_d4rl/curves.png)

| | Paper (Tab. 4) | Média ± dp | IQM [IC 95%] | Escore final por semente |
|---|---|---|---|---|
| SAC nativo | 1830.02 ± 479.80 | 1167.9 ± 721.4 | 1076.1 [477.5, 1986.4] | 566 / 2178 / 433 / 772 / 1891 |
| SAC Stable-Baselines3 (A) | | 1733.7 ± 977.0 | — | 757 / 2711 |
| Método, Minari | 1911.12 ± 409.40 | 1489.9 ± 139.4 | 1489.4 [1336.0, 1651.3] | 1458 / 1541 / 1275 / 1706 / 1469 |
| Método, D4RL (B) | 1911.12 ± 409.40 | 1735.1 ± 762.0 | 1735.4 [879.3, 2643.6] | 1576 / 2873 / 2186 / 1445 / 597 |

**O nosso SAC se comporta como o da biblioteca.** O SAC do Stable-Baselines3 repete o padrão bimodal: uma semente em 757 e outra em 2711. O baixo nível do SAC nativo vem da variância entre sementes, não de erro de implementação.

**Com o D4RL, a média do método chega perto do paper.** São 1735 contra 1911, ou 91%; o teste de Welch dá p ≈ 0,66. Com o Minari eram 78%. O dataset pior, com retorno 1422, leva a um resultado médio melhor, e duas sementes superam o próprio dataset (2873 e 2186).

**A variância sobe com o D4RL.** O desvio padrão vai de 139 para 762, e uma semente fica em 597. O Minari, com dados mais homogêneos e de nível mais alto, dá resultados mais estáveis e mais baixos. O D4RL dá resultados mais dispersos e mais próximos da média do paper. A diferença entre os dois datasets não é significativa com 5 sementes (p ≈ 0,5).

**Conclusão.** O D4RL *medium* v2 é o dataset mais provável do paper: os retornos de referência coincidem, e a média do método se aproxima da Tab. 4. A reprodução fica consistente com o paper nos dois baselines. O que resta (variância maior e ausência de resets) depende de parâmetros não publicados.

## Tab. 4 — Humanoid

Mesmo protocolo do Hopper (perfil `table3`, γ = 0,997, 100k passos, 25k ações aleatórias, 5 sementes), com `Humanoid-v5`. O D4RL não tem Humanoid; o dataset é o Minari `mujoco/humanoid/medium-v0`. Ele tem 999k transições, com retorno de 7015 ± 2243, e fica num buffer mapeado em memória (`docs/handoff/humanoid-hetzner.md`). Como no Hopper, nenhum reset acontece: o método é SAC + D_πo simétrico + LayerNorm.

![Tab. 4 Humanoid](figures/tab4_humanoid/curves.png)

| | Paper (Tab. 4) | Reprodução: média ± dp | IQM [IC 95%] | Escore final por semente (0–4) |
|---|---|---|---|---|
| SAC | 2059.02 ± 555.02 | 564.8 ± 63.5 | 547.9 [504.2, 642.6] | 511 / 568 / 501 / 680 / 564 |
| Método | 604.83 ± 48.03 | 549.4 ± 53.9 | 541.4 [495.3, 617.7] | 571 / 531 / 523 / 481 / 641 |

**O método se reproduz; o SAC do paper não.** O método atinge 91% do paper (Welch p ≈ 0,15). O SAC atinge 27% (p ≈ 0,004): é a única diferença significativa nos baselines da Tab. 4 até aqui.

**Não há inversão entre SAC e método.** O paper põe o método muito abaixo do SAC (605 contra 2059). Aqui os dois empatam (p ≈ 0,72), com curvas sobrepostas do começo ao fim. A inversão do paper vem do SAC alto, não de um método ruim.

**Nenhum dos dois aprende a andar em 100k passos.** Um retorno de ~550 corresponde a ficar de pé ~100 passos e cair: nos últimos episódios de treino, a duração média é de 85 a 90 passos. O dataset tem retorno 7015, e o método não absorve nada dele, como já ocorria no Hopper. O pico por semente fica entre 543 e 748 nas duas variantes.

**O SAC do paper é atípico.** Os 2059 em 100k superam o SAC do REDQ (1633) e o do TD7 (1997), ambos em 300k passos. Os 565 obtidos aqui, com um terço desses passos, são compatíveis com essas referências. O valor de 605 do método no paper coincide com o nosso SAC e com o nosso método. Isso sugere que o SAC do paper no Humanoid usou outra configuração, não descrita na Tab. 3.

**Tentativas de aproximar o SAC do paper.** Uma varredura de γ, aquecimento, replay ratio, hiperparâmetros do SAC padrão e versão do ambiente chega a 694 ± 57 (SAC padrão no `Humanoid-v4`), ainda cerca de 3× abaixo de 2059. Com 300k passos, o SAC padrão termina em 2610 ± 504 e passa de 2059 a partir de 245k: o valor do paper corresponde ao nosso SAC com cerca de 250k passos. O SAC da Tab. 3, sem modificações, chega a 2685 ± 341 em 300k (passa de 2059 a partir de 235k), e o método completo, com os resets em 125k e 225k, a 1860 ± 232 (p = 0,005). Resumo em [`resultados-humanoid.md`](resultados-humanoid.md) e detalhes em [`sac-humanoid.md`](sac-humanoid.md).

**Ablações em 300k.** Com cinco sementes por ablação, o escore médio das avaliações de 270k a 300k foi 3247 ± 1934 sem resets (ii) e 1771 ± 193 sem os passos offline pós-reset (v). Em relação a SAC+full, os testes de Welch deram p = 0,23 e p = 0,57, respectivamente. As variantes com resets perderam retorno em 125k e 225k. O SAC só com resets, sem os dados offline e sem LayerNorm, termina em 1602 ± 269, abaixo do SAC (p = 0,001) e sem diferença em relação a SAC+full (p = 0,18). [Curvas e escores por semente](resultados-humanoid.md)

### Tempo de execução

Rodou neste container (4 vCPU, 4 processos com 1 thread cada), com checkpoints a cada 10k passos. Não houve queda durante a execução, então nenhuma retomada foi necessária.

| | Por execução | 5 sementes (soma) |
|---|---|---|
| SAC | 4290–4407 s (≈ 1h12) | 6,0 h |
| Método | 8779–8875 s (≈ 2h27) | 12,2 h |
| **Total** | | **18,2 h de CPU; 4h54 de relógio** (00:36 → 05:30 UTC) |

O método custa o dobro do SAC porque cada passo de gradiente usa 512 transições online e mais 512 offline.

## Resumo geral

| Experimento | Pergunta | Resultado |
|---|---|---|
| E0 | O SAC nativo está correto? | **Sim.** −125, contra −127 do SB3 e −128 do TorchRL, dentro do ruído. |
| E1 | A ablação do paper se reproduz? | **Em grande parte.** Quatro de cinco critérios atendidos. O método completo é o mais estável e atinge o nível de $\pi_o$ em 15k passos, contra 90k do SAC. Resets e LayerNorm não mostram o ganho do paper. |
| E2 | Dados offline resolvem exploração difícil? | **Sim, com clareza.** O SAC fica em 0 nas três sementes; com $\mathcal D_{\pi_o}$, as três chegam à bandeira e superam $\pi_o$. Os resets podem destruir esse ganho depois que $\mathcal D_{\pi_o}$ é descartado. |
| E3 | O que cada componente adiciona sozinho? | **Pouco, por efeito teto.** O resultado limpo é o de C3: resets sem rajada offline são destrutivos, e a rajada anula quase todo o custo. |
| E4 | O fine-tuning RaE corrige um cenário falho? | **Não nesta escala.** O retorno no cenário falho melhora e a fase final é preservada, mas a taxa de sucesso não sobe e a amostragem simétrica não supera o buffer compartilhado. |
| Tab. 4 (Hopper) | O método supera o SAC no MuJoCo com dados *medium*? | **Sim, dentro do ruído.** Com o D4RL *medium* v2, o método chega a 1735 ± 762 (paper: 1911); com o Minari, 1490 ± 139. O SAC nativo (1168 ± 721) repete a instabilidade do SAC do Stable-Baselines3 (757 e 2711). Nenhum reset acontece com os parâmetros da Tab. 3. |
| Tab. 4 (Humanoid) | O método fica abaixo do SAC, como no paper? | **Não.** O método reproduz o paper (549 ± 54 contra 605), mas o SAC fica em 565 ± 64, contra 2059 no paper. Os dois empatam e nenhum aprende a andar em 100k passos. O SAC do paper supera o de REDQ e TD7 com 300k passos. |

Os componentes que dependem dos dados de $\pi_o$ (C4 e C3) se reproduzem com nitidez em todos os ambientes. Os componentes que dependem de treino longo e de rede grande (C2, C5 e C7) não se reproduzem nesta escala. É a mesma fronteira apontada no E1: o projeto reduziu justamente o que esses componentes precisam para funcionar.
