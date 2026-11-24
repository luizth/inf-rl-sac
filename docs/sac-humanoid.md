# SAC no Humanoid: aproximação da Tab. 4

Objetivo: aproximar o SAC padrão (sem o método) do valor da Tab. 4 do paper no Humanoid, **2059,02 ± 555,02**. Cada modificação vem com a justificativa de por que foi testada.

Resultado: nenhuma configuração passou de **694**. A melhor (M6) fica 23% acima da configuração da Tab. 3, mas a diferença para o paper continua em cerca de 3×.

Com 300k passos, o mesmo SAC padrão (M4) passa a média de 2059 em 245k e termina com **2610 ± 504**. O valor do paper corresponde ao nosso SAC com cerca de 2,5× mais passos (seção "Teste com 300k passos"). O SAC da Tab. 3, sem modificações, também passa de 2059 com 300k passos: **2684,7 ± 340,6**. O método completo, com os resets acontecendo, termina abaixo: **1859,7 ± 231,6** (p = 0,005; seção "SAC da Tab. 3 em 300k").

## Ponto de partida: reprodução da Tab. 4

Configuração da Tab. 3 do paper (perfil `table3`), usada no SAC e no método, com 5 sementes:

| Item | Valor |
|---|---|
| Ambiente | `Humanoid-v5`, 100k passos |
| Rede (política e duas Q) | MLP 4 × 256 + saída, ReLU; LayerNorm só no método |
| Otimização | Adam, lr 5e-4 (ator, crítico e α), batch 512, RR 1 |
| SAC | γ 0,997, τ 0,005, α automático (inicial 1,0), alvo de entropia −dim(A) |
| Ações aleatórias iniciais | 25k |
| Método (`full`) | + D_πo Minari `mujoco/humanoid/medium-v0` com amostragem simétrica 512/512, LayerNorm, hard resets a cada 100k passos de gradiente com rajada offline de 6400 passos |

Com 25k ações aleatórias e RR 1, há só 75k passos de gradiente, e nenhum reset acontece. Na prática, o método é SAC + D_πo + LayerNorm.

| | Paper (Tab. 4) | Reprodução | Escores por semente |
|---|---|---|---|
| SAC | 2059,02 ± 555,02 | 564,8 ± 63,5 (p = 0,004) | 511 / 568 / 501 / 680 / 564 |
| Método | 604,83 ± 48,03 | 549,4 ± 53,9 (p = 0,15) | 571 / 531 / 523 / 481 / 641 |

O método se reproduz (91% do paper). O SAC fica em 27% do paper e empata com o método (p = 0,72). Este documento investiga essa diferença do SAC. Detalhes da reprodução em `resultados.md`, seção "Tab. 4 — Humanoid".

## Protocolo

O protocolo é o mesmo da reprodução da Tab. 4 (`docs/resultados.md`, seção "Tab. 4 — Humanoid"):

- 100k passos de ambiente.
- Avaliação determinística a cada 5k passos, com 10 episódios.
- Escore final: média das avaliações em 90k, 95k e 100k (`final_scores`, últimos 10%).
- `±` é o desvio padrão entre sementes, populacional, como em `resultados.md`.
- IQM com IC 95% por bootstrap.
- Teste t de Welch contra o paper e entre configurações, com p arredondado.

As modificações foram triadas com as sementes 0 e 1 e são cumulativas: cada uma parte da melhor anterior. As configurações promissoras foram completadas até 5 sementes.

A base é o perfil `table3` com `Humanoid-v5`:

| Parâmetro | Valor |
|---|---|
| Rede | 4 × 256 |
| lr | 5e-4 |
| batch | 512 |
| γ | 0,997 |
| Ações aleatórias iniciais | 25k |
| RR | 1 |
| α | automático, inicial 1,0 |
| τ | 0,005 |

## Modificações testadas

| Config. | Modificação (sobre) | Justificativa | Sementes | Escores finais | Média ± dp | Tempo/execução |
|---|---|---|---|---|---|---|
| Base | perfil `table3` | Configuração literal da Tab. 3, a mesma do método sem os componentes | 5 | 511 / 568 / 501 / 680 / 564 | 564,8 ± 63,5 | 4,3–4,4k s |
| M1 | γ = 0,99 (base) | γ padrão do SAC e do protocolo do TD7, que o paper cita para a Tab. 4. Com γ = 0,997 o horizonte efetivo (~333 passos) passa do tamanho típico dos episódios no início do treino | 2 | 590 / 556 | 573,2 ± 16,8 | 4,6k s |
| M2 | 10k ações aleatórias (M1) | Aquecimento mais curto, comum em implementações do SAC. Libera 15k passos a mais de gradiente dentro de 100k | 2 | 607 / 530 | 568,5 ± 38,7 | 5,5k s |
| M3 | RR = 2 (M1) | O paper atribui a instabilidade do Humanoid a "replay ratio alto". O RR de 1 da Tab. 3 talvez não seja o usado | 2 | 677 / 462 | 569,2 ± 107,6 | 9,5k s |
| M3 | RR = 4 (M1) | Idem, com um passo maior | 2 | 437 / 462 | 449,7 ± 12,3 | 18,5k s |
| **M4** | SAC padrão: rede 2 × 256, lr 3e-4, batch 256, 10k ações aleatórias (M1) | Hiperparâmetros de Haarnoja et al. (2018), que são o "SAC padrão" de REDQ, TD7 e da maior parte da literatura | 5 | 567 / 642 / 704 / 640 / 679 | **646,6 ± 46,4** | 1,8k s |
| M5 | RR = 4 (M4) | Rede menor torna o RR alto barato. Testa o RR alto de novo, agora sobre o SAC padrão | 2 | 539 / 573 | 556,0 ± 17,3 | 6,8k s |
| **M6** | `Humanoid-v4` (M4) | O protocolo do TD7, que o paper cita para a Tab. 4, usa os ambientes Gym v4 | 5 | 714 / 647 / 662 / 649 / 797 | **693,8 ± 56,9** | 1,7–1,9k s |
| M7 | LayerNorm na política e nas redes Q (base) | O paper descreve as redes como "5-layer MLPs, all layers with a size of 256, ReLU activations, and layer normalization". Até aqui o LayerNorm só entrava no método (`full`) | 5 | 608 / 528 / 540 / 466 / 470 | 522,4 ± 52,3 | 4,7k s |

Com 5 sementes:

| Config. | IQM [IC 95%] | p contra a base | p contra o paper |
|---|---|---|---|
| Base | 547,9 [504,2; 642,6] | — | 0,004 |
| M4 | 653,9 [591,5; 695,8] | 0,07 | 0,005 |
| M6 | 675,0 [648,3; 769,1] | **0,02** | 0,005 |
| M7 | 512,6 [467,1; 585,5] | 0,33 | 0,003 |

Entre M6 e M4, p = 0,24. M7 fica abaixo de M4 (p = 0,008) e de M6 (p = 0,002).

![Curvas de aprendizado](figures/sac_humanoid/curves.png)

## O que cada teste mostrou

**γ e o tamanho do aquecimento não mudam o resultado.** M1 e M2 ficam dentro da variação entre sementes da base, de 501 a 680.

**Replay ratio alto piora o resultado e custa caro.** O RR 2 não muda a média e aumenta a variância. O RR 4 piora o resultado nas duas redes: 450 com a rede da Tab. 3 e 556 com a do SAC padrão. O tempo cresce na proporção do RR: 18,5k s por execução com RR 4. Sem as técnicas de REDQ ou DroQ (ensemble, dropout, resets), o SAC com RR alto superestima o Q. Esse é o comportamento conhecido na literatura. A explicação "RR alto" do paper não aproxima o SAC de 2059.

**O SAC padrão é melhor e 2,4× mais rápido que o perfil da Tab. 3.** M4 ganha +82 sobre a base, com p = 0,07. A rede de 4 camadas, o batch 512 e o lr 5e-4 da Tab. 3 não ajudam o SAC sem LayerNorm.

**O Humanoid-v4 dá o maior ganho, mas parte dele é só a definição da recompensa.** M6 ganha +47 sobre M4 (p = 0,24) e +129 sobre a base (p = 0,02).

- **Recompensa:** a do v4 não tem o custo de contato do v5. O custo medido no v5 é de cerca de −0,14 por passo com ações aleatórias. Episódios com retorno de ~700 duram ~140 passos, então isso dá cerca de 20 pontos de retorno.
- **Observação:** o v4 tem 376 dimensões, das quais 71 são constantes. O v5 tem 348, das quais 37 são constantes. As forças de contato `cfrc_ext` estão nas duas versões.

**O LayerNorm sozinho não melhora o SAC.** M7 dá 522,4 ± 52,3, −42 em relação à base (564,8 ± 63,5; p = 0,33), dentro da variação entre sementes. Também fica perto do método `full` da Tab. 4 (549,4 ± 53,9; p = 0,44), que é SAC + D_πo + LayerNorm. Portanto o LayerNorm não explica nenhuma diferença entre o SAC e o método: base, M7 e `full` ficam todos entre 520 e 565. Com o perfil da Tab. 3, nem o LayerNorm nem os dados offline aproximam o resultado de 2059. M7 também é ~8% mais lento que a base.

**A configuração mais próxima do paper é M6.** Ela segue o SAC padrão e o protocolo do TD7, que o paper cita para a Tab. 4: γ = 0,99, ambientes v4 e avaliação determinística a cada 5k passos. Mesmo assim fica em 694, e a diferença para 2059 é significativa (p = 0,005). Para comparar com o método, que roda no `Humanoid-v5`, a referência adequada é M4: mesmo ambiente, mesma recompensa.

## Por que 2059 não foi alcançado

Nenhuma configuração do SAC padrão chega perto de 2059 em 100k passos. O valor do paper é atípico na literatura:

| Fonte | Retorno | Passos |
|---|---|---|
| Paper, Tab. 4 | 2059 | 100k |
| REDQ (SAC) | 1633 | 300k |
| TD7 (SAC) | 1997 | 300k |
| Reprodução, M6 | 694 | 100k |

Hipóteses não testáveis com o que o paper informa:

- **Métrica diferente.** O retorno máximo de episódio de treino por semente fica entre 1100 e 1830 em todas as configurações. A média das sementes vai de 1301 na base a 1491 no M4, mais perto de 2059 que o escore final. O pico de avaliação por semente tem média de 658 a 793. Se o paper reporta o máximo de treino, ou o melhor ponto da curva com política estocástica, a diferença diminui. O paper não diz qual métrica usa.
- **Orçamento maior.** 2059 é o valor que o SAC atinge com cerca de 300k passos. O teste abaixo confirma: nosso SAC passa de 2059 em média a partir de 245k passos.
- **Detalhes não reportados.** Normalização de observações, escala de recompensa ou outra versão do ambiente podem estar no código do paper, mas não são descritos.

## Teste com 300k passos

Mesma configuração M4 (SAC padrão, `Humanoid-v5`), com `train.total_steps=300000` e 5 sementes. O escore final é a média das avaliações nos últimos 10% do treino, de 270k a 300k.

![Curva até 300k](figures/sac_humanoid/curves_300k.png)

| Passo | Retorno por semente | Média ± dp |
|---|---|---|
| 100k | 537 / 727 / 766 / 572 / 762 | 673 ± 98 |
| 150k | 759 / 724 / 869 / 1034 / 861 | 849 ± 108 |
| 200k | 1148 / 972 / 1184 / 1132 / 1263 | 1140 ± 95 |
| 250k | 1536 / 1722 / 1889 / 4309 / 1140 | 2119 ± 1123 |
| 300k | 3084 / 3694 / 2614 / 2305 / 4318 | 3203 ± 728 |

| Medida | Valor |
|---|---|
| Escore final (270k–300k) | 1901 / 2671 / 3113 / 2184 / 3183 |
| Média ± dp | **2610,4 ± 503,8** |
| IQM [IC 95%] | 2656,1 [1995,3; 3159,5] |
| Escore em 100k (90k–100k) | 646,6 ± 46,4, idêntico ao M4 semente a semente |
| Primeiro passo com média ≥ 2059 | 245k |

**A implementação do SAC está correta.** Em 300k, o escore fica acima do SAC do REDQ (1633) e do TD7 (1997) no mesmo orçamento. Nossos 2610 contra 2059 do paper não diferem significativamente (p = 0,16).

**Os 2059 do paper equivalem ao nosso SAC com cerca de 250k passos.** O aprendizado da marcha começa depois de 200k: até lá a média cresce devagar (673 em 100k, 1140 em 200k), e depois salta, com variância alta entre sementes. Em 100k nenhuma configuração testada chega perto, porque o Humanoid ainda não anda. A hipótese mais simples para a Tab. 4 é que o SAC do paper foi avaliado com mais passos do que os 100k do protocolo.

**O escore em 100k reproduz o M4 exatamente.** As execuções de 100k e de 300k usam as mesmas sementes e são determinísticas. A retomada por checkpoint (ver abaixo) não alterou as curvas.

**Incidente de memória.** Com 4 workers, as 4 execuções gravaram checkpoint ao mesmo tempo perto de 260k. O checkpoint copia o buffer, cada processo chegou a ~6 GB e o container (15 GB) matou os processos. A retomada do último checkpoint (~250k) com 2 workers terminou sem perda além dos últimos 5–10k passos refeitos.

## SAC da Tab. 3 em 300k

Mesma configuração do ponto de partida (perfil `table3`, `Humanoid-v5`, SAC sem componentes do método), agora com `train.total_steps=300000` e 5 sementes. É a base para comparar com o método (`full`) em 300k, em que os hard resets passam a acontecer (em ~125k e ~225k passos). O SAC não tem resets: a lista de componentes do método é vazia.

![SAC da Tab. 3 e M4 até 300k](figures/sac_humanoid/curves_300k_tab3.png)

| Passo | Retorno por semente | Média ± dp | M4 (média ± dp) |
|---|---|---|---|
| 100k | 443 / 691 / 563 / 663 / 558 | 584 ± 88 | 673 ± 98 |
| 150k | 1062 / 1179 / 947 / 368 / 758 | 863 ± 284 | 849 ± 108 |
| 200k | 1176 / 1095 / 1525 / 389 / 1065 | 1050 ± 369 | 1140 ± 95 |
| 250k | 2838 / 2750 / 4225 / 1172 / 1503 | 2497 ± 1087 | 2119 ± 1123 |
| 300k | 2148 / 3870 / 2730 / 2938 / 2883 | 2914 ± 554 | 3203 ± 728 |

| Medida | SAC da Tab. 3 | M4 |
|---|---|---|
| Escore final (270k–300k) | 2699 / 2908 / 3155 / 2161 / 2499 | 1901 / 2671 / 3113 / 2184 / 3183 |
| Média ± dp | **2684,7 ± 340,6** | 2610,4 ± 503,8 |
| IQM [IC 95%] | 2702,2 [2273,9; 3073,1] | 2656,1 [1995,3; 3159,5] |
| Escore em 100k (90k–100k) | 564,8 ± 63,5 | 646,6 ± 46,4 |
| Primeiro passo com média ≥ 2059 | 235k | 245k |
| p contra o paper (2059) | 0,08 | 0,16 |

**Sem nenhuma modificação, o SAC da Tab. 3 passa os 2059 do paper com 300k passos.** O escore final (2685) fica acima do paper, sem diferença significativa (p = 0,08).

**Em 300k, a configuração deixa de importar.** O SAC da Tab. 3 e o M4 empatam (p = 0,81). A vantagem do M4 em 100k (647 contra 565) some depois de 150k: a configuração da Tab. 3 aprende mais devagar até ~130k e mais rápido entre 200k e 270k. Isso confirma que a diferença entre a reprodução em 100k (565) e o paper (2059) vem do orçamento de passos, não dos hiperparâmetros.

**O escore em 100k reproduz o ponto de partida semente a semente** (511 / 568 / 501 / 680 / 564). A execução é determinística, e a retomada por checkpoint após o reinício do container em ~55k não alterou as curvas.

### Comparação com o método (`full`) em 300k

O método completo foi rodado em outra sessão com a mesma configuração (perfil `table3`, `Humanoid-v5`, 300k passos, 5 sementes). Com 300k passos, os dois hard resets acontecem, em 125k e 225k passos de ambiente (100k e 200k passos de gradiente), cada um seguido da rajada offline de 6400 passos. O D_πo é descartado no primeiro reset. Resultados completos em [`figures/full_humanoid_tab3_300k/resultados.md`](figures/full_humanoid_tab3_300k/resultados.md).

![SAC e SAC+full até 300k](figures/sac_humanoid/curves_300k_sac_full.png)

| Passo | SAC (média ± dp) | SAC+full (média ± dp) |
|---|---|---|
| 100k | 584 ± 88 | 621 ± 138 |
| 120k (antes do 1º reset) | 511 ± 179 | 756 ± 123 |
| 130k (depois do 1º reset) | 597 ± 144 | 351 ± 26 |
| 200k | 1050 ± 369 | 1102 ± 216 |
| 220k (antes do 2º reset) | 1998 ± 947 | 1336 ± 224 |
| 230k (depois do 2º reset) | 1466 ± 423 | 300 ± 53 |
| 250k | 2497 ± 1087 | 623 ± 189 |
| 300k | 2914 ± 554 | 2100 ± 710 |

| Medida | SAC | SAC+full |
|---|---|---|
| Escore final (270k–300k) | 2699 / 2908 / 3155 / 2161 / 2499 | 2253 / 1740 / 1564 / 1946 / 1797 |
| Média ± dp | **2684,7 ± 340,6** | **1859,7 ± 231,6** |
| IQM [IC 95%] | 2702,2 [2273,9; 3073,1] | 1827,2 [1622,4; 2150,7] |
| Escore em 100k (90k–100k) | 564,8 ± 63,5 | 632,3 ± 71,7 |
| Primeiro passo com média ≥ 2059 | 235k | 290k |
| Tempo por execução | 17,5k–19,5k s | 24,7k–26,9k s |

**Em 300k, o SAC supera o método** (2685 contra 1860, p = 0,005, Welch): o método fica 31% abaixo, e os intervalos do IQM não se sobrepõem. Em 100k os dois empatam: o método tem +67 (632 contra 565), mas a diferença não é significativa (p = 0,20).

**Os resets explicam a diferença.** Até 120k o método está à frente (756 contra 511). Cada reset derruba o retorno para ~100–380, e a rajada offline de 6400 passos não evita a queda. Depois do 1º reset o método leva ~70k passos para voltar ao nível do SAC. O 2º reset, em 225k, cai justamente na fase em que o SAC sobe de ~1000 para ~2500, e o método ainda está se recuperando aos 270k, quando começa a janela do escore final. Sem reset no meio, o SAC passa de 2059 em 235k; o método só passa em 290k.

**Depois do 1º reset, o método não usa mais dados offline.** O D_πo é descartado no primeiro reset, então de 125k em diante o método é SAC + LayerNorm + resets. O LayerNorm sozinho não muda o SAC em 100k (M7: 522,4 contra 564,8; p = 0,33).

**Em 100k, esta execução do método reproduz o paper:** 632,3 ± 71,7 contra 604,83 ± 48,03. É mais próximo que os 549,4 da reprodução inicial, que foi rodada antes da correção da semente do `OfflineDataHook` (merge com `main`).

**Conclusão.** No Humanoid, com o orçamento em que os resets de fato acontecem, o método completo do paper fica abaixo do SAC sem modificações. Com 300k passos, o SAC chega ao valor que o paper reporta para ele (2059); o método passa dos 605 do paper, mas fica 825 pontos abaixo do SAC no mesmo orçamento.

**Ressalvas.**

- **O resultado depende do orçamento.** Em 300k a curva do método ainda sobe forte (2100 ± 710 em 300k), só 75k passos depois do 2º reset. Com mais passos depois do último reset, a diferença pode diminuir. Estes dados não dizem nada sobre orçamentos maiores.
- **Só uma configuração de reset foi testada:** intervalo de 100k passos de gradiente e rajada offline de 6400 passos, da Tab. 3, com o D_πo descartado no 1º reset. Outros intervalos e a rajada sem descartar o D_πo não foram testados.

## Configuração final

| Uso | Configuração | Escore |
|---|---|---|
| Aproximação do protocolo do paper (TD7) | M6: `Humanoid-v4`, γ = 0,99, rede 2 × 256, lr 3e-4, batch 256, 10k ações aleatórias, RR 1, α automático (inicial 1,0), τ = 0,005 | 693,8 ± 56,9 |
| Referência no mesmo ambiente do método (`Humanoid-v5`) | M4: os mesmos hiperparâmetros | 646,6 ± 46,4 |

## Alterações no código

- `scripts/sac_humanoid.sh` (novo): roda a varredura com o perfil `table3` mais overrides `--set`. Grava checkpoint a cada 10k passos e retoma automaticamente. `RUNS_ROOT` define onde as execuções ficam e `ENV` escolhe o ambiente (`humanoid` ou `humanoid_v4`).
- `src/saclab/envs/registry.py`: novo ambiente `humanoid_v4` (`Humanoid-v4`), sem dataset offline, só para o SAC. Os defaults do protocolo são os mesmos de `humanoid`.

Nenhuma alteração no SAC, no trainer ou na avaliação: todas as modificações são overrides de configuração.

## Reprodução

```bash
export RUNS_ROOT=runs
COMUM="sac.gamma=0.99 train.warmup_steps=10000 sac.actor_net.hidden_sizes=[256,256] sac.critic_net.hidden_sizes=[256,256] sac.actor_lr=0.0003 sac.critic_lr=0.0003 sac.alpha_lr=0.0003 train.batch_size=256"
bash scripts/sac_humanoid.sh sac_humanoid_m1 "0 1" 2 sac.gamma=0.99
bash scripts/sac_humanoid.sh sac_humanoid_m2 "0 1" 2 sac.gamma=0.99 train.warmup_steps=10000
bash scripts/sac_humanoid.sh sac_humanoid_m3_rr2 "0 1" 2 sac.gamma=0.99 train.replay_ratio=2
bash scripts/sac_humanoid.sh sac_humanoid_m3_rr4 "0 1" 2 sac.gamma=0.99 train.replay_ratio=4
bash scripts/sac_humanoid.sh sac_humanoid_m4 "0 1 2 3 4" 2 $COMUM
bash scripts/sac_humanoid.sh sac_humanoid_m5_rr4 "0 1" 2 $COMUM train.replay_ratio=4
ENV=humanoid_v4 bash scripts/sac_humanoid.sh sac_humanoid_m6_v4 "0 1 2 3 4" 3 $COMUM
bash scripts/sac_humanoid.sh sac_humanoid_m4_300k "0 1 2 3 4" 2 $COMUM train.total_steps=300000  # 2 workers: com 4, falta memória
bash scripts/sac_humanoid.sh sac_humanoid_m7_ln "0 1 2 3 4" 4 sac.actor_net.layer_norm=true sac.critic_net.layer_norm=true
bash scripts/sac_humanoid.sh sac_humanoid_tab3_300k "0 1 2 3 4" 2 train.total_steps=300000
uv run saclab ablation --env humanoid --name full_humanoid_tab3_300k --variants full --profile table3 --seeds 0 1 2 3 4 --workers 2 --root "$RUNS_ROOT" --set train.checkpoint_every=10000 train.total_steps=300000
```

## Tempo de execução

| Medida | Valor |
|---|---|
| Máquina | 4 vCPUs, 1 thread por execução |
| Tempo total de CPU | 30,1 CPU-h na varredura de 100k + 7,6 CPU-h no teste de 300k (5,5k s por execução) + 6,5 CPU-h em M7 (4,7k s por execução) + 25,6 CPU-h no SAC da Tab. 3 em 300k (17,5k–19,5k s por execução) + 35,7 CPU-h no método em 300k (24,7k–26,9k s por execução, em outra máquina) = 105,5 CPU-h |
| Tempo de parede | 8 h na varredura (10:03–18:02 UTC de 16/11/2026) + 3h25 no teste de 300k (18:50–22:15 UTC) + 2h40 em M7 (19:14–21:55 UTC, em outra máquina) + 15h36 no SAC da Tab. 3 em 300k (00:58–16:34 UTC de 17/11, com 2 workers e um reinício do container) + 21h20 no método em 300k (01:00–22:19 UTC de 17/11, com 2 workers, em outra máquina) |
| Maior custo | RR 4 sobre a rede da Tab. 3: 37k s, 23% do total |

As execuções não ficam no git (`runs/` é ignorado), como nas outras tabelas.
