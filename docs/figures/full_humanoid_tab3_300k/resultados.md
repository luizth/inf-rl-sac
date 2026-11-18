# Método completo (`full`) — Humanoid-v5, 300k passos, perfil `table3`

Sementes concluídas: [0, 1, 2, 3, 4] (n=5)

## Escore final (média das avaliações de 270k a 300k)

| Semente | Escore final |
|---|---|
| 0 | 2253.3 |
| 1 | 1739.6 |
| 2 | 1563.7 |
| 3 | 1945.5 |
| 4 | 1796.5 |

- Média ± dp (populacional): **1859.7 ± 231.6**
- IQM [IC 95%]: **1827.2 [1622.4, 2150.7]**

## Retorno médio ± dp ao longo do treino

| Passo | Média ± dp | Por semente |
|---|---|---|
| 100k | 620.5 ± 138.3 | 719, 651, 347, 695, 690 |
| 200k | 1101.8 ± 216.5 | 1208, 890, 1395, 815, 1202 |
| 300k | 2100.3 ± 710.1 | 2437, 1540, 1289, 3289, 1947 |

## Passo em que a média passa do limiar

- 605: 90k passos
- 2059: 290k passos

## Resets (de `events.csv`)

Antes = última avaliação antes do reset; depois = primeira avaliação após o reset (já depois da rajada offline); +25k = avaliação 25k passos após o reset.

| Semente | Reset | Passo amb. | Passo grad. | Eventos | Antes | Depois | +25k |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 124999 | 100000 | offline_burst, offline_dropped, reset | 988 (120k) | 167 | 632 |
| 0 | 2 | 224999 | 200000 | offline_burst, reset | 1045 (220k) | 94 | 940 |
| 1 | 1 | 124999 | 100000 | offline_burst, offline_dropped, reset | 651 (120k) | 74 | 307 |
| 1 | 2 | 224999 | 200000 | offline_burst, reset | 1293 (220k) | 384 | 645 |
| 2 | 1 | 124999 | 100000 | offline_burst, offline_dropped, reset | 658 (120k) | 322 | 637 |
| 2 | 2 | 224999 | 200000 | offline_burst, reset | 1164 (220k) | 187 | 421 |
| 3 | 1 | 124999 | 100000 | offline_burst, offline_dropped, reset | 734 (120k) | 97 | 623 |
| 3 | 2 | 224999 | 200000 | offline_burst, reset | 1651 (220k) | 220 | 437 |
| 4 | 1 | 124999 | 100000 | offline_burst, offline_dropped, reset | 748 (120k) | 125 | 331 |
| 4 | 2 | 224999 | 200000 | offline_burst, reset | 1527 (220k) | 204 | 671 |

## Tempo por execução (`wall_time_s` da última linha de `eval.csv`)

| Semente | Tempo (s) | Tempo (h) |
|---|---|---|
| 0 | 24917 | 6.92 |
| 1 | 24665 | 6.85 |
| 2 | 26833 | 7.45 |
| 3 | 26880 | 7.47 |
| 4 | 25068 | 6.96 |

Soma: 128363 s (35.7 h de CPU-execução; 2 workers em paralelo).
