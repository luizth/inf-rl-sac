# Humanoid: resultados da Tab. 4

Configuração do agente e hiperparâmetros da Tab. 3 do paper (perfil `table3`), `Humanoid-v5`, 5 sementes (4 nas ablações (ii) e (v), 3 no SAC só com resets). Escore final: média das avaliações nos últimos 10% do treino; ± é o desvio padrão.

## Resultados

| Passos | Método | Paper (Tab. 4) | Reprodução | IQM [IC 95%] | p contra o paper |
|---|---|---|---|---|---|
| 100k | SAC | 2059,02 ± 555,02 | **564,8 ± 63,5** | 547,9 [504,2; 642,6] | 0,004 |
| 100k | SAC+full | 604,83 ± 48,03 | **632,3 ± 71,7** | — | 0,53 |
| 300k | SAC | — | **2684,7 ± 340,6** | 2702,2 [2273,9; 3073,1] | — |
| 300k | SAC+full | — | **1859,7 ± 231,6** | 1827,2 [1622,4; 2150,7] | — |
| 300k | (ii) sem resets | — | **2516,9 ± 1417,1** | 2563,9 [471,2; 4468,5] | — |
| 300k | (v) sem passos offline | — | **1733,2 ± 198,9** | 1697,6 [1492,1; 2045,5] | — |
| 300k | SAC só com resets | — | **1552,8 ± 291,3** | 1552,8 [1212,4; 1923,9] | — |

![Retorno de avaliação de SAC, SAC+full e ablações até 300k, com quatro sementes por variante](figures/ablation_humanoid_tab3_300k/sac_ablation_n4.png)

O gráfico usa quatro sementes por variante para comparar as curvas no mesmo subconjunto (sementes 0–3). As faixas mostram ±1 desvio padrão. A tabela usa todas as sementes disponíveis, cinco para SAC e SAC+full, quatro para (ii) e (v) e três para o SAC só com resets. O [gráfico com todas as variantes e sementes](figures/ablation_humanoid_tab3_300k/curves.png) inclui o SAC só com resets. [Escores por semente](figures/ablation_humanoid_tab3_300k/resumo.md)

## Resumo

- **100k: o método se reproduz, o SAC não.** O SAC+full fica igual ao paper; o SAC fica em 27% dos 2059 do paper. Entre si, os dois empatam (p = 0,20). Com 25k ações aleatórias e RR 1, há só 75k passos de gradiente, e nenhum reset acontece.
- **300k: o SAC chega ao valor do paper.** Sem nenhuma modificação, o SAC passa de 2059 em 235k passos e termina em 2685. O valor do paper corresponde ao nosso SAC com ~250k passos.
- **300k: o SAC+full fica abaixo do SAC** (p = 0,005). Os dois hard resets, em 125k e 225k, derrubam o retorno para ~100–380; o método só passa de 2059 em 290k.
- **Ablações em 300k.** Sem resets (ii), o escore médio se aproxima do SAC (p = 0,85), com alta dispersão entre as quatro sementes (471 a 4469) e evidência inconclusiva de melhora sobre SAC+full (p = 0,48). Sem os 6.400 passos offline (v), o escore fica abaixo do SAC (p = 0,003) e a diferença em relação a SAC+full é inconclusiva (p = 0,46).
- **300k: os resets sozinhos reproduzem a queda.** O SAC só com resets (hard resets e burst de 6.400 passos, sem D_πo, LayerNorm nem currículo, n = 3) termina abaixo do SAC (−1132 [−1838; −426], p = 0,010) e não se distingue do SAC+full (p = 0,28). Na média de 200k a 220k, antes do 2º reset, empata com o SAC (+35, p = 0,93). As duas comparações com o SAC foram fixadas antes de rodar.
- **Conclusão.** Aumentar o orçamento para 300k permite que o SAC da Tab. 3 alcance o escore do paper. As variantes com resets perdem retorno logo após as reinicializações. A ablação sem resets também mantém os dados offline até o fim, então sozinha ela combina mudanças nos resets e na exposição a esses dados; o SAC só com resets, que não usa esses dados, perde o mesmo tanto que o SAC+full, então a queda do escore final em 300k vem dos resets. Como o retorno volta ao nível do SAC entre o 1º e o 2º reset, a perda parece ser o custo de recuperação do 2º reset, que a janela final (45k–75k passos depois dele) ainda não cobre. Com n = 3, é um resultado preliminar.

O SAC+full em 100k é o trecho de 90k–100k da execução de 300k, já com a correção da semente do `OfflineDataHook`. A primeira reprodução, anterior à correção, deu 549,4 ± 53,9 (p = 0,15).

## Tempo de treinamento

Máquina com 4 vCPUs, 1 thread por execução, só CPU.

| Caso | Por execução | 5 sementes (CPU) | Relógio |
|---|---|---|---|
| SAC, 100k | 4,3–4,4k s (~1h12) | 6,0 h | 4h54 para SAC e SAC+full juntos, 4 execuções em paralelo |
| SAC+full, 100k | 8,8–8,9k s (~2h27) | 12,2 h | |
| SAC, 300k | 17,5–19,5k s (~5h) | 25,6 h | 15h36, 2 em paralelo (com 4, falta memória) |
| SAC+full, 300k | 24,7–26,9k s (~7h) | 35,7 h | 21h20, 2 em paralelo, em outra máquina |
| (ii) sem resets, 300k | 38,2–38,8k s (~10h40) | 42,8 h (4 sementes) | ~10h45 por rodada de 2 sementes de (ii) e (v), 4 em paralelo |
| (v) sem passos offline, 300k | 27,1–27,2k s (~7h30) | 30,2 h (4 sementes) | |
| SAC só com resets, 300k | 26,8–27,0k s (~7h30) | 22,4 h (3 sementes) | 7h30, 3 em paralelo, em outra máquina |

O SAC+full custa de 1,4× a 2× o SAC: cada passo de gradiente usa 512 transições online e, até o 1º reset, mais 512 offline. Sem resets (ii), o batch offline fica até o fim, e a execução é a mais cara. Em 300k o tempo por passo fica ~40% acima do de 100k; os checkpoints copiam o buffer, que cresce com o treino.

## Índice

| Item | Conteúdo |
|---|---|
| [`sac-humanoid.md`](sac-humanoid.md) | Investigação completa: configuração, modificações, 300k, SAC × SAC+full |
| [`resultados.md`](resultados.md), seção "Tab. 4 — Humanoid" | Reprodução inicial em 100k |
| [`figures/tab4_humanoid/`](figures/tab4_humanoid/) | Curvas e resumo da reprodução em 100k |
| [`figures/sac_humanoid/`](figures/sac_humanoid/) | Curvas das modificações e dos testes em 300k |
| [`figures/sac_humanoid_tab3_300k/`](figures/sac_humanoid_tab3_300k/) | Curvas por semente do SAC em 300k |
| [`figures/full_humanoid_tab3_300k/`](figures/full_humanoid_tab3_300k/) | Resultados, resets e curvas por semente do SAC+full em 300k |
| [`figures/ablation_humanoid_tab3_300k/`](figures/ablation_humanoid_tab3_300k/) | Ablações (ii), (v) e SAC só com resets em 300k: curvas, escores por semente, p-valores e desvios declarados |
| `scripts/sac_humanoid.sh`, `scripts/tab4_humanoid.sh` | Scripts de execução |
| `scripts/plot_humanoid_300k_ablation.py` | Gráfico de SAC, SAC+full e ablações em 300k |

## Modificações e ablação

Tentativas de aproximar o SAC dos 2059 em 100k, cada uma sobre a configuração indicada. Detalhes e justificativas em [`sac-humanoid.md`](sac-humanoid.md).

| Config. | Modificação | Sementes | Média ± dp | Tempo/execução |
|---|---|---|---|---|
| Base | Tab. 3 | 5 | 564,8 ± 63,5 | 4,3–4,4k s |
| M1 | γ = 0,99 | 2 | 573,2 ± 16,8 | 4,6k s |
| M2 | M1 + 10k ações aleatórias | 2 | 568,5 ± 38,7 | 5,5k s |
| M3 | M1 + RR 2 / RR 4 | 2 | 569,2 ± 107,6 / 449,7 ± 12,3 | 9,5k / 18,5k s |
| M4 | SAC padrão: rede 2 × 256, lr 3e-4, batch 256, γ 0,99, 10k ações aleatórias | 5 | 646,6 ± 46,4 | 1,8k s |
| M5 | M4 + RR 4 | 2 | 556,0 ± 17,3 | 6,8k s |
| M6 | M4 no `Humanoid-v4` | 5 | 693,8 ± 56,9 | 1,7–1,9k s |
| M7 (ablação) | Base + LayerNorm no SAC | 5 | 522,4 ± 52,3 | 4,7k s |
| M4 em 300k | M4 com 300k passos | 5 | 2610,4 ± 503,8 | 5,5k s |

Nenhuma modificação passa de 694 em 100k. O LayerNorm sozinho não muda o SAC (p = 0,33). Em 300k, M4 e a Tab. 3 empatam (p = 0,81).
