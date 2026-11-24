# Humanoid: resultados da Tab. 4

Configuração do agente e hiperparâmetros da Tab. 3 do paper (perfil `table3`), `Humanoid-v5`, 5 sementes. Escore final: média das avaliações nos últimos 10% do treino; ± é o desvio padrão.

## Resultados

| Passos | Método | Paper (Tab. 4) | Reprodução | IQM [IC 95%] | p contra o paper |
|---|---|---|---|---|---|
| 100k | SAC | 2059,02 ± 555,02 | **564,8 ± 63,5** | 547,9 [504,2; 642,6] | 0,004 |
| 100k | SAC+full | 604,83 ± 48,03 | **632,3 ± 71,7** | — | 0,53 |
| 300k | SAC | — | **2684,7 ± 340,6** | 2702,2 [2273,9; 3073,1] | — |
| 300k | SAC+full | — | **1859,7 ± 231,6** | 1827,2 [1622,4; 2150,7] | — |

![SAC e SAC+full até 300k](figures/sac_humanoid/curves_300k_sac_full.png)

## Resumo

- **100k: o método se reproduz, o SAC não.** O SAC+full fica igual ao paper; o SAC fica em 27% dos 2059 do paper. Entre si, os dois empatam (p = 0,20). Com 25k ações aleatórias e RR 1, há só 75k passos de gradiente, e nenhum reset acontece.
- **300k: o SAC chega ao valor do paper.** Sem nenhuma modificação, o SAC passa de 2059 em 235k passos e termina em 2685. O valor do paper corresponde ao nosso SAC com ~250k passos.
- **300k: o SAC+full fica abaixo do SAC** (p = 0,005). Os dois hard resets, em 125k e 225k, derrubam o retorno para ~100–380; o método só passa de 2059 em 290k.
- **Conclusão.** A diferença entre a reprodução e o paper no SAC vem do orçamento de passos, não da configuração. No orçamento em que os resets acontecem, o método completo fica abaixo do SAC.

O SAC+full em 100k é o trecho de 90k–100k da execução de 300k, já com a correção da semente do `OfflineDataHook`. A primeira reprodução, anterior à correção, deu 549,4 ± 53,9 (p = 0,15).

## Tempo de treinamento

Máquina com 4 vCPUs, 1 thread por execução, só CPU.

| Caso | Por execução | 5 sementes (CPU) | Relógio |
|---|---|---|---|
| SAC, 100k | 4,3–4,4k s (~1h12) | 6,0 h | 4h54 para SAC e SAC+full juntos, 4 execuções em paralelo |
| SAC+full, 100k | 8,8–8,9k s (~2h27) | 12,2 h | |
| SAC, 300k | 17,5–19,5k s (~5h) | 25,6 h | 15h36, 2 em paralelo (com 4, falta memória) |
| SAC+full, 300k | 24,7–26,9k s (~7h) | 35,7 h | 21h20, 2 em paralelo, em outra máquina |

O SAC+full custa de 1,4× a 2× o SAC: cada passo de gradiente usa 512 transições online e, até o 1º reset, mais 512 offline. Em 300k o tempo por passo fica ~40% acima do de 100k; os checkpoints copiam o buffer, que cresce com o treino.

## Índice

| Item | Conteúdo |
|---|---|
| [`sac-humanoid.md`](sac-humanoid.md) | Investigação completa: configuração, modificações, 300k, SAC × SAC+full |
| [`resultados.md`](resultados.md), seção "Tab. 4 — Humanoid" | Reprodução inicial em 100k |
| [`figures/tab4_humanoid/`](figures/tab4_humanoid/) | Curvas e resumo da reprodução em 100k |
| [`figures/sac_humanoid/`](figures/sac_humanoid/) | Curvas das modificações e dos testes em 300k |
| [`figures/sac_humanoid_tab3_300k/`](figures/sac_humanoid_tab3_300k/) | Curvas por semente do SAC em 300k |
| [`figures/full_humanoid_tab3_300k/`](figures/full_humanoid_tab3_300k/) | Resultados, resets e curvas por semente do SAC+full em 300k |
| `scripts/sac_humanoid.sh`, `scripts/tab4_humanoid.sh` | Scripts de execução |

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
