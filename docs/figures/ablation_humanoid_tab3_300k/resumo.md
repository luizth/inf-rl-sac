| Variante | n | Status | 100k | 200k | 300k | Escore final (270k–300k) |
|---|---|---|---|---|---|---|
| SAC (vi) | 5 | concluído | 584 ± 88 | 1050 ± 369 | 2914 ± 554 | 2685 ± 341 |
| SAC+full (i) | 5 | concluído | 621 ± 138 | 1102 ± 216 | 2100 ± 710 | 1860 ± 232 |
| sem resets (ii) | 4 | concluído | 603 ± 150 | 1093 ± 393 | 2784 ± 1671 | 2517 ± 1417 |
| sem passos offline (v) | 4 | concluído | 603 ± 150 | 1537 ± 305 | 2929 ± 883 | 1733 ± 199 |

Resultado preliminar: as ablações têm n=4 (sementes 0–3); SAC e SAC+full têm n=5. Perfil `table3`, `Humanoid-v5`, 300k passos. Linhas pontilhadas no gráfico: resets em 125k e 225k (só SAC+full e (v)).

Escore final por semente (média das avaliações de 270k a 300k):

| Variante | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Média ± dp |
|---|---|---|---|---|---|---|
| SAC (vi) | 2699 | 2908 | 3155 | 2161 | 2499 | 2685 ± 341 |
| SAC+full (i) | 2253 | 1740 | 1564 | 1945 | 1797 | 1860 ± 232 |
| sem resets (ii) | 4469 | 471 | 2433 | 2694 | – | 2517 ± 1417 |
| sem passos offline (v) | 1703 | 2045 | 1492 | 1692 | – | 1733 ± 199 |

Welch (p): (ii) × SAC+full 0,48; (ii) × SAC 0,85; (v) × SAC+full 0,46; (v) × SAC 0,003.

Desvios declarados: em (ii), sem reset, D_πo nunca é descartado e ocupa 50% de cada batch nos 300k passos; dataset Minari baixado com `HF_HUB_DISABLE_XET=1` (mesmo conteúdo). Tempo por execução: (ii) ~38,2k–38,8k s, (v) ~27,1k–27,2k s (4 em paralelo).

Dados brutos por semente em [`dados/`](dados/), no layout de `saclab` (`<variante>/seed_<n>/`): `config.json`, `eval.csv` (avaliações a cada 5k), `episodes.csv` (episódios de treino), `updates.csv` (diagnósticos de treino), `events.csv` (resets, descarte de D_πo) e `done` (resumo). `uv run saclab plot docs/figures/ablation_humanoid_tab3_300k/dados` regenera as figuras padrão.
