| Variante | n | Status | 100k | 200k | 300k | Escore final (270k–300k) |
|---|---|---|---|---|---|---|
| SAC (vi) | 5 | concluído | 584 ± 88 | 1050 ± 369 | 2914 ± 554 | 2685 ± 341 |
| SAC+full (i) | 5 | concluído | 621 ± 138 | 1102 ± 216 | 2100 ± 710 | 1860 ± 232 |
| sem resets (ii) | 2 | concluído | 685 ± 34 | 1023 ± 541 | 1799 ± 1289 | 2470 ± 1999 |
| sem passos offline (v) | 2 | concluído | 685 ± 34 | 1355 ± 179 | 3203 ± 1086 | 1874 ± 171 |

Resultado preliminar: as ablações têm n=2 (sementes 0 e 1); SAC e SAC+full têm n=5. Perfil `table3`, `Humanoid-v5`, 300k passos. Linhas tracejadas no gráfico: resets em 125k e 225k (só SAC+full e (v)).

Escore final por semente (média das avaliações de 270k a 300k):

| Variante | Seed 0 | Seed 1 | Média seeds 0–1 |
|---|---|---|---|
| SAC (vi) | 2699 | 2908 | 2804 |
| SAC+full (i) | 2253 | 1740 | 1996 |
| sem resets (ii) | 4469 | 471 | 2470 |
| sem passos offline (v) | 1703 | 2045 | 1874 |

Desvios declarados: em (ii), sem reset, D_πo nunca é descartado e ocupa 50% de cada batch nos 300k passos; dataset Minari baixado com `HF_HUB_DISABLE_XET=1` (mesmo conteúdo). Tempo por execução: (ii) ~38,3k s, (v) ~27,1k s (4 em paralelo).

Dados brutos por semente em [`runs/`](runs/), no layout de `saclab` (`<variante>/seed_<n>/`): `config.json`, `eval.csv` (avaliações a cada 5k), `episodes.csv` (episódios de treino), `updates.csv` (diagnósticos de treino), `events.csv` (resets, descarte de D_πo) e `done` (resumo). `uv run saclab plot docs/figures/ablation_humanoid_tab3_300k/runs` regenera as figuras padrão.
