| Variante | n | Status | 100k | 200k | 300k | Escore final (270k–300k) |
|---|---|---|---|---|---|---|
| SAC (vi) | 5 | concluído | 584 ± 88 | 1050 ± 369 | 2914 ± 554 | 2685 ± 341 |
| SAC+full (i) | 5 | concluído | 621 ± 138 | 1102 ± 216 | 2100 ± 710 | 1860 ± 232 |
| sem resets (ii) | 4 | concluído | 603 ± 150 | 1093 ± 393 | 2784 ± 1671 | 2517 ± 1417 |
| sem passos offline (v) | 4 | concluído | 603 ± 150 | 1537 ± 305 | 2929 ± 883 | 1733 ± 199 |
| só resets (SAC + resets) | 3 | concluído | 688 ± 146 | 1311 ± 309 | 2472 ± 785 | 1553 ± 291 |

Resultado preliminar: as ablações (ii) e (v) têm n=4 (sementes 0–3) e o SAC só com resets tem n=3 (sementes 0–2); SAC e SAC+full têm n=5. Perfil `table3`, `Humanoid-v5`, 300k passos. Linhas pontilhadas no gráfico: resets em 125k e 225k (SAC+full, (v) e só resets).

Escore final por semente (média das avaliações de 270k a 300k):

| Variante | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Média ± dp |
|---|---|---|---|---|---|---|
| SAC (vi) | 2699 | 2908 | 3155 | 2161 | 2499 | 2685 ± 341 |
| SAC+full (i) | 2253 | 1740 | 1564 | 1945 | 1797 | 1860 ± 232 |
| sem resets (ii) | 4469 | 471 | 2433 | 2694 | – | 2517 ± 1417 |
| sem passos offline (v) | 1703 | 2045 | 1492 | 1692 | – | 1733 ± 199 |
| só resets (SAC + resets) | 1212 | 1522 | 1924 | – | – | 1553 ± 291 |

Welch (p): (ii) × SAC+full 0,48; (ii) × SAC 0,85; (v) × SAC+full 0,46; (v) × SAC 0,003; só resets × SAC+full 0,28.

O SAC só com resets (`sac+resets+reset_offline_steps`, rodada `humanoid-rs-s012`) é o SAC com os hard resets e, depois de cada reset, o burst de 6400 passos de gradiente sem interação; não tem D_πo, LayerNorm nem currículo, então só difere do SAC a partir do 1º reset, e o burst usa só o buffer online. Ele isola os resets, que no (ii) vêm misturados com manter D_πo no batch. As duas comparações com o SAC foram fixadas antes de rodar:

- escore final (270k–300k): 1553 ± 291 contra 2685 ± 341, diferença de −1132 [−1838; −426] (IC 95% de Welch), p = 0,010 (0,020 com Holm nas duas comparações);
- média das avaliações de 200k a 220k, antes do 2º reset: 1584 ± 265 contra 1548 ± 668, diferença de +35 [−910; 981], p = 0,93.

A cada reset o retorno cai para 199–336 (1º) e 308–466 (2º). Depois do 1º reset ele volta ao nível do SAC antes do 2º; a janela final começa 45k passos depois do 2º reset, com a recuperação ainda incompleta. Contra o SAC+full, que também tem D_πo e LayerNorm, a diferença no escore final é de −307 (p = 0,28).

Desvios declarados: em (ii), sem reset, D_πo nunca é descartado e ocupa 50% de cada batch nos 300k passos; dataset Minari baixado com `HF_HUB_DISABLE_XET=1` (mesmo conteúdo). No só resets, `train.buffer_size=300000`, sem efeito porque o buffer nunca enche em 300k passos. Tempo por execução: (ii) ~38,2k–38,8k s, (v) ~27,1k–27,2k s (4 em paralelo), só resets ~26,8k–27,0k s (3 em paralelo).

Dados brutos por semente das ablações (ii) e (v) fora do repositório, em `no_resets_humanoid_tab3_300k.tar.gz` e `no_offline_steps_humanoid_tab3_300k.tar.gz` (layout de `saclab`: `<variante>/seed_<n>/` com `config.json`, `eval.csv`, `episodes.csv`, `updates.csv`, `events.csv` e `done`, mais os logs). Descompactado, `uv run saclab plot <pasta>` regenera as figuras padrão. Do só resets, `config.json`, `eval.csv` e `done` estão em `sementes/` e a nota da rodada em `rodadas/`; os demais arquivos brutos ficaram com quem rodou. `uv run python scripts/plot_humanoid_300k_ablation.py` refaz o `curves.png` a partir dos CSVs por semente.
