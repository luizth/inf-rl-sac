| Variante | n | Status | 100k | 200k | 300k | Escore final (270k–300k) |
|---|---|---|---|---|---|---|
| SAC (vi) | 5 | concluído | 584 ± 88 | 1050 ± 369 | 2914 ± 554 | 2685 ± 341 |
| SAC+full (i) | 5 | concluído | 621 ± 138 | 1102 ± 216 | 2100 ± 710 | 1860 ± 232 |
| sem resets (ii) | 10 | concluído | 624 ± 143 | 950 ± 542 | 2486 ± 2308 | 2202 ± 1784 |
| sem passos offline (v) | 5 | concluído | 649 ± 163 | 1397 ± 391 | 2976 ± 795 | 1771 ± 193 |
| só resets (SAC + resets) | 5 | concluído | 662 ± 128 | 1378 ± 255 | 2652 ± 711 | 1602 ± 269 |
| SAC + LayerNorm | 5 | concluído | 561 ± 60 | 737 ± 104 | 859 ± 131 | 871 ± 84 |

n=5 (sementes 0–4) em todas as variantes, menos no sem resets (ii), com n=10 (sementes 0–9). Perfil `table3`, `Humanoid-v5`, 300k passos. Linhas pontilhadas no gráfico: resets em 125k e 225k (SAC+full, (v) e só resets).

Escore final por semente (média das avaliações de 270k a 300k):

| Variante | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Média ± dp |
|---|---|---|---|---|---|---|
| SAC (vi) | 2699 | 2908 | 3155 | 2161 | 2499 | 2685 ± 341 |
| SAC+full (i) | 2253 | 1740 | 1564 | 1945 | 1797 | 1860 ± 232 |
| sem resets (ii), sementes 0–4 | 4469 | 471 | 2433 | 2694 | 6169 | 3247 ± 1934 |
| sem passos offline (v) | 1703 | 2045 | 1492 | 1692 | 1921 | 1771 ± 193 |
| só resets (SAC + resets) | 1212 | 1522 | 1924 | 1885 | 1465 | 1602 ± 269 |
| SAC + LayerNorm | 909 | 974 | 913 | 730 | 827 | 871 ± 84 |

Sementes 5–9 do sem resets (ii): 813, 1915, 465, 1991 e 599. Com as 10 sementes, o (ii) fica em 2202 ± 1784, de 465 a 6169.

Welch (p), com as 10 sementes do (ii): (ii) × SAC+full 0,59; (ii) × SAC 0,45; (v) × SAC+full 0,57; (v) × SAC 0,003; só resets × SAC+full 0,18; só resets × SAC 0,001; SAC + LayerNorm × SAC 0,0003; SAC + LayerNorm × SAC+full 0,0005; SAC + LayerNorm × só resets 0,004.

Comparação direta entre as ablações (Welch, sem ajuste): (ii) × (v), p = 0,491 (n=10 vs. n=5; médias 2202 vs. 1771).

O SAC só com resets (`sac+resets+reset_offline_steps`, rodadas `humanoid-rs-s012` e `humanoid-rs-s34`) é o SAC com os hard resets e, depois de cada reset, o burst de 6400 passos de gradiente sem interação; não tem D_πo, LayerNorm nem currículo, então só difere do SAC a partir do 1º reset, e o burst usa só o buffer online. Ele isola os resets, que no (ii) vêm misturados com manter D_πo no batch. As duas comparações com o SAC foram fixadas antes de rodar:

- escore final (270k–300k): 1602 ± 269 contra 2685 ± 341, diferença de −1083 [−1588; −578] (IC 95% de Welch), p = 0,001 (0,002 com Holm nas duas comparações);
- média das avaliações de 200k a 220k, antes do 2º reset: 1526 ± 222 contra 1548 ± 668, diferença de −22 [−934; 889], p = 0,95.

A cada reset o retorno cai para 199–483 (1º) e 276–466 (2º). Depois do 1º reset ele volta ao nível do SAC antes do 2º; a janela final começa 45k passos depois do 2º reset, com a recuperação ainda incompleta. Contra o SAC+full, que também tem D_πo e LayerNorm, a diferença no escore final é de −258 (p = 0,18).

O SAC + LayerNorm (`sac+layer_norm`, rodada `humanoid-sacln-s0a4`) é o SAC com LayerNorm no ator e no crítico, sem resets, sem burst e sem D_πo. A comparação com o SAC foi fixada antes de rodar:

- escore final (270k–300k): 871 ± 84 contra 2685 ± 341, diferença de −1814 [−2281; −1347] (IC 95% de Welch), p = 0,0003.

Até ~150k ele acompanha o SAC (média de 90k a 100k: 547 ± 38 contra 565, compatível com os 522 do M7 em 100k); depois fica entre ~600 e ~950, enquanto o SAC passa de 1200 em 200k. O SAC+full, que também tem LayerNorm, fica no nível do SAC até o 2º reset (média de 195k a 200k: 1274 contra 1220; SAC + LayerNorm 703), então a LayerNorm sozinha não explica a queda do SAC+full no escore final. Contra o SAC+full, o SAC + LayerNorm fica −989 [−1305; −673] abaixo (p = 0,0005).

Desvios declarados: em (ii), sem reset, D_πo nunca é descartado e ocupa 50% de cada batch nos 300k passos; dataset Minari baixado com `HF_HUB_DISABLE_XET=1` (mesmo conteúdo). No só resets, no SAC + LayerNorm e na semente 4 de (ii) e de (v), `train.buffer_size=300000`, sem efeito porque o buffer nunca enche em 300k passos. Tempo por execução: (ii) ~38,2k–38,8k s e (v) ~27,1k–27,2k s nas sementes 0–3 (4 em paralelo); a semente 4 rodou em outra máquina, com pouca RAM livre, em 143,3k s no (ii) e 102,9k s no (v); sementes 5–9 do (ii) ~74,4k–76,7k s em outra máquina (Colab, só CPU); só resets ~26,8k–27,0k s nas sementes 0–2 (3 em paralelo) e ~29,8k–30,0k s nas sementes 3–4 (5 em paralelo, contando as do Standup); SAC + LayerNorm ~30,1k–30,8k s (5 em paralelo).

Dados brutos por semente das sementes 0–3 de (ii) e (v) fora do repositório, em `no_resets_humanoid_tab3_300k.tar.gz` e `no_offline_steps_humanoid_tab3_300k.tar.gz` (layout de `saclab`: `<variante>/seed_<n>/` com `config.json`, `eval.csv`, `episodes.csv`, `updates.csv`, `events.csv` e `done`, mais os logs). Descompactado, `uv run saclab plot <pasta>` regenera as figuras padrão. Das sementes 4–9 de (ii), da semente 4 de (v) e de todas as sementes do só resets e do SAC + LayerNorm, `config.json`, `eval.csv` e `done` estão em `sementes/` e as notas das rodadas em `rodadas/`; os demais arquivos brutos ficaram com quem rodou. `uv run python scripts/plot_humanoid_300k_ablation.py` refaz o `curves.png` a partir dos CSVs por semente.
