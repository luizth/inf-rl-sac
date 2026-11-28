| Variante | n | Status | 100k | 200k | 300k | Escore final (270k–300k) |
|---|---|---|---|---|---|---|
| SAC (vi) | 3 | concluído | 67,0k ± 42,0k | 70,5k ± 42,8k | 73,6k ± 42,3k | 75,6k ± 43,4k |
| SAC+full (i) | 3 | concluído | 84,5k ± 17,1k | 140,7k ± 7,5k | 115,1k ± 32,2k | 126,8k ± 4,3k |
| sem resets (ii) | 3 | em andamento | | | | |
| sem passos offline (v) | – | planejado | | | | |

Perfil `table3`, `HumanoidStandup-v5`, 300k passos, sementes 0–2. Linhas tracejadas no gráfico (`curves.png`): resets em 125k e 225k (só SAC+full).

Escore final por semente (média das avaliações de 270k a 300k):

| Variante | Seed 0 | Seed 1 | Seed 2 | Média ± dp |
|---|---|---|---|---|
| SAC (vi) | 136.986 | 43.865 | 45.913 | 75.588 ± 43.423 |
| SAC+full (i) | 128.654 | 130.955 | 120.923 | 126.844 ± 4.291 |

Welch (p): SAC+full × SAC 0,24. A diferença não é significativa com 3 sementes: o SAC varia muito entre sementes.

## Resets do SAC+full (de `events.csv`)

Antes = avaliação em 120k ou 220k; depois = primeira avaliação após o reset (já depois da rajada offline); +25k = avaliação 25k passos após o reset; volta = passos até a avaliação voltar ao valor de antes.

| Semente | Reset | Passo amb. | Passo grad. | Antes | Depois | +25k | Volta |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 124999 | 100000 | 65.317 | 39.465 | 106.293 | 5k |
| 0 | 2 | 224999 | 200000 | 141.194 | 43.146 | 116.813 | 65k |
| 1 | 1 | 124999 | 100000 | 86.077 | 53.563 | 144.073 | 10k |
| 1 | 2 | 224999 | 200000 | 117.547 | 52.092 | 114.783 | 20k |
| 2 | 1 | 124999 | 100000 | 64.421 | 59.589 | 98.364 | 5k |
| 2 | 2 | 224999 | 200000 | 140.739 | 41.262 | 119.947 | 20k |

No Humanoid, com o mesmo critério, o SAC+full volta em 30k–65k passos no 1º reset e em 40k–60k no 2º.

## Estabilidade do crítico (de `updates.csv`)

Escala plausível do Q para esta recompensa e γ = 0,997: de ~10⁴ a ~2·10⁵ (recompensa por passo de dezenas a centenas, horizonte efetivo de ~330 passos). Maior |Q médio| previsto em cada execução:

| Variante | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| SAC (vi) | 5,6·10⁴ | 6,6·10¹⁰ | 3,1·10⁸ |
| SAC+full (i) | 4,1·10⁴ | 4,1·10⁴ | 4,0·10⁴ |

O crítico do SAC diverge nas sementes 1 e 2, justamente as de escore final baixo. A semente 0, sem divergência, termina com 137k, no nível do SAC+full. O SAC+full fica na escala plausível nas três; a cada reset o Q cai e volta a crescer. Gráfico em `critico.png`.

## Desvios declarados

- `train.buffer_size=300000` (canônico: 1M), por limite de RAM. Sem efeito: com 300k passos, o buffer nunca enche.
- Checkpoints a cada 25k passos no lançamento (é o valor gravado em `config.json`) e a cada 5k nas retomadas. Sem efeito no treino.
- As execuções foram interrompidas e retomadas do checkpoint várias vezes. Na última retomada, a semente 2 do SAC+full falhou com `MemoryError` ao gravar o checkpoint final (3 checkpoints de ~1,2 GB ao mesmo tempo) e foi refeita sozinha a partir do checkpoint de 295k.
- Dataset Minari baixado com `HF_HUB_DISABLE_XET=1` (mesmo conteúdo).

Tempo acumulado por execução (`wall_time_s` da última linha de `eval.csv`, somando as retomadas): SAC ~31,0k–31,9k s; SAC+full ~42,1k–42,2k s. Notebook com 6 núcleos físicos e 15 GB de RAM, até 6 execuções em paralelo.

Dados brutos por semente fora do repositório (`runs/standup_300k`, layout de `saclab`: `<variante>/seed_<n>/` com `config.json`, `eval.csv`, `episodes.csv`, `updates.csv`, `events.csv` e `done`).
