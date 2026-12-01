| Variante | n | Status | 100k | 200k | 300k | Escore final (270k–300k) |
|---|---|---|---|---|---|---|
| SAC (vi) | 3 | concluído | 67,0k ± 42,0k | 70,5k ± 42,8k | 73,6k ± 42,3k | 75,6k ± 43,4k |
| SAC+full (i) | 3 | concluído | 84,5k ± 17,1k | 140,7k ± 7,5k | 115,1k ± 32,2k | 126,8k ± 4,3k |
| sem resets (ii) | 3 | concluído | 84,5k ± 17,1k | 81,6k ± 6,1k | 83,8k ± 2,8k | 87,7k ± 1,2k |
| sem passos offline (v) | 3 | concluído | 84,5k ± 17,1k | 139,3k ± 8,1k | 140,1k ± 3,1k | 136,4k ± 3,6k |
| SAC + LayerNorm | 3 | concluído | 107,7k ± 9,2k | 140,3k ± 10,2k | 145,8k ± 8,0k | 142,6k ± 7,7k |

Perfil `table3`, `HumanoidStandup-v5`, 300k passos, sementes 0–2. Linhas tracejadas no gráfico (`curves.png`): resets em 125k e 225k (SAC+full e sem passos offline). Até 120k o sem resets (ii) e o sem passos offline (v) são idênticos ao SAC+full nas mesmas sementes, porque as três variantes só se separam no 1º reset; no gráfico, as curvas do (ii) e do (v) ficam cobertas pela do SAC+full até ali. O SAC + LayerNorm é idêntico ao SAC+full só até 20k, com ações aleatórias e sem treino; a partir de 25k, quando o treino começa, os dois se separam, porque o SAC+full usa os dados offline no batch. O currículo, o outro componente do SAC+full, não se aplica ao Standup.

Escore final por semente (média das avaliações de 270k a 300k):

| Variante | Seed 0 | Seed 1 | Seed 2 | Média ± dp |
|---|---|---|---|---|
| SAC (vi) | 136.986 | 43.865 | 45.913 | 75.588 ± 43.423 |
| SAC+full (i) | 128.654 | 130.955 | 120.923 | 126.844 ± 4.291 |
| sem resets (ii) | 86.678 | 89.364 | 86.931 | 87.658 ± 1.211 |
| sem passos offline (v) | 135.235 | 132.622 | 141.236 | 136.364 ± 3.606 |
| SAC + LayerNorm | 148.554 | 131.742 | 147.429 | 142.575 ± 7.674 |

Welch (p): sem passos offline × sem resets 0,001; SAC+full × sem resets 0,004; SAC + LayerNorm × sem resets 0,008; SAC+full × sem passos offline 0,076; SAC+full × SAC + LayerNorm 0,082; SAC + LayerNorm × SAC 0,16; sem passos offline × SAC 0,19; SAC+full × SAC 0,24; SAC + LayerNorm × sem passos offline 0,38; sem resets × SAC 0,73. Com 3 sementes, só as três diferenças contra o sem resets são significativas. Com a correção de Holm para as 10 comparações entre as cinco variantes, continuam abaixo de 0,05 o sem passos offline × sem resets (0,011) e o SAC+full × sem resets (0,032); o SAC + LayerNorm × sem resets fica em 0,067. O SAC+full, o sem resets, o sem passos offline e o SAC + LayerNorm variam pouco entre sementes; o SAC varia muito.

## Resets do SAC+full e do sem passos offline (de `events.csv`)

Antes = avaliação em 120k ou 220k; depois = primeira avaliação após o reset (no SAC+full, já depois da rajada offline); +25k = avaliação 25k passos após o reset; volta = passos até a avaliação voltar ao valor de antes.

SAC+full (i):

| Semente | Reset | Passo amb. | Passo grad. | Antes | Depois | +25k | Volta |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 124999 | 100000 | 65.317 | 39.465 | 106.293 | 5k |
| 0 | 2 | 224999 | 200000 | 141.194 | 43.146 | 116.813 | 65k |
| 1 | 1 | 124999 | 100000 | 86.077 | 53.563 | 144.073 | 10k |
| 1 | 2 | 224999 | 200000 | 117.547 | 52.092 | 114.783 | 20k |
| 2 | 1 | 124999 | 100000 | 64.421 | 59.589 | 98.364 | 5k |
| 2 | 2 | 224999 | 200000 | 140.739 | 41.262 | 119.947 | 20k |

Sem passos offline (v), resets nos mesmos passos, sem a rajada:

| Semente | Reset | Antes | Depois | +25k | Volta |
|---|---|---|---|---|---|
| 0 | 1 | 65.317 | 27.871 | 123.088 | 10k |
| 0 | 2 | 143.312 | 41.263 | 134.965 | 40k |
| 1 | 1 | 86.077 | 37.651 | 122.678 | 25k |
| 1 | 2 | 103.304 | 40.409 | 92.615 | 20k |
| 2 | 1 | 64.421 | 32.121 | 136.898 | 5k |
| 2 | 2 | 134.325 | 31.771 | 107.422 | 45k |

Sem a rajada, a primeira avaliação depois do reset fica mais baixa (28k–41k, contra 39k–60k no SAC+full), mas o retorno volta ao valor de antes num prazo parecido: 5k–25k no 1º reset (SAC+full: 5k–10k) e 20k–45k no 2º (SAC+full: 20k–65k).

No Humanoid, com o mesmo critério, o SAC+full volta em 30k–65k passos no 1º reset e em 40k–60k no 2º.

## Estabilidade do crítico (de `updates.csv`)

Escala plausível do Q para esta recompensa e γ = 0,997: de ~10⁴ a ~2·10⁵ (recompensa por passo de dezenas a centenas, horizonte efetivo de ~330 passos). Maior |Q médio| previsto em cada execução:

| Variante | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| SAC (vi) | 5,6·10⁴ | 6,6·10¹⁰ | 3,1·10⁸ |
| SAC+full (i) | 4,1·10⁴ | 4,1·10⁴ | 4,0·10⁴ |
| sem resets (ii) | 5,3·10⁴ | 5,1·10⁴ | 5,1·10⁴ |
| sem passos offline (v) | 4,1·10⁴ | 4,1·10⁴ | 4,0·10⁴ |
| SAC + LayerNorm | 4,0·10⁴ | 4,0·10⁴ | 4,3·10⁴ |

O crítico do SAC diverge nas sementes 1 e 2, justamente as de escore final baixo. A semente 0, sem divergência, termina com 137k, no nível do SAC+full. O SAC+full fica na escala plausível nas três; a cada reset o Q cai e volta a crescer. O sem resets também fica na escala plausível nas três, sem as quedas. O sem passos offline atinge o mesmo máximo do SAC+full, antes do 1º reset, quando as duas variantes são idênticas. Depois de cada reset o Q dele cai mais (mínimo de ~6·10¹ nos updates online, contra ~2·10³ no SAC+full), porque não há a rajada de 6.400 updates que retreina as redes antes de voltar ao ambiente, e volta a crescer com o treino online. O SAC + LayerNorm, sem resets e sem dados offline, também fica na escala plausível nas três sementes, inclusive nas duas em que o SAC diverge: só a LayerNorm já evita a divergência aqui. Gráfico em `critico.png`.

## Desvios declarados

- `train.buffer_size=300000` (canônico: 1M), por limite de RAM, nas cinco variantes. Sem efeito: com 300k passos, o buffer nunca enche.
- SAC e SAC+full: checkpoints a cada 25k passos no lançamento (é o valor gravado em `config.json`) e a cada 5k nas retomadas. Sem resets, sem passos offline e SAC + LayerNorm: a cada 5k desde o lançamento. Sem efeito no treino.
- SAC e SAC+full foram interrompidos e retomados do checkpoint várias vezes. Na última retomada, a semente 2 do SAC+full falhou com `MemoryError` ao gravar o checkpoint final (3 checkpoints de ~1,2 GB ao mesmo tempo) e foi refeita sozinha a partir do checkpoint de 295k.
- Sem resets: pausado em 95k e retomado do checkpoint. Em 100k–120k os retornos são idênticos aos do SAC+full, o que confirma que a retomada não mudou o treino.
- Sem passos offline: pausado com as sementes em 152k, 153k e 155k e retomado dos checkpoints de 150k, 150k e 155k; os passos depois do checkpoint foram refeitos.
- SAC + LayerNorm: rodou do começo ao fim sem interrupção.
- Em (ii), sem reset, D_πo nunca é descartado e ocupa 50% de cada batch nos 300k passos (no SAC+full, é descartado no 1º reset). É o comportamento da ablação, igual ao do Humanoid.
- Em (v), D_πo é descartado no 1º reset, como no SAC+full; só a rajada de 6.400 updates depois de cada reset é omitida. No SAC+full, essa rajada já usa só o buffer online, porque o descarte vem antes dela.
- Dataset Minari baixado com `HF_HUB_DISABLE_XET=1` (mesmo conteúdo).

Tempo acumulado por execução (`wall_time_s` da última linha de `eval.csv`, somando as retomadas): SAC ~31,0k–31,9k s; SAC+full ~42,1k–42,2k s; sem resets ~49,6k–49,9k s (3 em paralelo); sem passos offline ~36,4k–36,7k s (3 em paralelo); SAC + LayerNorm ~28,0k–28,1k s (3 em paralelo). Notebook com 6 núcleos físicos e 15 GB de RAM, até 6 execuções em paralelo.

Dados brutos por semente fora do repositório (`runs/standup_300k` e `runs/standup_300k_ablacao`, layout de `saclab`: `<variante>/seed_<n>/` com `config.json`, `eval.csv`, `episodes.csv`, `updates.csv`, `events.csv` e `done`). Do sem resets, do sem passos offline e do SAC + LayerNorm, `config.json`, `eval.csv` e `done` de cada semente estão em `sementes/no_resets/`, `sementes/no_offline_steps/` e `sementes/sac+layer_norm/`, e as notas das rodadas em `rodadas/standup-ii-s012.json`, `rodadas/standup-v-s012.json` e `rodadas/standup-sacln-s012.json`.
