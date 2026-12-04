| Variante | n | Status | 100k | 200k | 300k | Escore final (270k–300k) |
|---|---|---|---|---|---|---|
| SAC (vi) | 3 | concluído | 67,0k ± 42,0k | 70,5k ± 42,8k | 73,6k ± 42,3k | 75,6k ± 43,4k |
| SAC+full (i) | 3 | concluído | 84,5k ± 17,1k | 140,7k ± 7,5k | 115,1k ± 32,2k | 126,8k ± 4,3k |
| sem resets (ii) | 3 | concluído | 84,5k ± 17,1k | 81,6k ± 6,1k | 83,8k ± 2,8k | 87,7k ± 1,2k |
| sem passos offline (v) | 3 | concluído | 84,5k ± 17,1k | 139,3k ± 8,1k | 140,1k ± 3,1k | 136,4k ± 3,6k |
| SAC + LayerNorm | 3 | concluído | 107,7k ± 9,2k | 140,3k ± 10,2k | 145,8k ± 8,0k | 142,6k ± 7,7k |
| sem dados offline (iii) | 3 | concluído | 107,7k ± 9,2k | 128,5k ± 4,4k | 119,1k ± 3,2k | 113,4k ± 1,6k |

Perfil `table3`, `HumanoidStandup-v5`, 300k passos, sementes 0–2. Linhas tracejadas no gráfico (`curves.png`): resets em 125k e 225k (SAC+full, sem passos offline e sem dados offline). Até 120k o sem resets (ii) e o sem passos offline (v) são idênticos ao SAC+full nas mesmas sementes, porque as três variantes só se separam no 1º reset; no gráfico, as curvas do (ii) e do (v) ficam cobertas pela do SAC+full até ali. Pelo mesmo motivo, o sem dados offline (iii) é idêntico ao SAC + LayerNorm até 120k, e a curva dele fica coberta pela do SAC + LayerNorm até ali. O SAC + LayerNorm é idêntico ao SAC+full só até 20k, com ações aleatórias e sem treino; a partir de 25k, quando o treino começa, os dois se separam, porque o SAC+full usa os dados offline no batch. O currículo, o outro componente do SAC+full, não se aplica ao Standup.

Escore final por semente (média das avaliações de 270k a 300k):

| Variante | Seed 0 | Seed 1 | Seed 2 | Média ± dp |
|---|---|---|---|---|
| SAC (vi) | 136.986 | 43.865 | 45.913 | 75.588 ± 43.423 |
| SAC+full (i) | 128.654 | 130.955 | 120.923 | 126.844 ± 4.291 |
| sem resets (ii) | 86.678 | 89.364 | 86.931 | 87.658 ± 1.211 |
| sem passos offline (v) | 135.235 | 132.622 | 141.236 | 136.364 ± 3.606 |
| SAC + LayerNorm | 148.554 | 131.742 | 147.429 | 142.575 ± 7.674 |
| sem dados offline (iii) | 115.368 | 111.477 | 113.399 | 113.415 ± 1.588 |

Welch (p): sem passos offline × sem resets 0,001; SAC+full × sem resets 0,004; SAC + LayerNorm × sem resets 0,008; SAC+full × sem passos offline 0,076; SAC+full × SAC + LayerNorm 0,082; SAC + LayerNorm × SAC 0,16; sem passos offline × SAC 0,19; SAC+full × SAC 0,24; SAC + LayerNorm × sem passos offline 0,38; sem resets × SAC 0,73. Com 3 sementes, só as três diferenças contra o sem resets são significativas. Com a correção de Holm para as 10 comparações entre as cinco variantes, continuam abaixo de 0,05 o sem passos offline × sem resets (0,011) e o SAC+full × sem resets (0,032); o SAC + LayerNorm × sem resets fica em 0,067. O SAC+full, o sem resets, o sem passos offline e o SAC + LayerNorm variam pouco entre sementes; o SAC varia muito.

## Sem dados offline (iii): os resets isolados

O sem dados offline (`no_offline`, rodada `standup-iii-s012`) tem LayerNorm, os hard resets e a rajada de 6.400 updates depois de cada reset, mas não usa D_πo; sem D_πo, a rajada usa só o buffer online. Até 120k as avaliações são idênticas às do SAC + LayerNorm nas três sementes, porque os dois só se separam no 1º reset. Por isso, a diferença entre eles depois de 125k vem só dos resets (com a rajada). As duas comparações com o SAC + LayerNorm foram fixadas antes de rodar:

- escore final (270k–300k): 113,4k ± 1,6k contra 142,6k ± 7,7k, diferença de −29,2k [−51,3k; −7,0k] (IC 95% de Welch), p = 0,029 (0,057 com Holm nas duas comparações);
- média das avaliações de 200k a 220k, antes do 2º reset: 129,2k ± 5,7k contra 135,2k ± 7,3k, diferença de −6,0k [−24,6k; 12,5k], p = 0,41.

Com 3 sementes, a queda no escore final fica no limite: as três sementes do (iii) terminam abaixo das três do SAC + LayerNorm (111k–115k contra 132k–149k), mas, com a correção de Holm, o p passa de 0,05. Fora das comparações fixadas, o (iii) termina abaixo do SAC+full (−13,4k, p = 0,035) e do sem passos offline (−22,9k, p = 0,005), acima do sem resets (p < 0,001) e sem diferença em relação ao SAC (p = 0,34).

## Resets do SAC+full, do sem passos offline e do sem dados offline (de `events.csv`)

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

Sem dados offline (iii), resets nos mesmos passos, com a rajada só no buffer online:

| Semente | Reset | Antes | Depois | +25k | Volta |
|---|---|---|---|---|---|
| 0 | 1 | 113.854 | 61.103 | 110.257 | 10k |
| 0 | 2 | 139.325 | 41.356 | 120.042 | não volta até 300k |
| 1 | 1 | 114.690 | 62.983 | 107.627 | 20k |
| 1 | 2 | 115.921 | 57.525 | 89.997 | 20k |
| 2 | 1 | 117.456 | 63.386 | 115.702 | 5k |
| 2 | 2 | 140.674 | 78.355 | 118.280 | não volta até 300k |

No (iii), o retorno de antes de cada reset já é alto (114k–117k no 1º, como o SAC + LayerNorm em 120k). Ele volta a esse valor em 5k–20k depois do 1º reset, mas, depois do 2º, só a semente 1 volta (em 20k); as sementes 0 e 2 não voltam aos 139k–141k de antes até o fim do treino.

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
| sem dados offline (iii) | 2,8·10⁴ | 2,7·10⁴ | 2,8·10⁴ |

O crítico do SAC diverge nas sementes 1 e 2, justamente as de escore final baixo. A semente 0, sem divergência, termina com 137k, no nível do SAC+full. O SAC+full fica na escala plausível nas três; a cada reset o Q cai e volta a crescer. O sem resets também fica na escala plausível nas três, sem as quedas. O sem passos offline atinge o mesmo máximo do SAC+full, antes do 1º reset, quando as duas variantes são idênticas. Depois de cada reset o Q dele cai mais (mínimo de ~6·10¹ nos updates online, contra ~2·10³ no SAC+full), porque não há a rajada de 6.400 updates que retreina as redes antes de voltar ao ambiente, e volta a crescer com o treino online. O SAC + LayerNorm, sem resets e sem dados offline, também fica na escala plausível nas três sementes, inclusive nas duas em que o SAC diverge: só a LayerNorm já evita a divergência aqui. O sem dados offline também fica na escala plausível nas três sementes; como no SAC+full, a cada reset o Q cai (mínimo de ~2·10³ nos updates online) e volta a crescer, e o máximo fica abaixo do SAC + LayerNorm porque cada reset recomeça esse crescimento. Gráfico em `critico.png`.

## Desvios declarados

- `train.buffer_size=300000` (canônico: 1M), por limite de RAM, nas seis variantes. Sem efeito: com 300k passos, o buffer nunca enche.
- SAC e SAC+full: checkpoints a cada 25k passos no lançamento (é o valor gravado em `config.json`) e a cada 5k nas retomadas. Sem resets, sem passos offline, SAC + LayerNorm e sem dados offline: a cada 5k desde o lançamento. Sem efeito no treino.
- SAC e SAC+full foram interrompidos e retomados do checkpoint várias vezes. Na última retomada, a semente 2 do SAC+full falhou com `MemoryError` ao gravar o checkpoint final (3 checkpoints de ~1,2 GB ao mesmo tempo) e foi refeita sozinha a partir do checkpoint de 295k.
- Sem resets: pausado em 95k e retomado do checkpoint. Em 100k–120k os retornos são idênticos aos do SAC+full, o que confirma que a retomada não mudou o treino.
- Sem passos offline: pausado com as sementes em 152k, 153k e 155k e retomado dos checkpoints de 150k, 150k e 155k; os passos depois do checkpoint foram refeitos.
- SAC + LayerNorm: rodou do começo ao fim sem interrupção.
- Sem dados offline: pausado e retomado dos checkpoints de 220k, 220k e 225k; os passos depois do checkpoint foram refeitos.
- Em (ii), sem reset, D_πo nunca é descartado e ocupa 50% de cada batch nos 300k passos (no SAC+full, é descartado no 1º reset). É o comportamento da ablação, igual ao do Humanoid.
- Em (v), D_πo é descartado no 1º reset, como no SAC+full; só a rajada de 6.400 updates depois de cada reset é omitida. No SAC+full, essa rajada já usa só o buffer online, porque o descarte vem antes dela.
- Em (iii), sem D_πo desde o começo, a rajada de 6.400 updates depois de cada reset também usa só o buffer online.
- Dataset Minari baixado com `HF_HUB_DISABLE_XET=1` (mesmo conteúdo).

Tempo acumulado por execução (`wall_time_s` da última linha de `eval.csv`, somando as retomadas): SAC ~31,0k–31,9k s; SAC+full ~42,1k–42,2k s; sem resets ~49,6k–49,9k s (3 em paralelo); sem passos offline ~36,4k–36,7k s (3 em paralelo); SAC + LayerNorm ~28,0k–28,1k s (3 em paralelo); sem dados offline ~32,2k–33,1k s (5 em paralelo, 2 delas do Humanoid). Notebook com 6 núcleos físicos e 15 GB de RAM, até 6 execuções em paralelo.

Dados brutos por semente fora do repositório (`runs/standup_300k` e `runs/standup_300k_ablacao`, layout de `saclab`: `<variante>/seed_<n>/` com `config.json`, `eval.csv`, `episodes.csv`, `updates.csv`, `events.csv` e `done`). Do sem resets, do sem passos offline, do SAC + LayerNorm e do sem dados offline, `config.json`, `eval.csv` e `done` de cada semente estão em `sementes/no_resets/`, `sementes/no_offline_steps/`, `sementes/sac+layer_norm/` e `sementes/no_offline/`, e as notas das rodadas em `rodadas/standup-ii-s012.json`, `rodadas/standup-v-s012.json`, `rodadas/standup-sacln-s012.json` e `rodadas/standup-iii-s012.json`.
