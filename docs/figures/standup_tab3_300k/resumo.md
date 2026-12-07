| Variante | n | Status | 100k | 200k | 300k | Escore final (270k–300k) |
|---|---|---|---|---|---|---|
| SAC (vi) | 6 | concluído | 73,0k ± 39,0k | 68,6k ± 41,6k | 70,0k ± 41,8k | 72,1k ± 41,3k |
| SAC+full (i) | 6 | concluído | 84,5k ± 17,1k (n=3) | 136,6k ± 8,8k | 125,6k ± 25,7k | 128,4k ± 6,5k |
| sem resets (ii) | 3 | concluído | 84,5k ± 17,1k | 81,6k ± 6,1k | 83,8k ± 2,8k | 87,7k ± 1,2k |
| sem passos offline (v) | 6 | concluído | 72,5k ± 17,6k | 128,7k ± 19,2k | 140,7k ± 8,1k | 134,7k ± 4,2k |
| SAC + LayerNorm | 6 | concluído | 106,1k ± 13,9k | 142,5k ± 8,5k | 145,0k ± 9,2k | 145,3k ± 6,6k |
| sem dados offline (iii) | 6 | concluído | 107,1k ± 17,9k | 130,3k ± 4,5k | 123,9k ± 8,4k | 118,1k ± 6,3k |

Perfil `table3`, `HumanoidStandup-v5`, 300k passos, sementes 0–5 (0–2 no sem resets). As sementes 0–2 rodaram todas no mesmo notebook; nas 3–5, SAC, SAC+full, sem passos offline e SAC + LayerNorm rodaram no Colab, e o sem dados offline no notebook. Linhas tracejadas no gráfico (`curves.png`): resets em 125k e 225k (SAC+full, sem passos offline e sem dados offline).

Nas sementes 0–2, até 120k o sem resets (ii) e o sem passos offline (v) são idênticos ao SAC+full, porque as três variantes só se separam no 1º reset; pelo mesmo motivo, o sem dados offline (iii) é idêntico ao SAC + LayerNorm até 120k. O SAC + LayerNorm é idêntico ao SAC+full só até 20k, com ações aleatórias e sem treino; a partir de 25k, quando o treino começa, os dois se separam, porque o SAC+full usa os dados offline no batch. Entre máquinas, e entre sessões do Colab, as avaliações já diferem no passo 0, por diferença numérica com a mesma configuração; por isso, nas sementes 3–5, essas curvas não coincidem antes do 1º reset. O currículo, o outro componente do SAC+full, não se aplica ao Standup.

No SAC+full, as sementes 3–5 só têm avaliações a partir de 185k–190k (ver desvios): a curva dele no `curves.png` usa as sementes 0–2, e o escore final usa as seis.

Escore final por semente (média das avaliações de 270k a 300k):

| Variante | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Média ± dp |
|---|---|---|---|---|---|---|---|
| SAC (vi) | 136.986 | 43.865 | 45.913 | 123.579 | 41.253 | 41.101 | 72.116 ± 41.343 |
| SAC+full (i) | 128.654 | 130.955 | 120.923 | 137.614 | 132.893 | 119.245 | 128.381 ± 6.473 |
| sem resets (ii) | 86.678 | 89.364 | 86.931 | – | – | – | 87.658 ± 1.211 |
| sem passos offline (v) | 135.235 | 132.622 | 141.236 | 128.955 | 131.608 | 138.571 | 134.705 ± 4.180 |
| SAC + LayerNorm | 148.554 | 131.742 | 147.429 | 146.544 | 144.288 | 153.088 | 145.274 ± 6.610 |
| sem dados offline (iii) | 115.368 | 111.477 | 113.399 | 122.466 | 129.883 | 116.162 | 118.126 ± 6.259 |

Welch (p) entre as cinco primeiras variantes: sem passos offline × sem resets < 0,001; SAC + LayerNorm × sem resets < 0,001; SAC+full × sem resets < 0,001; SAC+full × SAC + LayerNorm 0,002; SAC + LayerNorm × SAC 0,010; SAC + LayerNorm × sem passos offline 0,016; sem passos offline × SAC 0,019; SAC+full × SAC 0,028; SAC+full × sem passos offline 0,10; sem resets × SAC 0,44. Com a correção de Holm para essas 10 comparações, ficam abaixo de 0,05 as três contra o sem resets (< 0,001) e o SAC + LayerNorm × SAC+full (0,015). As diferenças contra o SAC passam de 0,05 com Holm (de 0,062 a 0,084), por causa da variância dele: 2 das 6 sementes terminam com 124k–137k e 4 com 41k–46k. As outras variantes variam pouco entre sementes.

## Sem dados offline (iii): os resets isolados

O sem dados offline (`no_offline`, rodadas `standup-iii-s012` e `standup-iii-s3a5`) tem LayerNorm, os hard resets e a rajada de 6.400 updates depois de cada reset, mas não usa D_πo; sem D_πo, a rajada usa só o buffer online. Ele só difere do SAC + LayerNorm a partir do 1º reset: nas sementes 0–2, rodadas na mesma máquina, as avaliações dos dois são idênticas até 120k. Por isso, a diferença entre eles depois de 125k vem só dos resets (com a rajada). As duas comparações com o SAC + LayerNorm foram fixadas antes de rodar, e o n = 6 foi fixado antes do `standup-iii-s3a5`:

- escore final (270k–300k): 118,1k ± 6,3k contra 145,3k ± 6,6k, diferença de −27,1k [−36,2k; −18,1k] (IC 95% de Welch), p < 0,001 (< 0,001 com Holm nas duas comparações);
- média das avaliações de 200k a 220k, antes do 2º reset: 128,2k ± 4,3k contra 139,1k ± 6,5k, diferença de −10,8k [−18,7k; −2,9k], p = 0,013 (0,013 com Holm).

As seis sementes do (iii) terminam abaixo das seis do SAC + LayerNorm (111k–130k contra 132k–153k). Diferente do Humanoid, onde a média de 200k a 220k empata com o SAC, aqui a perda já aparece antes do 2º reset. Com as sementes 0–2, o escore final estava em p = 0,029 (0,057 com Holm) e a média de 200k a 220k em p = 0,41. Fora das comparações fixadas, o (iii) termina abaixo do SAC+full (−10,3k, p = 0,029) e do sem passos offline (−16,6k, p < 0,001), acima do sem resets (p < 0,001) e sem diferença clara em relação ao SAC (p = 0,055).

## Resets do SAC+full, do sem passos offline e do sem dados offline (de `events.csv`)

Antes = avaliação em 120k ou 220k; depois = primeira avaliação após o reset (no SAC+full, já depois da rajada offline); +25k = avaliação 25k passos após o reset; volta = passos até a avaliação voltar ao valor de antes.

SAC+full (i); nas sementes 3–5, sem avaliações antes de 185k, só o 2º reset:

| Semente | Reset | Passo amb. | Passo grad. | Antes | Depois | +25k | Volta |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 124999 | 100000 | 65.317 | 39.465 | 106.293 | 5k |
| 0 | 2 | 224999 | 200000 | 141.194 | 43.146 | 116.813 | 65k |
| 1 | 1 | 124999 | 100000 | 86.077 | 53.563 | 144.073 | 10k |
| 1 | 2 | 224999 | 200000 | 117.547 | 52.092 | 114.783 | 20k |
| 2 | 1 | 124999 | 100000 | 64.421 | 59.589 | 98.364 | 5k |
| 2 | 2 | 224999 | 200000 | 140.739 | 41.262 | 119.947 | 20k |
| 3 | 2 | 224999 | 200000 | 140.998 | 54.976 | 93.989 | 50k |
| 4 | 2 | 224999 | 200000 | 131.528 | 49.674 | 118.894 | 45k |
| 5 | 2 | 224999 | 200000 | 118.051 | 64.641 | 107.452 | 15k |

Sem passos offline (v), resets nos mesmos passos, sem a rajada:

| Semente | Reset | Antes | Depois | +25k | Volta |
|---|---|---|---|---|---|
| 0 | 1 | 65.317 | 27.871 | 123.088 | 10k |
| 0 | 2 | 143.312 | 41.263 | 134.965 | 40k |
| 1 | 1 | 86.077 | 37.651 | 122.678 | 25k |
| 1 | 2 | 103.304 | 40.409 | 92.615 | 20k |
| 2 | 1 | 64.421 | 32.121 | 136.898 | 5k |
| 2 | 2 | 134.325 | 31.771 | 107.422 | 45k |
| 3 | 1 | 87.726 | 26.934 | 116.903 | 10k |
| 3 | 2 | 135.389 | 28.005 | 92.758 | não volta até 300k |
| 4 | 1 | 79.267 | 30.200 | 127.826 | 10k |
| 4 | 2 | 147.139 | 32.195 | 101.171 | não volta até 300k |
| 5 | 1 | 63.981 | 41.085 | 124.183 | 5k |
| 5 | 2 | 137.644 | 27.501 | 103.108 | 30k |

Sem a rajada, a primeira avaliação depois do reset fica mais baixa (27k–41k, contra 39k–65k no SAC+full). No 1º reset, o retorno volta ao valor de antes num prazo parecido: 5k–25k no (v), contra 5k–10k no SAC+full (sementes 0–2). No 2º, o (v) volta em 20k–45k em quatro sementes e não volta até 300k nas sementes 3 e 4; o SAC+full volta em 15k–65k nas seis.

Sem dados offline (iii), resets nos mesmos passos, com a rajada só no buffer online:

| Semente | Reset | Antes | Depois | +25k | Volta |
|---|---|---|---|---|---|
| 0 | 1 | 113.854 | 61.103 | 110.257 | 10k |
| 0 | 2 | 139.325 | 41.356 | 120.042 | não volta até 300k |
| 1 | 1 | 114.690 | 62.983 | 107.627 | 20k |
| 1 | 2 | 115.921 | 57.525 | 89.997 | 20k |
| 2 | 1 | 117.456 | 63.386 | 115.702 | 5k |
| 2 | 2 | 140.674 | 78.355 | 118.280 | não volta até 300k |
| 3 | 1 | 127.368 | 73.483 | 84.465 | 75k |
| 3 | 2 | 129.362 | 49.343 | 88.334 | 35k |
| 4 | 1 | 146.443 | 53.252 | 133.287 | não volta antes do 2º reset |
| 4 | 2 | 125.432 | 67.126 | 117.770 | 20k |
| 5 | 1 | 122.697 | 78.619 | 81.345 | 20k |
| 5 | 2 | 132.389 | 78.168 | 95.539 | não volta até 300k |

No (iii), o retorno de antes do 1º reset já é alto (114k–146k), porque até ali ele é o SAC + LayerNorm. No 1º reset, ele volta a esse valor em 5k–75k em cinco sementes e não volta antes do 2º reset na semente 4. No 2º, volta em 20k–35k em três sementes (1, 3 e 4) e não volta até 300k nas outras três (0, 2 e 5).

No Humanoid, com o mesmo critério, o SAC+full volta em 30k–65k passos no 1º reset e em 40k–60k no 2º.

## Estabilidade do crítico (de `updates.csv`)

Escala plausível do Q para esta recompensa e γ = 0,997: de ~10⁴ a ~2·10⁵ (recompensa por passo de dezenas a centenas, horizonte efetivo de ~330 passos). Maior |Q médio| previsto em cada execução das sementes 0–2:

| Variante | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| SAC (vi) | 5,6·10⁴ | 6,6·10¹⁰ | 3,1·10⁸ |
| SAC+full (i) | 4,1·10⁴ | 4,1·10⁴ | 4,0·10⁴ |
| sem resets (ii) | 5,3·10⁴ | 5,1·10⁴ | 5,1·10⁴ |
| sem passos offline (v) | 4,1·10⁴ | 4,1·10⁴ | 4,0·10⁴ |
| SAC + LayerNorm | 4,0·10⁴ | 4,0·10⁴ | 4,3·10⁴ |
| sem dados offline (iii) | 2,8·10⁴ | 2,7·10⁴ | 2,8·10⁴ |

O crítico do SAC diverge nas sementes 1 e 2, justamente as de escore final baixo. A semente 0, sem divergência, termina com 137k, no nível do SAC+full. O SAC+full fica na escala plausível nas três; a cada reset o Q cai e volta a crescer. O sem resets também fica na escala plausível nas três, sem as quedas. O sem passos offline atinge o mesmo máximo do SAC+full, antes do 1º reset, quando as duas variantes são idênticas. Depois de cada reset o Q dele cai mais (mínimo de ~6·10¹ nos updates online, contra ~2·10³ no SAC+full), porque não há a rajada de 6.400 updates que retreina as redes antes de voltar ao ambiente, e volta a crescer com o treino online. O SAC + LayerNorm, sem resets e sem dados offline, também fica na escala plausível nas três sementes, inclusive nas duas em que o SAC diverge: só a LayerNorm já evita a divergência aqui. O sem dados offline também fica na escala plausível nas três sementes; como no SAC+full, a cada reset o Q cai (mínimo de ~2·10³ nos updates online) e volta a crescer, e o máximo fica abaixo do SAC + LayerNorm porque cada reset recomeça esse crescimento. Gráfico em `critico.png`.

Nas sementes 3–5, o sem dados offline também fica na escala plausível (maior |Q médio| de 2,8·10⁴, 3,0·10⁴ e 2,4·10⁴). As sementes 3–5 de SAC, SAC+full, sem passos offline e SAC + LayerNorm foram entregues sem `updates.csv`, então não há registro do crítico nelas. No SAC, os escores finais dessas sementes repetem o padrão das sementes 0–2: uma termina bem (124k) e duas ficam em 41k.

## Desvios declarados

- `train.buffer_size=300000` (canônico: 1M), por limite de RAM, nas sementes 0–2 de todas as variantes e nas 3–5 do sem dados offline. As sementes 3–5 de SAC, SAC+full, sem passos offline e SAC + LayerNorm rodaram no Colab com o buffer canônico. Sem efeito: com 300k passos, o buffer nunca enche.
- Nas sementes 0–2, SAC e SAC+full: checkpoints a cada 25k passos no lançamento (é o valor gravado em `config.json`) e a cada 5k nas retomadas. Sem resets, sem passos offline, SAC + LayerNorm e sem dados offline: a cada 5k desde o lançamento. Sem efeito no treino.
- SAC e SAC+full, sementes 0–2: interrompidos e retomados do checkpoint várias vezes. Na última retomada, a semente 2 do SAC+full falhou com `MemoryError` ao gravar o checkpoint final (3 checkpoints de ~1,2 GB ao mesmo tempo) e foi refeita sozinha a partir do checkpoint de 295k.
- SAC+full, sementes 3–5: o `eval.csv` entregue só tem as avaliações a partir de 190k, 190k e 185k. O `done` mostra execuções completas (300k passos, 2 resets, 12.800 passos offline), então o escore final e a média de 200k a 220k valem, mas essas sementes ficam fora da curva do `curves.png` e da tabela do 1º reset.
- Sementes 3–5 de SAC, SAC+full, sem passos offline e SAC + LayerNorm: rodadas no Colab (rodadas `standup-*-s3a5`); as notas não registram interrupções.
- Sem resets: pausado em 95k e retomado do checkpoint. Em 100k–120k os retornos são idênticos aos do SAC+full, o que confirma que a retomada não mudou o treino.
- Sem passos offline, sementes 0–2: pausado com as sementes em 152k, 153k e 155k e retomado dos checkpoints de 150k, 150k e 155k; os passos depois do checkpoint foram refeitos.
- SAC + LayerNorm, sementes 0–2: rodou do começo ao fim sem interrupção.
- Sem dados offline, sementes 0–2: pausado e retomado dos checkpoints de 220k, 220k e 225k; os passos depois do checkpoint foram refeitos. Sementes 3–5: sem interrupção.
- Em (ii), sem reset, D_πo nunca é descartado e ocupa 50% de cada batch nos 300k passos (no SAC+full, é descartado no 1º reset). É o comportamento da ablação, igual ao do Humanoid.
- Em (v), D_πo é descartado no 1º reset, como no SAC+full; só a rajada de 6.400 updates depois de cada reset é omitida. No SAC+full, essa rajada já usa só o buffer online, porque o descarte vem antes dela.
- Em (iii), sem D_πo desde o começo, a rajada de 6.400 updates depois de cada reset também usa só o buffer online.
- Dataset Minari baixado com `HF_HUB_DISABLE_XET=1` (mesmo conteúdo).

Tempo acumulado por execução (`wall_time_s` da última linha de `eval.csv`, somando as retomadas). Sementes 0–2, no notebook (6 núcleos físicos, 15 GB de RAM, até 6 execuções em paralelo): SAC ~31,0k–31,9k s; SAC+full ~42,1k–42,2k s; sem resets ~49,6k–49,9k s (3 em paralelo); sem passos offline ~36,4k–36,7k s (3 em paralelo); SAC + LayerNorm ~28,0k–28,1k s (3 em paralelo); sem dados offline ~32,2k–33,1k s (5 em paralelo, 2 delas do Humanoid). Sementes 3–5, no Colab (8 vCPUs, 51 GB de RAM): SAC ~31,2k–32,2k s; SAC+full ~55,6k–56,2k s; sem passos offline ~43,8k–44,0k s; SAC + LayerNorm ~32,8k–32,9k s. Sem dados offline, sementes 3–5, no notebook: ~29,2k–29,3k s (3 em paralelo).

Dados brutos das sementes 0–2 fora do repositório (`runs/standup_300k` e `runs/standup_300k_ablacao`, layout de `saclab`: `<variante>/seed_<n>/` com `config.json`, `eval.csv`, `episodes.csv`, `updates.csv`, `events.csv` e `done`). Das sementes entregues pelo guia de treinos (todas as do sem resets, do sem passos offline, do SAC + LayerNorm e do sem dados offline, e as 3–5 do SAC e do SAC+full), `config.json`, `eval.csv` e `done` estão em `sementes/<variante>/seed_<n>/`, e as notas das rodadas em `rodadas/`.
