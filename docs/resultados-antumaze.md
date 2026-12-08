# Resultados do AntMaze U-Maze

Em 300 mil passos, o SAC+full sem resets foi a única variante a alcançar o objetivo. As duas sementes tiveram quatro sucessos durante o treino. A semente 1 também teve um sucesso em dez episódios de avaliação aos 205 mil e aos 215 mil passos. Na janela final de 270 a 300 mil passos, todas as variantes tiveram 0% de sucesso em avaliação.

## Protocolo

U-Maze corrigido (`AntMaze_UMaze-v4`), perfil `table3`, sementes 0 e 1, 25 mil ações aleatórias e replay ratio 1. O treino usa a penalidade `r − 1` e a avaliação usa a recompensa esparsa original, com dez episódios determinísticos a cada 5 mil passos. Os métodos SAC+full usam LayerNorm e amostram 50% do buffer online e 50% de `D4RL/antmaze/umaze-diverse-v2` até o primeiro reset, ou até o fim na variante sem resets. O SAC padrão usa dados online e a rede sem LayerNorm. [Recompensas e métricas](antmaze-evaluation.md)

## Resultados por semente

A distância pelo labirinto é o menor número de movimentos entre células livres até a célula do objetivo. Para cada episódio, o mínimo foi recalculado pelas trajetórias XY, usando posições em células transitáveis. A tabela mostra a média desses mínimos nas sete avaliações da janela final. O melhor XY é a menor distância euclidiana na mesma janela. O sucesso exige chegar a 0,45 unidades XY do objetivo.

| Variante | Semente | Sucessos no treino | Sucessos em avaliação até 300k | Células restantes, média final | Melhor XY na janela final |
| --- | ---: | ---: | ---: | ---: | ---: |
| SAC | 0 | 0/428 | 0/610 | 5,44 | 5,69 |
| SAC | 1 | 0/428 | 0/610 | 5,83 | 5,77 |
| SAC+full | 0 | 0/428 | 0/610 | 5,71 | 6,08 |
| SAC+full | 1 | 0/428 | 0/610 | 5,77 | 5,46 |
| SAC+full sem resets | 0 | 4/429 | 0/610 | 4,13 | 0,77 |
| SAC+full sem resets | 1 | 4/430 | 2/610 | 4,64 | 0,75 |
| SAC+full sem passos offline | 0 | 0/428 | 0/610 | 5,84 | 5,75 |
| SAC+full sem passos offline | 1 | 0/428 | 0/610 | 5,81 | 5,94 |

O SAC+full sem resets terminou mais perto do objetivo nas duas sementes, com média final de **4,39 células**, contra **5,64** no SAC, **5,74** no SAC+full e **5,83** sem os passos offline. As duas sementes entraram na célula do objetivo na avaliação de 300 mil passos. A variante sem resets também mantém o dataset offline após 125 mil passos, então essa comparação mede o efeito conjunto da ausência de resets, da ausência de rajadas e da exposição mais longa ao dataset. Com duas sementes, a comparação é descritiva.

## Recuperação após os resets

Os resets ocorreram em 124.999 e 224.999 passos de ambiente. O SAC+full descartou o dataset offline no primeiro reset e fez 6.400 updates de recuperação após cada reset. A ablação sem passos offline manteve os resets e o descarte, com zero updates de recuperação. Nas 25 avaliações até 120 mil passos, as três variantes SAC+full tiveram as mesmas distâncias e taxas de sucesso para cada semente.

A tabela compara a média das distâncias mínimas em células na última avaliação antes e na primeira depois de cada reset. O tempo de recuperação é medido a partir do reset até a primeira avaliação com distância igual ou menor que a anterior. Quando a recuperação fica censurada, a observação termina no próximo reset ou no fim do treino.

| Variante | Semente | 120k → 125k | Recuperação após o 1º reset | 220k → 225k | Recuperação após o 2º reset |
| --- | ---: | ---: | --- | ---: | --- |
| SAC+full | 0 | 4,8 → 6,0 | Censurada no 2º reset | 5,1 → 5,6 | 30 mil passos |
| SAC+full | 1 | 5,6 → 6,0 | 55 mil passos | 6,0 → 5,8 | Sem piora na avaliação |
| SAC+full sem passos offline | 0 | 4,8 → 6,0 | Censurada no 2º reset | 5,9 → 5,9 | Sem piora na avaliação |
| SAC+full sem passos offline | 1 | 5,6 → 6,0 | 40 mil passos | 5,2 → 6,0 | Censurada em 300 mil passos |

As oito execuções de 300 mil passos estão registradas nas [entregas por semente](figures/antmaze_umaze_tab3_300k/sementes/) e nas [notas das rodadas](figures/antmaze_umaze_tab3_300k/rodadas/). Os arquivos `episodes.csv`, `events.csv` e as trajetórias XY usados nesta análise estão nos diretórios locais `runs/` indicados na [fila de treinos](fila-treinos.json).
