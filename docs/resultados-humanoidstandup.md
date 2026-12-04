# Resultados: HumanoidStandup

Configuração do agente e hiperparâmetros da Tab. 3 do paper (perfil `table3`), `HumanoidStandup-v5`, 3 sementes (0–2), 300k passos. Escore final: média das avaliações de 270k a 300k; ± é o desvio padrão.

## Por que esta tarefa

O HumanoidStandup usa o mesmo corpo do Humanoid, com a mesma dimensão (observação 348, ação 17). Mudam o objetivo e o fim do episódio:

| | Humanoid-v5 | HumanoidStandup-v5 |
|---|---|---|
| Objetivo | andar para frente sem cair | levantar do chão |
| Recompensa por passo | 1,25 × velocidade + 5 (vivo) − controle − contato | altura do tronco ÷ 0,003 + 1 − controle − impacto |
| Fim do episódio | ao cair (tronco fora de 1,0–2,0 m) ou em 1.000 passos | sempre em 1.000 passos |
| Estado inicial | de pé | deitado |

A hipótese do Apêndice G diz que resets com muitas atualizações prejudicam tarefas de alta dimensão. Se for a dimensão, o Standup deve sofrer como o Humanoid.

Escala da recompensa: deitado, o agente faz ~35k por episódio; de pé, ~470k. Nenhuma execução chegou a ficar de pé: ~127k corresponde a um tronco a ~38 cm do chão em média.

## Resultados

| Passos | Método | Reprodução | Situação |
|---|---|---|---|
| 300k | SAC | **75,6k ± 43,4k** | concluído |
| 300k | SAC+full | **126,8k ± 4,3k** | concluído |
| 300k | (ii) sem resets | **87,7k ± 1,2k** | concluído |
| 300k | (v) sem passos offline | **136,4k ± 3,6k** | concluído |
| 300k | SAC + LayerNorm | **142,6k ± 7,7k** | concluído |
| 300k | (iii) sem dados offline | **113,4k ± 1,6k** | concluído |

![SAC, SAC+full, as ablações (ii), (v) e (iii) e o SAC + LayerNorm no HumanoidStandup até 300k](figures/standup_tab3_300k/curves.png)

## Resumo

- **Até o 1º reset, SAC e SAC+full andam juntos.** Entre 30k e 120k, as duas médias ficam na mesma faixa, de ~65k a ~90k. Nos primeiros 25k a curva é plana: são as ações aleatórias, sem treino.
- **O SAC+full cai em cada reset e se recupera rápido.** No 1º reset volta ao valor de antes em 5k–10k passos (Humanoid: 30k–65k); no 2º, em 20k–65k (Humanoid: 40k–60k). Detalhes por semente em [`figures/standup_tab3_300k/resumo.md`](figures/standup_tab3_300k/resumo.md).
- **O SAC+full termina à frente do SAC, mas sem significância.** 126,8k contra 75,6k, Welch p = 0,24 com 3 sementes. As três sementes do SAC+full ficam entre 121k e 131k; as do SAC, entre 44k e 137k.
- **Sem resets (ii), o método termina abaixo do SAC+full.** 87,7k contra 126,8k, Welch p = 0,004 com 3 sementes. Até 120k as duas variantes são idênticas, porque só se separam no 1º reset. Depois, o (ii) não tem as quedas dos resets, mas a média fica entre ~75k e ~100k, enquanto o SAC+full chega a 120k–145k. As três sementes do (ii) terminam entre 87k e 89k. Contra o SAC, a diferença não é significativa (p = 0,73).
- **Sem os passos offline (v), o método termina no nível do SAC+full.** 136,4k contra 126,8k, Welch p = 0,076 com 3 sementes, sem significância. Até 120k as duas variantes são idênticas. Sem a rajada de 6.400 updates, a primeira avaliação depois de cada reset fica mais baixa (28k–41k, contra 39k–60k no SAC+full), mas o retorno volta ao valor de antes num prazo parecido. As três sementes terminam entre 133k e 141k. O (v) fica acima do sem resets (p = 0,001); contra o SAC, a diferença não é significativa (p = 0,19).
- **O SAC + LayerNorm, sem resets nem dados offline, termina no nível do SAC+full.** 142,6k contra 126,8k, Welch p = 0,082 com 3 sementes, sem significância; é a maior média das cinco variantes. Ele é idêntico ao SAC+full só até 20k, com ações aleatórias. A partir de 25k, quando o treino começa, já fica à frente: entre 45k e 120k, antes de qualquer reset, a média vai de ~88k a ~115k, contra ~67k a ~85k do SAC+full. Nesse trecho os dois diferem só pelos dados offline no batch, porque o currículo não se aplica ao Standup. As três sementes terminam entre 132k e 149k. Fica acima do sem resets (p = 0,008); contra o SAC, a diferença não é significativa (p = 0,16), por causa da variância do SAC.
- **Sem dados offline (iii), os resets derrubam o escore final em relação ao SAC + LayerNorm.** 113,4k contra 142,6k, diferença de −29,2k [−51,3k; −7,0k], Welch p = 0,029 com 3 sementes (0,057 com Holm nas duas comparações fixadas antes de rodar). O (iii) tem LayerNorm, resets e a rajada de 6.400 updates, sem dados offline, e é idêntico ao SAC + LayerNorm até 120k, então a diferença vem só dos resets. Na média de 200k a 220k, antes do 2º reset, a diferença é pequena (−6,0k, p = 0,41); a perda aparece depois do 2º reset, do qual duas das três sementes não voltam ao valor de antes até 300k. As três sementes terminam entre 111k e 115k, abaixo das três do SAC + LayerNorm (132k–149k). O (iii) também fica abaixo do SAC+full (p = 0,035) e do (v) (p = 0,005).
- **O crítico do SAC diverge em 2 de 3 sementes.** O Q médio previsto chega a 6,6·10¹⁰ e 3,1·10⁸, contra uma escala plausível de 10⁴–2·10⁵. São as duas sementes com escore baixo; a terceira, sem divergência, termina com 137k. O SAC+full, o sem resets, o sem passos offline, o SAC + LayerNorm e o sem dados offline ficam na escala plausível nas três ([`figures/standup_tab3_300k/critico.png`](figures/standup_tab3_300k/critico.png)). Só a LayerNorm, sem nenhum outro componente, já evita a divergência nas mesmas sementes em que o SAC diverge.
- **Leitura.** Com o mesmo corpo e a mesma dimensão do Humanoid, tirar os resets do SAC+full tem efeitos opostos. No Humanoid, o (ii) fica no nível do SAC, acima do SAC+full mas sem significância (p = 0,23). No Standup, tirar os resets do SAC+full piora o resultado (p = 0,004). A rajada offline depois do reset não muda o resultado em nenhuma das duas tarefas: sem ela, o método fica no nível do SAC+full (Humanoid p = 0,57; Standup p = 0,076). Então o ganho do SAC+full sobre o (ii) no Standup não vem desse retreino. Sem reset, $\mathcal D_{\pi_o}$ nunca é descartado e ocupa metade de cada batch até o fim; o SAC+full e o (v) o descartam no 1º reset. As diferenças contra o (ii) misturam os resets com esse descarte, e o SAC + LayerNorm ajuda a separar os dois: ele também não tem resets e termina acima do (ii) (p = 0,008), e os dois diferem só pelos dados offline. Então o que piora o (ii) no Standup parece ser manter $\mathcal D_{\pi_o}$ no batch, não a falta de resets. Os testes que isolam os resets apontam na mesma direção nas duas tarefas: o SAC só com resets no Humanoid (n = 5; −1083 contra o SAC, p = 0,001) e o (iii) no Standup (n = 3; −29,2k contra o SAC + LayerNorm, p = 0,029, 0,057 com Holm) empatam com a referência antes do 2º reset e terminam abaixo dela. Como as duas tarefas têm a mesma dimensão, esses resultados não separam o papel da dimensão. A vantagem do SAC+full sobre o SAC no Standup parece vir da LayerNorm, que evita a divergência do crítico, e não dos resets nem dos dados offline. No Humanoid, só há SAC + LayerNorm em 100k: 522 contra 565 do SAC, p = 0,33 (M7 em [`resultados-humanoid.md`](resultados-humanoid.md)).
- **Comparações múltiplas.** Com a correção de Holm para as 10 comparações entre as cinco primeiras variantes, continuam abaixo de 0,05 (v) × (ii), com 0,011, e SAC+full × (ii), com 0,032. O SAC + LayerNorm × (ii) fica em 0,067. As duas comparações do (iii) com o SAC + LayerNorm, fixadas antes de rodar, são corrigidas à parte: 0,057 no escore final e 0,41 na média de 200k a 220k.

## Tempo de treinamento

Notebook com 6 núcleos físicos e 15 GB de RAM, só CPU, 1 thread por execução, até 6 execuções em paralelo.

| Caso | Por execução (acumulado) |
|---|---|
| SAC, 300k | ~31,0k–31,9k s (~8h40) |
| SAC+full, 300k | ~42,1k–42,2k s (~11h45) |
| sem resets (ii), 300k | ~49,6k–49,9k s (~13h50, 3 em paralelo) |
| sem passos offline (v), 300k | ~36,4k–36,7k s (~10h10, 3 em paralelo) |
| SAC + LayerNorm, 300k | ~28,0k–28,1k s (~7h50, 3 em paralelo) |
| sem dados offline (iii), 300k | ~32,2k–33,1k s (~9h, 5 em paralelo) |

O SAC+full é mais lento até o 1º reset (512 transições online + 512 offline por batch); depois do descarte de $\mathcal D_{\pi_o}$ fica perto do SAC. Sem resets (ii), o batch offline fica até o fim, e a execução é a mais cara. O (ii), o (v) e o SAC + LayerNorm rodaram 3 em paralelo, o (iii), 5 (2 delas do Humanoid), e o SAC e o SAC+full, até 6: a comparação de tempo entre os grupos não é direta. Com 3 execuções gravando checkpoint ao mesmo tempo no fim do treino (~1,2 GB cada), uma delas falhou por falta de memória; retomar do checkpoint resolve.

## Reprodução

```bash
HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=1 uv run saclab ablation --env humanoidstandup \
  --name standup_300k --variants full sac --profile table3 --seeds 0 1 2 --workers 6 \
  --root runs --set train.total_steps=300000 train.buffer_size=300000 train.checkpoint_every=5000
```

O mesmo comando retoma do último checkpoint. A ablação usa `--name standup_300k_ablacao`, com `--variants no_resets`, `--variants no_offline_steps`, `--variants 'sac+layer_norm'` e `--variants no_offline`.

## Mudanças no código

- **Registro** (`src/saclab/envs/registry.py`): entrada `humanoidstandup`, copiando o protocolo do `humanoid` (25k ações aleatórias, reset a cada 100k passos de gradiente, 6.400 passos offline, avaliação a cada 5k com 10 episódios) e o dataset `mujoco/humanoidstandup/medium-v0` do Minari inteiro, lido com `mmap`. O D4RL não tem dataset do HumanoidStandup.
- **Correção para Windows** (`src/saclab/data/mmap_dataset.py`, `write_mmap_dataset`): a variável do laço `arr` mantinha o último `.npy` aberto, e o Windows não renomeia uma pasta com arquivo aberto. A conversão do dataset falhava com `PermissionError`. Correção: `del obs, action, reward, terminated, obs_index, arr` antes do `rename`.

## Índice

| Item | Conteúdo |
|---|---|
| [`figures/standup_tab3_300k/`](figures/standup_tab3_300k/) | Escores por semente, resets, crítico, desvios declarados, curvas |
| [`resultados-humanoid.md`](resultados-humanoid.md) | Resultados do Humanoid, para comparação |
