# Resultados: HumanoidStandup

Configuração do agente e hiperparâmetros da Tab. 3 do paper (perfil `table3`), `HumanoidStandup-v5`, 6 sementes (0–5; 3 no (ii)), 300k passos. Escore final: média das avaliações de 270k a 300k; ± é o desvio padrão.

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
| 300k | SAC | **72,1k ± 41,3k** | concluído |
| 300k | SAC+full | **128,4k ± 6,5k** | concluído |
| 300k | (ii) sem resets | **87,7k ± 1,2k** (n = 3) | concluído |
| 300k | (v) sem passos offline | **134,7k ± 4,2k** | concluído |
| 300k | SAC + LayerNorm | **145,3k ± 6,6k** | concluído |
| 300k | (iii) sem dados offline | **118,1k ± 6,3k** | concluído |

![SAC, SAC+full, as ablações (ii), (v) e (iii) e o SAC + LayerNorm no HumanoidStandup até 300k](figures/standup_tab3_300k/curves.png)

Na curva do SAC+full entram só as sementes 0–2, porque as 3–5 só têm avaliações a partir de 185k–190k; o escore final usa as seis.

## Resumo

- **Até o 1º reset, SAC e SAC+full andam juntos.** Entre 30k e 120k, as duas médias ficam na mesma faixa, de ~65k a ~90k (no SAC+full, só as sementes 0–2 têm esse trecho). Nos primeiros 25k a curva é plana: são as ações aleatórias, sem treino.
- **O SAC+full cai em cada reset e se recupera rápido.** No 1º reset volta ao valor de antes em 5k–10k passos (sementes 0–2; Humanoid: 30k–65k); no 2º, em 15k–65k nas seis sementes (Humanoid: 40k–60k). Detalhes por semente em [`figures/standup_tab3_300k/resumo.md`](figures/standup_tab3_300k/resumo.md).
- **O SAC+full termina à frente do SAC.** 128,4k contra 72,1k, Welch p = 0,028 com 6 sementes (0,084 com Holm nas 10 comparações). As seis sementes do SAC+full ficam entre 119k e 138k; as do SAC se dividem em dois grupos: 2 entre 124k e 137k e 4 entre 41k e 46k.
- **Sem resets (ii), o método termina abaixo do SAC+full.** 87,7k contra 128,4k, Welch p < 0,001 (3 contra 6 sementes). Nas sementes 0–2, até 120k as duas variantes são idênticas, porque só se separam no 1º reset. Depois, o (ii) não tem as quedas dos resets, mas a média fica entre ~75k e ~100k, enquanto o SAC+full chega a 120k–145k. As três sementes do (ii) terminam entre 87k e 89k. Contra o SAC, a diferença não é significativa (p = 0,44).
- **Sem os passos offline (v), o método termina no nível do SAC+full.** 134,7k contra 128,4k, Welch p = 0,10 com 6 sementes. Nas sementes 0–2, até 120k as duas variantes são idênticas. Sem a rajada de 6.400 updates, a primeira avaliação depois de cada reset fica mais baixa (27k–41k, contra 39k–65k no SAC+full); no 1º reset o retorno volta ao valor de antes num prazo parecido, mas no 2º duas das seis sementes não voltam até 300k. As seis sementes terminam entre 129k e 141k. O (v) fica acima do sem resets (p < 0,001) e do SAC (p = 0,019; 0,078 com Holm).
- **O SAC + LayerNorm, sem resets nem dados offline, termina acima do SAC+full.** 145,3k contra 128,4k, Welch p = 0,002 com 6 sementes (0,015 com Holm); é a maior média das seis variantes. Ele é idêntico ao SAC+full só até 20k, com ações aleatórias. A partir de 25k, quando o treino começa, já fica à frente: nas sementes 0–2, entre 45k e 120k, antes de qualquer reset, a média vai de ~88k a ~115k, contra ~67k a ~85k do SAC+full. Nesse trecho os dois diferem só pelos dados offline no batch, porque o currículo não se aplica ao Standup. As seis sementes terminam entre 132k e 153k. Fica acima do sem resets (p < 0,001) e do SAC (p = 0,010; 0,062 com Holm, por causa da variância do SAC).
- **Sem dados offline (iii), os resets derrubam o escore final em relação ao SAC + LayerNorm.** 118,1k contra 145,3k, diferença de −27,1k [−36,2k; −18,1k], Welch p < 0,001 com 6 sementes (também < 0,001 com Holm nas duas comparações fixadas antes de rodar). O (iii) tem LayerNorm, resets e a rajada de 6.400 updates, sem dados offline, e só difere do SAC + LayerNorm a partir do 1º reset, então a diferença vem só dos resets. A perda já aparece antes do 2º reset: na média de 200k a 220k, −10,8k [−18,7k; −2,9k], p = 0,013. Depois do 2º reset, três das seis sementes não voltam ao valor de antes até 300k. As seis sementes terminam entre 111k e 130k, abaixo das seis do SAC + LayerNorm (132k–153k). O (iii) também fica abaixo do SAC+full (p = 0,029) e do (v) (p < 0,001).
- **O crítico do SAC diverge em 2 das 3 sementes com registro.** Nas sementes 0–2, o Q médio previsto chega a 6,6·10¹⁰ e 3,1·10⁸, contra uma escala plausível de 10⁴–2·10⁵. São as duas sementes com escore baixo; a terceira, sem divergência, termina com 137k. As sementes 3–5 do SAC vieram sem `updates.csv`, mas os escores finais repetem o padrão: uma termina com 124k e duas com 41k. O SAC+full, o sem resets, o sem passos offline, o SAC + LayerNorm e o sem dados offline ficam na escala plausível em todas as sementes com registro ([`figures/standup_tab3_300k/critico.png`](figures/standup_tab3_300k/critico.png)). Só a LayerNorm, sem nenhum outro componente, já evita a divergência nas mesmas sementes em que o SAC diverge.
- **Leitura.** Com o mesmo corpo e a mesma dimensão do Humanoid, tirar os resets do SAC+full tem efeitos opostos. No Humanoid, o (ii), com 10 sementes, fica entre o SAC+full e o SAC, sem se distinguir de nenhum dos dois (p = 0,59 e 0,45). No Standup, tirar os resets do SAC+full piora o resultado (p < 0,001). A rajada offline depois do reset não muda o escore final em nenhuma das duas tarefas: sem ela, o método fica no nível do SAC+full (Humanoid p = 0,57; Standup p = 0,10). Então o ganho do SAC+full sobre o (ii) no Standup não vem desse retreino. Sem reset, $\mathcal D_{\pi_o}$ nunca é descartado e ocupa metade de cada batch até o fim; o SAC+full e o (v) o descartam no 1º reset. As diferenças contra o (ii) misturam os resets com esse descarte, e o SAC + LayerNorm ajuda a separar os dois: ele também não tem resets e termina acima do (ii) (p < 0,001), e os dois diferem só pelos dados offline. Então o que piora o (ii) no Standup parece ser manter $\mathcal D_{\pi_o}$ no batch, não a falta de resets. Os testes que isolam os resets apontam na mesma direção nas duas tarefas: o SAC só com resets no Humanoid (n = 5; −1083 contra o SAC, p = 0,001) e o (iii) no Standup (n = 6; −27,1k contra o SAC + LayerNorm, p < 0,001) terminam abaixo da referência. No Humanoid a perda só aparece depois do 2º reset (a média de 200k a 220k empata); no Standup ela já aparece antes (−10,8k, p = 0,013). Como as duas tarefas têm a mesma dimensão, esses resultados não separam o papel da dimensão. A vantagem do SAC+full sobre o SAC no Standup parece vir da LayerNorm, que evita a divergência do crítico; e o SAC + LayerNorm termina acima do SAC+full (p = 0,002), ou seja, somar resets e dados offline à LayerNorm piora o resultado aqui. No Humanoid, só há SAC + LayerNorm em 100k: 522 contra 565 do SAC, p = 0,33 (M7 em [`resultados-humanoid.md`](resultados-humanoid.md)).
- **Comparações múltiplas.** Com a correção de Holm para as 10 comparações entre as cinco primeiras variantes, ficam abaixo de 0,05 as três contra o (ii) (< 0,001) e SAC + LayerNorm × SAC+full (0,015); as diferenças contra o SAC ficam entre 0,062 e 0,084. As duas comparações do (iii) com o SAC + LayerNorm, fixadas antes de rodar, são corrigidas à parte: < 0,001 no escore final e 0,013 na média de 200k a 220k.

## Tempo de treinamento

Sementes 0–2 e sementes 3–5 do (iii): notebook com 6 núcleos físicos e 15 GB de RAM, só CPU, 1 thread por execução, até 6 execuções em paralelo. Sementes 3–5 das outras variantes: Colab (8 vCPUs, 51 GB de RAM, só CPU).

| Caso | Sementes 0–2, por execução (acumulado) | Sementes 3–5, por execução |
|---|---|---|
| SAC, 300k | ~31,0k–31,9k s (~8h40) | ~31,2k–32,2k s (Colab) |
| SAC+full, 300k | ~42,1k–42,2k s (~11h45) | ~55,6k–56,2k s (Colab) |
| sem resets (ii), 300k | ~49,6k–49,9k s (~13h50, 3 em paralelo) | – |
| sem passos offline (v), 300k | ~36,4k–36,7k s (~10h10, 3 em paralelo) | ~43,8k–44,0k s (Colab) |
| SAC + LayerNorm, 300k | ~28,0k–28,1k s (~7h50, 3 em paralelo) | ~32,8k–32,9k s (Colab) |
| sem dados offline (iii), 300k | ~32,2k–33,1k s (~9h, 5 em paralelo) | ~29,2k–29,3k s (~8h10, notebook, 3 em paralelo) |

O SAC+full é mais lento até o 1º reset (512 transições online + 512 offline por batch); depois do descarte de $\mathcal D_{\pi_o}$ fica perto do SAC. Sem resets (ii), o batch offline fica até o fim, e a execução é a mais cara. No notebook, o (ii), o (v) e o SAC + LayerNorm rodaram 3 em paralelo, o (iii), 3 ou 5, e o SAC e o SAC+full, até 6; as notas do Colab não registram quantas rodaram juntas. A comparação de tempo entre os grupos não é direta. Com 3 execuções gravando checkpoint ao mesmo tempo no fim do treino (~1,2 GB cada), uma delas falhou por falta de memória; retomar do checkpoint resolve.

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
