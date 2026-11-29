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
| 300k | (ii) sem resets | | em andamento |
| 300k | (v) sem passos offline | | planejado |

![SAC e SAC+full no HumanoidStandup até 300k](figures/standup_tab3_300k/curves.png)

## Resumo

- **Até o 1º reset, SAC e SAC+full andam juntos.** Entre 30k e 120k, as duas médias ficam na mesma faixa, de ~65k a ~90k. Nos primeiros 25k a curva é plana: são as ações aleatórias, sem treino.
- **O SAC+full cai em cada reset e se recupera rápido.** No 1º reset volta ao valor de antes em 5k–10k passos (Humanoid: 30k–65k); no 2º, em 20k–65k (Humanoid: 40k–60k). Detalhes por semente em [`figures/standup_tab3_300k/resumo.md`](figures/standup_tab3_300k/resumo.md).
- **O SAC+full termina à frente do SAC, mas sem significância.** 126,8k contra 75,6k, Welch p = 0,24 com 3 sementes. As três sementes do SAC+full ficam entre 121k e 131k; as do SAC, entre 44k e 137k.
- **O crítico do SAC diverge em 2 de 3 sementes.** O Q médio previsto chega a 6,6·10¹⁰ e 3,1·10⁸, contra uma escala plausível de 10⁴–2·10⁵. São as duas sementes com escore baixo; a terceira, sem divergência, termina com 137k. O SAC+full fica na escala plausível nas três ([`figures/standup_tab3_300k/critico.png`](figures/standup_tab3_300k/critico.png)).
- **Leitura.** Com o mesmo corpo e a mesma dimensão do Humanoid, o SAC+full se recupera muito mais rápido dos resets. A dimensão, sozinha, não explica a perda do Humanoid. A diferença entre SAC e SAC+full nesta tarefa mistura LayerNorm, dados offline e resets: a variante (ii) separa os resets, e SAC + LayerNorm separaria a LayerNorm.

## Tempo de treinamento

Notebook com 6 núcleos físicos e 15 GB de RAM, só CPU, 1 thread por execução, até 6 execuções em paralelo.

| Caso | Por execução (acumulado) |
|---|---|
| SAC, 300k | ~31,0k–31,9k s (~8h40) |
| SAC+full, 300k | ~42,1k–42,2k s (~11h45) |

O SAC+full é mais lento até o 1º reset (512 transições online + 512 offline por batch); depois do descarte de $\mathcal D_{\pi_o}$ fica perto do SAC. Com 3 execuções gravando checkpoint ao mesmo tempo no fim do treino (~1,2 GB cada), uma delas falhou por falta de memória; retomar do checkpoint resolve.

## Reprodução

```bash
HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=1 uv run saclab ablation --env humanoidstandup \
  --name standup_300k --variants full sac --profile table3 --seeds 0 1 2 --workers 6 \
  --root runs --set train.total_steps=300000 train.buffer_size=300000 train.checkpoint_every=5000
```

O mesmo comando retoma do último checkpoint. A ablação usa `--name standup_300k_ablacao --variants no_resets` (e depois `no_offline_steps`).

## Mudanças no código

- **Registro** (`src/saclab/envs/registry.py`): entrada `humanoidstandup`, copiando o protocolo do `humanoid` (25k ações aleatórias, reset a cada 100k passos de gradiente, 6.400 passos offline, avaliação a cada 5k com 10 episódios) e o dataset `mujoco/humanoidstandup/medium-v0` do Minari inteiro, lido com `mmap`. O D4RL não tem dataset do HumanoidStandup.
- **Correção para Windows** (`src/saclab/data/mmap_dataset.py`, `write_mmap_dataset`): a variável do laço `arr` mantinha o último `.npy` aberto, e o Windows não renomeia uma pasta com arquivo aberto. A conversão do dataset falhava com `PermissionError`. Correção: `del obs, action, reward, terminated, obs_index, arr` antes do `rename`.

## Índice

| Item | Conteúdo |
|---|---|
| [`figures/standup_tab3_300k/`](figures/standup_tab3_300k/) | Escores por semente, resets, crítico, desvios declarados, curvas |
| [`resultados-humanoid.md`](resultados-humanoid.md) | Resultados do Humanoid, para comparação |
