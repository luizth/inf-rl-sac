# Guia de treinos

O que falta rodar para o artigo e como rodar. Se alguém pediu à sua IA para pegar um treino, ela pode seguir este guia do começo ao fim.

A lista está em [`fila-treinos.json`](fila-treinos.json) e o script [`scripts/fila_treinos.py`](../scripts/fila_treinos.py) mostra o estado de cada rodada e gera os comandos. Ninguém edita estado à mão: ele vem dos arquivos no repositório e dos branches `treino/<id>`.

| Estado | Como o script sabe |
|---|---|
| `livre` | não há nota nem sementes entregues |
| `pegada` | existe a nota `<pasta_docs>/rodadas/<id>.json` no `main` ou no branch `treino/<id>` |
| `feita` | todas as sementes têm `<pasta_docs>/sementes/<variante>/seed_<n>/eval.csv` no `main` |

## 1. Pegar uma rodada

1. `git switch main && git pull`
2. `uv run python scripts/fila_treinos.py listar`. Ele atualiza os branches `treino/*` antes de mostrar a lista. Escolha a rodada `livre` de menor prioridade que caiba na máquina (ver "Recursos"), ou a que a pessoa pediu. As rodadas **reservadas** aparecem à parte: são lotes grandes, e só podem ser pegas se a pessoa pediu aquela rodada pelo nome (o `pegar` exige `--reservada`). Não as escolha por conta própria.
3. `git switch -c treino/<id>`
4. `uv run python scripts/fila_treinos.py pegar <id> --quem "<nome da pessoa>" --maquina "<núcleos, RAM, SO>"`. Ele grava a nota da rodada.
5. Commit da nota (`treino: pega <id>`) e `git push -u origin treino/<id>`. A partir daí a rodada aparece como `pegada` para todos.

Se o push for recusado, outra pessoa pegou a mesma rodada antes: volte ao `main`, apague o branch local (`git branch -D treino/<id>`) e escolha outra. Nunca use push forçado.

## 2. Rodar

1. `uv run python scripts/fila_treinos.py comando <id>` gera o comando (opções: `--workers N`, `--pouca-ram`). Rode exatamente esse comando, sem `--set` a mais, em segundo plano e com o log em `runs/<experimento>.log`. O comando é para bash; no PowerShell, defina antes as variáveis de ambiente (`$env:HF_HUB_DISABLE_XET="1"` etc.).
2. Uns minutos depois de começar, rode `uv run python scripts/fila_treinos.py conferir <id>`. Ele compara a configuração que o treino gravou (`config.json`) com a que o perfil `table3` gera para a rodada. Se apontar diferença, pare o treino e rode o comando gerado.
3. O checkpoint é gravado a cada 5k passos (10 a 15 min). Depois de uma interrupção, rode **o mesmo comando**: ele retoma do último checkpoint e pula as sementes concluídas.
4. Opcional: `uv run python scripts/fila_treinos.py progresso <id>` grava o passo de cada semente na nota; com commit e push no branch, os outros veem o progresso no `listar`.
5. Não deixe o computador suspender durante o treino.

## 3. Entregar

1. Quando todas as sementes tiverem o arquivo `done`: `uv run python scripts/fila_treinos.py entregar <id>`. Ele confere de novo a configuração de cada semente, copia `eval.csv`, `done` e `config.json` para `<pasta_docs>/sementes/<variante>/seed_<n>/`, grava tempo, escore final e desvios na nota e imprime o escore. Desvios sem efeito no treino (o `buffer_size` do `--pouca-ram`) são declarados sozinhos; qualquer outra diferença bloqueia a entrega, a não ser que tenha sido intencional e seja declarada com `--aceitar-desvios`.
2. Commit (`treino: entrega <id>`), push e um PR de `treino/<id>` para o `main`.
3. Esse PR leva só os arquivos da rodada (`sementes/` e `rodadas/<id>.json`). Não mexa em `eval_por_semente_*.csv`, `resumo.md` nem nas figuras: assim duas rodadas nunca entram em conflito, mesmo na mesma variante. O resto de `runs/` (checkpoints, outros CSVs) não entra no repositório.

## 4. Juntar

Depois que uma ou mais entregas estiverem no `main`, alguém roda `uv run python scripts/fila_treinos.py juntar <pasta_docs>`. Ele refaz `eval_por_semente_<variante>.csv` com as sementes que já estavam no CSV e as de `sementes/`, e imprime o escore final e o Welch entre as variantes. Em seguida, atualize o `resumo.md` e as figuras da pasta (o `scripts/plot_humanoid_300k_ablation.py` aceita `--runs <pasta_docs>/sementes`) e abra um PR só com isso.

## Se não for terminar

Apague o branch (`git push origin --delete treino/<id>`) e a rodada volta a ficar `livre`. Checkpoints de outra máquina não servem: quem pegar começa do zero.

## Recursos

| Variante | Por execução, 300k passos | Observação |
|---|---|---|
| SAC (`sac`) | Humanoid ~5 h (4 vCPUs); Standup ~8h40 (notebook, 6 em paralelo) | |
| SAC+full (`full`) | Humanoid ~7 h; Standup ~11h45 | |
| sem resets (`no_resets`, ii) | Humanoid ~10h40; Standup ~13h50 (3 em paralelo) | A mais cara: batch offline até o fim |
| sem passos offline (`no_offline_steps`, v) | Humanoid ~7h30; Standup ~10h10 (3 em paralelo) | |
| SAC + LayerNorm (`sac+layer_norm`) | Humanoid ~8h30 (5 em paralelo); Standup ~7h50 (3 em paralelo) | |
| SAC + resets (`sac+resets+reset_offline_steps`) | Humanoid ~7h30 (3 em paralelo) | Sem dataset: não usa dados offline |
| sem dados offline (`no_offline`, iii) | Standup ~8h10 (3 em paralelo; ~9 h com 5) | Sem dataset: não usa dados offline |

- **Um núcleo por execução** (`OMP_NUM_THREADS=1`).
- **Memória:** cada execução de 300k chega a ~1,2 GB de checkpoint no fim. Com 15 GB de RAM, no máximo 3 em paralelo; com 4 vCPUs, houve falta de memória com 4. Com pouca RAM, use `--pouca-ram`.
- **HumanoidStandup:** o dataset `mujoco/humanoidstandup/medium-v0` do Minari é baixado e convertido na primeira execução.

## Regras

- Perfil `table3` sempre, como no [`AGENTS.md`](../AGENTS.md), pelo comando que o `comando` gera. O `conferir` e o `entregar` checam isso.
- Sementes fixas: as da rodada. Para mais sementes, acrescente uma rodada nova em `fila-treinos.json` (por PR), com o n alvo (`n_alvo`) decidido antes de rodar. Nunca acrescente sementes até a diferença ficar significativa: isso infla os falsos positivos.
