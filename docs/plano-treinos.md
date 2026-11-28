# Plano de treinos até o artigo

Artigo em 08/12. Os experimentos congelam em **04/12** (`prazo_congelamento` na fila); 05–07/12 ficam para figuras e escrita.

A fila fica em [`fila-treinos.json`](fila-treinos.json) e é manipulada por [`scripts/fila_treinos.py`](../scripts/fila_treinos.py). Este documento é o protocolo: quem pede a um agente "veja o que treinar" deve fazê-lo seguir os passos abaixo.

## Protocolo para agentes

### 1. Escolher e reservar uma rodada

1. Atualize o repositório: `git pull --rebase` no `main`.
2. Veja a fila: `uv run python scripts/fila_treinos.py listar`.
3. Escolha a rodada `livre` de menor número de prioridade que caiba na máquina (ver "Recursos"). Se a pessoa já disse qual quer, use essa.
4. Reserve: `uv run python scripts/fila_treinos.py pegar <id> --quem "<nome da pessoa>" --maquina "<núcleos, RAM, SO>"`.
5. **Antes de treinar**, faça commit só de `docs/fila-treinos.json`, com a mensagem `fila: pega <id>`, e push direto no `main`. A reserva só vale depois do push.
6. Se o push for recusado, rode `git pull --rebase`. Se a rodada aparecer como `rodando` por outra pessoa, escolha outra e repita. Nunca sobrescreva a reserva de outra pessoa.

### 2. Rodar

1. Gere o comando: `uv run python scripts/fila_treinos.py comando <id>` (opções: `--workers N`, `--pouca-ram`).
2. Rode em segundo plano, com o log em `runs/<experimento>.log`. O comando é para bash; no PowerShell, defina as variáveis de ambiente antes (`$env:HF_HUB_DISABLE_XET="1"` etc.).
3. O checkpoint é gravado a cada 5k passos (~10–15 min). Para continuar depois de uma interrupção, rode **o mesmo comando**: ele retoma do último checkpoint e pula as sementes concluídas.
4. De tempos em tempos, e sempre que a pessoa for parar a máquina: `uv run python scripts/fila_treinos.py progresso <id>`, depois commit e push de `docs/fila-treinos.json` (`fila: progresso <id>`). Assim os outros veem em que passo cada semente está.
5. Não deixe o computador suspender durante o treino.

### 3. Entregar

1. Quando todas as sementes tiverem o arquivo `done`: `uv run python scripts/fila_treinos.py concluir <id>`. Ele grava `eval_por_semente_<variante>.csv` em `pasta_docs` (juntando com sementes que já estejam lá), marca a rodada como `concluido` e imprime o escore final por semente e o Welch contra as outras variantes da pasta.
2. Atualize o `resumo.md` de `pasta_docs` no mesmo formato dos existentes: escore final por semente, Welch, resets (antes, depois, +25k) quando houver, tempo por execução e **desvios declarados** (tudo que estiver em `desvios` na fila, mais qualquer outro).
3. Abra um PR com `pasta_docs` e `docs/fila-treinos.json`. Os dados brutos (`runs/`) não entram no repositório; compacte-os e guarde fora dele.

### Se não for terminar

Se a pessoa desistir de uma rodada, rode `uv run python scripts/fila_treinos.py liberar <id>` e faça commit e push da fila, para outra máquina poder pegá-la. Checkpoints de outra máquina não servem: quem pegar começa do zero.

## Recursos

| Variante | Por execução, 300k passos | Observação |
|---|---|---|
| SAC (`sac`) | Humanoid ~5 h (4 vCPUs); Standup ~8h40 (notebook, 6 em paralelo) | |
| SAC+full (`full`) | Humanoid ~7 h; Standup ~11h45 | |
| sem resets (`no_resets`, ii) | Humanoid ~10h40 | A mais cara: batch offline até o fim |
| sem passos offline (`no_offline_steps`, v) | Humanoid ~7h30 | |
| SAC + LayerNorm (`sac+layer_norm`) | ~5–6 h no Humanoid (estimado) | |

- **Um núcleo por execução** (`OMP_NUM_THREADS=1`).
- **Memória:** cada execução de 300k chega a ~1,2 GB de checkpoint no fim. Com 15 GB de RAM, no máximo 3 em paralelo; com 4 vCPUs, o colega teve falta de memória com 4. Com pouca RAM, use `--pouca-ram` (`train.buffer_size=300000`, sem efeito com 300k passos; já vai para os desvios).
- **HumanoidStandup** precisa da entrada `humanoidstandup` em `src/saclab/envs/registry.py`. O dataset `mujoco/humanoidstandup/medium-v0` do Minari é baixado e convertido na primeira execução.

## Regras

- Perfil `table3` sempre, como no `AGENTS.md`. Qualquer desvio vai para `desvios` na fila e para o `resumo.md`.
- Sementes fixas: as da rodada. Não troque nem acrescente sementes sem criar uma rodada nova na fila.
- Uma rodada por pessoa por vez, a não ser que a máquina comporte as duas.
