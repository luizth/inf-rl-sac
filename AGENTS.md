# AGENTS.md

## Perfil de hiperparâmetros

Ao executar experimentos com SAC ou SAC+full (`--variants sac full`), use o perfil canônico `--profile table3`, derivado da Tab. 3 do paper. Num benchmark novo, crie a entrada no registro (`src/saclab/envs/registry.py`) com os parâmetros fixos do perfil: 25k ações aleatórias, reset a cada 100k passos de gradiente, 6.400 passos offline e o dataset *medium* inteiro (D4RL quando existe, Minari quando não). Qualquer desvio deve ser declarado. Definição completa em [`docs/perfis-canonicos.md`](docs/perfis-canonicos.md) (ADR-20).

## Treinos do grupo

Antes de iniciar qualquer treino, siga o protocolo de [`docs/plano-treinos.md`](docs/plano-treinos.md): a fila está em [`docs/fila-treinos.json`](docs/fila-treinos.json) e é manipulada por `scripts/fila_treinos.py`. Reserve a rodada (commit e push da fila) antes de treinar e nunca rode uma rodada reservada por outra pessoa.
