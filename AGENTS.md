# AGENTS.md

## Perfil de hiperparâmetros

Ao executar experimentos com SAC ou SAC+full (`--variants sac full`), use o perfil canônico `--profile table3`, derivado da Tab. 3 do paper. Num benchmark novo, crie a entrada no registro (`src/saclab/envs/registry.py`) com os parâmetros fixos do perfil: 25k ações aleatórias, reset a cada 100k passos de gradiente, 6.400 passos offline e o dataset *medium* inteiro (D4RL quando existe, Minari quando não). Qualquer desvio deve ser declarado. Definição completa em [`docs/perfis-canonicos.md`](docs/perfis-canonicos.md) (ADR-20).
