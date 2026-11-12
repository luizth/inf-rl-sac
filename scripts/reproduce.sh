#!/usr/bin/env bash
# Reproduz os experimentos de docs/architecture/05-experimentos.md.
# Execuções concluídas são puladas: o script pode ser interrompido e retomado.
set -euo pipefail
cd "$(dirname "$0")/.."

WORKERS="${WORKERS:-4}"
SEEDS="${SEEDS:-0 1 2}"

# Datasets offline (π_o) são compartilhados por todas as variantes e sementes.
uv run saclab collect --env pendulum
uv run saclab collect --env mountaincar
uv run saclab collect --env lunarlander

# E0: SAC nativo vs bibliotecas de referência (mesmos hiperparâmetros, perfil "validation").
uv run saclab ablation --env pendulum --name e0_pendulum --variants sac --profile validation --seeds $SEEDS --workers "$WORKERS"
uv run saclab baseline --env pendulum --name e0_pendulum --lib sb3 --seeds $SEEDS
uv run saclab baseline --env pendulum --name e0_pendulum --lib torchrl --seeds $SEEDS

# E3: ablação aditiva barata (SAC + um componente).
uv run saclab ablation --env pendulum --name e3_pendulum_additive --seeds $SEEDS --workers "$WORKERS" \
  --variants sac sac+layer_norm sac+resets sac+resets+reset_offline_steps sac+offline_data+layer_norm full

# E2: exploração com recompensa esparsa.
uv run saclab ablation --env mountaincar --name e2_mountaincar --seeds $SEEDS --workers "$WORKERS" \
  --variants sac sac+offline_data+layer_norm full

# E1: ablação do paper (Fig. 3) no ambiente principal.
# Salva agente e buffer finais: o E4 parte da execução principal do método completo.
uv run saclab ablation --env lunarlander --name e1_lunarlander --variants paper --seeds $SEEDS --workers "$WORKERS" \
  --set train.save_artifacts=true

# E4: fine-tuning (RaE) no cenário gale, fora do currículo: simétrico vs buffer compartilhado.
# 100k passos (o orçamento do treino principal): redes novas precisam disso para superar o agente base (ADR-18).
uv run saclab finetune runs/e1_lunarlander/full/seed_0 --scenario gale --seeds $SEEDS --steps 100000 --workers "$WORKERS"

for exp in runs/e0_pendulum runs/e3_pendulum_additive runs/e2_mountaincar runs/e1_lunarlander runs/e4_finetune; do
  uv run saclab plot "$exp"
done
