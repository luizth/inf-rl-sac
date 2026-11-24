#!/usr/bin/env bash
# Aproximação do SAC da Tab. 4 no Humanoid: perfil table3 + modificações cumulativas.
#
#   bash scripts/sac_humanoid.sh <nome> "<sementes>" <workers> [override ...]
#   ex.: bash scripts/sac_humanoid.sh sac_humanoid_m1 "0 1" 2 sac.gamma=0.99
#
# Idempotente: execuções concluídas são puladas e as interrompidas retomam do checkpoint
# (a cada 10k passos). RUNS_ROOT define onde ficam execuções e checkpoints (padrão: runs).
# ENV escolhe o ambiente (padrão: humanoid = Humanoid-v5; humanoid_v4 = Humanoid-v4).
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=$1 SEEDS=$2 WORKERS=$3; shift 3
RUNS_ROOT="${RUNS_ROOT:-runs}" ENV="${ENV:-humanoid}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run saclab ablation --env "$ENV" --name "$NAME" --variants sac --profile table3 \
  --seeds $SEEDS --workers "$WORKERS" --root "$RUNS_ROOT" \
  --set train.checkpoint_every=10000 "$@"
