#!/usr/bin/env bash
# Tab. 4 (Humanoid): SAC e método, 5 sementes, parâmetros da Tab. 3.
#
# Idempotente: execuções concluídas são puladas e as interrompidas retomam do último checkpoint
# (a cada 10k passos de ambiente). Depois de uma queda do container, basta rodar de novo.
#
#   RUNS_ROOT  onde ficam execuções e checkpoints (padrão: runs). Use um disco que sobreviva
#              à queda; os resultados concluídos também vão para o git (SYNC=1).
#   SYNC=1     a cada execução concluída, copia os CSVs para runs/ no repositório, faz commit e push.
set -uo pipefail
cd "$(dirname "$0")/.."

RUNS_ROOT="${RUNS_ROOT:-runs}"
WORKERS="${WORKERS:-4}"
SEEDS="${SEEDS:-0 1 2 3 4}"
SYNC="${SYNC:-0}"
NAME=tab4_humanoid
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_DISABLE_XET=1

sync_results() {
  [ "$SYNC" = 1 ] || return 0
  local changed=0
  for run in "$RUNS_ROOT"/$NAME/*/seed_*; do
    [ -f "$run/done" ] || continue
    local rel=${run#"$RUNS_ROOT"/}
    [ -f "runs/$rel/done" ] && [ "$RUNS_ROOT" != runs ] && continue
    mkdir -p "runs/$rel"
    [ "$RUNS_ROOT" != runs ] && cp "$run"/*.csv "$run"/config.json "$run"/done "runs/$rel/"
    git add -f "runs/$rel"/*.csv "runs/$rel/config.json" "runs/$rel/done" && changed=1
  done
  git add -f "runs/$NAME/experiment.json" 2>/dev/null || true
  if [ "$changed" = 1 ] && ! git diff --cached --quiet; then
    git commit -qm "Tab. 4 Humanoid: execuções concluídas ($(ls -d runs/$NAME/*/seed_*/done | wc -l)/10)" \
      -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01UojkM4gPC3eCELWxnBhtUU"
    for i in 1 2 3 4; do git push -q origin HEAD && break; sleep $((2 ** i)); done
  fi
}

(while sleep 600; do sync_results; done) &
SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null' EXIT

# Ordem semente a semente (método e SAC alternados): resultados parciais cobrem as duas variantes.
uv run saclab ablation --env humanoid --name $NAME --variants full sac --profile table3 \
  --seeds $SEEDS --workers "$WORKERS" --root "$RUNS_ROOT" --set train.checkpoint_every=10000
status=$?
sync_results
exit $status
