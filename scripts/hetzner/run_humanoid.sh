#!/usr/bin/env bash
# Tab. 4, linha Humanoid, no servidor Hetzner (docs/handoff/humanoid-hetzner.md, seção 5).
#
# Roda SAC e depois o método completo (5 sementes cada) e publica os resultados no branch
# $PUSH_BRANCH a cada $SYNC_EVERY segundos e ao terminar. Execuções concluídas (`done`) são
# puladas: depois de uma queda ou reboot, basta rodar de novo.
#
#   herdr --session humanoid                    # sessão persistente; dentro dela:
#   bash scripts/hetzner/run_humanoid.sh        # sair sem parar: Ctrl+B Q; voltar: herdr session attach humanoid
#   TOTAL_STEPS=3000 PUSH_BRANCH=hetzner/smoke bash scripts/hetzner/run_humanoid.sh   # teste curto
#
# Variáveis: SEEDS, VARIANTS, WORKERS, TOTAL_STEPS, PUSH_BRANCH, CODE_BRANCH, SYNC_EVERY.
#
# O corpo fica dentro de `main`: o bash lê a função inteira antes de executar, então trocar de
# branch ou dar `git pull` com o script rodando não altera o que já está em execução.
set -euo pipefail

SEEDS="${SEEDS:-0 1 2 3 4}"
VARIANTS="${VARIANTS:-sac full}" # em fases: os baselines do SAC saem primeiro
WORKERS="${WORKERS:-2}"          # um processo por vCPU
TOTAL_STEPS="${TOTAL_STEPS:-}"   # vazio = 100k do protocolo; menor = teste, em outro --name
PUSH_BRANCH="${PUSH_BRANCH:-hetzner/humanoid}"
CODE_BRANCH="${CODE_BRANCH:-claude/mujoco-table4}" # base de um branch de resultados novo
SYNC_EVERY="${SYNC_EVERY:-1800}" # segundos

# PYTHONUNBUFFERED: o progresso do runner aparece no log na hora, não só ao fim de cada fase.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
# Mensagens do sync vão para um arquivo não versionado: escrever no log de treino depois do
# commit deixaria o working tree sempre modificado (e impediria trocar de branch).
sync_log() { echo "[$(date '+%F %T')] $*" | tee -a "$SYNC_LOG"; }

# Commit de runs/ e do log no branch local e push para $PUSH_BRANCH. Nunca derruba o treino:
# se o push falhar, o commit fica local e vai junto no próximo ciclo.
sync_results() {
  git add -f "runs/$NAME" "$LOG" 2>/dev/null || true
  if ! git diff --cached --quiet; then
    local n
    n=$(find "runs/$NAME" -name 'done' 2>/dev/null | wc -l | tr -d ' ')
    git commit -q -m "humanoid: $n execuções concluídas" || true
  fi
  if git push -q origin "HEAD:refs/heads/$PUSH_BRANCH" 2>>"$SYNC_LOG"; then
    sync_log "sync: push para $PUSH_BRANCH ok"
  else
    sync_log "sync: push falhou; tenta de novo no próximo ciclo"
  fi
}

# O `sleep` roda em segundo plano e o laço espera com `wait`, que o TERM interrompe na hora:
# assim nenhum `sleep` órfão fica segurando o terminal ou o pipe do `tee`. Se o TERM chegar
# durante um sync, o bash só trata o sinal quando o git terminar, sem corromper o índice.
sync_loop() {
  local sleep_pid=
  trap 'kill "$sleep_pid" 2>/dev/null; exit 0' TERM INT
  while :; do
    sleep "$SYNC_EVERY" >/dev/null 2>&1 &
    sleep_pid=$!
    wait "$sleep_pid" || true
    sync_results || true
  done
}

# Trabalha num branch local com o nome de $PUSH_BRANCH, que só recebe commits de resultados.
# Um branch novo parte do código em origin/$CODE_BRANCH, nunca do HEAD atual: assim o
# hetzner/humanoid não herda os resultados do teste curto. Se o branch remoto já existe (outra
# máquina, clone novo), incorpora o histórico dele para que o push seja sempre fast-forward.
checkout_results_branch() {
  # Sem rede, segue com as refs locais: o treino não depende do GitHub.
  git fetch -q origin "+refs/heads/$CODE_BRANCH:refs/remotes/origin/$CODE_BRANCH" 2>/dev/null ||
    echo "aviso: fetch de $CODE_BRANCH falhou; usando a ref local" >&2
  git fetch -q origin "+refs/heads/$PUSH_BRANCH:refs/remotes/origin/$PUSH_BRANCH" 2>/dev/null || true
  if git show-ref --verify --quiet "refs/heads/$PUSH_BRANCH"; then
    git checkout -q "$PUSH_BRANCH"
  else
    git checkout -q -b "$PUSH_BRANCH" "origin/$CODE_BRANCH"
  fi
  if git rev-parse -q --verify "refs/remotes/origin/$PUSH_BRANCH" >/dev/null; then
    git merge -q --no-edit "origin/$PUSH_BRANCH"
  fi
  git config user.email >/dev/null || git config user.email "hetzner@inf-rl-sac"
  git config user.name >/dev/null || git config user.name "hetzner"
}

main() {
  cd "$(dirname "$0")/../.."

  NAME=tab4_humanoid
  LOG=logs/humanoid.log
  local overrides=()
  if [[ -n "$TOTAL_STEPS" ]]; then
    # Teste curto: mesmas proporções do protocolo (aquecimento = 1/4), avaliações mais baratas.
    NAME="tab4_humanoid_smoke${TOTAL_STEPS}"
    LOG="logs/humanoid_smoke${TOTAL_STEPS}.log"
    overrides=(--set "train.total_steps=$TOTAL_STEPS" "train.warmup_steps=$((TOTAL_STEPS / 4))"
      "train.eval_every=$((TOTAL_STEPS / 4))" "train.eval_episodes=2")
  fi
  SYNC_LOG="${LOG%.log}.sync.log"

  checkout_results_branch
  mkdir -p logs # depois do checkout, que pode remover a pasta ao trocar de branch
  log "início: $NAME variantes=[$VARIANTS] sementes=[$SEEDS] workers=$WORKERS branch=$PUSH_BRANCH ($(git rev-parse --short HEAD))"

  # Converte o dataset antes dos workers, para que eles nunca disputem a conversão.
  uv run saclab collect --env humanoid 2>&1 | tee -a "$LOG"

  sync_loop &
  SYNC_PID=$!
  trap 'kill "$SYNC_PID" 2>/dev/null || true; wait "$SYNC_PID" 2>/dev/null || true; sync_results' EXIT
  # Ctrl+C ou kill encerram o script. Sem isto, o Python trata o KeyboardInterrupt, sai com
  # código 1, e o bash seguiria para a próxima fase como se fosse só uma falha.
  trap 'log "interrompido"; exit 130' INT
  trap 'log "interrompido"; exit 143' TERM

  local status=0 v
  for v in $VARIANTS; do
    log "fase: $v"
    # shellcheck disable=SC2086  # SEEDS é uma lista separada por espaços
    if ! uv run saclab ablation --env humanoid --name "$NAME" --variants "$v" --profile table3 \
      --seeds $SEEDS --workers "$WORKERS" "${overrides[@]}" 2>&1 | tee -a "$LOG"; then
      # Uma falha não impede a próxima fase; rodar o script de novo repete só o que faltou.
      log "fase $v terminou com falhas"
      status=1
    fi
  done
  log "fim: $(find "runs/$NAME" -name 'done' | wc -l | tr -d ' ') execuções concluídas (status=$status)"
  return "$status"
}

main "$@"
exit
