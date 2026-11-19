#!/usr/bin/env bash
# Orchestrator for 2026-11-19-phase3-replication (PROTOCOL.md).
# Adapted from <runs>/2026-11-18-decision-closure/run_step2.sh: same launch flags, same gates, same restore.
# No `set -e`: every exit code is checked explicitly.
# Every GPU launch passes `drivers/check_launch_dc.py` before any benchmark request is sent.
# The machine's usual serving setup (`<serving-recipe>`) is restored on
# 127.0.0.1:8001 and request-verified on completion and on any error/signal exit.
#
# Usage:
#   ./run_replication.sh run [--dry-run]      # kdaoff-best (rep 2, 3) -> row128-best-partials (rep 2, 3) -> restore
#   ./run_replication.sh restore [--dry-run]  # stop test engines, restore the machine's usual serving setup on :8001

R="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
D="$R/drivers"
S=<stacks>/cuteafd-v5
VS=<vllm-stack>
STANDING_RECIPE="<serving-recipe>"

PY=<runs>/2026-10-27-long-context-pilot2/.venv/bin/python
KEY="$R/secrets/bench-api-key"
CC=cuteafd-coordinator-local-v5
VC=<serving-container>
LOG="$R/logs/run.log"
RUN_TAG=m1
REPS=(2 3)

export HF_HOME=<hf-home> PYTHONDONTWRITEBYTECODE=1 DC_RUN_ROOT="$R"

CMD="${1:-}"
shift || true
DRY=0
for arg in "$@"; do
  [ "$arg" = "--dry-run" ] && DRY=1
done

if [ -z "$CMD" ]; then
  sed -n '9,11p' "$0"
  exit 64
fi

mkdir -p "$R/logs" "$R/ok" "$R/analysis" "$R/tasks"

log(){ echo "$(date -Is) [repl:$CMD] $*" | tee -a "$LOG"; }

exec 9>"$R/.run.lock"
if ! flock -n 9; then
  echo "another run_replication.sh holds $R/.run.lock"
  exit 75
fi

LOGPID=""
GPID=""
HPID=""
RESTORE_ON_EXIT=0

unfollow_log(){
  [ -n "$LOGPID" ] && kill "$LOGPID" 2>/dev/null
  LOGPID=""
}

start_telemetry(){
  [ $DRY = 1 ] && return 0
  if [ -z "$GPID" ]; then
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw,temperature.gpu \
      --format=csv -l 15 >> "$R/logs/gpu-telemetry.csv" 2>&1 9>&- &
    GPID=$!
  fi
  if [ -z "$HPID" ]; then
    ( while :; do
        avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
        swapf=$(awk '/SwapFree/{print int($2/1048576)}' /proc/meminfo)
        echo "$(date -Is) MemAvailable_GiB=$avail SwapFree_GiB=$swapf load=$(cut -d' ' -f1-3 /proc/loadavg)"
        [ "$avail" -lt 10 ] && touch "$R/logs/LOWMEM"
        sleep 15
      done ) >> "$R/logs/host-telemetry.log" 2>&1 9>&- &
    HPID=$!
  fi
}

stop_telemetry(){
  [ -n "$GPID" ] && kill "$GPID" 2>/dev/null; GPID=""
  [ -n "$HPID" ] && kill "$HPID" 2>/dev/null; HPID=""
}

shred_key(){
  if [ -f "$KEY" ]; then
    shred -u "$KEY" 2>/dev/null || rm -f "$KEY"
    log "bench key shredded"
  fi
  return 0
}

stop_cute(){
  [ $DRY = 1 ] && { log "DRY: stop CuteAFD ($CC)"; return 0; }
  unfollow_log
  if docker ps -q -f "name=^$CC\$" | grep -q .; then
    (cd "$S" && ./stop.sh --config local/glm53-flash-exl3-k4-core-k6-hqa-2rtx.config) >> "$LOG" 2>&1
    docker ps -q -f "name=^$CC\$" | grep -q . && docker stop -t 60 "$CC" >> "$LOG" 2>&1
  fi
  docker ps -aq -f "name=^$CC\$" -f status=exited | grep -q . && docker rm "$CC" >> "$LOG" 2>&1
  return 0
}

stop_vllm(){
  [ $DRY = 1 ] && { log "DRY: stop vLLM ($VC)"; return 0; }
  unfollow_log
  if docker ps -q -f "name=^$VC\$" | grep -q .; then
    (cd "$VS" && ./stop.sh) >> "$LOG" 2>&1
    sleep 5
  fi
  docker ps -aq -f "name=^$VC\$" -f status=exited | grep -q . && docker rm "$VC" >> "$LOG" 2>&1
  return 0
}

down_all(){
  stop_cute
  stop_vllm
  shred_key
  return 0
}

gpu_clear(){
  [ $DRY = 1 ] && { log "DRY: gpu_clear check before $1"; return 0; }
  nvidia-smi > "$R/logs/nvidia-smi-before-$1.txt" 2>&1
  local others
  others=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | grep . |
           grep -v -E '<desktop-apps>')
  if [ -n "$others" ]; then
    log "compute apps still on GPUs, refusing to start $1: $(echo "$others" | tr '\n' ';')"
    return 1
  fi
  log "GPUs clear before $1: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ';')"
  return 0
}

cute_arm_cfg(){
  SETS=()
  CFG=""
  case "$1" in
    kdaoff-best)
      CFG=glm53-flash-exl3-k4-core-k6-bf16core-2rtx
      SETS=(--set GLM5_FLASH_KDA_FP8=off --set FP8_SCALES=best)
      ;;
    row128-best-partials)
      CFG=glm53-flash-exl3-k4-core-k6-bf16core-2rtx
      SETS=(--set GLM5_FLASH_KDA_SPLIT=partials --set FP8_SCALES=best)
      ;;
    *)
      log "unknown CuteAFD arm: $1"
      return 1
      ;;
  esac
  return 0
}

wait_cute_models(){
  local timeout_s="$1" t=0
  until curl -sf --max-time 5 http://127.0.0.1:8001/v1/models > /dev/null 2>&1; do
    sleep 5
    t=$((t + 5))
    [ -f "$R/logs/LOWMEM" ] && return 3
    docker ps -q -f "name=^$CC\$" | grep -q . || [ $t -lt 60 ] || return 2
    [ $t -ge "$timeout_s" ] && return 1
  done
  return 0
}

up_cute(){
  local arm="$1" tag="$1-serve-$(date +%H%M%S)" rc=0
  cute_arm_cfg "$arm" || return 1
  if [ $DRY = 1 ]; then
    log "DRY: launch CuteAFD $arm (serve) -> local/$CFG.config ${SETS[*]}"
    return 0
  fi
  down_all
  gpu_clear "$tag" || return 1
  log "starting CuteAFD $arm (serve): $CFG ${SETS[*]}"
  (cd "$S" && ./run.sh --config "local/$CFG.config" "${SETS[@]}") > "$R/logs/$tag.start.log" 2>&1
  rc=$?
  [ $rc = 0 ] || { log "launcher exit $rc: see logs/$tag.start.log"; return $rc; }
  docker logs -f "$CC" > "$R/logs/$tag.server.log" 2>&1 9>&- &
  LOGPID=$!
  wait_cute_models 1800
  rc=$?
  [ $rc = 0 ] || { log "$arm (serve) not ready (rc $rc): see logs/$tag.server.log"; down_all; return $rc; }
  "$PY" -B "$D/check_launch_dc.py" --arm "$arm" --form serve --server-log "$R/logs/$tag.server.log" --out "$R/ok/$tag.launch.json" >> "$LOG" 2>&1
  rc=$?
  [ $rc = 0 ] || { log "check_launch_dc FAILED for $arm (serve): see ok/$tag.launch.json"; down_all; return $rc; }
  log "CuteAFD $arm (serve) verified ready (tag $tag)"
  return 0
}

# Copied verbatim from <runs>/2026-11-18-decision-closure/run_step2.sh (only $LOG/$R differ by variable).
restore_standing_vllm(){
  down_all
  if [ $DRY = 1 ]; then
    log "DRY: restore the machine's usual serving setup ($STANDING_RECIPE) on 127.0.0.1:8001"
    return 0
  fi
  log "restoring the machine's usual serving setup ($STANDING_RECIPE)"
  local rlog="$R/logs/restore-$(date +%H%M%S).log" t=0
  bash -c "source '$STANDING_RECIPE/env.sh' && cd '$VS' && ./local-start.sh" > "$rlog" 2>&1
  local rc=$?
  [ $rc = 0 ] || { log "the machine's usual serving setup start exit $rc: see $rlog"; return $rc; }
  until docker logs "$VC" 2>&1 | grep -q 'container is ready'; do
    sleep 10
    t=$((t + 10))
    [ $t -ge 3600 ] && { log "the machine's usual serving setup NOT ready after 1h"; return 1; }
  done
  local m out
  m=$(curl -s --max-time 10 http://127.0.0.1:8001/v1/models | "$PY" -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])")
  out=$(curl -s --max-time 120 http://127.0.0.1:8001/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: ready\"}],\"max_tokens\":32}" |
    "$PY" -c "import json,sys;print(repr(json.load(sys.stdin)['choices'][0]['message']['content'])[:80])")
  log "the machine's usual serving setup restored on :8001: model=$m reply=$out"
  return 0
}

# Second, independent post-restore check (this study's addition; a different prompt, usage echoed).
verify_restore_again(){
  [ $DRY = 1 ] && return 0
  local m out
  m=$(curl -s --max-time 10 http://127.0.0.1:8001/v1/models | "$PY" -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null)
  [ -n "$m" ] || { log "post-restore check: /v1/models unavailable"; return 1; }
  out=$(curl -s --max-time 120 http://127.0.0.1:8001/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 7 times 6? Reply with the number only.\"}],\"max_tokens\":16}" |
    "$PY" -c "import json,sys;d=json.load(sys.stdin);print(repr(d['choices'][0]['message']['content'])[:60], d.get('usage'))" 2>&1)
  log "post-restore check 2: model=$m reply=$out"
  return 0
}

on_exit(){
  local rc=$?
  shred_key
  stop_telemetry
  if [ $RESTORE_ON_EXIT = 1 ] && [ $DRY = 0 ]; then
    restore_standing_vllm
    rrc=$?
    [ $rrc = 0 ] && verify_restore_again || log "RESTORE FAILED rc=$rrc (decision needed)"
  fi
  log "finished with exit $rc"
}
trap on_exit EXIT
trap 'log "signal received; aborting cleanly"; exit 130' INT TERM

run_reps(){
  local cute_arms=(kdaoff-best row128-best-partials) arm rep rc=0
  for arm in "${cute_arms[@]}"; do
    up_cute "$arm" || return 1
    for rep in "${REPS[@]}"; do
      if [ $DRY = 1 ]; then
        "$PY" -B "$D/run_tasks_dc.py" --arm "$arm" --run-tag "$RUN_TAG" --set measured --rep "$rep" --lengths 4k 128k --concurrency 8 --max-tokens 32768 --dry-run || return 1
      else
        log "first request for $arm rep $rep follows (driver start)"
        "$PY" -B "$D/run_tasks_dc.py" --arm "$arm" --run-tag "$RUN_TAG" --set measured --rep "$rep" --lengths 4k 128k --concurrency 8 --max-tokens 32768 >> "$R/logs/tasks-$arm.log" 2>&1
        rc=$?
        log "tasks $arm rep $rep exit $rc"
        [ $rc = 0 ] || { down_all; return $rc; }
      fi
    done
    down_all
  done
  if [ $DRY = 0 ]; then
    nice -n 19 "$PY" -B "$D/analyze_replication.py" >> "$LOG" 2>&1 || log "analyze_replication.py exit $? (re-run by hand)"
  fi
  return 0
}

case "$CMD" in
  run)
    if [ $DRY = 0 ]; then
      "$PY" -B -c "import sys; sys.path.insert(0,'$D'); import probelib_dc as P; P.verify_frozen()" || exit 2
    fi
    RESTORE_ON_EXIT=1; start_telemetry
    run_reps || exit $?
    ;;
  restore)
    restore_standing_vllm || exit $?
    verify_restore_again
    ;;
  *)
    sed -n '9,11p' "$0"
    exit 64
    ;;
esac
