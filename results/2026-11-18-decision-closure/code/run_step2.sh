#!/usr/bin/env bash
# Pre-registered Step 2 GPU orchestrator for 2026-11-18-decision-closure (PROTOCOL.md).
# No `set -e`: every exit code is checked explicitly.
# Every GPU launch passes `drivers/check_launch_dc.py` before any benchmark request is sent.
# Ephemeral bench key (`0600`) is shredded on every exit path.
# The machine's usual serving setup (`<serving-recipe>`) is restored
# on 127.0.0.1:8001 and request-verified on completion and on any error/signal exit (unless
# graceful boundary pause `$R/PAUSE_AFTER_ARM` is present).
#
# Usage:
#   ./run_step2.sh stage2a [--dry-run]   # Turn Check v2 across anchor-best, kdaoff-best, row128-best-partials, fp8c
#   ./run_step2.sh stage2b [--dry-run]   # Graded 4K+127K tasks across kdaoff-best, row128-best-partials, vllm-k4 (r0+r1)
#   ./run_step2.sh all [--dry-run]       # stage2a + stage2b seamlessly, one restore at the end
#   ./run_step2.sh restore [--dry-run]   # stop test engines, shred bench key, restore the machine's usual serving setup on :8001

R="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
D="$R/drivers"
S=<stacks>/cuteafd-v5
VS=<vllm-stack>
K4_RECIPE="<k4-recipe>"
STANDING_RECIPE="<serving-recipe>"

PY=<runs>/2026-10-27-long-context-pilot2/.venv/bin/python
KEY="$R/secrets/bench-api-key"
DUMPS="$R/turncheck_v2/dumps"
CC=cuteafd-coordinator-local-v5
VC=<serving-container>
LOG="$R/logs/step2.log"

export HF_HOME=<hf-home> PYTHONDONTWRITEBYTECODE=1 DC_RUN_ROOT="$R"

CMD="${1:-}"
shift || true
DRY=0
for arg in "$@"; do
  [ "$arg" = "--dry-run" ] && DRY=1
done

if [ -z "$CMD" ]; then
  sed -n '11,15p' "$0"
  exit 64
fi

mkdir -p "$R/logs" "$R/ok" "$R/analysis" "$R/tasks" "$R/turncheck_v2/receipts" "$DUMPS"

log(){ echo "$(date -Is) [step2:$CMD] $*" | tee -a "$LOG"; }

exec 9>"$R/.step2.lock"
if ! flock -n 9; then
  echo "another run_step2.sh holds $R/.step2.lock"
  exit 75
fi

LOGPID=""
GPID=""
HPID=""
RESTORE_ON_EXIT=0
SKIP_RESTORE=0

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

make_key(){
  [ $DRY = 1 ] && { log "DRY: create 0600 bench key"; return 0; }
  ( umask 077; mkdir -p "$(dirname "$KEY")" && head -c 32 /dev/urandom | base64 | tr -d '/+=\n' > "$KEY" )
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
    anchor-best)
      CFG=glm53-flash-exl3-k4-core-k6-bf16core-2rtx
      SETS=(--set GLM5_FLASH_KDA_FP8=off --set GLM5_FLASH_FP8_HEAD=off --set GLM5_FLASH_FP8_PREFILL=off --set FP8_SCALES=best)
      ;;
    kdaoff-best)
      CFG=glm53-flash-exl3-k4-core-k6-bf16core-2rtx
      SETS=(--set GLM5_FLASH_KDA_FP8=off --set FP8_SCALES=best)
      ;;
    row128-best-partials)
      CFG=glm53-flash-exl3-k4-core-k6-bf16core-2rtx
      SETS=(--set GLM5_FLASH_KDA_SPLIT=partials --set FP8_SCALES=best)
      ;;
    fp8c)
      CFG=glm53-flash-exl3-k4-core-k6-hqa-2rtx
      SETS=(--set ATTENTION_MODE=fp8-compact)
      ;;
    *)
      log "unknown CuteAFD arm: $1"
      return 1
      ;;
  esac
  return 0
}

wait_cute_models(){
  local timeout_s="$1" use_key="$2" t=0 h=()
  [ "$use_key" = 1 ] && h=(-H "Authorization: Bearer $(cat "$KEY")")
  until curl -sf --max-time 5 "${h[@]}" http://127.0.0.1:8001/v1/models > /dev/null 2>&1; do
    sleep 5
    t=$((t + 5))
    [ -f "$R/logs/LOWMEM" ] && return 3
    docker ps -q -f "name=^$CC\$" | grep -q . || [ $t -lt 60 ] || return 2
    [ $t -ge "$timeout_s" ] && return 1
  done
  return 0
}

up_cute(){
  local arm="$1" form="$2" tag="$1-$2-$(date +%H%M%S)" extra=() usekey=0 rc=0
  cute_arm_cfg "$arm" || return 1
  if [ "$form" = "turn" ]; then
    usekey=1
    mkdir -p "$DUMPS"
    extra=(--set ENABLE_BENCH=on --set API_KEY_FILE="$KEY" --set PROBE_DUMP_ROOT="$DUMPS")
  elif [ "$form" = "serve" ]; then
    usekey=0
  else
    log "unsupported CuteAFD form: $form"
    return 1
  fi
  if [ $DRY = 1 ]; then
    log "DRY: launch CuteAFD $arm ($form) -> local/$CFG.config ${SETS[*]} ${extra[*]}"
    return 0
  fi
  down_all
  gpu_clear "$tag" || return 1
  [ $usekey = 1 ] && { make_key || return 1; }
  log "starting CuteAFD $arm ($form): $CFG ${SETS[*]} ${extra[*]}"
  (cd "$S" && ./run.sh --config "local/$CFG.config" "${SETS[@]}" "${extra[@]}") > "$R/logs/$tag.start.log" 2>&1
  rc=$?
  [ $rc = 0 ] || { log "launcher exit $rc: see logs/$tag.start.log"; return $rc; }
  docker logs -f "$CC" > "$R/logs/$tag.server.log" 2>&1 9>&- &
  LOGPID=$!
  wait_cute_models 1800 $usekey
  rc=$?
  [ $rc = 0 ] || { log "$arm ($form) not ready (rc $rc): see logs/$tag.server.log"; down_all; return $rc; }
  "$PY" -B "$D/check_launch_dc.py" --arm "$arm" --form "$form" --server-log "$R/logs/$tag.server.log" --out "$R/ok/$tag.launch.json" >> "$LOG" 2>&1
  rc=$?
  [ $rc = 0 ] || { log "check_launch_dc FAILED for $arm ($form): see ok/$tag.launch.json"; down_all; return $rc; }
  log "CuteAFD $arm ($form) verified ready (tag $tag)"
  return 0
}

up_vllm_k4(){
  local run_tag="$1" tag="vllm-k4-$1-$(date +%H%M%S)" rc=0 t=0
  if [ $DRY = 1 ]; then
    log "DRY: launch vLLM K4 ($run_tag) from $K4_RECIPE"
    return 0
  fi
  down_all
  gpu_clear "$tag" || return 1
  log "starting vLLM K4 ($run_tag) via $K4_RECIPE"
  bash -c "source '$K4_RECIPE/env.sh' && cd '$VS' && ./local-start.sh" > "$R/logs/$tag.start.log" 2>&1
  rc=$?
  [ $rc = 0 ] || { log "vLLM K4 start script exit $rc: see logs/$tag.start.log"; return $rc; }
  docker logs -f "$VC" > "$R/logs/$tag.server.log" 2>&1 9>&- &
  LOGPID=$!
  until docker logs "$VC" 2>&1 | grep -q 'container is ready'; do
    sleep 10
    t=$((t + 10))
    [ -f "$R/logs/LOWMEM" ] && { down_all; return 3; }
    docker ps -q -f "name=^$VC\$" | grep -q . || { down_all; return 2; }
    [ $t -ge 3600 ] && { down_all; return 1; }
  done
  "$PY" -B "$D/check_launch_dc.py" --arm vllm-k4 --form serve --server-log "$R/logs/$tag.server.log" --out "$R/ok/$tag.launch.json" >> "$LOG" 2>&1
  rc=$?
  [ $rc = 0 ] || { log "check_launch_dc FAILED for vllm-k4 ($run_tag): see ok/$tag.launch.json"; down_all; return $rc; }
  log "vLLM K4 ($run_tag) verified ready (tag $tag)"
  return 0
}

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

check_pause_boundary(){
  if [ -f "$R/PAUSE_AFTER_ARM" ]; then
    rm -f "$R/PAUSE_AFTER_ARM"
    log "PAUSE_AFTER_ARM detected at clean arm boundary; stopping test engine without restoring the machine's usual serving setup"
    SKIP_RESTORE=1
    down_all
    exit 0
  fi
}

on_exit(){
  local rc=$?
  shred_key
  stop_telemetry
  if [ $RESTORE_ON_EXIT = 1 ] && [ $SKIP_RESTORE = 0 ] && [ $DRY = 0 ]; then
    restore_standing_vllm
  fi
  log "finished with exit $rc"
}
trap on_exit EXIT
trap 'log "signal received; aborting cleanly"; exit 130' INT TERM

stage2a_arm_complete(){
  local rep_file="$R/turncheck_v2/receipts/$1/r0/run_report.json"
  [ -f "$rep_file" ] || return 1
  "$PY" -B -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('complete') is True else 1)" "$rep_file"
}

run_stage2a(){
  local arms=(anchor-best kdaoff-best row128-best-partials fp8c) arm rc=0
  for arm in "${arms[@]}"; do
    if [ $DRY = 0 ] && stage2a_arm_complete "$arm"; then
      log "stage2a $arm already complete (run_report.json complete=true); skipping launch"
      continue
    fi
    up_cute "$arm" turn || return 1
    if [ $DRY = 1 ]; then
      "$PY" -B "$D/run_turncheck_v2.py" --arm "$arm" --run-tag r0 --dump-root "$DUMPS" --api-key-file "$KEY" --dry-run || return 1
    else
      "$PY" -B "$D/run_turncheck_v2.py" --arm "$arm" --run-tag r0 --dump-root "$DUMPS" --api-key-file "$KEY" >> "$R/logs/stage2a-$arm.log" 2>&1
      rc=$?
      log "stage2a $arm exit $rc"
      [ $rc = 0 ] || { down_all; return $rc; }
    fi
    down_all
    check_pause_boundary
  done
  if [ $DRY = 0 ]; then
    nice -n 19 "$PY" -B "$D/analyze_turncheck_v2.py" analyze --run-tag r0 >> "$LOG" 2>&1 || return 1
  fi
  return 0
}

run_stage2b(){
  # Amendment 1 (U1): run both rep 0 and rep 1 on kdaoff-best and row128-best-partials (240 reqs/arm)
  local cute_arms=(kdaoff-best row128-best-partials) arm rep rc=0
  for arm in "${cute_arms[@]}"; do
    up_cute "$arm" serve || return 1
    for rep in 0 1; do
      if [ $DRY = 1 ]; then
        "$PY" -B "$D/run_tasks_dc.py" --arm "$arm" --run-tag m0 --set measured --rep "$rep" --lengths 4k 128k --concurrency 8 --max-tokens 32768 --dry-run || return 1
      else
        "$PY" -B "$D/run_tasks_dc.py" --arm "$arm" --run-tag m0 --set measured --rep "$rep" --lengths 4k 128k --concurrency 8 --max-tokens 32768 >> "$R/logs/stage2b-$arm.log" 2>&1
        rc=$?
        log "stage2b $arm rep $rep exit $rc"
        [ $rc = 0 ] || { down_all; return $rc; }
      fi
    done
    down_all
    check_pause_boundary
  done

  # Two separate container launches of vLLM K4 (r0 rep 0, r1 rep 1) per the local rule on vLLM run-to-run variance
  for rep in 0 1; do
    up_vllm_k4 "r$rep" || return 1
    if [ $DRY = 1 ]; then
      "$PY" -B "$D/run_tasks_dc.py" --arm vllm-k4 --run-tag "r$rep" --set measured --rep "$rep" --lengths 4k 128k --concurrency 8 --max-tokens 32768 --dry-run || return 1
    else
      "$PY" -B "$D/run_tasks_dc.py" --arm vllm-k4 --run-tag "r$rep" --set measured --rep "$rep" --lengths 4k 128k --concurrency 8 --max-tokens 32768 >> "$R/logs/stage2b-vllm-k4-r$rep.log" 2>&1
      rc=$?
      log "stage2b vllm-k4 r$rep exit $rc"
      [ $rc = 0 ] || { down_all; return $rc; }
    fi
    down_all
    check_pause_boundary
  done

  if [ $DRY = 0 ]; then
    nice -n 19 "$PY" -B "$D/analyze_tasks_dc.py" --set measured >> "$LOG" 2>&1 || return 1
  fi
  return 0
}

case "$CMD" in
  stage2a)
    [ $DRY = 0 ] && "$PY" -B -c "import sys; sys.path.insert(0,'$D'); import probelib_dc as P; P.verify_frozen()" || [ $DRY = 1 ] || exit 2
    RESTORE_ON_EXIT=1; start_telemetry; run_stage2a || exit $?
    ;;
  stage2b)
    [ $DRY = 0 ] && "$PY" -B -c "import sys; sys.path.insert(0,'$D'); import probelib_dc as P; P.verify_frozen()" || [ $DRY = 1 ] || exit 2
    RESTORE_ON_EXIT=1; start_telemetry; run_stage2b || exit $?
    ;;
  all)
    [ $DRY = 0 ] && "$PY" -B -c "import sys; sys.path.insert(0,'$D'); import probelib_dc as P; P.verify_frozen()" || [ $DRY = 1 ] || exit 2
    RESTORE_ON_EXIT=1; start_telemetry
    run_stage2a || exit $?
    run_stage2b || exit $?
    ;;
  restore)
    restore_standing_vllm || exit $?
    ;;
  *)
    sed -n '11,15p' "$0"
    exit 64
    ;;
esac
