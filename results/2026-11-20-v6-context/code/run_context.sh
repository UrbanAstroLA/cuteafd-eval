#!/usr/bin/env bash
# Orchestrator for 2026-11-20-v6-context (PROTOCOL.md): v6 Stage 2 #1, the context-probe comparators re-measured on
# CuteAFD v6.0.0. New arms v6-k6compact and v6-exlr8-k4; v6-bf16core reps 2-3; v6-hqa and v6-bf16core reps 0-1 are the
# 2026-11-19-v6-bridge b0 receipts (read by pointer). Copied from 2026-11-19-v6-bridge/run_bridge.sh; changes are the
# arms, the steps, the scoring list and the analysis script.
# No `set -e`: every exit code is checked explicitly.
#
# Usage:
#   ./run_context.sh probe ARM       # pre-freeze: launch ARM (score form), parse the log, stop, restore; no requests
#   ./run_context.sh run [--dry-run] # PROTOCOL §6 steps 1-5, restore the machine's usual serving setup, CPU scoring, analysis
#   ./run_context.sh score           # CPU scoring + analysis only (no engine)
#   ./run_context.sh restore         # stop CuteAFD, restore the machine's usual serving setup on 127.0.0.1:8001

R="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
D="$R/drivers"
B="$R/bf16ref"
O="$B/scores"
DUMPS="$B/dumps"
S=<stacks>/cuteafd-v6
VS=<vllm-stack>
STANDING_RECIPE="<serving-recipe>"
PREV10=<runs>/2026-11-10-context-probe
K=<run>/stage0/scorers
PLAN_PA=$K/plans/pa.cuteafd-plan.json
TKL=$S/scripts/bench/glmf-teacher-kl.py
DS_CFG=glm5_flash-v2_20261005_bf16root
DS_REV=a7e7d1b4d82329acebe54ca88dc71d47d0d2056d

PY=<runs>/2026-10-27-long-context-pilot2/.venv/bin/python
PYK=<venv>/bin/python
KEY="$R/secrets/bench-api-key"
CC=cuteafd-coordinator-local-v6
VC=<serving-container>
LOG="$R/logs/run.log"
RUN_TAG=c0

export HF_HOME=<hf-home> PYTHONDONTWRITEBYTECODE=1 DC_RUN_ROOT="$R"

CMD="${1:-}"
shift || true
DRY=0
PROBE_ARMS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    *) PROBE_ARMS+=("$arg") ;;
  esac
done
if [ -z "$CMD" ]; then
  sed -n '8,12p' "$0"
  exit 64
fi

mkdir -p "$R/logs" "$R/ok" "$R/analysis" "$R/tasks" "$B/logs" "$B/pa" "$B/pb" "$O/pa" "$O/pb"

log(){ echo "$(date -Is) [context:$CMD] $*" | tee -a "$LOG"; }

exec 9>"$R/.run.lock"
if ! flock -n 9; then
  echo "another run_context.sh holds $R/.run.lock"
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

make_key(){ ( umask 077; mkdir -p "$(dirname "$KEY")" && head -c 32 /dev/urandom | base64 | tr -d '/+=\n' > "$KEY" ); }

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
           grep -v -E 'snapd-desktop-integration|desktop-app|[aA]ntigravity|gnome-shell|Xwayland|xdg-desktop-portal|firefox|nautilus|snap-store')
  if [ -n "$others" ]; then
    log "compute apps still on GPUs, refusing to start $1: $(echo "$others" | tr '\n' ';')"
    return 1
  fi
  log "GPUs clear before $1: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ';')"
  return 0
}

arm_cfg(){
  SETS=()
  NSROOT=
  case "$1" in
    v6-k6compact)
      CFG=glm53-flash-exl3-k4-core-k6-2rtx
      SETS=(--set KV_MAX_TOKENS=2097152)
      ;;
    v6-exlr8-k4)
      # Native EXLR8 experts load only by push from a SparkNest store, so this arm
      # alone reads its snapshot through the one-host store's mount, as context-probe chain.sh did on v5.
      CFG=glm53-flash-exlr8-k4-2rtx
      SETS=(--set KV_MAX_TOKENS=2097152)
      NSROOT=<stacks>/sparknest/mnt
      ;;
    v6-bf16core)
      CFG=glm53-flash-exl3-k4-core-k6-bf16core-2rtx
      ;;
    *)
      log "unknown arm: $1"
      return 1
      ;;
  esac
  return 0
}

wait_models(){ # $1 timeout s, $2 usekey (1/0)
  local t=0 h=()
  [ "$2" = 1 ] && h=(-H "Authorization: Bearer $(cat "$KEY")")
  until curl -sf --max-time 5 "${h[@]}" http://127.0.0.1:8001/v1/models > /dev/null 2>&1; do
    sleep 5
    t=$((t + 5))
    [ -f "$R/logs/LOWMEM" ] && return 3
    docker ps -q -f "name=^$CC\$" | grep -q . || [ $t -lt 60 ] || return 2
    [ $t -ge "$1" ] && return 1
  done
  return 0
}

# $1 arm, $2 form (score|serve), $3 check mode (gate|record). Sets TAG.
up(){
  local arm=$1 form=$2 mode=${3:-gate} extra=() cfg usekey=1 rc
  TAG="$arm-$form-$(date +%H%M%S)"
  arm_cfg "$arm" || return 1
  case $form in
    score) cfg="$CFG-score"; extra=(--set "API_KEY_FILE=$KEY" --set "PROBE_DUMP_ROOT=$DUMPS") ;;
    serve) cfg="$CFG"; usekey=0 ;;
    *) log "unknown form $form"; return 1 ;;
  esac
  if [ $DRY = 1 ]; then
    log "DRY: launch $arm ($form) -> local/$cfg.config ${SETS[*]} ${extra[*]}"
    return 0
  fi
  down_all
  gpu_clear "$TAG" || return 1
  if [ "$usekey" = 1 ]; then
    mkdir -p "$DUMPS"
    make_key || return 1
  fi
  if [ -n "$NSROOT" ]; then
    mountpoint -q "$NSROOT" || { log "store not mounted at $NSROOT (systemctl --user start sparknestd)"; return 1; }
  fi
  log "starting $arm ($form): local/$cfg.config ${SETS[*]} ${extra[*]}${NSROOT:+ (CUTEAFD_NAMESPACE_ROOT=$NSROOT)}"
  (cd "$S" && if [ -n "$NSROOT" ]; then export CUTEAFD_NAMESPACE_ROOT="$NSROOT"; fi; ./run.sh --config "local/$cfg.config" "${SETS[@]}" "${extra[@]}") > "$R/logs/$TAG.start.log" 2>&1 9>&-
  rc=$?
  [ $rc = 0 ] || { log "launcher exit $rc: see logs/$TAG.start.log"; return $rc; }
  docker logs -f "$CC" < /dev/null > "$R/logs/$TAG.server.log" 2>&1 9>&- &
  LOGPID=$!
  wait_models 1800 "$usekey"
  rc=$?
  [ $rc = 0 ] || { log "$arm ($form) not ready (rc $rc): see logs/$TAG.server.log"; return $rc; }
  "$PY" -B "$D/check_launch_v6.py" --arms "$D/arms.json" --arm "$arm" --container "$CC" \
    --server-log "$R/logs/$TAG.server.log" --out "$R/ok/$TAG.launch.json" >> "$LOG" 2>&1
  rc=$?
  if [ "$mode" = gate ] && [ $rc != 0 ]; then
    log "check_launch FAILED for $arm ($form): see ok/$TAG.launch.json"
    return $rc
  fi
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv > "$R/logs/$TAG.vram.csv" 2>&1
  log "$arm ($form) ready, check rc $rc, tag $TAG ($(tr '\n' ';' < "$R/logs/$TAG.vram.csv"))"
  return 0
}

# Gate 3: prefill scoring is streamed (score form) and one real request answers 7 x 6 correctly.
smoke(){ # $1 form
  [ $DRY = 1 ] && { log "DRY: smoke ($1)"; return 0; }
  local h=() m out
  [ "$1" = score ] && h=(-H "Authorization: Bearer $(cat "$KEY")")
  if [ "$1" = score ]; then
    curl -sf --max-time 15 "${h[@]}" http://127.0.0.1:8001/v1/bench/status > "$R/logs/$TAG.bench-status.json" 2>&1
    grep -q '"prefill_scoring": *"streamed"' "$R/logs/$TAG.bench-status.json" ||
      { log "gate 3 FAILED: /v1/bench/status does not report prefill_scoring=streamed (logs/$TAG.bench-status.json)"; return 1; }
  fi
  m=$(curl -sf --max-time 15 "${h[@]}" http://127.0.0.1:8001/v1/models | "$PY" -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])")
  out=$(curl -sf --max-time 300 "${h[@]}" http://127.0.0.1:8001/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 7 times 6? Reply with the number only.\"}],\"max_tokens\":2048,\"seed\":1}" |
    "$PY" -c "import json,sys;d=json.load(sys.stdin);print(d['choices'][0]['message']['content'].strip()[-40:])")
  echo "$out" > "$R/logs/$TAG.smoke.txt"
  case "$out" in
    *42*) log "gate 3 passed ($1): model=$m reply=$(echo "$out" | tr '\n' ' ')" ;;
    *) log "gate 3 FAILED ($1): reply=$(echo "$out" | tr '\n' ' ')"; return 1 ;;
  esac
  return 0
}

glmf_pa(){ # $1 arm
  local arm=$1 out=$B/pa/$1 rc
  [ -f "$R/ok/pa-$arm" ] && { log "pa $arm: already done"; return 0; }
  [ $DRY = 1 ] && { log "DRY: P-A $arm"; return 0; }
  mkdir -p "$out"
  ( export CUTEAFD_API_KEY="$(cat "$KEY")"
    timeout 5400 python3 -B "$TKL" --url http://127.0.0.1:8001 --plan "$PLAN_PA" --dump-root "$DUMPS" --path prefill --out "$out" ) > "$B/logs/pa-$arm.log" 2>&1 9>&-
  rc=$?
  log "pa $arm: exit $rc"
  [ $rc = 0 ] && date -Is > "$R/ok/pa-$arm"
  return $rc
}

pb_cli(){ # $1 arm, $2 tag (r0|r1)
  local arm=$1 tag=$2 leaf=bf16ref-pb-$1-$2 rc
  [ -f "$R/ok/pbcli-$arm-$tag" ] && { log "pbcli $arm $tag: already done"; return 0; }
  [ $DRY = 1 ] && { log "DRY: P-B $arm $tag"; return 0; }
  [ -e "$DUMPS/$leaf" ] && mv "$DUMPS/$leaf" "$DUMPS/$leaf.partial-$(date +%H%M%S)"
  ( export CUTEAFD_API_KEY="$(cat "$KEY")"
    timeout 3600 docker exec -e CUTEAFD_API_KEY "$CC" cuteafd bench fidelity run --url http://127.0.0.1:8001 --tier full \
      --score-path prefill --arm "$arm-$tag" --dataset-config "$DS_CFG" --dataset-revision "$DS_REV" \
      --dump-dir "$DUMPS/$leaf" --out "$DUMPS/$leaf.json" ) > "$B/logs/pbcli-$arm-$tag.log" 2>&1 9>&-
  rc=$?
  log "pbcli $arm $tag: exit $rc ($(tail -1 "$B/logs/pbcli-$arm-$tag.log" | cut -c1-120))"
  [ $rc = 0 ] && cp "$DUMPS/$leaf.json" "$B/pb/cli-$arm-$tag.json" && date -Is > "$R/ok/pbcli-$arm-$tag"
  return $rc
}

tasks(){ # $1 arm, $2.. reps
  local arm=$1 rep rc
  shift
  for rep in "$@"; do
    if [ $DRY = 1 ]; then
      "$PY" -B "$D/run_tasks_dc.py" --arm "$arm" --run-tag "$RUN_TAG" --set measured --rep "$rep" --lengths 4k 128k --concurrency 8 --max-tokens 32768 --dry-run || return 1
      continue
    fi
    log "first request for $arm rep $rep follows (driver start)"
    "$PY" -B "$D/run_tasks_dc.py" --arm "$arm" --run-tag "$RUN_TAG" --set measured --rep "$rep" --lengths 4k 128k --concurrency 8 --max-tokens 32768 >> "$R/logs/tasks-$arm.log" 2>&1
    rc=$?
    log "tasks $arm rep $rep exit $rc"
    [ $rc = 0 ] || return $rc
  done
  return 0
}

# Copied verbatim from head-prefill-ablation run_ablation.sh (itself from decision-closure run_step2.sh).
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

# CPU only. Scores every capture, validates P-B against the engine's own CLI records, writes the pairs the
# analysis reads (B - A), then runs the frozen analysis.
score_all(){
  local n="nice -n 19 ionice -c3 taskset -c 0-7" arm tag rc pa_args=()
  for arm in v6-k6compact v6-exlr8-k4; do
    [ -f "$R/ok/pa-$arm" ] && pa_args+=(--arm "$arm=$B/pa/$arm")
  done
  if [ ${#pa_args[@]} -gt 0 ] && [ ! -f "$R/ok/pascored" ]; then
    $n "$PYK" -B "$K/score_pa.py" score "${pa_args[@]}" --out "$O/pa" --jobs 4 > "$B/logs/score-pa.log" 2>&1 9>&-
    rc=$?; log "score_pa: exit $rc"
    [ $rc = 0 ] && date -Is > "$R/ok/pascored"
  fi
  for arm in v6-k6compact v6-exlr8-k4; do
    for tag in r0 r1; do
      [ -f "$R/ok/pbcli-$arm-$tag" ] || continue
      [ -f "$R/ok/pbscored-$arm-$tag" ] && continue
      $n "$PYK" -B "$K/score_pb.py" score --engine "$DUMPS/bf16ref-pb-$arm-$tag" --layout cuteafd-dump --cli-order full \
        --arm "$arm-$tag" --out "$O/pb" --jobs 4 > "$B/logs/score-pb-$arm-$tag.log" 2>&1 9>&-
      rc=$?; log "score_pb $arm $tag: exit $rc"
      [ $rc = 0 ] || continue
      $n "$PYK" -B "$K/validate_pb.py" records --cli "$B/pb/cli-$arm-$tag.json" --port "$O/pb/pb-$arm-$tag.records.json" \
        --mode same-dump --out "$O/pb/validate-$arm-$tag.json" > "$B/logs/validate-pb-$arm-$tag.log" 2>&1 9>&-
      rc=$?; log "validate_pb $arm $tag: exit $rc"
      [ $rc = 0 ] && date -Is > "$R/ok/pbscored-$arm-$tag"
    done
  done
  pair(){ # $1 kind (pa|pb), $2 A rows, $3 B rows, $4 out name
    [ -f "$2" ] && [ -f "$3" ] || { log "pair $4: input missing, skipped"; return 0; }
    $n "$PYK" -B "$K/score_$1.py" pair --a "$2" --b "$3" --out "$O/$1/$4.json" > /dev/null 2>&1
    log "pair $4: exit $?"
  }
  local V=<runs>/2026-11-19-v6-bridge/bf16ref/scores
  pair pb "$PREV10/bf16ref/scores/pb/pb-compact-r0.rows.npz" "$O/pb/pb-v6-k6compact-r0.rows.npz" pb-pair-v5compact-vs-v6k6compact
  pair pb "$PREV10/bf16ref/scores/pb/pb-exlr8-k4-r0.rows.npz" "$O/pb/pb-v6-exlr8-k4-r0.rows.npz" pb-pair-v5exlr8-vs-v6exlr8
  pair pb "$V/pb/pb-v6-bf16core-r0.rows.npz" "$O/pb/pb-v6-k6compact-r0.rows.npz" pb-pair-v6bf16core-vs-v6k6compact
  pair pb "$V/pb/pb-v6-bf16core-r0.rows.npz" "$O/pb/pb-v6-exlr8-k4-r0.rows.npz" pb-pair-v6bf16core-vs-v6exlr8
  pair pb "$V/pb/pb-v6-hqa-r0.rows.npz" "$O/pb/pb-v6-k6compact-r0.rows.npz" pb-pair-v6hqa-vs-v6k6compact
  pair pa "$PREV10/bf16ref/scores/pa/pa-compact.rows.npz" "$O/pa/pa-v6-k6compact.rows.npz" pa-pair-v5compact-vs-v6k6compact
  pair pa "$PREV10/bf16ref/scores/pa/pa-exlr8-k4.rows.npz" "$O/pa/pa-v6-exlr8-k4.rows.npz" pa-pair-v5exlr8-vs-v6exlr8
  pair pa "$V/pa/pa-v6-bf16core.rows.npz" "$O/pa/pa-v6-k6compact.rows.npz" pa-pair-v6bf16core-vs-v6k6compact
  pair pa "$V/pa/pa-v6-bf16core.rows.npz" "$O/pa/pa-v6-exlr8-k4.rows.npz" pa-pair-v6bf16core-vs-v6exlr8
  pair pa "$V/pa/pa-v6-hqa.rows.npz" "$O/pa/pa-v6-k6compact.rows.npz" pa-pair-v6hqa-vs-v6k6compact
  nice -n 19 "$PY" -B "$D/analyze_context.py" >> "$LOG" 2>&1 || log "analyze_context.py exit $? (re-run by hand)"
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

preflight(){
  local free
  [ $DRY = 1 ] && return 0
  "$PY" -B -c "import sys; sys.path.insert(0,'$D'); import probelib_dc as P; P.verify_frozen()" || return 2
  free=$(df --output=avail -BG <data> | tail -1 | tr -dc '0-9')
  [ "$free" -ge 250 ] || { log "only ${free}G free on <data>, 250G needed for dumps"; return 1; }
  return 0
}

# PROTOCOL §6. Each step leaves an ok/ marker, so a re-run resumes after the last completed step.
run_steps(){
  local step
  step(){ [ -f "$R/ok/step-$1" ]; }
  done_step(){ [ $DRY = 1 ] || date -Is > "$R/ok/step-$1"; log "step $1 done"; }

  if ! step 1; then
    up v6-k6compact score && smoke score && glmf_pa v6-k6compact && pb_cli v6-k6compact r0 || return 1
    done_step 1
  fi
  if ! step 2; then
    up v6-k6compact serve && smoke serve && tasks v6-k6compact 0 1 2 3 || return 1
    done_step 2
  fi
  if ! step 3; then
    up v6-exlr8-k4 score && smoke score && glmf_pa v6-exlr8-k4 && pb_cli v6-exlr8-k4 r0 || return 1
    done_step 3
  fi
  if ! step 4; then
    up v6-exlr8-k4 serve && smoke serve && tasks v6-exlr8-k4 0 1 2 3 || return 1
    done_step 4
  fi
  if ! step 5; then
    up v6-bf16core serve && smoke serve && tasks v6-bf16core 2 3 || return 1
    done_step 5
  fi
  return 0
}

case "$CMD" in
  probe)
    [ -f "$R/FROZEN.json" ] && { log "probe is pre-freeze only"; exit 2; }
    [ ${#PROBE_ARMS[@]} -gt 0 ] || { log "probe needs at least one arm"; exit 64; }
    RESTORE_ON_EXIT=1
    start_telemetry
    stop_vllm
    prc=0
    for parm in "${PROBE_ARMS[@]}"; do
      up "$parm" score record
      rc=$?
      if [ $rc = 0 ]; then
        curl -sf --max-time 15 -H "Authorization: Bearer $(cat "$KEY")" http://127.0.0.1:8001/v1/bench/status > "$R/logs/$TAG.bench-status.json" 2>&1
        log "probe $parm: bench status exit $? ($(tr -d '\n' < "$R/logs/$TAG.bench-status.json" | cut -c1-160))"
      fi
      log "probe $parm: up rc $rc; parsed launch info in ok/${TAG:-none}.launch.json"
      [ $rc = 0 ] || prc=$rc
      stop_cute
      shred_key
    done
    rc=$prc
    exit $rc
    ;;
  run)
    preflight || exit $?
    RESTORE_ON_EXIT=1
    start_telemetry
    run_steps
    rc=$?
    down_all
    restore_standing_vllm && verify_restore_again
    RESTORE_ON_EXIT=0
    [ $DRY = 0 ] && score_all
    exit $rc
    ;;
  score)
    score_all
    ;;
  restore)
    restore_standing_vllm || exit $?
    verify_restore_again
    ;;
  *)
    sed -n '8,12p' "$0"
    exit 64
    ;;
esac
