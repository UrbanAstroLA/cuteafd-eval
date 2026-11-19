#!/usr/bin/env bash
# Pre-registered two-stage Row128 attribution, Block T speed, and functional code correctness study
# (`2026-11-16-row128-code-speed`, Amendment 1 pre-Stage-2).
# No `set -e`: exit codes are checked explicitly. Temporary full-vocab dumps are scored, validated,
# paired, and deleted after every Stage 1A arm. Every GPU launch passes `drivers/check_launch_v5.py`
# before any benchmark request is sent. The machine's usual serving setup
# is restored at final completion and on every error/signal abort path (unless graceful boundary pause
# `$R/PAUSE_AFTER_ARM` is requested).
#
#   run_stage.sh stage1a   # row128-partials, row128-best, bf16kda-best, anchor-best + exploratory kdaoff-best KL
#   run_stage.sh stage1b   # core-fp8, row128-partials, fp8c, bf16kda-best, anchor-best Block T + gate
#   run_stage.sh stage1    # stage1a + stage1b + restore standing vLLM
#   run_stage.sh stage2    # 5-arm code suite (core-fp8 + ctrl, row128-best, kdaoff-best, fp8c, <winner>) + restore
#   run_stage.sh all       # stage1a + stage1b + stage2 seamlessly + restore standing vLLM
#   run_stage.sh amend2    # Amendment 2: row128-best-partials score + row128-best-ctrl gate + row128-best-partials code + restore
#   run_stage.sh restore   # stop CuteAFD and restore standing vLLM (127.0.0.1:8001)

R=<runs>/2026-11-16-row128-code-speed
D=$R/drivers
B=$R/bf16ref
O=$B/scores
DUMPS=$B/dumps
PREV10=<runs>/2026-11-10-context-probe
PREV15=<runs>/2026-11-15-fp8-core-contrasts
CT=<ct-run>
S=<stacks>/cuteafd-v5
K=<run>/stage0/scorers
PLAN_PA=$K/plans/pa.cuteafd-plan.json
TKL=$S/scripts/bench/glmf-teacher-kl.py
DS_CFG=glm5_flash-v2_20261005_bf16root
DS_REV=a7e7d1b4d82329acebe54ca88dc71d47d0d2056d

PY=<runs>/2026-10-27-long-context-pilot2/.venv/bin/python
PYK=<venv>/bin/python
KEY=$R/secrets/bench-api-key
CC=cuteafd-coordinator-local-v5
VC=glm53-flash-exl3-b12x-vllm
VS=<vllm-stack>
VRECIPE="<serving-recipe>"
LOG=$R/logs/chain.log

export HF_HOME=<hf-home> PYTHONDONTWRITEBYTECODE=1
mkdir -p "$R/logs" "$R/ok" "$R/t" "$R/l" "$R/analysis" "$B/logs" "$B/ok" "$B/pa" "$B/pb" "$DUMPS" "$O/pa" "$O/pb"

log(){ echo "$(date -Is) $*" | tee -a "$LOG"; }

LOGPID=""
GPID=""
SKIP_RESTORE=0

unfollow_log(){
  [ -n "$LOGPID" ] && kill "$LOGPID" 2>/dev/null
  LOGPID=""
}

start_gpu_telemetry(){
  [ -n "$GPID" ] && return 0
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv -l 30 >> "$R/logs/gpu-telemetry.csv" 2>&1 9>&- &
  GPID=$!
}

stop_gpu_telemetry(){
  [ -n "$GPID" ] && kill "$GPID" 2>/dev/null
  GPID=""
}

check_pause_request(){
  if [ -f "$R/PAUSE_AFTER_ARM" ]; then
    rm -f "$R/PAUSE_AFTER_ARM"
    log "PAUSE_AFTER_ARM detected at clean arm boundary; skipping vLLM restore and exiting 0"
    SKIP_RESTORE=1
    down
    exit 0
  fi
}

arm_cfg(){
  SETS=()
  CFG_DIR=$S/local
  CFG=""
  case $1 in
    core-fp8)
      CFG=glm53-flash-exl3-k4-core-k6-bf16core-2rtx
      ;;
    row128-partials)
      CFG=glm53-flash-exl3-k4-core-k6-bf16core-2rtx
      SETS=(--set GLM5_FLASH_KDA_SPLIT=partials)
      ;;
    row128-best)
      CFG=glm53-flash-exl3-k4-core-k6-bf16core-2rtx
      SETS=(--set FP8_SCALES=best)
      ;;
    row128-best-partials)
      CFG=glm53-flash-exl3-k4-core-k6-bf16core-2rtx
      SETS=(--set GLM5_FLASH_KDA_SPLIT=partials --set FP8_SCALES=best)
      ;;
    kdaoff-best)
      CFG=glm53-flash-exl3-k4-core-k6-bf16core-2rtx
      SETS=(--set GLM5_FLASH_KDA_FP8=off --set FP8_SCALES=best)
      ;;
    fp8c)
      CFG=glm53-flash-exl3-k4-core-k6-hqa-2rtx
      SETS=(--set ATTENTION_MODE=fp8-compact)
      ;;
    bf16kda-best)
      CFG=glm53-flash-exl3-k4-core-k6-bf16core-2rtx
      SETS=(--set GLM5_FLASH_KDA_FP8=off --set GLM5_FLASH_FP8_PREFILL=off --set FP8_SCALES=best)
      ;;
    anchor-best)
      CFG=glm53-flash-exl3-k4-core-k6-bf16core-2rtx
      SETS=(--set GLM5_FLASH_KDA_FP8=off --set GLM5_FLASH_FP8_HEAD=off --set GLM5_FLASH_FP8_PREFILL=off --set FP8_SCALES=best)
      ;;
    *)
      log "unknown arm $1"
      return 1
      ;;
  esac
}

make_key(){ ( umask 077; mkdir -p "$(dirname "$KEY")" && head -c 32 /dev/urandom | base64 | tr -d '/+=\n' > "$KEY" ); }
shred_key(){ [ -f "$KEY" ] && { shred -u "$KEY" 2>/dev/null || rm -f "$KEY"; log "bench key shredded"; }; return 0; }

stop_cute(){
  unfollow_log
  docker ps -q -f "name=^$CC\$" | grep -q . && {
    (cd "$S" && ./stop.sh --config local/glm53-flash-exl3-k4-core-k6-hqa-2rtx.config) >> "$LOG" 2>&1 9>&-
    docker ps -q -f "name=^$CC\$" | grep -q . && docker stop "$CC" >> "$LOG" 2>&1 9>&-
  }
  docker ps -aq -f "name=^$CC\$" -f status=exited | grep -q . && docker rm "$CC" >> "$LOG" 2>&1 9>&-
  return 0
}

stop_vllm(){
  docker ps -q -f "name=^$VC\$" | grep -q . && {
    (cd "$VS" && ./stop.sh) >> "$LOG" 2>&1 9>&-
    docker ps -q -f "name=^$VC\$" | grep -q . && docker stop "$VC" >> "$LOG" 2>&1 9>&-
    sleep 5
  }
  return 0
}

gpu_clear(){
  nvidia-smi > "$R/logs/nvidia-smi-before-$1.txt" 2>&1
  local others
  others=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | grep . |
           grep -v -E 'snapd-desktop-integration|desktop-app|gnome-shell|Xwayland|xdg-desktop-portal|firefox')
  [ -z "$others" ] || { log "compute apps still on the GPUs, refusing to start $1: $(echo "$others" | tr '\n' ';')"; return 1; }
  log "GPUs before $1: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ';')"
  return 0
}

wait_models(){ # $1 timeout s, $2 usekey (1/0)
  local t=0 h=()
  [ "$2" = 1 ] && h=(-H "Authorization: Bearer $(cat "$KEY")")
  until curl -sf --max-time 5 "${h[@]}" http://127.0.0.1:8001/v1/models > /dev/null 2>&1; do
    sleep 5
    t=$((t + 5))
    docker ps -q -f "name=^$CC\$" | grep -q . || [ $t -lt 60 ] || return 2
    [ $t -ge "$1" ] && return 1
  done
  return 0
}

up(){ # $1 arm, $2 form (score|serve)
  local arm=$1 form=$2 tag="$1-$2-$(date +%H%M%S)" extra=() cfg usekey=1 rc h=()
  arm_cfg "$arm" || return 1
  stop_vllm
  stop_cute
  gpu_clear "$tag" || return 1
  case $form in
    score) cfg="$CFG-score"; mkdir -p "$DUMPS"; extra=(--set "API_KEY_FILE=$KEY" --set "PROBE_DUMP_ROOT=$DUMPS") ;;
    serve) cfg="$CFG"; usekey=0 ;;
    *) log "unknown form $form"; return 1 ;;
  esac
  [ "$usekey" = 1 ] && { [ -f "$KEY" ] || make_key || return 1; }
  log "starting $arm ($form): $CFG_DIR/$cfg.config ${SETS[*]} ${extra[*]}"
  (cd "$S" && ./run.sh --config "$CFG_DIR/$cfg.config" "${SETS[@]}" "${extra[@]}") > "$R/logs/$tag.start.log" 2>&1 9>&-
  rc=$?
  [ "$rc" = 0 ] || { log "launcher exit $rc: see logs/$tag.start.log"; return "$rc"; }
  docker logs -f "$CC" < /dev/null > "$R/logs/$tag.server.log" 2>&1 9>&- &
  LOGPID=$!
  wait_models 1800 "$usekey"
  rc=$?
  [ "$rc" = 0 ] || { log "$arm ($form) not ready (rc $rc): see logs/$tag.server.log"; return "$rc"; }

  "$PY" -B "$D/check_launch_v5.py" --arm "$arm" --form "$form" --container "$CC" \
    --server-log "$R/logs/$tag.server.log" --out "$R/logs/$tag.verified.json" | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || { log "ABORT: launch verification failed for $arm ($form) [tag $tag]"; return "$rc"; }

  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv > "$R/logs/$tag.vram.csv" 2>&1
  [ "$usekey" = 1 ] && h=(-H "Authorization: Bearer $(cat "$KEY")")
  curl -sf --max-time 30 "${h[@]}" http://127.0.0.1:8001/v1/stats > "$R/logs/$tag.stats.json" 2>/dev/null || true
  echo "$tag" > "$R/logs/CURRENT"
  log "$arm ($form) verified & ready, tag $tag ($(tr '\n' ';' < "$R/logs/$tag.vram.csv"))"
  return 0
}

down(){ stop_cute; shred_key; }

restore(){
  stop_gpu_telemetry
  down
  if ! docker ps -q -f "name=^$VC\$" | grep -q .; then
    log "restoring standing vLLM recipe"
    bash -c "source '$VRECIPE/env.sh' && cd '$VS' && ./local-start.sh" > "$R/logs/restore-$(date +%H%M%S).log" 2>&1 9>&-
    local rc=$?
    [ "$rc" = 0 ] || { log "vLLM start script exited $rc"; return 1; }
    local t=0
    until docker logs "$VC" 2>&1 | grep -q 'container is ready'; do
      sleep 10
      t=$((t + 10))
      [ $t -ge 3600 ] && { log "vLLM restore NOT ready after 1 h"; return 1; }
    done
  else
    log "vLLM container already up; verifying serving health"
  fi
  local m out
  m=$(curl -sf --max-time 15 http://127.0.0.1:8001/v1/models | "$PY" -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])")
  [ -n "$m" ] || { log "vLLM /v1/models check failed"; return 1; }
  out=$(curl -sf --max-time 120 http://127.0.0.1:8001/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: ready\"}],\"max_tokens\":32}" |
    "$PY" -c "import json,sys;print(repr(json.load(sys.stdin)['choices'][0]['message']['content'])[:80])")
  [ -n "$out" ] || { log "vLLM chat completion check failed"; return 1; }
  log "vLLM restored: model $m, reply $out"
  return 0
}

stage_exit_inter(){ local rc=$?; stop_gpu_telemetry; log "stage exit $rc"; if [ "$SKIP_RESTORE" = 1 ]; then down; elif [ "$rc" -ne 0 ]; then restore; else down; fi; }
stage_exit_final(){ local rc=$?; stop_gpu_telemetry; log "final exit $rc"; if [ "$SKIP_RESTORE" = 1 ]; then down; else restore; fi; }

check_preflight(){
  [ -f "$R/FROZEN.json" ] || { log "FROZEN.json missing, refusing to start"; return 1; }
  "$PY" -B - "$R/FROZEN.json" <<'PYEOF' || { log "FROZEN.json verification failed"; return 1; }
import hashlib, json, sys
from pathlib import Path
fz = json.loads(Path(sys.argv[1]).read_text())
bad = []
for p, want in fz["sha256"].items():
    pp = Path(p)
    if not pp.exists():
        bad.append(f"missing:{p}")
        continue
    h = hashlib.sha256()
    with open(pp, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    if h.hexdigest() != want:
        bad.append(p)
if bad:
    print("FROZEN mismatch:", bad[:5], file=sys.stderr)
    sys.exit(1)
PYEOF
  local others free
  others=$(systemctl --user list-units --type=service --state=active --no-legend 'local-*' 2>/dev/null | awk '{print $1}' | grep -v -E '^local-(status|daily)\.service$' || true)
  [ -z "$others" ] || { log "other active local units found: $others"; return 1; }
  free=$(df --output=avail -BG "$DUMPS" | tail -1 | tr -dc '0-9')
  [ "$free" -ge 150 ] || { log "insufficient disk space under $DUMPS: ${free}G < 150G"; return 1; }
  return 0
}

glmf_pa(){ # $1 arm, $2 tag
  local arm=$1 tag=$2 out=$B/pa/$1
  [ -f "$B/ok/pa-$arm-$tag" ] && { log "bf16ref pa $arm $tag: already done"; return 0; }
  mkdir -p "$out"
  ( export CUTEAFD_API_KEY="$(cat "$KEY")"
    timeout 5400 python3 -B "$TKL" --url http://127.0.0.1:8001 --plan "$PLAN_PA" --dump-root "$DUMPS" --path prefill --out "$out" ) > "$B/logs/pa-$arm-$tag.log" 2>&1 9>&-
  local rc=$?
  log "bf16ref pa $arm $tag: exit $rc"
  [ "$rc" = 0 ] && date -Is > "$B/ok/pa-$arm-$tag"
  return "$rc"
}

pb_cli(){ # $1 arm, $2 tag
  local arm=$1 tag=$2 leaf=bf16ref-pb-$1-$2 rc
  [ -f "$B/ok/pbcli-$arm-$tag" ] && { log "bf16ref pbcli $arm $tag: already done"; return 0; }
  [ -e "$DUMPS/$leaf" ] && mv "$DUMPS/$leaf" "$DUMPS/$leaf.partial-$(date +%H%M%S)"
  ( export CUTEAFD_API_KEY="$(cat "$KEY")"
    timeout 3600 docker exec -e CUTEAFD_API_KEY "$CC" cuteafd bench fidelity run --url http://127.0.0.1:8001 --tier full \
      --score-path prefill --arm "$arm-$tag" --dataset-config "$DS_CFG" --dataset-revision "$DS_REV" \
      --dump-dir "$DUMPS/$leaf" --out "$DUMPS/$leaf.json" ) > "$B/logs/pbcli-$arm-$tag.log" 2>&1 9>&-
  rc=$?
  log "bf16ref pbcli $arm $tag: exit $rc ($(tail -1 "$B/logs/pbcli-$arm-$tag.log" | cut -c1-120))"
  [ "$rc" = 0 ] && cp "$DUMPS/$leaf.json" "$B/pb/cli-$arm-$tag.json" && date -Is > "$B/ok/pbcli-$arm-$tag"
  return "$rc"
}

score_and_clean_arm(){ # $1 arm, $2 tag
  local arm=$1 tag=$2 rc base other
  local n="nice -n 19 ionice -c3 taskset -c 0-7"

  if [ ! -f "$B/ok/pascored-$arm" ]; then
    $n "$PYK" -B "$K/score_pa.py" score --arm "$arm=$B/pa/$arm" --out "$O/pa" --jobs 4 > "$B/logs/score-pa-$arm.log" 2>&1 9>&-
    rc=$?; log "score_pa $arm: exit $rc"
    [ "$rc" = 0 ] || return "$rc"
    "$PY" -B -c "import json,sys; d=json.load(open(sys.argv[1])); kl=d['overall']['kl']['value']; errs=d.get('errors',[]); assert not errs, errs; print(f'pa {sys.argv[2]} KL={kl:.6f}'); assert kl <= 0.045, f'KL too high: {kl}'" "$O/pa/pa-$arm.json" "$arm" | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" = 0 ] || return 1
    [ -f "$O/pa/pa-$arm.rows.npz" ] || { log "missing $O/pa/pa-$arm.rows.npz"; return 1; }

    for base in anchor hqa compact exlr8-k4; do
      if [ -f "$PREV10/bf16ref/scores/pa/pa-$base.rows.npz" ]; then
        $n "$PYK" -B "$K/score_pa.py" pair --a "$PREV10/bf16ref/scores/pa/pa-$base.rows.npz" --b "$O/pa/pa-$arm.rows.npz" --out "$O/pa/pa-pair-$base-vs-$arm.json" > /dev/null 2>&1 || return 1
      fi
    done
    for base in anchor-amax fp8c core-fp8; do
      if [ -f "$PREV15/bf16ref/scores/pa/pa-$base.rows.npz" ]; then
        $n "$PYK" -B "$K/score_pa.py" pair --a "$PREV15/bf16ref/scores/pa/pa-$base.rows.npz" --b "$O/pa/pa-$arm.rows.npz" --out "$O/pa/pa-pair-$base-vs-$arm.json" > /dev/null 2>&1 || return 1
      fi
    done
    for other in row128-partials row128-best row128-best-partials kdaoff-best bf16kda-best anchor-best; do
      if [ "$other" != "$arm" ] && [ -f "$O/pa/pa-$other.rows.npz" ]; then
        $n "$PYK" -B "$K/score_pa.py" pair --a "$O/pa/pa-$other.rows.npz" --b "$O/pa/pa-$arm.rows.npz" --out "$O/pa/pa-pair-$other-vs-$arm.json" > /dev/null 2>&1 || return 1
      fi
    done
    [ -f "$B/pa/$arm/run.json" ] && cp "$B/pa/$arm/run.json" "$B/pa/run-$arm.json"
    rm -rf "$B/pa/$arm"
    date -Is > "$B/ok/pascored-$arm"
  fi

  if [ ! -f "$B/ok/pbscored-$arm-$tag" ]; then
    $n "$PYK" -B "$K/score_pb.py" score --engine "$DUMPS/bf16ref-pb-$arm-$tag" --layout cuteafd-dump --cli-order full \
      --arm "$arm-$tag" --out "$O/pb" --jobs 4 > "$B/logs/score-pb-$arm-$tag.log" 2>&1 9>&-
    rc=$?; log "score_pb $arm $tag: exit $rc"
    [ "$rc" = 0 ] || return "$rc"
    $n "$PYK" -B "$K/validate_pb.py" records --cli "$B/pb/cli-$arm-$tag.json" --port "$O/pb/pb-$arm-$tag.records.json" \
      --mode same-dump --out "$O/pb/validate-$arm-$tag.json" > "$B/logs/validate-pb-$arm-$tag.log" 2>&1 9>&-
    rc=$?; log "validate_pb $arm $tag: exit $rc"
    [ "$rc" = 0 ] || return "$rc"
    "$PY" -B -c "import json,sys; p=json.load(open(sys.argv[1])); v=json.load(open(sys.argv[2])); assert not p.get('errors'), p['errors']; assert v.get('pass') is True and not v.get('failures'), v; print(f'pb {sys.argv[3]} KL={p[\"summary\"][\"gen\"][\"overall\"][\"kl\"][\"value\"]:.6f}')" "$O/pb/pb-$arm-$tag.json" "$O/pb/validate-$arm-$tag.json" "$arm" | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" = 0 ] || return 1
    [ -f "$O/pb/pb-$arm-$tag.rows.npz" ] || { log "missing $O/pb/pb-$arm-$tag.rows.npz"; return 1; }

    for base in anchor hqa compact exlr8-k4; do
      if [ -f "$PREV10/bf16ref/scores/pb/pb-$base-r0.rows.npz" ]; then
        $n "$PYK" -B "$K/score_pb.py" pair --a "$PREV10/bf16ref/scores/pb/pb-$base-r0.rows.npz" --b "$O/pb/pb-$arm-r0.rows.npz" --out "$O/pb/pb-pair-$base-vs-$arm.json" > /dev/null 2>&1 || return 1
      fi
    done
    for base in anchor-amax fp8c core-fp8; do
      if [ -f "$PREV15/bf16ref/scores/pb/pb-$base-r0.rows.npz" ]; then
        $n "$PYK" -B "$K/score_pb.py" pair --a "$PREV15/bf16ref/scores/pb/pb-$base-r0.rows.npz" --b "$O/pb/pb-$arm-r0.rows.npz" --out "$O/pb/pb-pair-$base-vs-$arm.json" > /dev/null 2>&1 || return 1
      fi
    done
    for other in row128-partials row128-best row128-best-partials kdaoff-best bf16kda-best anchor-best; do
      if [ "$other" != "$arm" ] && [ -f "$O/pb/pb-$other-r0.rows.npz" ]; then
        $n "$PYK" -B "$K/score_pb.py" pair --a "$O/pb/pb-$other-r0.rows.npz" --b "$O/pb/pb-$arm-r0.rows.npz" --out "$O/pb/pb-pair-$other-vs-$arm.json" > /dev/null 2>&1 || return 1
      fi
    done

    rm -rf "$DUMPS/bf16ref-pb-$arm-$tag" "$DUMPS/bf16ref-pb-$arm-$tag.json"
    date -Is > "$B/ok/pbscored-$arm-$tag"
  fi
  return 0
}

cmd_stage1a(){
  check_preflight || return 1
  start_gpu_telemetry
  local arm
  for arm in row128-partials row128-best bf16kda-best anchor-best kdaoff-best; do
    if [ ! -f "$B/ok/pascored-$arm" ] || [ ! -f "$B/ok/pbscored-$arm-r0" ]; then
      up "$arm" score || return 1
      glmf_pa "$arm" r0 || return 1
      pb_cli "$arm" r0 || return 1
      down
      score_and_clean_arm "$arm" r0 || return 1
      check_pause_request
    else
      log "stage1a $arm: already scored & cleaned"
    fi
  done
  log "stage1a completed cleanly"
  return 0
}

cmd_stage1b(){
  check_preflight || return 1
  start_gpu_telemetry
  local arm rc
  for arm in core-fp8 row128-partials fp8c bf16kda-best anchor-best; do
    if [ ! -f "$R/ok/speed-$arm" ]; then
      up "$arm" serve || return 1
      "$PY" -B "$D/run_block_t_v5.py" --arm C --label "$arm-full" --out "$R/t/$arm-full.json" >> "$R/logs/block-t-$arm.log" 2>&1 9>&-
      rc=$?; log "block_t full $arm: exit $rc"
      [ "$rc" = 0 ] || return "$rc"
      "$PY" -B "$D/run_block_t_v5.py" --arm C --label "$arm-drift" --subset drift --out "$R/t/$arm-drift.json" >> "$R/logs/block-t-$arm.log" 2>&1 9>&-
      rc=$?; log "block_t drift $arm: exit $rc"
      [ "$rc" = 0 ] || return "$rc"
      down
      date -Is > "$R/ok/speed-$arm"
      check_pause_request
    else
      log "stage1b $arm: already completed"
    fi
  done
  "$PY" -B "$R/analysis/analyze_speed.py" --require-all | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" = 0 ] || return 1
  "$PY" -B "$R/analysis/gate_stage1.py" | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" = 0 ] || return 1
  "$PY" -B "$R/analysis/compile_summary.py" | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" = 0 ] || return 1
  log "stage1b completed cleanly"
  return 0
}

analyze_code_arm(){ # $1 label
  local lab=$1 rc
  [ -f "$R/ok/code-analyzed-$lab" ] && { log "analyze_l $lab: already done"; return 0; }
  nice -n 10 python3 -B "$CT/stage0/drivers/analyze_l.py" "$R/l/$lab-L3.json" --out "$R/l/$lab-L3.analysis.json" > "$R/logs/analyze-l-$lab.log" 2>&1 9>&-
  rc=$?; log "analyze_l $lab: exit $rc ($(tail -1 "$R/logs/analyze-l-$lab.log" | cut -c1-140))"
  [ "$rc" = 0 ] && date -Is > "$R/ok/code-analyzed-$lab"
  return "$rc"
}

cmd_stage2(){
  check_preflight || return 1
  [ -f "$R/analysis/STAGE1_GATE.json" ] || { log "STAGE1_GATE.json missing; run stage1b first"; return 1; }
  start_gpu_telemetry
  local winner arm rc
  winner=$("$PY" -B -c "import json; print(json.load(open('$R/analysis/STAGE1_GATE.json'))['selected_stage2_arm'])")
  [ -n "$winner" ] || { log "could not read stage2 winner"; return 1; }
  log "Stage 2 code suite (Amendment 1) starting with winner=$winner"

  for arm in core-fp8 row128-best kdaoff-best fp8c "$winner"; do
    if [ ! -f "$R/ok/code-run-$arm" ]; then
      up "$arm" serve || return 1
      if [ "$arm" = "core-fp8" ] && [ ! -f "$R/ok/code-ctrl-core-fp8" ]; then
        "$PY" -B "$D/run_code_v5.py" --arm C --label core-fp8-ctrl --stages L3 --control --out "$R/l/core-fp8-ctrl-L3.json" >> "$R/logs/code-core-fp8-ctrl.log" 2>&1 9>&-
        rc=$?; log "code control core-fp8-ctrl: exit $rc"
        [ "$rc" = 0 ] || return "$rc"
        date -Is > "$R/ok/code-ctrl-core-fp8"
      fi
      "$PY" -B "$D/run_code_v5.py" --arm C --label "$arm" --stages L3 --out "$R/l/$arm-L3.json" >> "$R/logs/code-$arm.log" 2>&1 9>&-
      rc=$?; log "code suite $arm: exit $rc"
      [ "$rc" = 0 ] || return "$rc"
      down
      date -Is > "$R/ok/code-run-$arm"
    else
      log "stage2 $arm: generation already complete"
    fi

    if [ "$arm" = "core-fp8" ] && [ -f "$R/l/core-fp8-ctrl-L3.json" ]; then
      analyze_code_arm core-fp8-ctrl || return 1
    fi
    analyze_code_arm "$arm" || return 1
    "$PY" -B "$R/analysis/analyze_code.py" --winner "$winner" | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" = 0 ] || return 1
    "$PY" -B "$R/analysis/compile_summary.py" | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" = 0 ] || return 1
    check_pause_request
  done

  "$PY" -B "$R/analysis/analyze_code.py" --winner "$winner" --require-all | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" = 0 ] || return 1
  "$PY" -B "$R/analysis/compile_summary.py" --final | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" = 0 ] || return 1
  log "stage2 completed cleanly"
  return 0
}

verify_row128_best_ctrl_exact(){
  "$PY" -B - "$R/l/row128-best-ctrl-L3.json" "$R/l/row128-best-L3.json" <<'PYEOF'
import gzip, json, sys
from pathlib import Path

def load_p3r3(rec_path: Path):
    doc = json.loads(rec_path.read_text(encoding="utf-8"))
    tdir = rec_path.parent / doc["text_dir"]
    for st in doc.get("stages", []):
        for req in st.get("requests", []):
            if int(req.get("prompt_index", -1)) == 3 and int(req.get("rep", -1)) == 3:
                with gzip.open(tdir / req["text_file"], "rt", encoding="utf-8") as fh:
                    payload = json.load(fh)
                return req, payload
    raise RuntimeError(f"p3 r3 not found in {rec_path}")

c_req, c_pay = load_p3r3(Path(sys.argv[1]))
m_req, m_pay = load_p3r3(Path(sys.argv[2]))
r_eq = c_pay.get("reasoning", "").encode("utf-8") == m_pay.get("reasoning", "").encode("utf-8")
t_eq = c_pay.get("content", "").encode("utf-8") == m_pay.get("content", "").encode("utf-8")
tok_eq = c_req.get("completion_tokens") == m_req.get("completion_tokens")
print(json.dumps({
    "control": "row128-best-ctrl vs row128-best (p3 r3, seed 2026110803)",
    "ctrl_tokens": c_req.get("completion_tokens"),
    "main_tokens": m_req.get("completion_tokens"),
    "reasoning_byte_identical": r_eq,
    "content_byte_identical": t_eq,
    "pass": bool(r_eq and t_eq and tok_eq),
}))
if not (r_eq and t_eq and tok_eq):
    sys.exit(2)
PYEOF
}

cmd_amend2(){
  check_preflight || return 1
  [ -f "$R/analysis/STAGE1_GATE.json" ] || { log "STAGE1_GATE.json missing"; return 1; }
  [ -f "$R/l/row128-best-L3.json" ] || { log "Stage 2 row128-best-L3.json missing"; return 1; }
  start_gpu_telemetry
  local winner rc
  winner=$("$PY" -B -c "import json; print(json.load(open('$R/analysis/STAGE1_GATE.json'))['selected_stage2_arm'])")
  [ -n "$winner" ] || { log "could not read stage2 winner"; return 1; }
  log "Amendment 2 starting (row128-best-partials score + row128-best-ctrl gate + row128-best-partials code, winner=$winner)"

  # 1. Static P-A & P-B score pass on row128-best-partials
  if [ ! -f "$B/ok/pascored-row128-best-partials" ] || [ ! -f "$B/ok/pbscored-row128-best-partials-r0" ]; then
    up row128-best-partials score || return 1
    glmf_pa row128-best-partials r0 || return 1
    pb_cli row128-best-partials r0 || return 1
    down
    score_and_clean_arm row128-best-partials r0 || return 1
    "$PY" -B "$R/analysis/compile_summary.py" | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" = 0 ] || return 1
    check_pause_request
  else
    log "amend2 stage1a row128-best-partials: already scored & cleaned"
  fi

  # 2. Same-day 1-reply byte-identity gate on row128-best (p3 r3, seed 2026110803)
  if [ ! -f "$R/ok/code-ctrl-row128-best" ]; then
    up row128-best serve || return 1
    "$PY" -B "$D/run_code_v5.py" --arm C --label row128-best-ctrl --stages L3 --control --out "$R/l/row128-best-ctrl-L3.json" >> "$R/logs/code-row128-best-ctrl.log" 2>&1 9>&-
    rc=$?; log "code control row128-best-ctrl: exit $rc"
    [ "$rc" = 0 ] || return "$rc"
    down
    analyze_code_arm row128-best-ctrl || return 1
    verify_row128_best_ctrl_exact | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
    [ "$rc" = 0 ] || { log "ABORT: row128-best-ctrl failed byte-identity gate against Stage 2 row128-best"; return "$rc"; }
    date -Is > "$R/ok/code-ctrl-row128-best"
    check_pause_request
  else
    log "amend2 row128-best-ctrl: already verified"
    verify_row128_best_ctrl_exact | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" = 0 ] || return 1
  fi

  # 3. Confirmatory 64-reply code suite on row128-best-partials
  if [ ! -f "$R/ok/code-run-row128-best-partials" ]; then
    up row128-best-partials serve || return 1
    "$PY" -B "$D/run_code_v5.py" --arm C --label row128-best-partials --stages L3 --out "$R/l/row128-best-partials-L3.json" >> "$R/logs/code-row128-best-partials.log" 2>&1 9>&-
    rc=$?; log "code suite row128-best-partials: exit $rc"
    [ "$rc" = 0 ] || return "$rc"
    down
    date -Is > "$R/ok/code-run-row128-best-partials"
  else
    log "amend2 row128-best-partials: generation already complete"
  fi

  analyze_code_arm row128-best-partials || return 1
  "$PY" -B "$R/analysis/analyze_code.py" --winner "$winner" --require-all | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" = 0 ] || return 1
  "$PY" -B "$R/analysis/compile_summary.py" --final | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" = 0 ] || return 1
  log "amend2 completed cleanly"
  return 0
}

cmd=$1
shift || true

if [ "$cmd" != "restore" ]; then
  exec 9>"$R/.chain.lock"
  flock -n 9 || { echo "chain already running ($R/.chain.lock held)" >&2; exit 75; }
fi

case $cmd in
  stage1a)
    trap stage_exit_inter EXIT
    trap 'log interrupted; exit 130' INT TERM
    cmd_stage1a
    ;;
  stage1b)
    trap stage_exit_inter EXIT
    trap 'log interrupted; exit 130' INT TERM
    cmd_stage1b
    ;;
  stage1)
    trap stage_exit_final EXIT
    trap 'log interrupted; exit 130' INT TERM
    cmd_stage1a && cmd_stage1b
    ;;
  stage2)
    trap stage_exit_final EXIT
    trap 'log interrupted; exit 130' INT TERM
    cmd_stage2
    ;;
  all)
    trap stage_exit_final EXIT
    trap 'log interrupted; exit 130' INT TERM
    cmd_stage1a && cmd_stage1b && cmd_stage2
    ;;
  amend2)
    trap stage_exit_final EXIT
    trap 'log interrupted; exit 130' INT TERM
    cmd_amend2
    ;;
  restore)
    restore
    ;;
  *)
    echo "usage: $0 {stage1a|stage1b|stage1|stage2|all|amend2|restore}" >&2
    exit 2
    ;;
esac
