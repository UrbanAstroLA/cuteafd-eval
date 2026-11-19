#!/usr/bin/env bash
# Pre-registered two-stage quantization optimization study (2026-11-15-fp8-core-contrasts).
# No `set -e`: exit codes are checked explicitly. Temporary full-vocab dumps are scored,
# validated, paired, and deleted after every bf16ref arm. Standing vLLM is restored at
# stage2 completion or on any non-zero abort / signal.
#
#   run_stage.sh stage1a   # anchor-amax (r0), fp8c (r0, r1), core-fp8 (r0, r1) static KL
#   run_stage.sh stage1b   # fp8c & core-fp8 interleaved 4-pass behavioral probe + gate
#   run_stage.sh stage2    # k325-hqa & k325-fp8c r0 static KL + 4-pass winner + restore
#   run_stage.sh restore   # stop cuteafd and restore standing vLLM (127.0.0.1:8001)

R=<runs>/2026-11-15-fp8-core-contrasts
D=$R/drivers
B=$R/bf16ref
O=$B/scores
DUMPS=$B/dumps
PREV=<runs>/2026-11-10-context-probe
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
mkdir -p "$R/logs" "$B/logs" "$B/ok" "$B/pa" "$B/pb" "$DUMPS" "$O/pa" "$O/pb"

log(){ echo "$(date -Is) $*" | tee -a "$LOG"; }

arm_cfg(){
  SETS=()
  CFG_DIR=""
  CFG=""
  case $1 in
    anchor-amax)
      CFG_DIR=$S/local
      CFG=glm53-flash-exl3-k4-core-k6-bf16core-2rtx
      SETS=(--set GLM5_FLASH_KDA_FP8=off --set GLM5_FLASH_FP8_HEAD=off --set GLM5_FLASH_FP8_PREFILL=off --set FP8_SCALES=amax)
      ;;
    fp8c)
      CFG_DIR=$S/local
      CFG=glm53-flash-exl3-k4-core-k6-hqa-2rtx
      SETS=(--set ATTENTION_MODE=fp8-compact)
      ;;
    core-fp8)
      CFG_DIR=$S/local
      CFG=glm53-flash-exl3-k4-core-k6-bf16core-2rtx
      ;;
    k325-hqa)
      CFG_DIR=$R/configs
      CFG=glm53-flash-exl3-k3.25-core-k6-hqa-2rtx
      ;;
    k325-fp8c)
      CFG_DIR=$R/configs
      CFG=glm53-flash-exl3-k3.25-core-k6-hqa-2rtx
      SETS=(--set ATTENTION_MODE=fp8-compact)
      ;;
    k325-compact)
      CFG_DIR=$R/configs
      CFG=glm53-flash-exl3-k3.25-core-k6-hqa-2rtx
      SETS=(--set ATTENTION_MODE=compact)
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
  docker ps -q -f "name=^$CC\$" | grep -q . && {
    (cd "$S" && ./stop.sh --config local/glm53-flash-exl3-k4-core-k6-hqa-2rtx.config) >> "$LOG" 2>&1
    docker ps -q -f "name=^$CC\$" | grep -q . && docker stop "$CC" >> "$LOG" 2>&1
  }
  docker ps -aq -f "name=^$CC\$" -f status=exited | grep -q . && docker rm "$CC" >> "$LOG" 2>&1
  return 0
}

stop_vllm(){
  docker ps -q -f "name=^$VC\$" | grep -q . && {
    (cd "$VS" && ./stop.sh) >> "$LOG" 2>&1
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
  (cd "$S" && ./run.sh --config "$CFG_DIR/$cfg.config" "${SETS[@]}" "${extra[@]}") > "$R/logs/$tag.start.log" 2>&1
  rc=$?
  [ "$rc" = 0 ] || { log "launcher exit $rc: see logs/$tag.start.log"; return "$rc"; }
  ( docker logs -f "$CC" < /dev/null > "$R/logs/$tag.server.log" 2>&1 & )
  wait_models 1800 "$usekey"
  rc=$?
  [ "$rc" = 0 ] || { log "$arm ($form) not ready (rc $rc): see logs/$tag.server.log"; return "$rc"; }

  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv > "$R/logs/$tag.vram.csv" 2>&1
  [ "$usekey" = 1 ] && h=(-H "Authorization: Bearer $(cat "$KEY")")
  curl -sf --max-time 30 "${h[@]}" http://127.0.0.1:8001/v1/stats > "$R/logs/$tag.stats.json" 2>/dev/null || true
  echo "$tag" > "$R/logs/CURRENT"
  log "$arm ($form) ready, tag $tag ($(tr '\n' ';' < "$R/logs/$tag.vram.csv"))"
  return 0
}

down(){ stop_cute; shred_key; }

restore(){
  down
  if ! docker ps -q -f "name=^$VC\$" | grep -q .; then
    log "restoring standing vLLM recipe"
    bash -c "source '$VRECIPE/env.sh' && cd '$VS' && ./local-start.sh" > "$R/logs/restore-$(date +%H%M%S).log" 2>&1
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

stage_exit_inter(){ local rc=$?; log "stage exit $rc"; if [ "$rc" -ne 0 ]; then restore; else down; fi; }
stage_exit_final(){ local rc=$?; log "stage2 exit $rc"; restore; }

glmf_pa(){ # $1 arm, $2 tag
  local arm=$1 tag=$2 out=$B/pa/$1
  [ -f "$B/ok/pa-$arm-$tag" ] && { log "bf16ref pa $arm $tag: already done"; return 0; }
  mkdir -p "$out"
  ( export CUTEAFD_API_KEY="$(cat "$KEY")"
    timeout 5400 python3 -B "$TKL" --url http://127.0.0.1:8001 --plan "$PLAN_PA" --dump-root "$DUMPS" --path prefill --out "$out" ) > "$B/logs/pa-$arm-$tag.log" 2>&1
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
      --dump-dir "$DUMPS/$leaf" --out "$DUMPS/$leaf.json" ) > "$B/logs/pbcli-$arm-$tag.log" 2>&1
  rc=$?
  log "bf16ref pbcli $arm $tag: exit $rc ($(tail -1 "$B/logs/pbcli-$arm-$tag.log" | cut -c1-120))"
  [ "$rc" = 0 ] && cp "$DUMPS/$leaf.json" "$B/pb/cli-$arm-$tag.json" && date -Is > "$B/ok/pbcli-$arm-$tag"
  return "$rc"
}

score_and_clean_arm(){ # $1 arm, $2 tag, $3 do_pa (1|0)
  local arm=$1 tag=$2 do_pa=$3 rc base other
  local n="nice -n 19 ionice -c3 taskset -c 0-7"

  if [ "$do_pa" = 1 ] && [ ! -f "$B/ok/pascored-$arm" ]; then
    if [ ! -f "$O/pa/pa-$arm.json" ] || [ ! -f "$O/pa/pa-$arm.rows.npz" ]; then
      $n "$PYK" -B "$K/score_pa.py" score --arm "$arm=$B/pa/$arm" --out "$O/pa" --jobs 4 > "$B/logs/score-pa-$arm.log" 2>&1
      rc=$?; log "score_pa $arm: exit $rc"
      [ "$rc" = 0 ] || return "$rc"
    fi
    "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); kl=d['overall']['kl']['value']; errs=d.get('errors',[]); assert not errs, errs; print(f'pa $arm KL={kl:.6f}'); lim=0.045 if sys.argv[2]=='fp8c' else (0.050 if sys.argv[2]=='k325-fp8c' else None); assert lim is None or kl <= lim, f'KL too high: {kl} > {lim}'" "$O/pa/pa-$arm.json" "$arm" || return 1
    [ -f "$O/pa/pa-$arm.rows.npz" ] || { log "missing $O/pa/pa-$arm.rows.npz"; return 1; }
    for base in anchor hqa compact exlr8-k4 k325-fp8; do
      if [ -f "$PREV/bf16ref/scores/pa/pa-$base.rows.npz" ]; then
        $n "$PYK" -B "$K/score_pa.py" pair --a "$PREV/bf16ref/scores/pa/pa-$base.rows.npz" --b "$O/pa/pa-$arm.rows.npz" --out "$O/pa/pa-pair-$base-vs-$arm.json" > /dev/null 2>&1 || return 1
      fi
    done
    for other in anchor-amax fp8c core-fp8 k325-hqa k325-fp8c; do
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
      --arm "$arm-$tag" --out "$O/pb" --jobs 4 > "$B/logs/score-pb-$arm-$tag.log" 2>&1
    rc=$?; log "score_pb $arm $tag: exit $rc"
    [ "$rc" = 0 ] || return "$rc"
    $n "$PYK" -B "$K/validate_pb.py" records --cli "$B/pb/cli-$arm-$tag.json" --port "$O/pb/pb-$arm-$tag.records.json" \
      --mode same-dump --out "$O/pb/validate-$arm-$tag.json" > "$B/logs/validate-pb-$arm-$tag.log" 2>&1
    rc=$?; log "validate_pb $arm $tag: exit $rc"
    [ "$rc" = 0 ] || return "$rc"
    "$PY" -c "import json,sys; p=json.load(open(sys.argv[1])); v=json.load(open(sys.argv[2])); assert not p.get('errors'), p['errors']; assert v.get('pass') is True and not v.get('failures'), v" "$O/pb/pb-$arm-$tag.json" "$O/pb/validate-$arm-$tag.json" || return 1
    [ -f "$O/pb/pb-$arm-$tag.rows.npz" ] || { log "missing $O/pb/pb-$arm-$tag.rows.npz"; return 1; }

    if [ "$tag" = "r0" ]; then
      for base in anchor hqa compact exlr8-k4 k325-fp8; do
        if [ -f "$PREV/bf16ref/scores/pb/pb-$base-r0.rows.npz" ]; then
          $n "$PYK" -B "$K/score_pb.py" pair --a "$PREV/bf16ref/scores/pb/pb-$base-r0.rows.npz" --b "$O/pb/pb-$arm-r0.rows.npz" --out "$O/pb/pb-pair-$base-vs-$arm.json" > /dev/null 2>&1 || return 1
        fi
      done
      for other in anchor-amax fp8c core-fp8 k325-hqa k325-fp8c; do
        if [ "$other" != "$arm" ] && [ -f "$O/pb/pb-$other-r0.rows.npz" ]; then
          $n "$PYK" -B "$K/score_pb.py" pair --a "$O/pb/pb-$other-r0.rows.npz" --b "$O/pb/pb-$arm-r0.rows.npz" --out "$O/pb/pb-pair-$other-vs-$arm.json" > /dev/null 2>&1 || return 1
        fi
      done
    elif [ "$tag" = "r1" ]; then
      $n "$PYK" -B "$K/score_pb.py" pair --a "$O/pb/pb-$arm-r0.rows.npz" --b "$O/pb/pb-$arm-r1.rows.npz" --out "$O/pb/pb-pair-$arm-r0-r1.json" > /dev/null 2>&1 || return 1
    fi

    rm -rf "$DUMPS/bf16ref-pb-$arm-$tag" "$DUMPS/bf16ref-pb-$arm-$tag.json"
    date -Is > "$B/ok/pbscored-$arm-$tag"
  fi
  return 0
}

tasks_run(){
  local arm=$1; shift
  "$PY" -B "$D/run_tasks.py" --arm "$arm" "$@" >> "$R/logs/tasks-$arm.log" 2>&1
  local rc=$?
  log "tasks $arm $*: exit $rc"
  return "$rc"
}

check_preflight(){
  [ -f "$R/FROZEN.json" ] || { log "FROZEN.json missing, refusing to start"; return 1; }
  local free
  free=$(df --output=avail -BG "$DUMPS" | tail -1 | tr -dc '0-9')
  [ "$free" -ge 150 ] || { log "insufficient disk space under $DUMPS: ${free}G < 150G"; return 1; }
  return 0
}

cmd_stage1a(){
  check_preflight || return 1
  local arm
  for arm in anchor-amax fp8c core-fp8; do
    if [ ! -f "$B/ok/pascored-$arm" ] || [ ! -f "$B/ok/pbscored-$arm-r0" ]; then
      up "$arm" score || return 1
      glmf_pa "$arm" r0 || return 1
      pb_cli "$arm" r0 || return 1
      down
      score_and_clean_arm "$arm" r0 1 || return 1
    fi
  done
  for arm in fp8c core-fp8; do
    if [ ! -f "$B/ok/pbscored-$arm-r1" ]; then
      up "$arm" score || return 1
      pb_cli "$arm" r1 || return 1
      down
      score_and_clean_arm "$arm" r1 0 || return 1
    fi
  done
  log "stage1a completed cleanly"
  return 0
}

cmd_stage1b(){
  check_preflight || return 1
  local rep arm
  for rep in 0 1 2 3; do
    for arm in fp8c core-fp8; do
      up "$arm" serve || return 1
      tasks_run "$arm" --run-tag m0 --set measured --max-tokens 32768 --concurrency 8 --mode single --rep "$rep" || return 1
      down
    done
  done
  "$PY" -B "$R/analysis/make_samples_local.py" >> "$LOG" 2>&1 || return 1
  "$PY" -B "$R/analysis/make_endings_local.py" >> "$LOG" 2>&1 || return 1
  "$PY" -B "$R/analysis/gate_stage2.py" | tee -a "$LOG" || return 1
  [ "${PIPESTATUS[0]}" = 0 ] || return 1
  log "stage1b completed cleanly"
  return 0
}

cmd_stage2(){
  check_preflight || return 1
  [ -f "$R/analysis/STAGE1_GATE.json" ] || { log "STAGE1_GATE.json missing, run stage1b first"; return 1; }
  local arm winner rep
  for arm in k325-hqa k325-fp8c; do
    if [ ! -f "$B/ok/pascored-$arm" ] || [ ! -f "$B/ok/pbscored-$arm-r0" ]; then
      if [ ! -f "$B/ok/pa-$arm-r0" ] || [ ! -f "$B/ok/pbcli-$arm-r0" ]; then
        up "$arm" score || return 1
        glmf_pa "$arm" r0 || return 1
        pb_cli "$arm" r0 || return 1
        down
      fi
      score_and_clean_arm "$arm" r0 1 || return 1
    fi
  done
  winner=$("$PY" -c "import json; print(json.load(open('$R/analysis/STAGE1_GATE.json'))['selected_stage2_arm'])")
  [ -n "$winner" ] || { log "could not read stage2 winner"; return 1; }
  log "Stage 2B selected arm: $winner"
  for rep in 0 1 2 3; do
    up "$winner" serve || return 1
    tasks_run "$winner" --run-tag m0 --set measured --max-tokens 32768 --concurrency 8 --mode single --rep "$rep" || return 1
    down
  done
  "$PY" -B "$R/analysis/make_samples_local.py" >> "$LOG" 2>&1 || return 1
  "$PY" -B "$R/analysis/make_endings_local.py" >> "$LOG" 2>&1 || return 1
  "$PY" -B "$R/analysis/compile_summary.py" >> "$LOG" 2>&1 || return 1
  log "stage2 completed cleanly"
  return 0
}

cmd=$1
shift || true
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
  stage2)
    trap stage_exit_final EXIT
    trap 'log interrupted; exit 130' INT TERM
    cmd_stage2
    ;;
  restore)
    restore
    ;;
  *)
    echo "usage: $0 {stage1a|stage1b|stage2|restore}" >&2
    exit 2
    ;;
esac
