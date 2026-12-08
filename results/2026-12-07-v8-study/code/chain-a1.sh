#!/usr/bin/env bash
# CuteAFD v8 study chain, AMENDMENT-1 copy (ERNIE config -hc0 only; otherwise identical to chain.sh) (PROTOCOL.md): arms k6 -> mul1 -> ernie, each after its pinned download. No `set -e`: exit codes are
# checked explicitly. CuteAFD is stopped on every exit path; nothing else is restored.   ./chain.sh [arm ...]
R=<runs>/2026-12-07-cuteafd-v8; S=<stacks>/cuteafd-v8; LOG=$R/logs/chain.log; TEL=$R/tel
mkdir -p $R/logs $R/tc/reports $R/t $R/gate $R/sq $TEL
TEB=<tool-eval-bench>/.venv/bin/tool-eval-bench
CC=cuteafd-coordinator-local-v8; PY=/usr/bin/python3; export HF_HOME=<hf-home>
exec 9>"$R/.chain.lock"; flock -n 9 || { echo "chain already running"; exit 75; }
log(){ echo "$(date -Is) $*" | tee -a "$LOG"; }
run(){ log "+ $*"; bash -c "$*" 9>&-; local rc=$?; log "  exit $rc"; return $rc; }
cfg(){ case $1 in k6) echo glm53-flash-exl3-k4-core-k6-2rtx;; mul1) echo glm53-flash-exl3-k4-mc-mul1-k8-2rtx;;
                  ernie) echo ernie55-flash-exl3-k4-mc-k8-2rtx-hc0;; esac; }
repo(){ case $1 in mul1) echo wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1;; ernie) echo wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC;; esac; }
is_glm(){ [ "$1" != ernie ]; }
LOGPID=""
follow_log(){ docker logs -f "$1" > "$2" 2>&1 9>&- & LOGPID=$!; }
unfollow(){ [ -n "$LOGPID" ] && kill "$LOGPID" 2>/dev/null; LOGPID=""; }
wait_models(){ local t=0; until curl -sf --max-time 5 http://127.0.0.1:8001/v1/models >/dev/null 2>&1; do sleep 5; t=$((t+5))
  [ $t -ge 60 ] && ! docker ps -q -f "name=^$CC\$" | grep -q . && return 2; [ $t -ge $1 ] && return 1; done; return 0; }
stop_cute(){ docker ps -q -f "name=^$CC\$" | grep -q . && run "cd $S && ./stop.sh --config local/$(cfg ${1:-k6}).config"; unfollow; sleep 5; }
gpu_clear(){ nvidia-smi > $TEL/nvidia-smi-before-$1.txt 2>&1
  local o; o=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | grep . | grep -v -E 'snapd-desktop-integration|/desktop-app|gnome-shell|Xwayland|xdg-desktop-portal')
  [ -z "$o" ] || { log "compute apps on the GPUs before $1: $o"; return 1; }; return 0; }
wait_download(){ local r; r=$(repo $1); [ -z "$r" ] && return 0
  until grep -q "$r rc=" $R/logs/download.log 2>/dev/null; do sleep 60; done
  grep -q "$r rc=0" $R/logs/download.log || { log "download of $r failed"; return 1; }; log "$r downloaded"; return 0; }
smoke(){ local out m; m=$(curl -sf --max-time 15 http://127.0.0.1:8001/v1/models | $PY -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])")
  out=$(curl -sf --max-time 600 http://127.0.0.1:8001/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"'"$m"'","messages":[{"role":"user","content":"What is 7 times 6? Reply with the number only."}],"max_tokens":4096,"seed":1}' |
    $PY -c "import json,sys;d=json.load(sys.stdin);print(d['choices'][0]['message']['content'].strip()[-40:])")
  echo "$out" > $R/logs/$1.smoke.txt; case "$out" in *42*) log "smoke $1 passed: $out";; *) log "smoke $1 FAILED: $out"; return 1;; esac; }
CUR=""
TPID=""
on_exit(){ local rc=$?; [ -n "$TPID" ] && kill $TPID 2>/dev/null; [ -n "$CUR" ] && stop_cute $CUR; log "exit $rc"; }
trap on_exit EXIT; trap 'log interrupted; exit 130' INT TERM
$PY $R/freeze.py --verify || exit 2
log "frozen inputs verified"
nvidia-smi --query-gpu=timestamp,index,power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv -l 5 >> $TEL/gpu.csv 2>&1 9>&- & TPID=$!
ARMS=("$@"); [ ${#ARMS[@]} = 0 ] && ARMS=(k6 mul1 ernie)
for arm in "${ARMS[@]}"; do
  wait_download $arm || continue
  [ -f $R/STOP ] && { log "STOP file present"; exit 0; }
  gpu_clear $arm || exit 1
  CUR=$arm
  run "cd $S && ./run.sh --config local/$(cfg $arm).config --restart > $R/logs/$arm.start.log 2>&1" || { log "start $arm failed"; stop_cute $arm; CUR=""; continue; }
  follow_log $CC $R/logs/$arm.server.log
  wait_models 1800; rc=$?; [ $rc = 0 ] || { log "$arm not ready (rc $rc)"; stop_cute $arm; CUR=""; continue; }
  log "$arm ready; $(grep -o 'pool[^,]*tokens[^,]*' $R/logs/$arm.server.log | head -1)"
  smoke $arm || { stop_cute $arm; CUR=""; continue; }
  if is_glm $arm; then
    run "$PY $R/drivers/gate_r2.py $R/drivers/gate-r-conversations.json $R/gate/$arm.json" || log "gate R2 request failed on $arm (reported)"
    tok=$(sha256sum $(ls -d $HF_HOME/hub/models--wrldsuksgo2mars--GLM-5.3-Flash-EXL3-K4-$( [ $arm = k6 ] && echo Core-K6 || echo MC-MUL1)/snapshots/*/)tokenizer.json | cut -c1-64)
    if [ "$tok" = 19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d ]; then
      run "cd $R && $PY -B drivers/run_block_t_v8.py --engine v8 --arm C --label $arm-full --reps 0 1 --out $R/t/$arm-full.json >> $R/logs/block-t-$arm.log 2>&1" || log "Block T full $arm non-zero"
      run "cd $R && $PY -B drivers/run_block_t_v8.py --engine v8 --arm C --label $arm-drift --subset drift --out $R/t/$arm-drift.json >> $R/logs/block-t-$arm.log 2>&1" || log "Block T drift $arm non-zero"
    else log "tokenizer $tok differs from the K4 family: Block T skipped for $arm"; fi
    KW="--backend-kwargs '{\"chat_template_kwargs\":{\"clear_thinking\":false}}'"; GKW='{"enable_thinking": true}'
  else KW=""; GKW=""; fi
  for s in 1001 1002 1003; do n=$((s-1000))
    run "timeout 3600 $TEB --base-url http://127.0.0.1:8001/v1 --temperature 0 --max-turns 8 --timeout 900 --parallel 8 --hardmode --reference-date 2026-09-04 --seed $s $KW --json-file $R/tc/$arm-r$n.json --output-dir $R/tc/reports > $R/logs/tc-$arm-r$n.log 2>&1" || log "tool-eval $arm r$n non-zero"
  done
  if [ $arm != k6 ]; then
    run "$PY -I $R/drivers/sq_probe.py --base http://127.0.0.1:8001 --out $R/sq/$arm --passes 1 2 --concurrency 8 ${GKW:+--template-kwargs '$GKW'} > $R/logs/sq-$arm.log 2>&1" || log "SQ $arm non-zero"
  fi
  curl -s --max-time 10 http://127.0.0.1:8001/metrics > $R/logs/$arm.metrics.txt 2>/dev/null
  log "$arm server log error lines: $(sed 's/\x1b\[[0-9;]*m//g' $R/logs/$arm.server.log | grep -Ec ' ERROR |out of memory|panicked|Traceback|CUDA error')"
  stop_cute $arm; CUR=""
done
log "chain done"
