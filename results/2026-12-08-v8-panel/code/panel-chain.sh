#!/usr/bin/env bash
# Panel chain (PANEL-PROTOCOL.md): arms mul1 -> exlr8-k4 -> ernie on CuteAFD v8.0.0, one launch per arm:
# MRCR 8-needle x2 passes, BFCL v4 multi-turn subset, LOCA-bench 32K then 128K. No `set -e`; CuteAFD stopped on every exit
# path; :8001 left down at exit.   ./panel-chain.sh [arm ...]
R=<runs>/2026-12-08-exlr8-v8; P=$R/panel; S=<stacks>/cuteafd-v8; LOG=$R/logs/panel-chain.log
CC=cuteafd-coordinator-local-v8; export HF_HOME=<hf-home>
mkdir -p $R/logs $P/mrcr
exec 9>"$R/.panel.lock"; flock -n 9 || { echo "panel chain already running"; exit 75; }
log(){ echo "$(date -Is) $*" | tee -a "$LOG"; }
run(){ log "+ $*"; bash -c "$*" 9>&-; local rc=$?; log "  exit $rc"; return $rc; }
cfg(){ case $1 in mul1) echo glm53-flash-exl3-k4-mc-mul1-k8-2rtx;; exlr8-k4) echo glm53-flash-exlr8-k4-2rtx;;
                  ernie) echo ernie55-flash-exl3-k4-mc-k8-2rtx-hc0;; esac; }
ns(){ [ "$1" = exlr8-k4 ] && echo <stacks>/sparknest/mnt; }
kw(){ [ "$1" = ernie ] && echo '{}' || echo '{"clear_thinking": false}'; }
LOGPID=""; CUR=""
stop_cute(){ docker ps -aq -f "name=^$CC\$" | grep -q . && run "cd $S && ./stop.sh --config local/$(cfg $1).config"; [ -n "$LOGPID" ] && kill $LOGPID 2>/dev/null; LOGPID=""; sleep 5; }
on_exit(){ local rc=$?; [ -n "$CUR" ] && stop_cute $CUR; log "exit $rc"; }
trap on_exit EXIT; trap 'log interrupted; exit 130' INT TERM
cd $R && sha256sum -c --quiet PANEL-FROZEN.sha256 || { log "frozen inputs changed"; exit 2; }
log "frozen inputs verified"
ARMS=("$@"); [ ${#ARMS[@]} = 0 ] && ARMS=(mul1 exlr8-k4 ernie)
for arm in "${ARMS[@]}"; do
  [ -f $R/STOP ] && { log "STOP file present"; exit 0; }
  o=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep . | grep -v -E 'snapd-desktop|/desktop-app|gnome-shell|Xwayland|xdg-desktop')
  [ -z "$o" ] || { log "GPU busy before $arm: $o"; exit 1; }
  if [ "$arm" = exlr8-k4 ]; then systemctl --user is-active -q sparknestd || { log "sparknestd not active"; continue; }; fi
  CUR=$arm
  run "cd $S && CUTEAFD_NAMESPACE_ROOT=$(ns $arm) ./run.sh --config local/$(cfg $arm).config --restart > $R/logs/panel-$arm.start.log 2>&1" || { log "start $arm failed"; stop_cute $arm; CUR=""; continue; }
  docker logs -f $CC > $R/logs/panel-$arm.server.log 2>&1 9>&- & LOGPID=$!
  t=0; until curl -sf -m 5 http://127.0.0.1:8001/v1/models >/dev/null; do sleep 5; t=$((t+5)); [ $t -ge 1800 ] && break; done
  M=$(curl -sf -m 10 http://127.0.0.1:8001/v1/models | python3 -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])")
  [ -n "$M" ] || { log "$arm not ready"; stop_cute $arm; CUR=""; continue; }
  out=$(curl -sf -m 600 http://127.0.0.1:8001/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"'"$M"'","messages":[{"role":"user","content":"What is 7 times 6? Reply with the number only."}],"max_tokens":4096,"seed":1}' | python3 -c "import json,sys;print(json.load(sys.stdin)['choices'][0]['message']['content'].strip()[-20:])")
  case "$out" in *42*) log "$arm ready ($M), smoke passed";; *) log "smoke $arm FAILED: $out"; stop_cute $arm; CUR=""; continue;; esac
  run "python3 -I $P/panel_longctx.py --bench mrcr --base http://127.0.0.1:8001 --out $P/mrcr/$arm --passes 1 2 --concurrency 8 > $R/logs/panel-mrcr-$arm.log 2>&1" || log "MRCR $arm non-zero"
  for sub in bfcl loca32k loca128k; do
    run "PANEL_MODEL_ID='$M' PANEL_CHAT_TEMPLATE_KWARGS='$(kw $arm)' timeout 21600 $P/run_agentic.sh $sub $arm > $R/logs/panel-$sub-$arm.log 2>&1" || log "$sub $arm non-zero"
  done
  curl -s -m 10 http://127.0.0.1:8001/metrics > $R/logs/panel-$arm.metrics.txt 2>/dev/null
  log "$arm server log error lines: $(sed 's/\x1b\[[0-9;]*m//g' $R/logs/panel-$arm.server.log | grep -Ec ' ERROR |out of memory|panicked|CUDA error') loop aborts: $(grep -c 'loop abort' $R/logs/panel-$arm.server.log)"
  stop_cute $arm; CUR=""
done
log "panel chain done"
