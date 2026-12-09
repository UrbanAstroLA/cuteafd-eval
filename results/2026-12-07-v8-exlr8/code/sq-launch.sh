#!/usr/bin/env bash
# SQ x2 on EXLR8 K4, CuteAFD v8.0.0. Protocol v1 exactly as the v8 study's mul1 arm: same driver
# (copied byte-identical from runs/2026-12-07-cuteafd-v8/drivers/sq_probe.py), T1.0 top_p 0.95, max_tokens 327,680, seeds
# 1234/1235, c8, {"enable_thinking": true}. Own launch after the panel chain (keeps the frozen panel untouched). No `set -e`;
# CuteAFD stopped on every exit path; :8001 left down.
R=<runs>/2026-12-08-exlr8-v8; S=<stacks>/cuteafd-v8; CFG=local/glm53-flash-exlr8-k4-2rtx.config; LOG=$R/logs/sq-exlr8.log
CC=cuteafd-coordinator-local-v8; export HF_HOME=<hf-home>
log(){ echo "$(date -Is) $*" | tee -a "$LOG"; }
while systemctl --user is-active -q panel-chain; do sleep 120; done
log "panel chain inactive; starting"
cmp -s $R/sq/sq_probe.py <runs>/2026-12-07-cuteafd-v8/drivers/sq_probe.py || { log "driver differs from the v8 study copy"; exit 2; }
o=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep . | grep -v -E 'snapd-desktop|/desktop-app|gnome-shell|Xwayland|xdg-desktop')
[ -z "$o" ] || { log "GPU busy: $o"; exit 1; }
systemctl --user is-active -q sparknestd || { log "sparknestd not active"; exit 1; }
trap '(cd $S && ./stop.sh --config $CFG) >> $LOG 2>&1; [ -n "$LP" ] && kill $LP 2>/dev/null; log "stopped; exit"' EXIT
(cd $S && CUTEAFD_NAMESPACE_ROOT=<stacks>/sparknest/mnt ./run.sh --config $CFG --restart) > $R/logs/sq-exlr8.start.log 2>&1 || { log "start failed"; exit 1; }
docker logs -f $CC > $R/logs/sq-exlr8.server.log 2>&1 & LP=$!
t=0; until curl -sf -m 5 http://127.0.0.1:8001/v1/models >/dev/null; do sleep 5; t=$((t+5)); [ $t -ge 1800 ] && { log "not ready"; exit 1; }; done
log "ready after launch"
python3 -I $R/sq/sq_probe.py --base http://127.0.0.1:8001 --out $R/sq/exlr8-k4 --passes 1 2 --concurrency 8 --template-kwargs '{"enable_thinking": true}' > $R/logs/sq-exlr8-probe.log 2>&1
log "probe exit $?; loop aborts in server log: $(grep -c 'loop abort' $R/logs/sq-exlr8.server.log)"
