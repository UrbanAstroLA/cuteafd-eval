#!/usr/bin/env bash
# Build export needs a free GPU: stop the machine's usual serving setup, build, freeze, stage 1, analyse.
# Any failure before stage 1 restores the machine's usual serving setup; stage 1 restores on its own exit trap.
R=<runs>/2026-11-19-fp8c-scale-rule-validation
LOG=$R/logs/chain.log
log(){ echo "$(date -Is) $*" | tee -a "$LOG"; }
fail(){ log "FAIL: $*; restoring the machine's usual serving setup"; "$R/run_validation.sh" restore >> "$LOG" 2>&1; log "restore exit $?"; exit 1; }
log "stopping the machine's usual serving setup for the WIP export"
(cd <vllm-stack> && ./stop.sh) >> "$LOG" 2>&1; sleep 5
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader >> "$LOG"
(cd <stacks>/cuteafd-v5-scale-rule && ./wip.sh --slot scale-rule --role coordinator \
   --config local/glm53-flash-exl3-k4-core-k6-hqa-2rtx.config) > "$R/logs/wip-build.log" 2>&1
rc=$?; log "wip build exit $rc"; [ "$rc" = 0 ] || fail "wip build"
(cd <stacks>/cuteafd-v5-scale-rule && ./run.sh --config local/glm53-flash-exl3-k4-core-k6-hqa-2rtx-score.config \
   --wip scale-rule --set ATTENTION_MODE=fp8-compact --set FP8_SCALES=pow2 --dry-run) > "$R/logs/launch-dryrun.log" 2>&1
rc=$?; log "launch dry-run exit $rc"; [ "$rc" = 0 ] || fail "launch dry-run"
[ -f "$R/FROZEN.json" ] || { python3 "$R/freeze.py" >> "$LOG" 2>&1 || fail "freeze"; }
log "frozen; first request follows"
"$R/run_validation.sh" stage1; rc=$?; log "stage1 exit $rc"
<venv>/bin/python -B "$R/analysis/analyze.py" > "$R/logs/analyze.log" 2>&1; log "analyze exit $?"
log "chain done"
