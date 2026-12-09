#!/usr/bin/env bash
# Stage 1: tool-eval hard x3 on the running EXLR8 launch, then stop CuteAFD (eval runs leave :8001 down).
R=<runs>/2026-12-08-exlr8-v8; S=<stacks>/cuteafd-v8; TEB=<tool-eval-bench>/.venv/bin/tool-eval-bench
trap '(cd $S && ./stop.sh --config local/glm53-flash-exlr8-k4-2rtx.config) > $R/logs/stop.log 2>&1; echo "$(date -Is) stopped rc=$?"' EXIT
docker logs -f cuteafd-coordinator-local-v8 > $R/logs/server.log 2>&1 & LP=$!
for s in 1001 1002 1003; do n=$((s-1000))
  echo "$(date -Is) tool-eval r$n"
  timeout 3600 $TEB --base-url http://127.0.0.1:8001/v1 --temperature 0 --max-turns 8 --timeout 900 --parallel 8 --hardmode \
    --reference-date 2026-09-04 --seed $s --backend-kwargs '{"chat_template_kwargs":{"clear_thinking":false}}' \
    --json-file $R/tc/exlr8-r$n.json --output-dir $R/tc/reports > $R/logs/tc-r$n.log 2>&1; echo "  exit $?"
done
kill $LP 2>/dev/null
