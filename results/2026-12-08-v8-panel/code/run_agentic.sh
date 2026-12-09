#!/bin/bash
# Agentic panel runner (BFCL v4 multi-turn subset, LOCA-bench 32K/128K x 3 env seeds).
# Written by the 2026-12-07 setup session and NOT run by it. Needs the endpoint up on :8001
# with the arm's recipe already serving; this script never starts or stops a server.
#
#   run_agentic.sh <bfcl|loca32k|loca128k> <ARM>          ARM: letters, digits, '-' (no '_' or '/')
#   e.g. systemd-run --user --collect --unit=agentic-bfcl-exlr8-k4 \
#          <runs>/2026-12-08-exlr8-v8/panel/run_agentic.sh bfcl exlr8-k4
#
# Frozen settings are the variables below; change them only before the first request of the panel.
P=<runs>/2026-12-08-exlr8-v8/panel
BASE=http://127.0.0.1:8001/v1
MODEL_ID=${PANEL_MODEL_ID:-zai-org/GLM-5.3-Flash}   # the chain sets it from /v1/models per arm (MUL1 and ERNIE serve their repo ids)
MAX_TOKENS=32768             # per request, both harnesses (LOCA upstream default)
BFCL_TEMPERATURE=0.001       # BFCL upstream default (bfcl_eval/__main__.py:108-110)
LOCA_MAX_CONTEXT=128000      # LOCA upstream default (loca/cli/commands/run.py:187-194), cl100k tokens
LOCA_MAX_RETRIES=3           # upstream 50; each retry of a 'length' finish is a full new generation
CONCURRENCY=8

SUB=$1
ARM=$2
if [[ ! "$ARM" =~ ^[A-Za-z0-9-]+$ ]]; then echo "ARM must match [A-Za-z0-9-]+" >&2; exit 2; fi

# Preflight: endpoint up and serving the expected id. (No set -e: every status query is checked here.)
models=$(curl -s --max-time 10 "$BASE/models")
rc=$?
if [ $rc -ne 0 ]; then echo "endpoint $BASE not reachable (curl rc=$rc)" >&2; exit 3; fi
if ! printf '%s' "$models" | grep -q "\"$MODEL_ID\""; then echo "served ids do not include $MODEL_ID: $models" >&2; exit 3; fi
date -Is
echo "sub=$SUB arm=$ARM models=$models"

case "$SUB" in
bfcl)
    cd "$P" || exit 4
    export BFCL_PROJECT_ROOT=$P/bfcl PANEL_ARM=$ARM PANEL_MODEL_ID=$MODEL_ID PANEL_BASE_URL=$BASE \
           PANEL_MAX_TOKENS=$MAX_TOKENS PANEL_SEED_BASE=panel-2026-12-08-bfcl HF_HUB_OFFLINE=1
    <tools>/bfcl/venv/bin/python -I bfcl_driver.py generate --model "$ARM" --run-ids \
        --num-threads $CONCURRENCY --temperature $BFCL_TEMPERATURE > "bfcl/generate-$ARM.log" 2>&1
    echo "generate rc=$?"
    <tools>/bfcl/venv/bin/python -I bfcl_driver.py evaluate --model "$ARM" \
        --test-category multi_turn_long_context,multi_turn_miss_param --partial-eval > "bfcl/evaluate-$ARM.log" 2>&1
    echo "evaluate rc=$?"
    python3 -I per_item.py bfcl "$P/bfcl" "$ARM" > "bfcl/per_item-$ARM.csv"
    echo "per_item rc=$?"
    ;;
loca32k|loca128k)
    SIZE=${SUB#loca}
    cd "$P/loca" || exit 4            # npx resolves the pinned MCP servers from ./node_modules: launch here
    . ./env.sh
    mkdir -p out
    export PANEL_ARM=$ARM PANEL_SEED_BASE=panel-2026-12-08-loca$SIZE \
           PANEL_REQUEST_LOG=$P/loca/out/$ARM-$SIZE.requests.jsonl LOCA_OPENAI_BASE_URL=$BASE
    python -I ../loca_driver.py run -c "$P/loca/configs/final_${SIZE}_3seed.json" -m "$MODEL_ID" \
        --output-dir "$P/loca/out/$ARM-$SIZE" --max-workers $CONCURRENCY --max-tokens $MAX_TOKENS \
        --max-context-size $LOCA_MAX_CONTEXT --max-retries $LOCA_MAX_RETRIES > "out/$ARM-$SIZE.log" 2>&1
    echo "loca rc=$?"
    python3 -I ../per_item.py loca "$P/loca/out/$ARM-$SIZE" "$ARM" > "out/per_item-$ARM-$SIZE.csv"
    echo "per_item rc=$?"
    ;;
*)
    echo "unknown subset: $SUB" >&2; exit 2 ;;
esac
date -Is
