# Source before any LOCA-bench command:  . <runs>/2026-12-08-exlr8-v8/panel/loca/env.sh
# Every runtime dependency resolves locally and offline; nothing here is persistent configuration.
# The uv/uvx/npx settings live in <tools>/loca-bench/shim-bin, not here: MCP servers are
# spawned with a reduced environment (PATH survives, UV_*/NPM_* would not).
T=<tools>/loca-bench
export PATH="$T/shim-bin:$T/node-bin:$T/venv/bin:$PATH"
export TIKTOKEN_CACHE_DIR="$T/tiktoken-cache"   # cl100k_base, upstream's context accounting
export HF_HUB_OFFLINE=1
export LOCA_OPENAI_API_KEY=EMPTY
export LOCA_OPENAI_BASE_URL=http://127.0.0.1:8001/v1
unset T
