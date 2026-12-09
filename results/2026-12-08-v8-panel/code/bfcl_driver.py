"""BFCL v4 driver for a local OpenAI-compatible chat endpoint with native tool calls.

Upstream (gorilla @6ea57973) is used unmodified. This file only:
  1. registers one model key in MODEL_CONFIG_MAPPING, pointing at a subclass of
     upstream's OpenAICompletionsHandler (api_inference/openai_completion.py);
  2. adds per-request max_tokens, seed and chat_template_kwargs, which upstream's
     _query_FC (openai_completion.py:79-94) does not send;
  3. builds the assistant history message explicitly, so whether prior-turn
     reasoning_content is resent is a recorded setting rather than an SDK side effect;
  4. appends one JSON line per HTTP request (seed, finish_reason, usage, sizes) to
     PANEL_REQUEST_LOG for paired / descriptive analysis;
  5. then hands argv to upstream's own CLI (bfcl_eval.__main__.cli).

Settings (environment):
  PANEL_ARM            registry key = result/score directory name. Letters, digits, '-'.
                       No '_' or '/': eval_runner.py:782 maps '_' back to '/'.
  PANEL_BASE_URL       default http://127.0.0.1:8001/v1
  PANEL_MODEL_ID       served model id; default: first id from GET {base}/models
  PANEL_MAX_TOKENS     per-request max_tokens (default 32768)
  PANEL_SEED_BASE      string folded into every per-request seed (default "panel-2026-12-08")
  PANEL_CHAT_TEMPLATE_KWARGS  JSON (default {"clear_thinking": false})
  PANEL_REASONING_HISTORY     keep | strip (default keep = what the stock handler does,
                              because openai-python re-serialises reasoning_content)
  PANEL_HTTP_TIMEOUT   seconds (default 3600); the SDK's own retries are disabled
  PANEL_REQUEST_LOG    JSONL path (default $BFCL_PROJECT_ROOT/requests-$PANEL_ARM.jsonl)
  PANEL_DRY_RUN=1      no HTTP at all: each request payload is written to
                       $PANEL_DRY_DIR/<id>.request.json and a canned empty answer is returned
"""
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.request

from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
from openai import OpenAI

ARM = os.environ.get("PANEL_ARM", "")
if not re.fullmatch(r"[A-Za-z0-9-]+", ARM):
    sys.exit("PANEL_ARM must be set to letters/digits/'-' only (no '_' or '/')")
BASE_URL = os.environ.get("PANEL_BASE_URL", "http://127.0.0.1:8001/v1").rstrip("/")
MAX_TOKENS = int(os.environ.get("PANEL_MAX_TOKENS", "32768"))
SEED_BASE = os.environ.get("PANEL_SEED_BASE", "panel-2026-12-08")
TEMPLATE_KWARGS = json.loads(os.environ.get("PANEL_CHAT_TEMPLATE_KWARGS", '{"clear_thinking": false}'))
REASONING_HISTORY = os.environ.get("PANEL_REASONING_HISTORY", "keep")
if REASONING_HISTORY not in ("keep", "strip"):
    sys.exit("PANEL_REASONING_HISTORY must be keep or strip")
HTTP_TIMEOUT = float(os.environ.get("PANEL_HTTP_TIMEOUT", "3600"))
DRY = os.environ.get("PANEL_DRY_RUN") == "1"
DRY_DIR = os.environ.get("PANEL_DRY_DIR", "")
PROJECT_ROOT = os.environ.get("BFCL_PROJECT_ROOT", "")
if not PROJECT_ROOT:
    sys.exit("BFCL_PROJECT_ROOT must be set (results, scores and the id file live there)")
LOG_PATH = os.environ.get("PANEL_REQUEST_LOG", os.path.join(PROJECT_ROOT, f"requests-{ARM}.jsonl"))
# Upstream's base __init__ builds a default OpenAI client before ours replaces it; it needs a key.
os.environ.setdefault("OPENAI_API_KEY", "EMPTY")


def served_model_id():
    if os.environ.get("PANEL_MODEL_ID"):
        return os.environ["PANEL_MODEL_ID"]
    if DRY:
        return "zai-org/GLM-5.3-Flash"
    with urllib.request.urlopen(BASE_URL + "/models", timeout=10) as r:
        return json.load(r)["data"][0]["id"]


def request_seed(test_id, n):
    """Distinct, reproducible seed per request: f(seed base, entry id, request index)."""
    digest = hashlib.sha256(f"{SEED_BASE}|{test_id}|{n}".encode()).hexdigest()
    return int(digest[:15], 16)  # < 2**60, fits the server's signed 64-bit seed


_log_lock = threading.Lock()
_ctx = threading.local()


def _log(record):
    with _log_lock:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class _Canned:
    """Minimal stand-in for a ChatCompletion in dry-run mode: an empty answer ends each turn."""

    class _Msg:
        role = "assistant"
        content = "DRY-RUN"
        tool_calls = None
        reasoning_content = ""

    class _Choice:
        finish_reason = "stop"

    class _Usage:
        prompt_tokens = 0
        completion_tokens = 0

    def __init__(self):
        self.choices = [self._Choice()]
        self.choices[0].message = self._Msg()
        self.usage = self._Usage()


class PanelFCHandler(OpenAICompletionsHandler):
    def __init__(self, model_name, temperature, registry_name, is_fc_model, **kwargs):
        super().__init__(model_name, temperature, registry_name, is_fc_model, **kwargs)
        # max_retries=0: every generation the server performs appears once in the request log.
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"), base_url=BASE_URL,
                             timeout=HTTP_TIMEOUT, max_retries=0)

    def inference(self, test_entry, include_input_log, exclude_state_log):
        _ctx.test_id = test_entry["id"]
        _ctx.n = 0
        return super().inference(test_entry, include_input_log, exclude_state_log)

    def _query_FC(self, inference_data):
        message = inference_data["message"]
        tools = inference_data["tools"]
        inference_data["inference_input_log"] = {"message": repr(message), "tools": tools}
        test_id, n = getattr(_ctx, "test_id", "unknown"), getattr(_ctx, "n", 0)
        _ctx.n = n + 1
        seed = request_seed(test_id, n)
        kwargs = {
            "messages": message,
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": MAX_TOKENS,
            "seed": seed,
            "extra_body": {"chat_template_kwargs": TEMPLATE_KWARGS},
        }
        if len(tools) > 0:
            kwargs["tools"] = tools
        _ctx.last = {"id": test_id, "n": n, "seed": seed}
        if DRY:
            body = {k: v for k, v in kwargs.items() if k != "extra_body"}
            body.update(kwargs["extra_body"])
            if DRY_DIR and n == 0:
                os.makedirs(DRY_DIR, exist_ok=True)
                with open(os.path.join(DRY_DIR, f"{test_id}.request.json"), "w", encoding="utf-8") as f:
                    json.dump(body, f, ensure_ascii=False, indent=1, default=str)
            return _Canned(), 0.0
        return self.generate_with_backoff(**kwargs)

    def _parse_query_response_FC(self, api_response):
        data = super()._parse_query_response_FC(api_response)
        msg = api_response.choices[0].message
        reasoning = getattr(msg, "reasoning_content", None)
        history = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            history["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]
        if REASONING_HISTORY == "keep" and isinstance(reasoning, str):
            history["reasoning_content"] = reasoning
        data["model_responses_message_for_chat_history"] = history
        if reasoning:
            data["reasoning_content"] = reasoning  # kept in the result file's inference log
        last = getattr(_ctx, "last", {})
        _log({
            "arm": ARM, "id": last.get("id"), "n": last.get("n"), "seed": last.get("seed"),
            "t": time.time(), "finish_reason": api_response.choices[0].finish_reason,
            "prompt_tokens": data["input_token"], "completion_tokens": data["output_token"],
            "reasoning_chars": len(reasoning or ""), "content_chars": len(msg.content or ""),
            "n_tool_calls": len(msg.tool_calls or []), "dry": DRY,
        })
        return data


MODEL_CONFIG_MAPPING[ARM] = ModelConfig(
    model_name=served_model_id(),
    display_name=f"{ARM} (FC)",
    url=BASE_URL,
    org="local",
    license="n/a",
    model_handler=PanelFCHandler,
    input_price=None,
    output_price=None,
    is_fc_model=True,
    underscore_to_dot=False,
)

if __name__ == "__main__":
    from bfcl_eval.__main__ import cli

    cli()
