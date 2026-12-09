"""LOCA-bench driver: upstream `loca run` (LOCA-bench @8b6fac49) with a recorded request layer.

Upstream code is not modified. Before handing argv to upstream's CLI (loca.cli.main.app), this
file replaces three module attributes of inference.run_react, in-process; worker processes
inherit them through fork (ProcessPoolExecutor, run_react.py:2875, Linux default start method):

  run_react.requests                 -> shim whose .post():
        * adds a per-request `seed` (upstream sends none: run_react.py:328-334) derived from
          (seed base, task name, env seed, step, attempt), so every request -- including
          upstream's silent retries -- has a distinct, recorded seed;
        * adds `chat_template_kwargs` (default {"clear_thinking": false});
        * replaces upstream's hard-coded 60 s HTTP timeout (run_react.py:628), which is
          shorter than one long thinking turn and would make upstream resend the request;
        * optionally overrides temperature/top_p (upstream hard-codes 1.0/1.0: run_react.py:1310);
        * appends one JSON line per HTTP attempt to PANEL_REQUEST_LOG.
  run_react.run_single_task          -> sets the task context, then calls the original.
  run_react.make_aihubmix_api_request -> counts steps, then calls the original.

Settings (environment):
  PANEL_ARM, PANEL_SEED_BASE (default "panel-2026-12-08"),
  PANEL_CHAT_TEMPLATE_KWARGS (JSON, default {"clear_thinking": false}),
  PANEL_HTTP_TIMEOUT (seconds, default 3600), PANEL_TEMPERATURE / PANEL_TOP_P (unset = upstream 1.0/1.0),
  PANEL_REQUEST_LOG (JSONL path, required),
  PANEL_DRY_RUN=1 + PANEL_DRY_DIR: no HTTP; the first request of every task is written to
  PANEL_DRY_DIR/<task>-seed<env seed>.request.json and a canned text answer ("DRY-RUN") is
  returned, which ends the episode through upstream's own evaluation path (reward expected 0).
"""
import hashlib
import inspect
import json
import os
import sys
import time

SRC = "<tools>/loca-bench/src"
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import requests as _real_requests  # noqa: E402

import inference.run_react as rr  # noqa: E402

ARM = os.environ.get("PANEL_ARM", "unset")
SEED_BASE = os.environ.get("PANEL_SEED_BASE", "panel-2026-12-08")
TEMPLATE_KWARGS = json.loads(os.environ.get("PANEL_CHAT_TEMPLATE_KWARGS", '{"clear_thinking": false}'))
HTTP_TIMEOUT = float(os.environ.get("PANEL_HTTP_TIMEOUT", "3600"))
TEMPERATURE = os.environ.get("PANEL_TEMPERATURE")
TOP_P = os.environ.get("PANEL_TOP_P")
LOG_PATH = os.environ.get("PANEL_REQUEST_LOG")
DRY = os.environ.get("PANEL_DRY_RUN") == "1"
DRY_DIR = os.environ.get("PANEL_DRY_DIR", "")
if not LOG_PATH:
    sys.exit("PANEL_REQUEST_LOG must be set")

_ctx = {"task": None, "env_seed": None, "run_id": None, "step": 0, "attempt": 0}


def _log(record):
    line = (json.dumps(record, ensure_ascii=False) + "\n").encode()
    fd = os.open(LOG_PATH, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def request_seed(task, env_seed, step, attempt):
    digest = hashlib.sha256(f"{SEED_BASE}|{task}|{env_seed}|{step}|{attempt}".encode()).hexdigest()
    return int(digest[:15], 16)


class _CannedResponse:
    status_code = 200

    def __init__(self):
        self.text = json.dumps({
            "id": "dry", "object": "chat.completion", "model": "dry",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "DRY-RUN", "reasoning_content": ""}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        })

    def json(self):
        return json.loads(self.text)


class _RequestsShim:
    """Stands in for the `requests` module inside run_react; only .post is intercepted."""

    exceptions = _real_requests.exceptions

    def __getattr__(self, name):
        return getattr(_real_requests, name)

    def post(self, url, headers=None, json=None, timeout=None, **kw):  # noqa: A002 - mirrors requests
        _ctx["attempt"] += 1
        body = dict(json or {})
        seed = request_seed(_ctx["task"], _ctx["env_seed"], _ctx["step"], _ctx["attempt"])
        body["seed"] = seed
        body["chat_template_kwargs"] = {**body.get("chat_template_kwargs", {}), **TEMPLATE_KWARGS}
        if TEMPERATURE is not None:
            body["temperature"] = float(TEMPERATURE)
        if TOP_P is not None:
            body["top_p"] = float(TOP_P)
        rec = {"arm": ARM, "task": _ctx["task"], "env_seed": _ctx["env_seed"], "run_id": _ctx["run_id"],
               "step": _ctx["step"], "attempt": _ctx["attempt"], "seed": seed, "t0": time.time(),
               "n_messages": len(body.get("messages", [])), "max_tokens": body.get("max_tokens"),
               "temperature": body.get("temperature"), "top_p": body.get("top_p"), "dry": DRY}
        if DRY:
            if DRY_DIR and _ctx["step"] == 1 and _ctx["attempt"] == 1:
                os.makedirs(DRY_DIR, exist_ok=True)
                path = os.path.join(DRY_DIR, f"{_ctx['task']}-seed{_ctx['env_seed']}.request.json")
                with open(path, "w", encoding="utf-8") as f:
                    __import__("json").dump(body, f, ensure_ascii=False, indent=1)
            rec.update(status=200, finish_reason="stop")
            _log(rec)
            return _CannedResponse()
        try:
            r = _real_requests.post(url, headers=headers, json=body, timeout=HTTP_TIMEOUT, **kw)
        except Exception as e:  # upstream handles Timeout/ConnectionError and retries
            rec.update(error=type(e).__name__, latency=time.time() - rec["t0"])
            _log(rec)
            raise
        rec.update(status=r.status_code, latency=time.time() - rec["t0"])
        try:
            res = r.json()
            ch = res["choices"][0]
            msg = ch.get("message", {})
            u = res.get("usage", {}) or {}
            rec.update(finish_reason=ch.get("finish_reason"), prompt_tokens=u.get("prompt_tokens"),
                       completion_tokens=u.get("completion_tokens"),
                       reasoning_chars=len(msg.get("reasoning_content") or ""),
                       content_chars=len(msg.get("content") or ""),
                       n_tool_calls=len(msg.get("tool_calls") or []))
        except Exception:
            rec.update(body_head=r.text[:300])
        _log(rec)
        return r


_orig_run_single_task = rr.run_single_task
_orig_request = rr.make_aihubmix_api_request
_sig = inspect.signature(_orig_run_single_task)


def run_single_task(*args, **kwargs):
    b = _sig.bind(*args, **kwargs)
    _ctx.update(task=b.arguments.get("config_name") or f"config{b.arguments['config_id']}",
                env_seed=b.arguments["env_params"].get("seed"), run_id=b.arguments["run_id"],
                step=0, attempt=0)
    return _orig_run_single_task(*args, **kwargs)


def make_aihubmix_api_request(*args, **kwargs):
    _ctx["step"] += 1
    _ctx["attempt"] = 0
    return _orig_request(*args, **kwargs)


# Same module and qualified name as the originals, so ProcessPoolExecutor can pickle them by reference.
for fn in (run_single_task, make_aihubmix_api_request):
    fn.__module__ = rr.__name__
rr.run_single_task = run_single_task
rr.make_aihubmix_api_request = make_aihubmix_api_request
rr.requests = _RequestsShim()

if __name__ == "__main__":
    from loca.cli.main import app

    app()
