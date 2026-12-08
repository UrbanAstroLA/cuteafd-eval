"""Shared definitions for the Decision-Driven Closure study (2026-11-18-decision-closure).

Self-contained adapter of `2026-11-10-context-probe/drivers/probelib.py` so no files in earlier
run folders are modified or polluted with bytecode. Reuses read-only:
  - `<run>/stage0/drivers/client.py` (SHA-256 prefix `232f9668`)
  - `<runs>/2026-11-10-context-probe/items/measured` (SHA-256 verified per item)
"""
from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import socket
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

sys.dont_write_bytecode = True

RUN = Path(os.environ.get("DC_RUN_ROOT", str(Path(__file__).resolve().parent.parent))).resolve()
PREV_PROBE = Path("<runs>/2026-11-10-context-probe")
ITEMS = PREV_PROBE / "items"
STAGE0 = Path("<run>/stage0")
DRIVERS0 = STAGE0 / "drivers"
K325_CLIENT_SHA256_PREFIX = "232f9668"
TOKENIZER = Path(
    "<hf-hub>/models--brandonmusic--GLM-5.3-Flash-tr3-4bpw/snapshots/"
    "a5fee929cf4888b1824323e33e8a19b60129e025/tokenizer.json"
)
TOKENIZER_SHA256 = "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"

BASE_URL = "http://127.0.0.1:8001"
KEY_FILE = str(RUN / "secrets" / "bench-api-key")

TEMPERATURE, TOP_P, TOP_K = 1.0, 0.95, -1
TEMPLATE_KWARGS = {"enable_thinking": True, "clear_thinking": False}
# Identical SALT and SEED_BASE to 2026-11-10-context-probe so Stage 2B requests pair 1-to-1
# by (item, length, rep, seed, nonce) with saved anchor, hqa, compact, exlr8-k4, and k325-fp8 receipts.
SALT = "CONTEXT-PROBE-2026-11-10"
SEED_BASE = {
    "single": 900_000_000,
    "turns": 910_000_000,
    "turncheck": 920_000_000,
    "depth": 930_000_000,
    "turncheck_v2": 940_000_000,
}
FAMILY_INDEX = {"ledger": 0, "join": 1, "trace": 2}
LENGTH_INDEX = {"4k": 0, "16k": 1, "64k": 2, "128k": 3}


def seed_for(kind: str, rep: int, family: str, index: int, length: str, turn: int = 0) -> int:
    assert 0 <= turn < 64 and 0 <= index < 1000 and 0 <= rep < 10
    ordinal = (FAMILY_INDEX[family] * 1000 + index) * 4 + LENGTH_INDEX[length]
    return SEED_BASE[kind] + rep * 1_000_000 + ordinal * 64 + turn


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def write_json_atomic(path: Path | str, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    os.replace(tmp, p)


def verify_frozen(run_root: Path | None = None) -> dict:
    root = (run_root or RUN).resolve()
    fz_path = root / "FROZEN.json"
    if not fz_path.exists():
        sys.exit(f"FROZEN.json missing at {fz_path}: measured requests require a frozen protocol")
    fz = json.loads(fz_path.read_text())
    bad = []
    for rel, want in fz.get("run_files_sha256", {}).items():
        target = root / rel
        if not target.exists() or sha256_file(target) != want:
            bad.append(f"run:{rel}")
    for abs_p, want in fz.get("external_inputs_sha256", {}).items():
        target = Path(abs_p)
        if not target.exists() or sha256_file(target) != want:
            bad.append(f"ext:{abs_p}")
    if bad:
        sys.exit(f"FROZEN.json mismatch on {len(bad)} entries: {bad[:5]}")
    return fz


class JsonlWriter:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", buffering=1)
        self._lock = threading.Lock()

    def write(self, obj: dict) -> None:
        line = json.dumps(obj, separators=(",", ":"))
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()

    def close(self) -> None:
        with self._lock:
            self._f.close()


def read_jsonl(path: Path | str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def stage0_client():
    if not sha256_file(DRIVERS0 / "client.py").startswith(K325_CLIENT_SHA256_PREFIX):
        sys.exit("reused Stage 0 client.py differs from recorded K3.25 prefix")
    if str(DRIVERS0) not in sys.path:
        sys.path.insert(0, str(DRIVERS0))
    import client  # noqa: E402
    return client


def read_key(path: str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return p.read_text().strip() or None


def headers(key: str | None) -> dict:
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def get_json(url: str, key: str | None = None, timeout: float = 60.0):
    req = urllib.request.Request(url, headers=headers(key))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def post_json(url: str, payload: dict, key: str | None = None, timeout: float = 1800.0):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), method="POST", headers=headers(key)
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:2000], time.perf_counter() - t0


def models_doc(base: str, key: str | None = None) -> dict:
    return get_json(base.rstrip("/") + "/v1/models", key)


def chat_body(model: str, messages: list[dict], max_tokens: int, seed: int, stream: bool = True) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "seed": int(seed),
        "stream": stream,
        "chat_template_kwargs": dict(TEMPLATE_KWARGS),
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    return body


def classify_error(e: BaseException) -> str:
    if isinstance(e, (socket.timeout, TimeoutError)):
        return "timeout"
    if isinstance(
        e,
        (
            ConnectionRefusedError,
            ConnectionResetError,
            BrokenPipeError,
            http.client.RemoteDisconnected,
        ),
    ):
        return "connection"
    return "exception"


def stream_chat(
    base: str,
    body: dict,
    *,
    key: str | None = None,
    read_timeout: float = 3600.0,
    stop_event: threading.Event | None = None,
) -> dict:
    u = urlparse(base)
    rec = {
        "status": None,
        "error_kind": None,
        "error": None,
        "http_status": None,
        "finish_reason": None,
        "usage": None,
        "chunks": 0,
        "ttft_s": None,
        "dur_s": None,
    }
    content, reasoning = [], []
    t_first = t_last = None
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=read_timeout)
    rec["wall_start"] = time.time()
    t0 = time.perf_counter()
    try:
        conn.request(
            "POST",
            (u.path.rstrip("/") or "") + "/v1/chat/completions",
            body=json.dumps(body),
            headers=headers(key),
        )
        resp = conn.getresponse()
        rec["http_status"] = resp.status
        if resp.status != 200:
            rec["status"], rec["error_kind"] = "error", "http"
            rec["error"] = f"HTTP {resp.status}: {resp.read()[:500]!r}"
            return rec
        for raw in resp:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            ev = json.loads(data)
            if ev.get("error"):
                rec["status"], rec["error_kind"] = "error", "stream"
                rec["error"] = f"stream error: {json.dumps(ev['error'])[:500]}"
                break
            if ev.get("usage"):
                rec["usage"] = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                txt = d.get("content") or ""
                rs = d.get("reasoning_content") or d.get("reasoning") or ""
                if txt or rs or d.get("tool_calls"):
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    rec["chunks"] += 1
                    content.append(txt)
                    reasoning.append(rs)
                if ch.get("finish_reason"):
                    rec["finish_reason"] = ch["finish_reason"]
            if stop_event is not None and stop_event.is_set():
                rec["status"], rec["error"] = "cancelled", "stopped by driver"
                break
    except Exception as e:
        rec["status"], rec["error_kind"], rec["error"] = "error", classify_error(e), repr(e)[:500]
    finally:
        try:
            if conn.sock is not None:
                conn.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        conn.close()
        t_end = time.perf_counter()
        rec["dur_s"] = round(t_end - t0, 4)
        if t_first is not None:
            rec["ttft_s"] = round(t_first - t0, 4)
        if rec["status"] is None:
            if rec["finish_reason"]:
                rec["status"] = "ok"
            else:
                rec["status"], rec["error_kind"] = "error", "incomplete"
                rec["error"] = rec["error"] or "stream ended without a finish reason"
        u2 = rec["usage"] or {}
        rec["prompt_tokens"] = u2.get("prompt_tokens")
        rec["completion_tokens"] = u2.get("completion_tokens")
        rec["reasoning_tokens"] = (u2.get("completion_tokens_details") or {}).get("reasoning_tokens")
        rec["cached_tokens"] = (u2.get("prompt_tokens_details") or {}).get(
            "cached_tokens", u2.get("prompt_cache_hit_tokens")
        )
        rec["finish_detail"] = u2.get("finish_detail")
        rec["prefix_cache_source"] = u2.get("prefix_cache_source")
        ct = rec["completion_tokens"]
        if ct and ct > 1 and t_first is not None and t_last is not None and t_last > t_first:
            rec["decode_tok_s"] = round((ct - 1) / (t_last - t_first), 3)
        else:
            rec["decode_tok_s"] = None
        rec["content"], rec["reasoning"] = "".join(content), "".join(reasoning)
    return rec


def finish_class(rec: dict) -> str:
    if rec.get("status") != "ok":
        return "error"
    fr, fd = rec.get("finish_reason"), rec.get("finish_detail")
    if fr == "stop":
        return "stop"
    if fr == "length":
        return "repetition" if fd == "repetition" else "cap"
    return f"other:{fr}"


def dump_index(dump_dir: Path | str | None) -> dict[int, Path]:
    d = Path(dump_dir) if dump_dir else None
    if d is None or not (d / "manifest.jsonl").exists():
        return {}
    return {
        int(m["position"]): d / m["file"]
        for m in map(json.loads, (d / "manifest.jsonl").read_text().splitlines())
    }


def read_logprob_row(path: Path | str):
    import numpy as np

    raw = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    meta = json.loads(raw[8 : 8 + n])["log_probs"]
    if meta["dtype"] != "F32":
        raise ValueError(f"{path}: dtype {meta['dtype']}")
    lo, hi = meta["data_offsets"]
    return np.frombuffer(raw, dtype="<f4", count=(hi - lo) // 4, offset=8 + n + lo).astype("float64")


def exact_kl_and_metrics(file_ref: Path | str, file_cand: Path | str, target_id: int | None = None) -> dict:
    """Exact float64 KL(ref || cand), KL(cand || ref), top-1 match, and excess NLL on target_id."""
    import numpy as np

    l_ref = read_logprob_row(file_ref)
    l_cand = read_logprob_row(file_cand)
    p_ref = np.exp(l_ref)
    p_cand = np.exp(l_cand)
    keep_r = p_ref > 0
    keep_c = p_cand > 0
    kl_fwd = float(np.sum(p_ref[keep_r] * (l_ref[keep_r] - l_cand[keep_r])))
    kl_rev = float(np.sum(p_cand[keep_c] * (l_cand[keep_c] - l_ref[keep_c])))
    a_ref = int(np.argmax(l_ref))
    a_cand = int(np.argmax(l_cand))
    out = {
        "kl_ref_to_cand": max(kl_fwd, 0.0),
        "kl_cand_to_ref": max(kl_rev, 0.0),
        "argmax_ref": a_ref,
        "argmax_cand": a_cand,
        "top1_equal": a_ref == a_cand,
    }
    if target_id is not None:
        out["nll_ref"] = float(-l_ref[target_id])
        out["nll_cand"] = float(-l_cand[target_id])
        out["excess_nll"] = float((-l_cand[target_id]) - (-l_ref[target_id]))
    return out


def lumped_kl(top_a: list, top_b: list) -> tuple[float, int]:
    lb = {int(i): lp for i, lp in top_b}
    pa_sum = pb_sum = kl = 0.0
    kept = 0
    for i, la in top_a:
        if int(i) not in lb:
            continue
        kept += 1
        pa, pb = math.exp(la), math.exp(lb[int(i)])
        pa_sum, pb_sum = pa_sum + pa, pb_sum + pb
        kl += pa * (la - lb[int(i)])
    ta, tb = max(1.0 - pa_sum, 0.0), max(1.0 - pb_sum, 1e-12)
    if ta > 1e-12:
        kl += ta * math.log(ta / tb)
    return max(kl, 0.0), kept
