#!/usr/bin/env python3
"""Long-context panel driver (MRCR 8-needle, Graphwalks, Oolong-synth) against one OpenAI-compatible endpoint.
Standard library only. Mirrors runs/2026-12-07-cuteafd-v8/drivers/sq_probe.py (records, texts, metrics sampler).

    python3 -I panel_longctx.py --bench {mrcr,graphwalks,oolong} --base http://127.0.0.1:8001/v1 --out <arm_dir>/<bench> \
        --passes 1 2 [--concurrency 8] [--items ID ...] [--dry-run]

Inputs: items/<bench>.json (frozen list, gold, GLM token counts) and prompts/<bench>.jsonl.gz (messages), built by
prep/build_items.py. Both are hash-checked before the first request (prompts file sha256 + per-item messages sha256).
Sampling: SAMPLING (temperature 1.0, top_p 0.95 = SQ protocol v1), nothing else; MAX_TOKENS per bench; seed 1233 + pass,
the same for every arm, so arms pair by (pass, item). No chat_template_kwargs: the checkpoint template's default
(thinking on, "Reasoning Effort: Max"). Streamed; usage requested via stream_options.
--base may end in /v1 or not. --dry-run writes every request body to <out>/dry-run-requests.jsonl.gz and sends nothing
(no /v1/models call; model = --model). Resumable: (pass, item) rows with status ok are skipped. Touch <out>/STOP to
drain and exit. A sampler thread records /metrics every 30 s to <out>/metrics.jsonl.

Per reply (descriptive; set before the first request):
  finish_class   stop | cap (finish_reason length) | cap_loop (cap with tail zlib ratio < 0.15) | error | other:*
  outcome        answered (content non-empty) | empty (stop, no content) | unfinished (cap / cap_loop) | error
  think_closed   content present (the server's reasoning parser split off a closed think block)
  clamp_risk     prompt_tokens + max_tokens > --context-limit (the engine would silently lower the output budget)
  prompt_tokens_delta  server prompt_tokens minus the frozen GLM count (template/tokenizer drift check; expect 0)
  cached_tokens  usage.prompt_tokens_details.cached_tokens (CuteAFD also: prompt_cache_hit_tokens, prefix_cache_source)
Scoring is not done here (score_longctx.py); only `content` is scored there, never reasoning.
"""
import argparse, gzip, hashlib, json, os, re, threading, time, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLING = {"temperature": 1.0, "top_p": 0.95}                       # frozen; SQ protocol v1
MAX_TOKENS = {"mrcr": 262144, "graphwalks": 327680, "oolong": 327680}  # see SETUP-LONGCTX.md section 4
CONTEXT_LIMIT = 524288                                               # MAX_CONTEXT_TOKENS in the v8 GLM configs
SEED_BASE = 1233
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
LOCK = threading.Lock()
METRICS = ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
           "vllm:gpu_cache_usage_perc", "vllm:num_preemptions_total", "vllm:generation_tokens_total",
           "vllm:prompt_tokens_total", "vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_draft_tokens_total",
           "vllm:spec_decode_num_accepted_tokens_total", "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def msg_sha(messages):
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def load(bench):
    meta = json.load(open(os.path.join(HERE, "items", f"{bench}.json")))
    pf = os.path.join(HERE, meta["prompts_file"]["path"])
    assert sha_file(pf) == meta["prompts_file"]["sha256"], "prompts file changed since freeze"
    msgs = {}
    with gzip.open(pf, "rt") as f:
        for line in f:
            d = json.loads(line)
            msgs[d["id"]] = d["messages"]
    items = []
    for it in meta["items"]:
        assert msg_sha(msgs[it["id"]]) == it["messages_sha256"], it["id"]
        items.append(it)
    return meta, items, msgs


def safe(item_id):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", item_id)


def tail_zlib(text, n):
    t = text[-n:].encode()
    return round(len(zlib.compress(t)) / len(t), 4) if t else None


def cjk_frac(text):
    return round(len(CJK.findall(text)) / len(text), 4) if text else None


def scrape(root):
    out = {}
    try:
        for line in urllib.request.urlopen(root + "/metrics", timeout=10).read().decode().splitlines():
            if line.startswith("#"):
                continue
            name = line.split("{", 1)[0].split(" ", 1)[0]
            if name in METRICS:
                out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return out


def sampler(root, out, stop):
    with open(os.path.join(out, "metrics.jsonl"), "a") as f:
        while not stop.is_set():
            f.write(json.dumps({"t": time.time(), **scrape(root)}) + "\n"); f.flush()
            stop.wait(30)
        f.write(json.dumps({"t": time.time(), "final": True, **scrape(root)}) + "\n")


def body_for(bench, model, p, messages):
    return {"model": model, "messages": messages, **SAMPLING, "max_tokens": MAX_TOKENS[bench], "seed": SEED_BASE + p,
            "stream": True, "stream_options": {"include_usage": True}}


def one(bench, root, model, p, item, messages, out):
    body = body_for(bench, model, p, messages)
    rec = {"bench": bench, "pass": p, "item": item["id"], "seed": body["seed"], "messages_sha256": item["messages_sha256"],
           "window": item.get("context_window_id"), "stratum": item.get("bin") or item.get("problem_type") or item.get("task_group"),
           "expected_prompt_tokens": item["glm_prompt_tokens"], "max_tokens": body["max_tokens"],
           "sampling": SAMPLING, "status": None, "error": None, "finish_reason": None, "usage": None, "wall_start": time.time()}
    reasoning, content = [], []
    t0 = time.perf_counter(); t_first = t_last = t_content = None; chunks = 0
    req = urllib.request.Request(root + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=14400) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("error"):
                    rec["status"], rec["error"] = "error", "stream: " + json.dumps(ev["error"])[:400]
                    break
                if ev.get("usage"):
                    rec["usage"] = ev["usage"]
                for ch in ev.get("choices") or []:
                    dl = ch.get("delta") or {}
                    rs = dl.get("reasoning_content") or dl.get("reasoning") or ""
                    tx = dl.get("content") or ""
                    if rs or tx:
                        now = time.perf_counter(); t_first = t_first or now; t_last = now; chunks += 1
                        if tx and t_content is None:
                            t_content = now
                        reasoning.append(rs); content.append(tx)
                    if ch.get("finish_reason"):
                        rec["finish_reason"] = ch["finish_reason"]
    except Exception as exc:
        rec["status"], rec["error"] = "error", f"{type(exc).__name__}: {exc}"[:400]
    rec["dur_s"] = round(time.perf_counter() - t0, 2)
    rec["ttft_s"] = round(t_first - t0, 3) if t_first else None
    rec["think_s"] = round(t_content - t0, 2) if t_content else None
    if rec["status"] is None:
        rec["status"] = "ok" if rec["finish_reason"] else "error"
        if rec["status"] == "error":
            rec["error"] = "stream ended without a finish reason"
    u = rec["usage"] or {}
    rec["prompt_tokens"], rec["completion_tokens"] = u.get("prompt_tokens"), u.get("completion_tokens")
    rec["cached_tokens"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens", u.get("prompt_cache_hit_tokens"))
    rec["prefix_cache_source"] = u.get("prefix_cache_source")
    rec["prompt_tokens_delta"] = (rec["prompt_tokens"] - item["glm_prompt_tokens"]) if rec["prompt_tokens"] is not None else None
    rec["clamp_risk"] = (rec["prompt_tokens"] or item["glm_prompt_tokens"]) + body["max_tokens"] > CONTEXT_LIMIT
    ct = rec["completion_tokens"]
    rec["decode_tok_s"] = round((ct - 1) / (t_last - t_first), 2) if ct and t_first and t_last and t_last > t_first else None
    rtext, ctext = "".join(reasoning), "".join(content)
    fr = rec["finish_reason"]
    z30 = tail_zlib(rtext + ctext, 30000)
    if rec["status"] != "ok":
        cls = "error"
    elif fr == "stop":
        cls = "stop"
    elif fr == "length":
        cls = "cap_loop" if (z30 or 1) < 0.15 else "cap"
    else:
        cls = f"other:{fr}"
    outcome = ("error" if cls == "error" else "unfinished" if cls != "stop" else "empty" if not ctext.strip() else "answered")
    rec.update({"finish_class": cls, "outcome": outcome, "chunks": chunks, "reasoning_chars": len(rtext),
                "content_chars": len(ctext), "reasoning_present": bool(rtext), "think_closed": bool(ctext.strip()),
                "tail_zlib_30k": z30, "tail_zlib_4k": tail_zlib(rtext + ctext, 4000),
                "cjk_frac_tail": cjk_frac(rtext[-30000:]), "cjk_frac_answer": cjk_frac(ctext),
                "response_sha256": hashlib.sha256(ctext.encode()).hexdigest()})
    tdir = os.path.join(out, "texts", f"p{p}"); os.makedirs(tdir, exist_ok=True)
    with gzip.open(os.path.join(tdir, f"{safe(item['id'])}.json.gz"), "wt") as f:
        json.dump({"bench": bench, "pass": p, "item": item["id"], "seed": body["seed"], "reasoning": rtext, "content": ctext}, f)
    with LOCK, open(os.path.join(out, "requests.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=sorted(MAX_TOKENS))
    ap.add_argument("--base", required=True, help="http://127.0.0.1:8001 or http://127.0.0.1:8001/v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--items", nargs="*", default=None, help="subset of item ids (default: all frozen items)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", default=None, help="dry run: model id to write (live: taken from /v1/models)")
    a = ap.parse_args()
    root = re.sub(r"/v1/?$", "", a.base.rstrip("/"))
    os.makedirs(a.out, exist_ok=True)
    meta, items, msgs = load(a.bench)
    if a.items is not None:
        want = set(a.items); items = [it for it in items if it["id"] in want]
        assert len(items) == len(want), "unknown item id"
    jobs_all = [(p, it) for p in a.passes for it in items]
    frozen = {"bench": a.bench, "items_file": f"items/{a.bench}.json", "items_sha256": sha_file(os.path.join(HERE, "items", f"{a.bench}.json")),
              "driver_sha256": sha_file(os.path.abspath(__file__)), "sampling": SAMPLING, "max_tokens": MAX_TOKENS[a.bench],
              "seeds": {p: SEED_BASE + p for p in a.passes}, "context_limit_assumed": CONTEXT_LIMIT, "n_items": len(items),
              "chat_template_kwargs": None, "concurrency": a.concurrency}

    if a.dry_run:
        model = a.model or "DRY-RUN-MODEL"
        path = os.path.join(a.out, "dry-run-requests.jsonl.gz")
        n_bytes = 0
        with gzip.GzipFile(path, "wb", mtime=0) as g:
            for p, it in jobs_all:
                b = json.dumps(body_for(a.bench, model, p, msgs[it["id"]])).encode()
                n_bytes += len(b)
                g.write(b + b"\n")
        with open(os.path.join(a.out, "dry-run-meta.json"), "w") as f:
            json.dump({**frozen, "model": model, "requests": len(jobs_all), "body_bytes": n_bytes,
                       "file": path, "file_sha256": sha_file(path), "created": time.time()}, f, indent=1)
        print(f"dry run: {len(jobs_all)} request bodies ({n_bytes} bytes) -> {path}; nothing sent")
        return 0

    models = json.load(urllib.request.urlopen(root + "/v1/models", timeout=30))
    model = models["data"][0]["id"]
    if a.model:
        assert a.model == model, (a.model, model)
    with open(os.path.join(a.out, "run-meta.json"), "a") as f:
        f.write(json.dumps({**frozen, "base": root, "model": model, "passes": a.passes, "started": time.time(),
                            "models_endpoint": models}) + "\n")
    stop = threading.Event()
    threading.Thread(target=sampler, args=(root, a.out, stop), daemon=True).start()
    rp = os.path.join(a.out, "requests.jsonl")

    def done_ok():
        s = set()
        if os.path.exists(rp):
            for line in open(rp):
                r = json.loads(line)
                if r["status"] == "ok":
                    s.add((r["pass"], r["item"]))
        return s

    for attempt in range(a.retries + 1):
        ok = done_ok()
        jobs = [(p, it) for p, it in jobs_all if (p, it["id"]) not in ok]
        if not jobs:
            break
        print(f"{time.strftime('%F %T')} attempt {attempt}: {len(jobs)} requests, concurrency {a.concurrency}, {model}", flush=True)
        n = 0
        with ThreadPoolExecutor(a.concurrency) as ex:
            futs = [ex.submit(lambda p=p, it=it: None if os.path.exists(os.path.join(a.out, "STOP"))
                              else one(a.bench, root, model, p, it, msgs[it["id"]], a.out)) for p, it in jobs]
            for fu in as_completed(futs):
                r = fu.result(); n += 1
                if r:
                    print(f"{time.strftime('%F %T')} [{n}/{len(jobs)}] p{r['pass']} {r['item']} {r['finish_class']}/{r['outcome']} "
                          f"pt={r['prompt_tokens']} (d{r['prompt_tokens_delta']}, cached {r['cached_tokens']}) ct={r['completion_tokens']} "
                          f"ttft={r['ttft_s']} {r['decode_tok_s']} tok/s", flush=True)
        if os.path.exists(os.path.join(a.out, "STOP")):
            print("STOP file present; exiting", flush=True)
            stop.set(); time.sleep(2); return 3
    stop.set(); time.sleep(2)
    left = [(p, it["id"]) for p, it in jobs_all if (p, it["id"]) not in done_ok()]
    print(f"{time.strftime('%F %T')} finished; {len(left)} requests not ok", flush=True)
    return 0 if not left else 4


if __name__ == "__main__":
    raise SystemExit(main())
