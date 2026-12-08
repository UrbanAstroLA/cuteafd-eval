#!/usr/bin/env python3
"""SQ passes against one OpenAI-compatible endpoint, full text kept, failure signals per reply.
Standard library only; host python3. Derived from runs/2026-11-27-k345-sq-explore/drivers/sq_loopprobe.py.

    python3 sq_probe.py --base http://127.0.0.1:8001 --out <arm_dir> --passes 1 2 [--concurrency 8] [--docs 0 1]

Prompts: lm-eval's own rendering (task sq_thinking, hash 87e807b3b27c8661, answer order of --seed 1235), read
from the published K3.25 pass-1 samples file: the 198 user messages are byte-identical to every earlier SQ run here.
Sampling: SQ protocol v1 (temperature 1.0, top_p 0.95, nothing else sent); --template-kwargs JSON passed as
chat_template_kwargs (GLM: {"enable_thinking": true} as the v6 SQ run; ERNIE: template default); max_tokens 327,680; seed
1233 + pass, the same for every arm so arms pair by (pass, doc). Scoring mirrors lm-eval flexible-extract: the last
"(X)" in the answer text (reasoning not scored). Resumable: (pass, doc) rows with status ok are skipped. Touch
<out>/STOP to drain and exit. A sampler thread records the server's /metrics every 30 s to <out>/metrics.jsonl.

Failure signals per reply (descriptive; set before the first request):
  finish_class  stop | cap (hit max_tokens) | cap_loop (cap with a compressible tail, zlib ratio < 0.15) | error | other:*
  outcome       answered (letter extracted) | no_extract (answer text, no "(X)") | empty (stop, no answer text)
                | unfinished (cap / cap_loop) | error
  tail_zlib_30k / tail_zlib_4k   compressibility of the last 30K / 4K chars (low = repetition)
  cjk_frac_tail / cjk_frac_answer  share of CJK characters in the reasoning tail / answer (language switching)
  think_closed  answer text present (the reasoning parser split off a closed think block)
"""
import argparse, gzip, hashlib, json, os, re, threading, time, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

SAMPLES = ("<runs>/sq/glm53-flash-exl3-k3.25@tpurtell__pass1/wrldsuksgo2mars__GLM-5.3-Flash-EXL3-K3.25-v1/"
           "samples_sq_thinking_2026-09-29T10-34-37.597068.jsonl")
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "max_tokens": 327680}   # 2026-12-07: protocol v1 settings
TEMPLATE_KWARGS = None
FLEX = re.compile(r"(\([A-Z]\))")
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
LOCK = threading.Lock()
METRICS = ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
           "vllm:gpu_cache_usage_perc", "vllm:num_preemptions_total", "vllm:generation_tokens_total",
           "vllm:prompt_tokens_total", "vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_draft_tokens_total",
           "vllm:spec_decode_num_accepted_tokens_total", "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total")


def load_items():
    items = {}
    for line in open(SAMPLES):
        d = json.loads(line)
        a = d["arguments"]["gen_args_0"]["arg_0"]
        msgs = json.loads(a[0] if isinstance(a, list) else a)
        prev = items.get(d["doc_id"])
        if prev:
            assert prev["prompt_hash"] == d["prompt_hash"] and prev["target"] == d["target"]
            continue
        items[d["doc_id"]] = {"msgs": msgs, "target": d["target"], "prompt_hash": d["prompt_hash"]}
    assert len(items) == 198, len(items)
    return items


def flexible(content):
    m = FLEX.findall(content or "")
    return m[-1] if m else None


def tail_zlib(text, n):
    t = text[-n:].encode()
    return round(len(zlib.compress(t)) / len(t), 4) if t else None


def cjk_frac(text):
    return round(len(CJK.findall(text)) / len(text), 4) if text else None


def scrape(base):
    out = {}
    try:
        for line in urllib.request.urlopen(base + "/metrics", timeout=10).read().decode().splitlines():
            if line.startswith("#"):
                continue
            name = line.split("{", 1)[0].split(" ", 1)[0]
            if name in METRICS:
                out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return out


def sampler(base, out, stop):
    with open(os.path.join(out, "metrics.jsonl"), "a") as f:
        while not stop.is_set():
            f.write(json.dumps({"t": time.time(), **scrape(base)}) + "\n"); f.flush()
            stop.wait(30)
        f.write(json.dumps({"t": time.time(), "final": True, **scrape(base)}) + "\n")


def one(base, model, p, doc, item, out):
    seed = 1233 + p
    body = {"model": model, "messages": item["msgs"], **SAMPLING, "seed": seed, "stream": True,
            "stream_options": {"include_usage": True}}
    if TEMPLATE_KWARGS:
        body["chat_template_kwargs"] = TEMPLATE_KWARGS
    rec = {"pass": p, "doc": doc, "seed": seed, "prompt_hash": item["prompt_hash"], "target": item["target"],
           "status": None, "error": None, "finish_reason": None, "usage": None, "wall_start": time.time()}
    reasoning, content = [], []
    t0 = time.perf_counter(); t_first = t_last = t_content = None; chunks = 0
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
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
    ans = flexible(ctext)
    if cls == "error":
        outcome = "error"
    elif cls != "stop":
        outcome = "unfinished"
    elif not ctext.strip():
        outcome = "empty"
    elif ans is None:
        outcome = "no_extract"
    else:
        outcome = "answered"
    rec.update({"finish_class": cls, "outcome": outcome, "chunks": chunks, "reasoning_chars": len(rtext),
                "content_chars": len(ctext), "think_closed": bool(ctext.strip()),
                "tail_zlib_30k": z30, "tail_zlib_4k": tail_zlib(rtext + ctext, 4000),
                "cjk_frac_tail": cjk_frac(rtext[-30000:]), "cjk_frac_answer": cjk_frac(ctext),
                "flex_answer": ans, "correct_flex": ans == item["target"],
                "response_sha256": hashlib.sha256(ctext.encode()).hexdigest()})
    tdir = os.path.join(out, "texts", f"p{p}"); os.makedirs(tdir, exist_ok=True)
    with gzip.open(os.path.join(tdir, f"doc{doc:03d}.json.gz"), "wt") as f:
        json.dump({"pass": p, "doc": doc, "seed": seed, "reasoning": rtext, "content": ctext}, f)
    with LOCK, open(os.path.join(out, "requests.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--docs", type=int, nargs="*", default=None)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--template-kwargs", default=None)
    a = ap.parse_args()
    global TEMPLATE_KWARGS
    TEMPLATE_KWARGS = json.loads(a.template_kwargs) if a.template_kwargs else None
    os.makedirs(a.out, exist_ok=True)
    items = load_items()
    docs = sorted(items) if a.docs is None else a.docs
    model = json.load(urllib.request.urlopen(a.base + "/v1/models", timeout=30))["data"][0]["id"]
    with open(os.path.join(a.out, "run-meta.json"), "w") as f:
        json.dump({"base": a.base, "model": model, "passes": a.passes, "n_docs": len(docs), "sampling": SAMPLING, "chat_template_kwargs": TEMPLATE_KWARGS,
                   "seeds": {p: 1233 + p for p in a.passes}, "concurrency": a.concurrency, "started": time.time(),
                   "models_endpoint": json.load(urllib.request.urlopen(a.base + "/v1/models", timeout=30))}, f, indent=1)
    stop = threading.Event()
    threading.Thread(target=sampler, args=(a.base, a.out, stop), daemon=True).start()
    rp = os.path.join(a.out, "requests.jsonl")

    def done_ok():
        s = set()
        if os.path.exists(rp):
            for line in open(rp):
                r = json.loads(line)
                if r["status"] == "ok":
                    s.add((r["pass"], r["doc"]))
        return s

    for attempt in range(a.retries + 1):
        ok = done_ok()
        jobs = [(p, d) for p in a.passes for d in docs if (p, d) not in ok]
        if not jobs:
            break
        print(f"{time.strftime('%F %T')} attempt {attempt}: {len(jobs)} requests, concurrency {a.concurrency}, {model}", flush=True)
        n = 0
        with ThreadPoolExecutor(a.concurrency) as ex:
            futs = [ex.submit(lambda p=p, d=d: None if os.path.exists(os.path.join(a.out, "STOP"))
                              else one(a.base, model, p, d, items[d], a.out)) for p, d in jobs]
            for fu in as_completed(futs):
                r = fu.result(); n += 1
                if r:
                    print(f"{time.strftime('%F %T')} [{n}/{len(jobs)}] p{r['pass']} doc{r['doc']:03d} {r['finish_class']}/"
                          f"{r['outcome']} ct={r['completion_tokens']} ans={r['flex_answer']} tgt={r['target']} "
                          f"{r['decode_tok_s']} tok/s", flush=True)
        if os.path.exists(os.path.join(a.out, "STOP")):
            print("STOP file present; exiting", flush=True)
            stop.set(); time.sleep(2); return 3
    stop.set(); time.sleep(2)
    left = [(p, d) for p in a.passes for d in docs if (p, d) not in done_ok()]
    print(f"{time.strftime('%F %T')} finished; {len(left)} requests not ok", flush=True)
    return 0 if not left else 4


if __name__ == "__main__":
    raise SystemExit(main())
