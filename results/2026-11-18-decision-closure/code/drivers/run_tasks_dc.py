#!/usr/bin/env python3
"""Stage 2B driver: Graded exact-match tasks at 4K and 127K (`128k` item key)
for `kdaoff-best` (rep 0, 1), `row128-best-partials` (rep 0, 1), and `vllm-k4` (2 launches: `r0` rep 0, `r1` rep 1).

Pairs 1-to-1 by `(item, length, rep, seed, nonce)` with `2026-11-10-context-probe`'s saved
`anchor`, `hqa`, `compact`, `exlr8-k4`, `k325-fp8` and `2026-11-15`'s `fp8c`, `core-fp8`, `k325-fp8c` receipts.
Standard library only.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probelib_dc as P  # noqa: E402
import tasklib_dc as T  # noqa: E402


def load_units(set_dir: Path, lengths: list[str], families: list[str], limit: int) -> tuple[list[dict], dict]:
    index = json.loads((set_dir / "index.json").read_text())
    rows = [r for r in index["items"] if r["length"] in lengths and r["family"] in families]
    rows.sort(key=lambda r: (r["index"], P.FAMILY_INDEX[r["family"]], P.LENGTH_INDEX[r["length"]]))
    if limit:
        keep = sorted({r["index"] for r in rows})[:limit]
        rows = [r for r in rows if r["index"] in keep]
    return rows, index


def load_item(set_dir: Path, row: dict) -> dict:
    path = set_dir / row["file"]
    if P.sha256_file(path) != row["file_sha256"]:
        sys.exit(f"item file changed since generation: {path}")
    return json.loads(path.read_text())


def run_unit(a, client, model: str, key: str | None, item: dict, unit_id: str, stop: threading.Event, log: P.JsonlWriter, texts_dir: Path) -> bool:
    session = uuid.uuid4().hex[:12]
    users = [T.single_content(item)]
    seed0 = P.seed_for("single", a.rep, item["family"], item["index"], item["length"])
    nonce = client.nonce_for(f"{P.SALT}:single", seed0)
    messages = [{"role": "user", "content": users[0]}]
    body = P.chat_body(model, client.with_nonce(messages, nonce), a.max_tokens, seed0)
    rec = P.stream_chat(a.base_url, body, key=key, read_timeout=a.timeout, stop_event=stop)
    content, reasoning = rec.pop("content"), rec.pop("reasoning")
    out = {
        "unit": unit_id,
        "session": session,
        "item": item["id"],
        "family": item["family"],
        "index": item["index"],
        "length": item["length"],
        "mode": "single",
        "parts": 0,
        "rep": a.rep,
        "turn": 0,
        "final": True,
        "seed": seed0,
        "nonce": nonce,
        "max_tokens": body["max_tokens"],
        "content_sha256": P.sha256_text(content),
        "content_chars": len(content),
        "reasoning_chars": len(reasoning),
        "finish_class": P.finish_class(rec),
        **rec,
    }
    out["score"] = T.score(item["answer"], content) if rec["status"] == "ok" else None
    log.write(out)
    texts = [{"turn": 0, "content": content, "reasoning": reasoning}]
    with gzip.open(texts_dir / f"{unit_id}.{session}.json.gz", "wt") as f:
        json.dump({"unit": unit_id, "session": session, "turns": texts}, f)
    if rec["status"] != "ok":
        stop.set()
        print(f"  {unit_id}: {rec['status']} {rec['error_kind']} {rec['error']}", flush=True)
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--run-tag", required=True, help="launch tag, e.g. m0, r0, r1")
    ap.add_argument("--set", default="measured")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--lengths", nargs="+", default=["4k", "128k"], choices=list(P.LENGTH_INDEX))
    ap.add_argument("--families", nargs="+", default=list(P.FAMILY_INDEX), choices=list(P.FAMILY_INDEX))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--base-url", default=P.BASE_URL)
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--exploratory", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    set_dir = P.ITEMS / a.set
    rows, index = load_units(set_dir, a.lengths, a.families, a.limit)
    sub = f"single-rep{a.rep}"
    out = P.RUN / "tasks" / a.arm / a.run_tag / sub
    print(
        f"{a.arm} {a.run_tag} {sub}: {len(rows)} items ({a.lengths}), "
        f"{sum(r['content_tokens'] for r in rows):,} content tokens, concurrency {a.concurrency}",
        flush=True,
    )
    if a.dry_run:
        client = P.stage0_client()
        for r in rows[:4]:
            s = P.seed_for("single", a.rep, r["family"], r["index"], r["length"])
            print(f"  {r['id']}-{r['length']}: seed {s}, nonce {client.nonce_for(f'{P.SALT}:single', s)}")
        seeds = [P.seed_for("single", a.rep, r["family"], r["index"], r["length"]) for r in rows]
        assert len(set(seeds)) == len(seeds), "seed collision"
        return 0

    if not a.exploratory:
        P.verify_frozen()

    key = P.read_key(a.api_key_file)
    client = P.stage0_client()
    doc = P.models_doc(a.base_url, key)
    model = doc["data"][0]["id"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "texts").mkdir(exist_ok=True)
    done = {r["unit"] for r in P.read_jsonl(out / "requests.jsonl") if r.get("final") and r["status"] == "ok"}
    todo = [r for r in rows if f"{r['id']}-{r['length']}" not in done]
    if not todo:
        print(f"skip {a.arm}/{a.run_tag}/{sub}: all {len(rows)} items already completed", flush=True)
        return 0

    log = P.JsonlWriter(out / "requests.jsonl")
    report = {
        "arm": a.arm,
        "run_tag": a.run_tag,
        "mode": "single",
        "parts": 0,
        "rep": a.rep,
        "set": a.set,
        "lengths": a.lengths,
        "exploratory": a.exploratory,
        "args": vars(a),
        "model": model,
        "models_doc": doc,
        "items_index_sha256": P.sha256_file(set_dir / "index.json"),
        "generator_sha256": index["generator_sha256"],
        "driver_sha256": P.sha256_file(__file__),
        "probelib_sha256": P.sha256_file(P.__file__),
        "tasklib_sha256": P.sha256_file(T.__file__),
        "settings": {
            "temperature": P.TEMPERATURE,
            "top_p": P.TOP_P,
            "top_k": P.TOP_K,
            "chat_template_kwargs": P.TEMPLATE_KWARGS,
            "salt": P.SALT,
        },
        "started": P.now_iso(),
        "gpu_start": client.gpu_snapshot(),
        "resumed_units": len(done),
        "complete": False,
    }
    try:
        report["stats_start"] = P.get_json(a.base_url.rstrip("/") + "/v1/stats", key)
    except Exception as e:
        report["stats_start"] = f"unavailable: {e!r}"
    P.write_json_atomic(out / "report.json", report)

    stop = threading.Event()
    t0 = time.time()
    n_ok = 0
    lock = threading.Lock()

    def work(r: dict) -> None:
        nonlocal n_ok
        if stop.is_set():
            return
        unit = f"{r['id']}-{r['length']}"
        ok = run_unit(a, client, model, key, load_item(set_dir, r), unit, stop, log, out / "texts")
        with lock:
            n_ok += int(ok)
            print(f"[{n_ok}/{len(todo)}] {unit} {'ok' if ok else 'FAILED'} ({time.time() - t0:.0f} s)", flush=True)

    try:
        with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
            list(pool.map(work, todo))
    finally:
        log.close()
        report.update(
            finished=P.now_iso(),
            wall_s=round(time.time() - t0, 1),
            units_run=n_ok,
            units_planned=len(todo),
            complete=(n_ok == len(todo) and not stop.is_set()),
            gpu_end=client.gpu_snapshot(),
        )
        try:
            report["stats_end"] = P.get_json(a.base_url.rstrip("/") + "/v1/stats", key)
        except Exception as e:
            report["stats_end"] = f"unavailable: {e!r}"
        P.write_json_atomic(out / "report.json", report)
    return 0 if report["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
