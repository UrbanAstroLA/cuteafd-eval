#!/usr/bin/env python3
"""CuteAFD v5.0.0 code-thinking & functional-correctness driver (`2026-11-16-row128-code-speed`).
Reuses the exact 16 Python package prompts (`p0-p15`), seeds (`2,026,110,500 + 100 * prompt + rep`),
wrapper, nonce salt (`K4-3E-2026-10-27:L`), cap (`130,048`), concurrency (`2`), and receipt format of
`2026-11-05-code-thinking/drivers/code_thinking.py` and `block_l3.py` so `analyze_l.py` + `code_check.py`
read every receipt unchanged, while:
  1. Recording accurate CuteAFD v5.0.0 engine metadata (`sha256:6194637e`),
  2. Verifying `<runs>/2026-11-16-row128-code-speed/FROZEN.json` before any live request,
  3. Supporting `--control` (`p3 r3`, seed `2026110803`), and
  4. Supporting exact per-request resume if an arm is interrupted mid-queue (reloads verified completed
     requests and `.json.gz` payloads, executing only unfinished `(prompt, rep)` items).
Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True

STUDY_ROOT = Path("<runs>/2026-11-16-row128-code-speed")
sys.path.insert(0, "<ct-run>/drivers")
import code_thinking as CT  # noqa: E402

B = CT.B
K = B.K
K.ENGINES["C"] = {
    "name": "CuteAFD v5.0.0 (tpurtell, image 6194637e)",
    "container": "cuteafd-coordinator-local-v5",
    "ready_regex": r"API ready at",
    "top20_route": "probe",
    "key": True,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_study_frozen() -> None:
    fz_path = STUDY_ROOT / "FROZEN.json"
    if not fz_path.exists():
        sys.exit(f"missing {fz_path}: freeze required before GPU requests")
    fz = json.loads(fz_path.read_text())
    bad = [p for p, want in fz["sha256"].items() if not Path(p).exists() or sha256_file(Path(p)) != want]
    if bad:
        sys.exit(f"FROZEN.json mismatch on {len(bad)} files, e.g. {bad[:3]}")


def load_resumable_requests(out: Path, text_dir: Path) -> dict[tuple[str, int, int, int], dict]:
    if not out.exists():
        return {}
    try:
        prev = json.loads(out.read_text())
    except Exception:
        return {}
    done: dict[tuple[str, int, int, int], dict] = {}
    for st in prev.get("stages", []):
        if st.get("stage") != "L3":
            continue
        for rec in st.get("requests", []):
            if rec.get("error"):
                continue
            tf = rec.get("text_file")
            want_sha = rec.get("text_file_sha256")
            if not tf or not want_sha:
                continue
            tf_path = text_dir / tf
            if not tf_path.exists() or sha256_file(tf_path) != want_sha:
                continue
            key = (rec["content"], int(rec["prompt_index"]), int(rec["rep"]), int(rec["seed"]))
            done[key] = rec
    return done


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="C", choices=list(K.ENGINES))
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", nargs="+", default=["L3"], choices=["L3"])
    ap.add_argument("--base-url", default=K.BASE_URL)
    ap.add_argument("--api-key-file")
    ap.add_argument("--grid", default=str(K.GRID))
    ap.add_argument("--read-timeout", type=float, default=14400)
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    grid = json.loads(Path(a.grid).read_text())
    if grid.get("status") != "FILLED":
        sys.exit("grid not filled")
    caps = B.stages_from_grid(grid)
    prompts = B.block_l.load_prompts()
    full_queue = (
        [("code", 3, 3, CT.SEED0 + 100 * 3 + 3)]
        if a.control
        else [("code", p, rep, CT.SEED0 + 100 * p + rep) for rep in range(CT.REPS) for p in range(CT.N_PROMPTS)]
    )
    cap, conc = caps["L3"]
    if a.control:
        conc = 1

    print(
        f"plan {a.label} ({'control' if a.control else 'full'}): {len(full_queue)} requests, cap {cap}, "
        f"{conc} concurrent, seeds distinct {len({x[3] for x in full_queue}) == len(full_queue)}",
        flush=True,
    )
    if a.dry_run:
        largest = max(prompts[(c, p)]["prompt_tokens"]["template_with_nonce"] for c, p, _, _ in full_queue)
        print(f"L3: {len(full_queue)} requests, worst-case {len(full_queue) * cap:,} output tokens, max prompt {largest}")
        return 0

    verify_study_frozen()
    K.require_frozen([B.__file__, K.__file__])

    out = Path(a.out)
    text_dir = out.with_name(out.stem + "-texts")
    text_dir.mkdir(parents=True, exist_ok=True)

    done_map = load_resumable_requests(out, text_dir)
    todo = [item for item in full_queue if item not in done_map]
    if not todo and len(done_map) == len(full_queue):
        print(f"skip {a.label}: all {len(full_queue)} requests already completed with valid text archives", flush=True)
        return 0
    if done_map:
        print(f"resuming {a.label}: {len(done_map)}/{len(full_queue)} already complete, {len(todo)} remaining", flush=True)

    key = K.read_key(a.api_key_file)
    model = B.client.model_id(a.base_url, key)
    salt = K.NONCE_SALT["L"]

    st_rec = {
        "stage": "L3",
        "cap": cap,
        "concurrency": conc,
        "started": K.now(),
        "requests": [done_map[item] for item in full_queue if item in done_map],
        "not_started": [],
    }
    report = {
        "label": a.label,
        "arm": a.arm,
        "engine": K.ENGINES[a.arm]["name"],
        "base_url": a.base_url,
        "model": model,
        "block": "L",
        "driver_sha256": sha256_file(Path(__file__)),
        "upstream_block_l3_sha256": sha256_file(Path(B.__file__)),
        "k325_block_l_sha256": K.sha256_file(B.block_l.__file__),
        "client_sha256": K.sha256_file(B.client.__file__),
        "l_index_sha256": K.sha256_file(B.client.PROMPTS / "L" / "index.json"),
        "grid_sha256": K.sha256_file(a.grid),
        "temperature": K.TEMPERATURE,
        "top_p": K.TOP_P,
        "top_k": K.TOP_K,
        "nonce_salt": salt,
        "text_dir": text_dir.name,
        "api_key": "file given" if a.api_key_file else "none",
        "resumed_count": len(done_map),
        "stages": [st_rec],
        "started": K.now(),
        "gpu_before": B.client.gpu_snapshot(),
    }

    lock = threading.Lock()
    stop = threading.Event()

    def task(item):
        if stop.is_set():
            with lock:
                st_rec["not_started"].append(
                    {
                        "content": item[0],
                        "prompt_index": item[1],
                        "rep": item[2],
                        "seed": item[3],
                        "reason": "gate stop: earlier HTTP error",
                    }
                )
            return
        rec = B.run_one(a, key, model, prompts, "L3", cap, item, salt, text_dir)
        with lock:
            if rec["error"]:
                stop.set()
            st_rec["requests"].append(rec)
            print(
                f"{a.label} L3 {rec['request_id']:40s} finish {rec['finish_reason']!s:7s} "
                f"tokens {rec['completion_tokens']!s:>7}  decode {rec.get('decode_tok_s') or float('nan'):6.1f}  "
                f"done {len(st_rec['requests'])}/{len(full_queue)}  error {rec['error']}",
                flush=True,
            )
            K.write_atomic(out, report)

    with ThreadPoolExecutor(max_workers=conc) as pool:
        list(pool.map(task, todo))

    st_rec["finished"] = K.now()
    st_rec["errors"] = sum(1 for r in st_rec["requests"] if r["error"])
    st_rec["gate"] = "stopped: HTTP error" if stop.is_set() else "passed (0 errors)"
    report["finished"] = K.now()
    report["gpu_after"] = B.client.gpu_snapshot()
    K.write_atomic(out, report)
    print(
        f"{a.label} stage L3: {len(st_rec['requests'])} total ({len(todo)} new), "
        f"{len(st_rec['not_started'])} not started, {st_rec['errors']} errors -> {st_rec['gate']}",
        flush=True,
    )
    return 2 if stop.is_set() else 0


if __name__ == "__main__":
    sys.exit(main())
