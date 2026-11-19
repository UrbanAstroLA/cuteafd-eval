#!/usr/bin/env python3
"""Stage 2A driver: Turn Check v2 (multi-turn decode-written history & recurrent drift probe).

Runs against CuteAFD v5.0.0 launched in `turn` form (`ENABLE_BENCH=on`, `API_KEY_FILE`, `PROBE_DUMP_ROOT`):
  - Part A (12 turn frontiers = mid + final across 6 frozen conversations, 21K-93K tokens, 42%-97% assistant):
      * `cold`: cold prefill, standard 4096-row chunking, `record_rows=16`, `record_state=True`, full-vocab dumps
      * `cold_b`: determinism floor on `conv-00.final` and `conv-03.final`
      * `cuts`: cold prefill cut at every user/assistant turn boundary (`decode=False`, `<=4096`)
      * `decode64`: user spans prefilled (`<=4096`), all prior assistant spans run through 64-row decode steps
        (`decode=True`, `<=64`), ending with final user follow-up prefill (`decode=False`)
  - Part B (continuous teacher-forced `score_path="decode"`, `verify_rows=64`, 64 spread positions per conversation
    = 384 exact full-vocabulary positions per arm across 0-93K multi-turn assistant-decoded depth).

Crash-safe per-leg `.json.gz` receipts under `turncheck_v2/receipts/<arm>/<run_tag>/`.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_turncheck_v2 as B  # noqa: E402
import probelib_dc as P  # noqa: E402

CONVS_DIR = P.RUN / "turncheck_v2" / "conversations"
RECEIPTS_DIR = P.RUN / "turncheck_v2" / "receipts"
FLOOR_TARGETS = {("conv-00", "final"), ("conv-03", "final")}


def load_conversations() -> tuple[list[dict], dict]:
    idx_path = CONVS_DIR / "index.json"
    if not idx_path.exists():
        sys.exit(f"missing {idx_path}: run build_turncheck_v2.py before freezing")
    idx = json.loads(idx_path.read_text())
    convs = []
    for entry in idx["conversations"]:
        p = CONVS_DIR / entry["file"]
        if P.sha256_file(p) != entry["file_sha256"]:
            sys.exit(f"conversation file modified since build: {p}")
        doc = json.loads(p.read_text())
        for f_name in ("mid", "final"):
            f_meta = doc["frontiers"][f_name]
            sub_ids = doc["full_ids"][: f_meta["n_tokens"]]
            if P.sha256_text(json.dumps(sub_ids)) != f_meta["ids_sha256"]:
                sys.exit(f"{doc['id']}.{f_name}: ids_sha256 mismatch")
        convs.append(doc)
    return convs, idx


def call_probe(base: str, key: str | None, body: dict, spec: dict, timeout: float) -> dict:
    code, raw, dt = P.post_json(base.rstrip("/") + "/v1/bench/probe", {"body": body, "spec": spec}, key, timeout)
    if code != 200:
        raise RuntimeError(f"HTTP {code}: {raw[:500]!r}")
    reply = json.loads(raw)
    pr = reply.get("probe") or {}
    if pr.get("error") or not pr.get("engine"):
        raise RuntimeError(f"probe rejected/failed: {pr.get('error')!r}")
    return {
        "elapsed_s": round(dt, 4),
        "timing": reply.get("timing"),
        "usage": reply.get("usage"),
        "server": reply.get("server"),
        "probe": pr,
    }


def save_leg_receipt(dest: Path, obj: dict) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(obj, f)
    tmp.replace(dest)


def prepare_dump_leaf(dump_root: str, leaf: str) -> str | None:
    if not dump_root:
        return None
    target = Path(dump_root) / leaf
    if target.exists():
        shutil.rmtree(target)
    return str(target)


def build_plan(convs: list[dict], rows: int) -> list[dict]:
    plan = []
    for conv in convs:
        cid = conv["id"]
        for f_name in ("mid", "final"):
            f_meta = conv["frontiers"][f_name]
            n_tok = f_meta["n_tokens"]
            spans = f_meta["reply_spans"]
            legs = [("cold", []), ("cuts", B.make_cold_steps(n_tok, spans, None, B.PREFILL_ROWS)), ("decode64", B.make_cold_steps(n_tok, spans, B.DECODE_ROWS, B.PREFILL_ROWS))]
            if (cid, f_name) in FLOOR_TARGETS:
                legs.insert(1, ("cold_b", []))
            for leg_name, c_steps in legs:
                B.validate_cold_steps_py(c_steps, n_tok, B.PREFILL_ROWS, B.DECODE_ROWS)
                plan.append(
                    {
                        "part": "A",
                        "conv_id": cid,
                        "conv_kind": conv["kind"],
                        "frontier": f_name,
                        "after_turns": f_meta["after_turns"],
                        "leg": leg_name,
                        "unit_key": f"{cid}.{f_name}.{leg_name}",
                        "seed": conv["seed"] + (0 if f_name == "mid" else 10),
                        "n_tokens": n_tok,
                        "assistant_tokens": f_meta["assistant_tokens"],
                        "assistant_fraction": f_meta["assistant_fraction"],
                        "reply_spans": spans,
                        "cold_steps": c_steps,
                        "record_rows": rows,
                    }
                )
        pb = conv["part_b_decode_score"]
        plan.append(
            {
                "part": "B",
                "conv_id": cid,
                "conv_kind": conv["kind"],
                "frontier": "full",
                "after_turns": conv["n_history_turns"],
                "leg": "decode_score",
                "unit_key": f"{cid}.partb.decode_score",
                "seed": conv["seed"] + 50,
                "n_tokens": len(conv["full_ids"]),
                "assistant_tokens": conv["frontiers"]["final"]["assistant_tokens"],
                "assistant_fraction": conv["frontiers"]["final"]["assistant_fraction"],
                "score_from": pb["score_from"],
                "verify_rows": pb["verify_rows"],
                "score_positions": pb["score_positions"],
            }
        )
    return plan


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--run-tag", default="r0")
    ap.add_argument("--rows", type=int, default=16, help="Part A greedy rows recorded per frontier")
    ap.add_argument("--dump-root", default="", help="PROBE_DUMP_ROOT configured at server launch")
    ap.add_argument("--api-key-file", default=P.KEY_FILE)
    ap.add_argument("--base-url", default=P.BASE_URL)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--exploratory", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    convs, idx = load_conversations()
    by_id = {c["id"]: c for c in convs}
    plan = build_plan(convs, a.rows)
    n_part_a = sum(1 for x in plan if x["part"] == "A")
    n_part_b = sum(1 for x in plan if x["part"] == "B")
    est_rows = n_part_a * a.rows + sum(len(x["score_positions"]) for x in plan if x["part"] == "B")
    print(
        f"TurnCheck-v2 plan for {a.arm}/{a.run_tag}: {len(convs)} conversations, "
        f"{n_part_a} Part-A probe legs ({a.rows} greedy rows each) + {n_part_b} Part-B decode-score trajectories "
        f"= {est_rows} full-vocab rows (~{est_rows * 0.62:.0f} MB dumps)",
        flush=True,
    )
    if a.dry_run:
        for item in plan[:8]:
            print(
                f"  [{item['part']}] {item['unit_key']:30s} tokens={item['n_tokens']:,} "
                f"asst={item['assistant_tokens']:,} ({100*item['assistant_fraction']:.1f}%)"
            )
        return 0

    if not a.exploratory:
        P.verify_frozen()

    key = P.read_key(a.api_key_file)
    client = P.stage0_client()
    models = P.models_doc(a.base_url, key)
    out_dir = RECEIPTS_DIR / a.arm / a.run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    run_meta = {
        "arm": a.arm,
        "run_tag": a.run_tag,
        "rows": a.rows,
        "dump_root": a.dump_root,
        "exploratory": a.exploratory,
        "models_doc": models,
        "conversations_index_sha256": P.sha256_file(CONVS_DIR / "index.json"),
        "driver_sha256": P.sha256_file(__file__),
        "started": P.now_iso(),
        "gpu_start": client.gpu_snapshot(),
        "total_units": len(plan),
        "completed_units": 0,
        "complete": False,
    }
    P.write_json_atomic(out_dir / "run_report.json", run_meta)

    completed = 0
    for idx_u, item in enumerate(plan, 1):
        ukey = item["unit_key"]
        dest = out_dir / f"{ukey}.json.gz"
        if dest.exists():
            try:
                with gzip.open(dest, "rt") as f:
                    prev_doc = json.load(f)
                if prev_doc.get("status") == "ok":
                    completed += 1
                    print(f"[{idx_u}/{len(plan)}] skip completed {ukey}", flush=True)
                    continue
            except Exception:
                pass

        conv = by_id[item["conv_id"]]
        leaf = f"{a.arm}-{a.run_tag}-{ukey.replace('.', '-')}" if a.dump_root else ""
        dump_dir = prepare_dump_leaf(a.dump_root, leaf) if leaf else None

        if item["part"] == "A":
            ids = conv["full_ids"][: item["n_tokens"]]
            body = {
                "messages": [{"role": "user", "content": "probe"}],
                "max_tokens": item["record_rows"],
                "seed": item["seed"],
                "chat_template_kwargs": dict(P.TEMPLATE_KWARGS),
            }
            spec = {
                "prompt_ids": ids,
                "cold": True,
                "no_speculation": True,
                "record_rows": item["record_rows"],
                "record_state": True,
                "top_k": 20,
                "output_dependent": True,
            }
            if item["cold_steps"]:
                spec["cold_steps"] = item["cold_steps"]
            if leaf:
                spec["dump_rows"] = leaf
        else:
            ids = conv["full_ids"]
            positions = item["score_positions"]
            body = {
                "messages": [{"role": "user", "content": "probe"}],
                "max_tokens": 1,
                "seed": item["seed"],
                "chat_template_kwargs": dict(P.TEMPLATE_KWARGS),
            }
            spec = {
                "prompt_ids": ids,
                "cold": True,
                "no_speculation": True,
                "score_from": item["score_from"],
                "score_path": "decode",
                "verify_rows": item["verify_rows"],
                "score_positions": positions,
                "top_k": 20,
                "want": {str(p): [ids[p]] for p in positions},
                "output_dependent": True,
            }
            if leaf:
                spec["dump_rows"] = leaf

        try:
            res = call_probe(a.base_url, key, body, spec, a.timeout)
        except Exception as e:
            err_doc = {
                "status": "error",
                "error": repr(e)[:800],
                "arm": a.arm,
                "run_tag": a.run_tag,
                "unit": {k: v for k, v in item.items() if k != "cold_steps"},
                "finished": P.now_iso(),
            }
            save_leg_receipt(dest, err_doc)
            run_meta.update(finished=P.now_iso(), completed_units=completed, error=err_doc["error"], gpu_end=client.gpu_snapshot())
            P.write_json_atomic(out_dir / "run_report.json", run_meta)
            print(f"[{idx_u}/{len(plan)}] FAILED {ukey}: {err_doc['error']}", flush=True)
            return 2

        pr = res["probe"]
        if pr.get("prompt_ids") != ids or pr.get("cached_tokens") != 0:
            raise SystemExit(f"{ukey}: probe did not execute exact prompt_ids cold")

        rec = {
            "status": "ok",
            "arm": a.arm,
            "run_tag": a.run_tag,
            "part": item["part"],
            "conv_id": item["conv_id"],
            "conv_kind": item["conv_kind"],
            "frontier": item["frontier"],
            "after_turns": item["after_turns"],
            "leg": item["leg"],
            "unit_key": ukey,
            "n_tokens": item["n_tokens"],
            "assistant_tokens": item["assistant_tokens"],
            "assistant_fraction": item["assistant_fraction"],
            "prompt_sha256": P.sha256_text(json.dumps(ids)),
            "elapsed_s": res["elapsed_s"],
            "timing": res["timing"],
            "usage": res["usage"],
            "dump_dir": dump_dir,
            "cold_steps_count": len(item.get("cold_steps") or []),
            "states": pr.get("states"),
            "generated": pr.get("generated") or [],
            "rows": pr.get("rows") or [],
            "finished": P.now_iso(),
        }
        save_leg_receipt(dest, rec)
        completed += 1
        print(
            f"[{idx_u}/{len(plan)}] ok {ukey:30s} rows={len(rec['rows']):3d} elapsed={rec['elapsed_s']:6.1f}s",
            flush=True,
        )

    run_meta.update(
        finished=P.now_iso(),
        completed_units=completed,
        complete=(completed == len(plan)),
        gpu_end=client.gpu_snapshot(),
    )
    P.write_json_atomic(out_dir / "run_report.json", run_meta)
    return 0 if run_meta["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
