#!/usr/bin/env python3
"""Collect per-request behavioral metrics (no reply text) from completed single-message passes in
tasks/<arm>/m0/single-rep{0..3}/requests.jsonl and write analysis/samples.csv in exact make_samples_amend2.py format.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

RUN = Path(__file__).resolve().parent.parent
PASSES = ("single-rep0", "single-rep1", "single-rep2", "single-rep3")
HEAD = [
    "arm", "pass", "cell", "item", "family", "length", "rep", "turn", "final", "seed",
    "status", "finish_class", "fields", "correct", "prompt_tokens", "completion_tokens",
    "cached_tokens", "reasoning_chars", "content_chars", "ttft_s", "decode_tok_s", "ack_ok",
]
ORDER = {"4k": 0, "16k": 1, "64k": 2, "128k": 3}


def main(tag: str = "m0") -> int:
    tasks_dir = RUN / "tasks"
    if not tasks_dir.is_dir():
        raise SystemExit(f"Tasks directory missing: {tasks_dir}")

    rows = []
    arms = sorted(p.name for p in tasks_dir.iterdir() if p.is_dir())
    for arm in arms:
        for ps in PASSES:
            req_path = tasks_dir / arm / tag / ps / "requests.jsonl"
            if not req_path.exists():
                continue
            with open(req_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    s = r.get("score") or {}
                    rows.append([
                        arm,
                        ps,
                        ps.rsplit("-rep", 1)[0],
                        r["item"],
                        r["family"],
                        r["length"],
                        r["rep"],
                        r["turn"],
                        int(bool(r["final"])),
                        r["seed"],
                        r["status"],
                        r["finish_class"],
                        s.get("fields", "") if r["final"] else "",
                        s.get("correct", "") if r["final"] else "",
                        r["prompt_tokens"],
                        r["completion_tokens"],
                        r["cached_tokens"],
                        r["reasoning_chars"],
                        r["content_chars"],
                        r["ttft_s"],
                        r["decode_tok_s"],
                        "" if r["final"] else int(bool(r.get("ack_ok"))),
                    ])

    rows.sort(key=lambda x: (x[0], PASSES.index(x[1]), x[4], x[3], ORDER[x[5]], x[7]))
    out_path = RUN / "analysis" / "samples.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEAD)
        w.writerows(["" if v is None else v for v in row] for row in rows)
    os.replace(tmp, out_path)
    print(f"wrote {len(rows)} rows across {sorted({r[0] for r in rows})} to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
