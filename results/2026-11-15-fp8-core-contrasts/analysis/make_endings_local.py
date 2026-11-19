#!/usr/bin/env python3
"""Derive reasoning-structure / copy-loop counts for all local single-message rows in analysis/samples.csv,
reusing read-only describe() from <runs>/2026-11-10-context-probe/analysis/make_endings.py without writing bytecode.
"""
from __future__ import annotations

import csv
import glob
import gzip
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

RUN = Path(__file__).resolve().parent.parent
PREV_ITEMS = Path("<runs>/2026-11-10-context-probe/items/measured")
MAKE_ENDINGS_PY = Path("<runs>/2026-11-10-context-probe/analysis/make_endings.py")


def load_describe():
    spec = importlib.util.spec_from_file_location("prev_make_endings", MAKE_ENDINGS_PY)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod.describe


def main(tag: str = "m0") -> int:
    describe = load_describe()
    samples_path = RUN / "analysis" / "samples.csv"
    rows = [
        r for r in csv.DictReader(open(samples_path, newline="", encoding="utf-8"))
        if r["cell"] == "single" and r["final"] == "1"
    ]
    items: dict[tuple[str, str], dict] = {}
    out_path = RUN / "analysis" / "endings.csv"
    tmp_path = out_path.with_suffix(".csv.tmp")
    w = None
    with open(tmp_path, "w", newline="", encoding="utf-8") as fh:
        for r in rows:
            k = (r["item"], r["length"])
            if k not in items:
                item_file = PREV_ITEMS / r["family"] / f"{r['item']}-{r['length']}.json"
                items[k] = json.loads(item_file.read_text(encoding="utf-8"))
            pat = str(RUN / "tasks" / r["arm"] / tag / r["pass"] / "texts" / f"{r['item']}-{r['length']}.*.json.gz")
            g = glob.glob(pat)
            assert len(g) == 1, f"Expected 1 text archive matching {pat}, got {g}"
            with gzip.open(g[0], "rt", encoding="utf-8") as tf:
                t = json.load(tf)["turns"][0]
            assert len(t["reasoning"]) == int(r["reasoning_chars"]), (
                f"reasoning_chars mismatch for {r['arm']} {r['pass']} {k}: {len(t['reasoning'])} != {r['reasoning_chars']}"
            )
            assert len(t["content"]) == int(r["content_chars"]), (
                f"content_chars mismatch for {r['arm']} {r['pass']} {k}: {len(t['content'])} != {r['content_chars']}"
            )
            row = {
                "arm": r["arm"],
                "pass": r["pass"],
                "item": r["item"],
                "family": r["family"],
                "length": r["length"],
                "seed": r["seed"],
            }
            row.update(describe(items[k], t["reasoning"]))
            if w is None:
                w = csv.DictWriter(fh, fieldnames=list(row), lineterminator="\n")
                w.writeheader()
            w.writerow(row)
    os.replace(tmp_path, out_path)
    print(f"wrote {len(rows)} ending rows to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
