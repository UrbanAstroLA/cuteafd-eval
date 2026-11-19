#!/usr/bin/env python3
"""Block T speed & drift comparator for CuteAFD v5.0.0 (`2026-11-16-row128-code-speed`, Amendment 1).
Preserves the exact `cells_of`, `clean_share`, and `max(0.08, max_drift_dev)` reading rules of
`<runs>/2026-10-30-cuteafd-v4/analysis/t_compare.py` while:
  - Supporting full multi-character arm names,
  - Separating **primary same-day CuteAFD v5.0.0 contrasts** (`vs core-fp8`, `vs fp8c`, `bf16kda-best vs anchor-best`)
    from **contextual cross-day reference contrasts** (`vs 2026-10-30 vLLM-K4 / v4-K4 / v4-K6`, which inherit each day's
    GPU 1 desktop graphics footprint; ~3.0 GiB on 2026-11-16).
Standard library only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st
import sys
from pathlib import Path

sys.dont_write_bytecode = True

RUN_ROOT = Path(__file__).resolve().parent.parent
V4_T_DIR = Path("<runs>/2026-10-30-cuteafd-v4/t")
LOCAL_ARMS = ("core-fp8", "row128-partials", "fp8c", "bf16kda-best", "anchor-best")


def write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)
        fh.write("\n")
    os.replace(tmp, path)


def cell_key(k: tuple[int, str, int]) -> str:
    return f"{k[0]}:{k[1]}:c{k[2]}"


def requests(batch: dict) -> list[dict]:
    return [r for g in batch["groups"] for r in g]


def clean_share(reqs: list[dict]) -> list[tuple[dict, float]]:
    out = []
    for r in reqs:
        if not (r.get("t_first") and r.get("t_last")) or r["t_last"] <= r["t_first"]:
            continue
        a, b = r["t_first"], r["t_last"]
        ov = 0.0
        for o in reqs:
            if o is r or not o.get("t_first"):
                continue
            lo, hi = max(a, o["t_send"]), min(b, o["t_first"])
            ov += max(0.0, hi - lo)
        out.append((r, ov / (b - a)))
    return out


def cells_of(rep: dict) -> dict[tuple[int, str, int], dict]:
    cells: dict[tuple[int, str, int], dict] = {}
    for b in rep.get("batches", []):
        if b.get("kind") != "measured":
            continue
        k = (int(b["length"]), str(b["content"]), int(b["level"]))
        c = cells.setdefault(k, {"reqs": [], "agg": [], "reps": {}, "clean": []})
        rq = requests(b)
        c["reqs"] += rq
        agg_val = (b.get("summary") or {}).get("aggregate_tok_s")
        if agg_val:
            c["agg"].append(agg_val)
            c["reps"][b["rep"]] = {
                "agg": agg_val,
                "decode": (b.get("summary") or {}).get("decode_tok_s_per_stream_median"),
            }
        c["clean"] += [r.get("decode_tok_s") for r, s in clean_share(rq) if s < 0.05 and r.get("decode_tok_s")]

    out: dict[tuple[int, str, int], dict] = {}
    for k, c in cells.items():
        ok = [r for r in c["reqs"] if not r.get("error") and r.get("decode_tok_s")]
        ttfts = [r["ttft_s"] for r in ok if r.get("ttft_s")]
        prefills = [r["prefill_tok_s"] for r in ok if r.get("prefill_tok_s")]
        out[k] = {
            "length": k[0],
            "content": k[1],
            "concurrency": k[2],
            "n": len(c["reqs"]),
            "errors": sum(1 for r in c["reqs"] if r.get("error")),
            "decode_med": st.median([r["decode_tok_s"] for r in ok]) if ok else None,
            "clean_decode_med": st.median(c["clean"]) if c["clean"] else None,
            "clean_n": len(c["clean"]),
            "aggregate": st.median(c["agg"]) if c["agg"] else None,
            "ttft_med": st.median(ttfts) if ttfts else None,
            "prefill_tok_s_med": st.median(prefills) if prefills else None,
            "left_reasoning": sum(1 for r in c["reqs"] if (r.get("content_chars") or 0) > 0) / max(1, len(c["reqs"])),
            "prompt_token_mismatch": sum(
                1
                for r in c["reqs"]
                if r.get("prompt_tokens") is not None and r["prompt_tokens"] != r.get("expected_prompt_tokens")
            ),
            "cached_tokens_nonzero": sum(1 for r in c["reqs"] if r.get("cached_tokens")),
            "reps": c["reps"],
        }
    return out


def cached_cell_of(rep: dict) -> dict | None:
    for b in rep.get("batches", []):
        if b.get("kind") != "cached":
            continue
        rq = requests(b)
        primer = b.get("primer") or []
        p_ttft = [r["ttft_s"] for r in primer if r.get("ttft_s")]
        m_ttft = [r["ttft_s"] for r in rq if r.get("ttft_s")]
        m_dec = [r["decode_tok_s"] for r in rq if r.get("decode_tok_s")]
        m_cached = [r.get("cached_tokens") for r in rq if r.get("cached_tokens") is not None]
        return {
            "length": int(b["length"]),
            "content": str(b["content"]),
            "n_measured": len(rq),
            "primer_ttft_s": st.median(p_ttft) if p_ttft else None,
            "measured_ttft_med_s": st.median(m_ttft) if m_ttft else None,
            "ttft_speedup_primer_over_measured": (
                st.median(p_ttft) / st.median(m_ttft) if p_ttft and m_ttft and st.median(m_ttft) > 0 else None
            ),
            "measured_decode_med": st.median(m_dec) if m_dec else None,
            "measured_cached_tokens": m_cached,
        }
    return None


def compare_pair(num_cells: dict, den_cells: dict, band_num: float, band_den: float, tier: str) -> dict:
    band = max(band_num, band_den)
    per_cell = {}
    c1_dec_ratios = []
    c4_agg_ratios = []
    readings = {"decode_med": {"faster": 0, "level": 0, "slower": 0}, "aggregate": {"faster": 0, "level": 0, "slower": 0}}

    for k in sorted(set(num_cells) & set(den_cells)):
        nc, dc = num_cells[k], den_cells[k]
        ck = cell_key(k)
        entry: dict = {"band_used": band}
        for m in ("decode_med", "clean_decode_med", "aggregate"):
            if nc.get(m) and dc.get(m):
                r = nc[m] / dc[m]
                rd = "level" if abs(r - 1.0) <= band else ("faster" if r > 1.0 else "slower")
                entry[f"{m}_ratio"] = r
                entry[f"{m}_reading"] = rd
                if m in readings:
                    readings[m][rd] += 1
                if m == "decode_med" and k[2] == 1:
                    c1_dec_ratios.append(r)
                if m == "aggregate" and k[2] == 4:
                    c4_agg_ratios.append(r)
        if nc.get("ttft_med") and dc.get("ttft_med"):
            entry["ttft_ratio"] = nc["ttft_med"] / dc["ttft_med"]
        if nc.get("prefill_tok_s_med") and dc.get("prefill_tok_s_med"):
            entry["prefill_tok_s_ratio"] = nc["prefill_tok_s_med"] / dc["prefill_tok_s_med"]
        reps = [
            nc["reps"][i]["agg"] / dc["reps"][i]["agg"]
            for i in nc["reps"]
            if i in dc["reps"] and dc["reps"][i].get("agg")
        ]
        entry["aggregate_ratio_range_over_reps"] = [min(reps), max(reps)] if reps else None
        per_cell[ck] = entry

    return {
        "tier": tier,
        "band_used": band,
        "cells_compared": len(per_cell),
        "c1_decode_geomean_ratio": math.exp(st.fmean(math.log(x) for x in c1_dec_ratios)) if c1_dec_ratios else None,
        "c4_aggregate_geomean_ratio": math.exp(st.fmean(math.log(x) for x in c4_agg_ratios)) if c4_agg_ratios else None,
        "reading_counts": readings,
        "cells": per_cell,
    }


def summarize_arm(cells: dict[tuple[int, str, int], dict]) -> dict:
    c1_short = [v["decode_med"] for k, v in cells.items() if k[2] == 1 and k[0] <= 8192 and v.get("decode_med")]
    c1_32k = [v["decode_med"] for k, v in cells.items() if k[2] == 1 and k[0] == 32768 and v.get("decode_med")]
    c1_128k = [v["decode_med"] for k, v in cells.items() if k[2] == 1 and k[0] == 131072 and v.get("decode_med")]
    c4_short = [v["aggregate"] for k, v in cells.items() if k[2] == 4 and k[0] <= 8192 and v.get("aggregate")]
    c4_32k = [v["aggregate"] for k, v in cells.items() if k[2] == 4 and k[0] == 32768 and v.get("aggregate")]
    ttft_32k_c1 = [v["ttft_med"] for k, v in cells.items() if k[2] == 1 and k[0] == 32768 and v.get("ttft_med")]
    ttft_128k_c1 = [v["ttft_med"] for k, v in cells.items() if k[2] == 1 and k[0] == 131072 and v.get("ttft_med")]
    return {
        "cells_count": len(cells),
        "errors_total": sum(v["errors"] for v in cells.values()),
        "prompt_token_mismatches_total": sum(v["prompt_token_mismatch"] for v in cells.values()),
        "uncached_cells_with_cached_tokens": sum(1 for v in cells.values() if v["cached_tokens_nonzero"] > 0),
        "c1_1k_8k_decode_mean": st.fmean(c1_short) if c1_short else None,
        "c1_32k_decode_mean": st.fmean(c1_32k) if c1_32k else None,
        "c1_128k_decode_mean": st.fmean(c1_128k) if c1_128k else None,
        "c4_1k_8k_aggregate_mean": st.fmean(c4_short) if c4_short else None,
        "c4_32k_aggregate_mean": st.fmean(c4_32k) if c4_32k else None,
        "c1_32k_ttft_mean_s": st.fmean(ttft_32k_c1) if ttft_32k_c1 else None,
        "c1_128k_ttft_mean_s": st.fmean(ttft_128k_c1) if ttft_128k_c1 else None,
        "code_1k_c1_decode_med": (cells.get((1024, "code", 1)) or {}).get("decode_med"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t-dir", default=str(RUN_ROOT / "t"))
    ap.add_argument("--v4-t-dir", default=str(V4_T_DIR))
    ap.add_argument("--out", default=str(RUN_ROOT / "analysis" / "SPEED_COMPARE.json"))
    ap.add_argument("--min-band", type=float, default=0.08)
    ap.add_argument("--require-all", action="store_true")
    a = ap.parse_args()

    t_dir = Path(a.t_dir)
    v4_dir = Path(a.v4_t_dir)

    raw_runs: dict[str, dict] = {}
    raw_drifts: list[tuple[str, str, dict]] = []

    missing = []
    for arm in LOCAL_ARMS:
        rp = t_dir / f"{arm}-full.json"
        dp = t_dir / f"{arm}-drift.json"
        if rp.exists():
            raw_runs[arm] = json.loads(rp.read_text())
            if dp.exists():
                raw_drifts.append((arm, f"{arm}-drift", json.loads(dp.read_text())))
            elif a.require_all:
                missing.append(str(dp))
        elif a.require_all:
            missing.append(str(rp))

    if missing:
        sys.exit(f"missing required Block T receipts: {missing}")

    ref_specs = [
        ("vLLM-K4", v4_dir / "k4" / "V-r1.json", [("V-d1", v4_dir / "k4" / "V-d1.json"), ("V-d2", v4_dir / "k4" / "V-d2.json")]),
        ("v4-K4", v4_dir / "k4" / "C-r1.json", [("C-d1", v4_dir / "k4" / "C-d1.json")]),
        ("v4-K6", v4_dir / "k6" / "C-r1.json", [("k6-C-d1", v4_dir / "k6" / "C-d1.json")]),
    ]
    for arm, rp, dlist in ref_specs:
        if rp.exists():
            raw_runs[arm] = json.loads(rp.read_text())
            for dlabel, dp in dlist:
                if dp.exists():
                    raw_drifts.append((arm, dlabel, json.loads(dp.read_text())))

    runs = {arm: cells_of(doc) for arm, doc in raw_runs.items()}
    cached = {arm: cached_cell_of(doc) for arm, doc in raw_runs.items()}

    drift_out: dict[str, dict] = {}
    bands: dict[str, float] = {arm: a.min_band for arm in runs}

    for base_arm, dlabel, ddoc in raw_drifts:
        base_cells = runs.get(base_arm)
        if not base_cells:
            continue
        dc = cells_of(ddoc)
        rows = {}
        for k, c in sorted(dc.items()):
            if k in base_cells and base_cells[k]["decode_med"] and c["decode_med"]:
                rows[cell_key(k)] = {
                    "decode_later_over_earlier": c["decode_med"] / base_cells[k]["decode_med"],
                    "aggregate_later_over_earlier": (
                        c["aggregate"] / base_cells[k]["aggregate"]
                        if c["aggregate"] and base_cells[k]["aggregate"]
                        else None
                    ),
                }
        drift_out[dlabel] = {"base_arm": base_arm, "cells": rows}
        devs = [abs(v[m] - 1.0) for v in rows.values() for m in v if v[m] is not None]
        if devs:
            bands[base_arm] = max(bands[base_arm], max(devs))

    all_keys = sorted({k for c in runs.values() for k in c})
    cells_table: dict[str, dict] = {
        cell_key(k): {arm: runs[arm].get(k, "not run (grid)") for arm in runs}
        for k in all_keys
    }

    primary_specs = []
    for arm in LOCAL_ARMS:
        if arm in runs and "core-fp8" in runs and arm != "core-fp8":
            primary_specs.append((arm, "core-fp8"))
    if "bf16kda-best" in runs and "anchor-best" in runs:
        primary_specs.append(("bf16kda-best", "anchor-best"))
    if "bf16kda-best" in runs and "fp8c" in runs:
        primary_specs.append(("bf16kda-best", "fp8c"))
    if "anchor-best" in runs and "fp8c" in runs:
        primary_specs.append(("anchor-best", "fp8c"))
    if "row128-partials" in runs and "fp8c" in runs:
        primary_specs.append(("row128-partials", "fp8c"))

    contextual_specs = []
    for arm in LOCAL_ARMS:
        if arm in runs and "vLLM-K4" in runs:
            contextual_specs.append((arm, "vLLM-K4"))
    if "core-fp8" in runs and "v4-K6" in runs:
        contextual_specs.append(("core-fp8", "v4-K6"))
    if "fp8c" in runs and "v4-K6" in runs:
        contextual_specs.append(("fp8c", "v4-K6"))
    if "core-fp8" in runs and "v4-K4" in runs:
        contextual_specs.append(("core-fp8", "v4-K4"))

    primary_same_day = {
        f"{num} / {den}": compare_pair(runs[num], runs[den], bands[num], bands[den], "primary_same_day_v5")
        for num, den in primary_specs
    }
    contextual_cross_day = {
        f"{num} / {den}": compare_pair(runs[num], runs[den], bands[num], bands[den], "contextual_cross_day_vs_2026_10_30")
        for num, den in contextual_specs
    }

    payload = {
        "study": "2026-11-16-row128-code-speed",
        "amendment": 1,
        "min_band": a.min_band,
        "cross_day_caveat": (
            "Same-day CuteAFD v5.0.0 comparisons (`primary_same_day_v5`) are primary. Cross-day comparisons to "
            "2026-10-30 (`vLLM-K4`, `v4-K4`, `v4-K6`) are contextual only: GPU 1 carried ~3.0 GiB of desktop graphics "
            "clients (`gnome-shell`, `Xwayland`, `firefox`, `desktop-app`) before every launch on 2026-11-16, and "
            "cross-day ratios inherit each day's desktop state."
        ),
        "arms_loaded": list(runs),
        "local_v5_arms": [arm for arm in LOCAL_ARMS if arm in runs],
        "reference_2026_10_30_arms": [arm for arm in ("vLLM-K4", "v4-K4", "v4-K6") if arm in runs],
        "band": bands,
        "arm_summaries": {arm: summarize_arm(c) for arm, c in runs.items()},
        "cached_cell": cached,
        "drift": drift_out,
        "primary_same_day_v5": primary_same_day,
        "contextual_cross_day_vs_2026_10_30": contextual_cross_day,
        "comparisons": {**primary_same_day, **contextual_cross_day},
        "cells": cells_table,
    }
    write_json_atomic(Path(a.out), payload)
    print(json.dumps({
        "out": a.out,
        "arms": list(runs),
        "bands": {k: round(v, 4) for k, v in bands.items()},
        "code_1k_c1_decode": {arm: round(s["code_1k_c1_decode_med"], 2) if s["code_1k_c1_decode_med"] else None
                              for arm, s in payload["arm_summaries"].items()},
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
