#!/usr/bin/env python3
"""4-rep replication analysis for 2026-11-19-phase3-replication (PROTOCOL.md section 3).

Reads reps 0-1 of `kdaoff-best` / `row128-best-partials` BY POINTER from decision-closure, reps 2-3 from this
study, `anchor` (and `core-fp8`, `fp8c` for secondary context) from the earlier studies. The estimator functions
are imported from the unchanged copy of decision-closure `analyze_tasks_dc.py` (field_score, item_means_by_length,
paired_diffs_all_reps, boot_interval, mcnemar, all_right), so the arithmetic is the same.
Standard library only. Run with the same interpreter as the drivers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_tasks_dc as A  # noqa: E402
import probelib_dc as P  # noqa: E402

DC = Path("<runs>/2026-11-18-decision-closure/tasks")
CP = Path("<runs>/2026-11-10-context-probe/tasks")
FC = Path("<runs>/2026-11-15-fp8-core-contrasts/tasks")
NEW = P.RUN / "tasks"
LENGTHS = A.LENGTHS
M = A.PRIMARY_M

SOURCES = {
    "kdaoff-best": [DC / "kdaoff-best", NEW / "kdaoff-best"],
    "row128-best-partials": [DC / "row128-best-partials", NEW / "row128-best-partials"],
    "anchor": [CP / "anchor"],
    "core-fp8": [FC / "core-fp8"],
    "fp8c": [FC / "fp8c"],
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_arm(arm: str, roots: list[Path], reps_wanted: set[int] | None = None) -> tuple[dict, list[dict]]:
    """(length, item, rep) -> rec, merged across roots (all roots, not first-hit). Records receipt pointers."""
    finals: dict[tuple[str, str, int], dict] = {}
    pointers: list[dict] = []
    for root in roots:
        if not root.exists():
            continue
        for report in sorted(root.glob("*/*/report.json")):
            doc = json.loads(report.read_text())
            if doc.get("args", {}).get("set") != "measured":
                continue
            if report.parent.name.rsplit("-rep", 1)[0] != "single":
                continue
            req = report.parent / "requests.jsonl"
            n = 0
            for r in P.read_jsonl(req):
                if r.get("final") and r.get("status") == "ok" and r["length"] in LENGTHS:
                    if reps_wanted is not None and int(r["rep"]) not in reps_wanted:
                        continue
                    key = (r["length"], r["item"], int(r["rep"]))
                    if key in finals:
                        sys.exit(f"duplicate receipt for {arm} {key}: {req}")
                    finals[key] = r
                    n += 1
            if n:
                pointers.append({"path": str(req), "sha256": sha256_file(req), "records_used": n,
                                 "complete": doc.get("complete"), "started": doc.get("started"),
                                 "finished": doc.get("finished")})
    return finals, pointers


def descriptive(recs: dict) -> dict:
    out = {}
    reps = sorted({k[2] for k in recs})
    for ln in LENGTHS:
        rs = [r for (l, _i, _r), r in recs.items() if l == ln]
        if not rs:
            continue
        per_rep = {}
        for rp in reps:
            rr = [r for (l, _i, r2), r in recs.items() if l == ln and r2 == rp]
            if not rr:
                continue
            fc = [r["finish_class"] for r in rr]
            fin = [r for r in rr if r["finish_class"] == "stop"]
            per_rep[f"rep{rp}"] = {
                "n": len(rr),
                "field_score": round(statistics.fmean(A.field_score(r) for r in rr), 4),
                "finished_only_field_score": round(statistics.fmean(A.field_score(r) for r in fin), 4) if fin else None,
                "all_fields_correct": round(statistics.fmean(float(A.all_right(r)) for r in rr), 4),
                "unfinished": {"cap": fc.count("cap"), "repetition": fc.count("repetition"),
                               "other": sum(c not in ("stop", "cap", "repetition") for c in fc)},
                "by_family": {fam: round(statistics.fmean(A.field_score(r) for r in rr if r["family"] == fam), 4)
                              for fam in ("join", "ledger", "trace")},
                "reasoning_chars_median": statistics.median(r["reasoning_chars"] for r in rr),
                "completion_tokens_median": statistics.median(r["completion_tokens"] for r in rr if r.get("completion_tokens") is not None),
                "decode_tok_s_median": round(statistics.median(r["decode_tok_s"] for r in rr if r.get("decode_tok_s") is not None), 2),
                "ttft_s_median": round(statistics.median(r["ttft_s"] for r in rr if r.get("ttft_s") is not None), 2),
                "wall_sum_dur_s": round(sum(r["dur_s"] for r in rr), 1),
            }
        fc_all = [r["finish_class"] for r in rs]
        fin_all = [r for r in rs if r["finish_class"] == "stop"]
        per_item = A.item_means_by_length(recs, length=ln)
        out[ln] = {
            "reps": reps,
            "n_requests": len(rs),
            "field_score_all_reps": A.boot_interval(per_item),
            "finished_only_field_score": round(statistics.fmean(A.field_score(r) for r in fin_all), 4) if fin_all else None,
            "unfinished_total": {"cap": fc_all.count("cap"), "repetition": fc_all.count("repetition")},
            "by_family_all_reps": {fam: round(statistics.fmean(A.field_score(r) for r in rs if r["family"] == fam), 4)
                                   for fam in ("join", "ledger", "trace")},
            "per_rep": per_rep,
        }
    return out


def finished_cells(xa: dict, xb: dict) -> set[tuple[str, str]]:
    """(length, item) cells where every available rep of BOTH arms finished (finish_class == stop)."""
    ok = set()
    cells = {(l, i) for (l, i, _r) in xa} & {(l, i) for (l, i, _r) in xb}
    for l, i in cells:
        ra = [r for (l2, i2, _r), r in xa.items() if (l2, i2) == (l, i)]
        rb = [r for (l2, i2, _r), r in xb.items() if (l2, i2) == (l, i)]
        if all(r["finish_class"] == "stop" for r in ra + rb):
            ok.add((l, i))
    return ok


def restrict(recs: dict, cells: set[tuple[str, str]]) -> dict:
    return {k: v for k, v in recs.items() if (k[0], k[1]) in cells}


def contrast(name: str, xa: dict, xb: dict, m_bonf: int) -> dict:
    d4 = A.paired_diffs_all_reps(xa, xb, "4k")
    d128 = A.paired_diffs_all_reps(xa, xb, "128k")
    dpool = A.paired_diffs_all_reps(xa, xb, None)
    dint = {i: d128[i] - d4[i] for i in set(d4) & set(d128)}
    dled = A.paired_diffs_all_reps(xa, xb, "128k", family="ledger")
    cells = finished_cells(xa, xb)
    fa, fb = restrict(xa, cells), restrict(xb, cells)
    f128 = A.paired_diffs_all_reps(fa, fb, "128k")
    f4 = A.paired_diffs_all_reps(fa, fb, "4k")
    parity = {}
    for ln in LENGTHS:
        shared = sorted(set(xa) & set(xb))
        deltas = [int(xb[k]["prompt_tokens"]) - int(xa[k]["prompt_tokens"]) for k in shared if k[0] == ln]
        parity[ln] = {"pairs": len(deltas), "exact": sum(d == 0 for d in deltas),
                      "min": min(deltas) if deltas else None, "max": max(deltas) if deltas else None}
    return {
        "direction": name,
        "reps_a": sorted({k[2] for k in xa}),
        "reps_b": sorted({k[2] for k in xb}),
        "prompt_tokens_parity": parity,
        "all_rep_item_paired": {
            "pooled_4k_128k": A.boot_interval(dpool, m_bonf=m_bonf),
            "at_4k": A.boot_interval(d4, m_bonf=m_bonf),
            "at_128k": A.boot_interval(d128, m_bonf=m_bonf),
            "interaction_128k_minus_4k": A.boot_interval(dint, m_bonf=m_bonf),
            "exploratory_ledger_128k": A.boot_interval(dled, m_bonf=1),
        },
        "finished_cells_only_exploratory": {
            "note": "cells where every rep of both arms finished; conditional on finishing, exploratory",
            "cells_128k": sum(1 for c in cells if c[0] == "128k"),
            "cells_4k": sum(1 for c in cells if c[0] == "4k"),
            "at_128k": A.boot_interval(f128, m_bonf=1),
            "at_4k": A.boot_interval(f4, m_bonf=1),
        },
    }


def wording(b: dict) -> str:
    lo, hi = b["ci95_unadjusted"]
    if lo > 0 or hi < 0:
        return f"indicated (unadjusted 95% excludes 0): {b['estimate']:+.4f} [{lo:+.3f}, {hi:+.3f}]"
    return f"not detected; rules out outside [{lo:+.3f}, {hi:+.3f}] (estimate {b['estimate']:+.4f})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(P.RUN / "analysis" / "REPLICATION_SUMMARY.json"))
    ap.add_argument("--reps-new", default="0,1,2,3", help="which reps of the two new arms to include (default all)")
    a = ap.parse_args()
    reps_new = {int(x) for x in a.reps_new.split(",")}

    loaded, pointers = {}, {}
    for arm, roots in SOURCES.items():
        recs, ptrs = load_arm(arm, roots, reps_new if arm in ("kdaoff-best", "row128-best-partials") else None)
        if recs:
            loaded[arm], pointers[arm] = recs, ptrs

    desc = {arm: descriptive(recs) for arm, recs in loaded.items()}

    kb, rb, an = loaded.get("kdaoff-best", {}), loaded.get("row128-best-partials", {}), loaded.get("anchor", {})
    primary = contrast("kdaoff-best - anchor", an, kb, M)
    p128 = primary["all_rep_item_paired"]["at_128k"]
    read = {
        "endpoint": "kdaoff-best - anchor at 128k, all-rep item-paired, unadjusted 95% (one pre-specified endpoint)",
        "estimate": p128["estimate"],
        "ci95_unadjusted": p128["ci95_unadjusted"],
        f"ci_bonferroni_m{M}": p128.get(f"ci95_bonferroni_m{M}"),
        "read": wording(p128),
        "next_step": (
            "propose FP8-head / FP8-prefill ablation for maintainer approval (not run)"
            if (p128["ci95_unadjusted"][0] > 0 or p128["ci95_unadjusted"][1] < 0)
            else "none: not separated from noise"
        ),
    }
    pooled = primary["all_rep_item_paired"]["pooled_4k_128k"]
    inter = primary["all_rep_item_paired"]["interaction_128k_minus_4k"]
    gate1a = {
        "pooled_unadjusted_lower": pooled["ci95_unadjusted"][0],
        "bound": -0.030,
        "pooled_rules_out_worse_than_-0.030": pooled["ci95_unadjusted"][0] >= -0.030,
        "interaction_128k_minus_4k_spans_0": inter["ci95_unadjusted"][0] <= 0 <= inter["ci95_unadjusted"][1],
    }
    gate1a["met"] = gate1a["pooled_rules_out_worse_than_-0.030"] and gate1a["interaction_128k_minus_4k_spans_0"]

    secondary = {
        "row128-best-partials - kdaoff-best": contrast("row128-best-partials - kdaoff-best", kb, rb, M),
        "row128-best-partials - anchor": contrast("row128-best-partials - anchor", an, rb, 1),
    }
    if "core-fp8" in loaded:
        secondary["row128-best-partials - core-fp8"] = contrast("row128-best-partials - core-fp8", loaded["core-fp8"], rb, 1)
        secondary["kdaoff-best - core-fp8"] = contrast("kdaoff-best - core-fp8", loaded["core-fp8"], kb, 1)
    if "fp8c" in loaded:
        secondary["fp8c - kdaoff-best"] = contrast("fp8c - kdaoff-best", kb, loaded["fp8c"], 1)

    # New-reps-only descriptive block (reps 2-3 alone), for the reader; not the pre-stated read.
    new_only = {}
    for arm in ("kdaoff-best", "row128-best-partials"):
        sub = {k: v for k, v in loaded.get(arm, {}).items() if k[2] in (2, 3)}
        if sub:
            new_only[arm] = descriptive(sub)
    new_only_contrast = None
    if all(arm in new_only for arm in ("kdaoff-best", "row128-best-partials")):
        kb23 = {k: v for k, v in kb.items() if k[2] in (2, 3)}
        an23 = {k: v for k, v in an.items() if k[2] in (2, 3)}
        new_only_contrast = {"kdaoff-best(r2,3) - anchor(r2,3)": contrast("kdaoff-best(r2,3) - anchor(r2,3)", an23, kb23, 1)}

    out = {
        "study": "2026-11-19-phase3-replication",
        "label": "replication of a post hoc lead; expect regression toward the mean",
        "generated_at": P.now_iso(),
        "estimator": "analyze_tasks_dc.py Amendment-1 primary (imported): item unit, all-rep item means, 10,000-draw item bootstrap (Random(5)), percentile CI; Bonferroni m=4 where stated",
        "reps_included_new_arms": sorted(reps_new),
        "receipt_pointers": pointers,
        "descriptives": desc,
        "primary": primary,
        "pre_stated_read": read,
        "gate_1a_reevaluated_4rep": gate1a,
        "secondary": secondary,
        "new_reps_only_descriptive": new_only,
        "new_reps_only_contrast": new_only_contrast,
    }
    P.write_json_atomic(a.out, out)
    print(f"Wrote {a.out}")
    print("PRIMARY kdaoff-best - anchor @128k:", read["read"], "| m=4:", read.get(f"ci_bonferroni_m{M}"))
    print("  pooled:", wording(pooled), "| gate1a met:", gate1a["met"])
    for k, v in secondary.items():
        c = v["all_rep_item_paired"]
        print(f"  {k}: pooled {c['pooled_4k_128k']['estimate']:+.4f} {c['pooled_4k_128k']['ci95_unadjusted']} | 128k {c['at_128k']['estimate']:+.4f} {c['at_128k']['ci95_unadjusted']} | 4k {c['at_4k']['estimate']:+.4f} | int {c['interaction_128k_minus_4k']['estimate']:+.4f}")
    for arm, d in desc.items():
        for ln in LENGTHS:
            if ln in d:
                print(f"  {arm:22s} {ln:4s} reps {d[ln]['reps']} score {d[ln]['field_score_all_reps']['estimate']:.4f} fin-only {d[ln]['finished_only_field_score']} unf {d[ln]['unfinished_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
