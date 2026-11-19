#!/usr/bin/env python3
"""Analysis for 2026-11-19-head-prefill-ablation (PROTOCOL.md section 3). Frozen before any request.

Arms: headoff-best, prefilloff-best (this study, reps 0-3); kdaoff-best (decision-closure reps 0-1 + phase3-replication
reps 2-3, by pointer); anchor (2026-11-10, reps 0-3, by pointer). Estimator functions are imported from the unchanged
copy of decision-closure `analyze_tasks_dc.py`. Standard library only; run with the drivers' interpreter.

Primary family (m = 2, read on the Bonferroni interval): headoff-best - kdaoff-best at 128k; prefilloff-best - kdaoff-best
at 128k. Secondary: each arm - anchor at 128k; pooled / 4k / interaction cells; finished-cells-only (exploratory).
Attribution read: see PROTOCOL.md 3.2; implemented in `attribution()` below, byte-for-byte the pre-stated rule.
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
REPL = Path("<runs>/2026-11-19-phase3-replication/tasks")
CP = Path("<runs>/2026-11-10-context-probe/tasks")
NEW = P.RUN / "tasks"
LENGTHS = A.LENGTHS
M_PRIMARY = 2
BORDER = 0.005  # a primary bound within this distance of 0 is reported as borderline (PROTOCOL 3.2)

SOURCES = {
    "headoff-best": [NEW / "headoff-best"],
    "prefilloff-best": [NEW / "prefilloff-best"],
    "kdaoff-best": [DC / "kdaoff-best", REPL / "kdaoff-best"],
    "anchor": [CP / "anchor"],
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_arm(arm: str, roots: list[Path]) -> tuple[dict, list[dict]]:
    finals, pointers = {}, []
    for root in roots:
        if not root.exists():
            continue
        for report in sorted(root.glob("*/*/report.json")):
            doc = json.loads(report.read_text())
            if doc.get("args", {}).get("set") != "measured" or report.parent.name.rsplit("-rep", 1)[0] != "single":
                continue
            req = report.parent / "requests.jsonl"
            n = 0
            for r in P.read_jsonl(req):
                if r.get("final") and r.get("status") == "ok" and r["length"] in LENGTHS:
                    key = (r["length"], r["item"], int(r["rep"]))
                    if key in finals:
                        sys.exit(f"duplicate receipt for {arm} {key}: {req}")
                    finals[key] = r
                    n += 1
            if n:
                pointers.append({"path": str(req), "sha256": sha256_file(req), "records_used": n, "complete": doc.get("complete")})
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
            fin = [r for r in rr if r["finish_class"] == "stop"]
            per_rep[f"rep{rp}"] = {
                "n": len(rr),
                "field_score": round(statistics.fmean(A.field_score(r) for r in rr), 4),
                "finished_only_field_score": round(statistics.fmean(A.field_score(r) for r in fin), 4) if fin else None,
                "unfinished_by_family": {fam: {"cap": sum(r["finish_class"] == "cap" and r["family"] == fam for r in rr),
                                               "repetition": sum(r["finish_class"] == "repetition" and r["family"] == fam for r in rr)}
                                         for fam in ("join", "ledger", "trace")},
                "by_family": {fam: round(statistics.fmean(A.field_score(r) for r in rr if r["family"] == fam), 4) for fam in ("join", "ledger", "trace")},
                "reasoning_chars_median": statistics.median(r["reasoning_chars"] for r in rr),
                "completion_tokens_median": statistics.median(r["completion_tokens"] for r in rr if r.get("completion_tokens") is not None),
                "decode_tok_s_median": round(statistics.median(r["decode_tok_s"] for r in rr if r.get("decode_tok_s") is not None), 2),
                "ttft_s_median": round(statistics.median(r["ttft_s"] for r in rr if r.get("ttft_s") is not None), 2),
            }
        fin_all = [r for r in rs if r["finish_class"] == "stop"]
        out[ln] = {
            "reps": reps,
            "n_requests": len(rs),
            "field_score_all_reps": A.boot_interval(A.item_means_by_length(recs, length=ln)),
            "finished_only_field_score": round(statistics.fmean(A.field_score(r) for r in fin_all), 4) if fin_all else None,
            "unfinished_total": {"cap": sum(r["finish_class"] == "cap" for r in rs), "repetition": sum(r["finish_class"] == "repetition" for r in rs)},
            "unfinished_by_family": {fam: sum(r["finish_class"] != "stop" and r["family"] == fam for r in rs) for fam in ("join", "ledger", "trace")},
            "by_family_all_reps": {fam: round(statistics.fmean(A.field_score(r) for r in rs if r["family"] == fam), 4) for fam in ("join", "ledger", "trace")},
            "per_rep": per_rep,
        }
    return out


def finished_cells(xa: dict, xb: dict) -> set:
    cells = {(l, i) for (l, i, _r) in xa} & {(l, i) for (l, i, _r) in xb}
    ok = set()
    for l, i in cells:
        ra = [r for (l2, i2, _r), r in xa.items() if (l2, i2) == (l, i)]
        rb = [r for (l2, i2, _r), r in xb.items() if (l2, i2) == (l, i)]
        if all(r["finish_class"] == "stop" for r in ra + rb):
            ok.add((l, i))
    return ok


def restrict(recs: dict, cells: set) -> dict:
    return {k: v for k, v in recs.items() if (k[0], k[1]) in cells}


def contrast(name: str, xa: dict, xb: dict, m_bonf: int) -> dict:
    d4 = A.paired_diffs_all_reps(xa, xb, "4k")
    d128 = A.paired_diffs_all_reps(xa, xb, "128k")
    dpool = A.paired_diffs_all_reps(xa, xb, None)
    dint = {i: d128[i] - d4[i] for i in set(d4) & set(d128)}
    dled = A.paired_diffs_all_reps(xa, xb, "128k", family="ledger")
    cells = finished_cells(xa, xb)
    f128 = A.paired_diffs_all_reps(restrict(xa, cells), restrict(xb, cells), "128k")
    parity = {}
    for ln in LENGTHS:
        shared = sorted(set(xa) & set(xb))
        deltas = [int(xb[k]["prompt_tokens"]) - int(xa[k]["prompt_tokens"]) for k in shared if k[0] == ln]
        parity[ln] = {"pairs": len(deltas), "exact": sum(d == 0 for d in deltas), "min": min(deltas) if deltas else None, "max": max(deltas) if deltas else None}
    return {
        "direction": name,
        "reps_a": sorted({k[2] for k in xa}),
        "reps_b": sorted({k[2] for k in xb}),
        "prompt_tokens_parity": parity,
        "all_rep_item_paired": {
            "at_128k": A.boot_interval(d128, m_bonf=m_bonf),
            "pooled_4k_128k": A.boot_interval(dpool, m_bonf=m_bonf),
            "at_4k": A.boot_interval(d4, m_bonf=m_bonf),
            "interaction_128k_minus_4k": A.boot_interval(dint, m_bonf=m_bonf),
            "exploratory_ledger_128k": A.boot_interval(dled, m_bonf=1),
        },
        "finished_cells_only_exploratory": {
            "note": "cells where every rep of both arms finished; conditional on finishing, exploratory",
            "cells_128k": sum(1 for c in cells if c[0] == "128k"),
            "at_128k": A.boot_interval(f128, m_bonf=1),
        },
    }


def interval_for_read(b: dict, m: int) -> list:
    return b[f"ci95_bonferroni_m{m}"] if m > 1 else b["ci95_unadjusted"]


def classify(b: dict, m: int) -> str:
    lo, hi = interval_for_read(b, m)
    if lo > 0:
        return "above 0"
    if hi < 0:
        return "below 0"
    return "includes 0"


def borderline(b: dict, m: int) -> bool:
    lo, hi = interval_for_read(b, m)
    return min(abs(lo), abs(hi)) < BORDER


def wording(b: dict, m: int) -> str:
    lo, hi = interval_for_read(b, m)
    lo_u, hi_u = b["ci95_unadjusted"]
    tag = f"m={m} Bonferroni" if m > 1 else "unadjusted 95%"
    if lo > 0 or hi < 0:
        s = f"detected ({tag} excludes 0): {b['estimate']:+.4f} [{lo:+.3f}, {hi:+.3f}]"
    else:
        s = f"not detected; rules out outside [{lo:+.3f}, {hi:+.3f}] {tag} (unadjusted [{lo_u:+.3f}, {hi_u:+.3f}]; estimate {b['estimate']:+.4f})"
    if borderline(b, m):
        s += " -- BORDERLINE (a bound within 0.005 of 0)"
    return s


def attribution(h_k: dict, p_k: dict, h_a: dict, p_a: dict, k_a: dict) -> dict:
    """PROTOCOL 3.2, pre-stated. h_k = headoff - kdaoff @128k, p_k = prefilloff - kdaoff @128k (m=2);
    h_a, p_a = arm - anchor @128k (unadjusted); k_a = kdaoff - anchor @128k (context)."""
    ch, cp = classify(h_k, M_PRIMARY), classify(p_k, M_PRIMARY)
    bh, bp = borderline(h_k, M_PRIMARY), borderline(p_k, M_PRIMARY)
    ha, pa = classify(h_a, 1), classify(p_a, 1)
    if bh or bp:
        verdict = "borderline: no attribution (at least one primary bound within 0.005 of 0)"
    elif ch == "above 0" and cp == "includes 0":
        verdict = "attributed to the FP8 head" + (" (headoff-best not detected to differ from anchor)" if ha == "includes 0" else " (headoff-best still differs from anchor: partial)")
    elif cp == "above 0" and ch == "includes 0":
        verdict = "attributed to FP8 MLA/FFN prefill" + (" (prefilloff-best not detected to differ from anchor)" if pa == "includes 0" else " (prefilloff-best still differs from anchor: partial)")
    elif ch == "above 0" and cp == "above 0":
        verdict = "both: turning either off recovers part of the difference"
    elif ch == "includes 0" and cp == "includes 0":
        if ha == "below 0" and pa == "below 0":
            verdict = "neither: both ablation arms remain below anchor and neither differs detectably from kdaoff-best (remaining candidates: FP8_SCALES=best or the arm combination; or the kdaoff-best lead itself is noise)"
        else:
            verdict = "neither detected: no primary contrast separates from 0; the kdaoff-best lead is not attributable to head or prefill with this power"
    else:
        verdict = f"unanticipated pattern (headoff-kdaoff {ch}, prefilloff-kdaoff {cp}): reported as such, no attribution"
    return {
        "headoff_minus_kdaoff_128k": wording(h_k, M_PRIMARY),
        "prefilloff_minus_kdaoff_128k": wording(p_k, M_PRIMARY),
        "headoff_minus_anchor_128k": wording(h_a, 1),
        "prefilloff_minus_anchor_128k": wording(p_a, 1),
        "kdaoff_minus_anchor_128k_context": wording(k_a, 1),
        "verdict": verdict,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(P.RUN / "analysis" / "SUMMARY.json"))
    ap.add_argument("--smoke", action="store_true", help="pre-freeze code-path check: stand in row128-best-partials (decision-closure + replication) for both ablation arms")
    a = ap.parse_args()

    sources = dict(SOURCES)
    if a.smoke:
        sources["headoff-best"] = [DC / "row128-best-partials", REPL / "row128-best-partials"]
        sources["prefilloff-best"] = [DC / "row128-best-partials", REPL / "row128-best-partials"]

    loaded, pointers = {}, {}
    for arm, roots in sources.items():
        recs, ptrs = load_arm(arm, roots)
        if recs:
            loaded[arm], pointers[arm] = recs, ptrs
    missing = [arm for arm in SOURCES if arm not in loaded]
    if missing:
        sys.exit(f"missing arms: {missing}")

    kb, an = loaded["kdaoff-best"], loaded["anchor"]
    ho, po = loaded["headoff-best"], loaded["prefilloff-best"]
    primary = {
        "headoff-best - kdaoff-best": contrast("headoff-best - kdaoff-best", kb, ho, M_PRIMARY),
        "prefilloff-best - kdaoff-best": contrast("prefilloff-best - kdaoff-best", kb, po, M_PRIMARY),
    }
    secondary = {
        "headoff-best - anchor": contrast("headoff-best - anchor", an, ho, 1),
        "prefilloff-best - anchor": contrast("prefilloff-best - anchor", an, po, 1),
        "kdaoff-best - anchor (context)": contrast("kdaoff-best - anchor", an, kb, 1),
        "prefilloff-best - headoff-best (exploratory)": contrast("prefilloff-best - headoff-best", ho, po, 1),
    }
    read = attribution(
        primary["headoff-best - kdaoff-best"]["all_rep_item_paired"]["at_128k"],
        primary["prefilloff-best - kdaoff-best"]["all_rep_item_paired"]["at_128k"],
        secondary["headoff-best - anchor"]["all_rep_item_paired"]["at_128k"],
        secondary["prefilloff-best - anchor"]["all_rep_item_paired"]["at_128k"],
        secondary["kdaoff-best - anchor (context)"]["all_rep_item_paired"]["at_128k"],
    )
    out = {
        "study": "2026-11-19-head-prefill-ablation",
        "smoke": a.smoke,
        "generated_at": P.now_iso(),
        "estimator": "analyze_tasks_dc.py Amendment-1 primary (imported): item unit (n=60), all-rep item means, 10,000-draw item bootstrap (Random(5)), percentile CI; primary family m=2 Bonferroni at 128k",
        "primary_family_m": M_PRIMARY,
        "receipt_pointers": pointers,
        "descriptives": {arm: descriptive(recs) for arm, recs in loaded.items()},
        "primary": primary,
        "secondary": secondary,
        "pre_stated_read": read,
    }
    P.write_json_atomic(a.out, out)
    print(f"Wrote {a.out}")
    for k, v in read.items():
        print(f"  {k}: {v}")
    for arm, d in out["descriptives"].items():
        for ln in LENGTHS:
            if ln in d:
                x = d[ln]
                print(f"  {arm:16s} {ln:4s} reps {x['reps']} score {x['field_score_all_reps']['estimate']:.4f} {x['field_score_all_reps']['ci95_unadjusted']} fin-only {x['finished_only_field_score']} unf {x['unfinished_total']} by-fam-unf {x['unfinished_by_family']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
