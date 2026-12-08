#!/usr/bin/env python3
"""Analysis for 2026-11-19-v6-bridge (PROTOCOL.md §5). Frozen before any request.

Arms: v6-hqa (reps 0-3), v6-hqa-fp8att (reps 0-1), v6-bf16core (reps 0-1) from this study; v5-hqa and v5-anchor
(2026-11-10 context-probe, reps 0-3, by pointer). Estimator functions are imported from the unchanged copy of
decision-closure `analyze_tasks_dc.py`; the loader, descriptives and contrast helpers are copied verbatim from
2026-11-19-head-prefill-ablation `analyze_ablation.py` (between `sha256_file` and `attribution`).
Static pairs (P-A/P-B, B - A) are read from the score_pa/score_pb pair files that run_bridge.sh writes.

Primary family (m = 2, Bonferroni): v6-hqa - v5-hqa at 128k and at 4k. Gate statistic S: P-B dKL v6-hqa - v5-hqa.
Bridge read: PROTOCOL.md §5.1, implemented in `bridge_read()` below.
Standard library only; run with the drivers' interpreter.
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

CP = Path("<runs>/2026-11-10-context-probe/tasks")
NEW = P.RUN / "tasks"
SC = P.RUN / "bf16ref" / "scores"
V5SC = Path("<runs>/2026-11-10-context-probe/bf16ref/scores")
LENGTHS = A.LENGTHS
M_PRIMARY = 2
BORDER = 0.005   # a task bound within this distance of 0 is borderline (PROTOCOL 5.1)
S_MARGIN = 0.002  # single-pass P-B scatter (local benchmark rule; PROTOCOL 5.1)

SOURCES = {
    "v6-hqa": [NEW / "v6-hqa"],
    "v6-hqa-fp8att": [NEW / "v6-hqa-fp8att"],
    "v6-bf16core": [NEW / "v6-bf16core"],
    "v5-hqa": [CP / "hqa"],
    "v5-anchor": [CP / "anchor"],
}
STATIC = {
    "pb_v5hqa_vs_v6hqa_r0": SC / "pb" / "pb-pair-v5hqa-vs-v6hqa.json",
    "pb_v5hqa_vs_v6hqa_r1": SC / "pb" / "pb-pair-v5hqa-vs-v6hqa-r1.json",
    "pb_v6hqa_r0_vs_r1": SC / "pb" / "pb-pair-v6hqa-r0-r1.json",
    "pb_v6hqa_vs_v6hqafp8att": SC / "pb" / "pb-pair-v6hqa-vs-v6hqafp8att.json",
    "pb_v5anchor_vs_v6bf16core": SC / "pb" / "pb-pair-v5anchor-vs-v6bf16core.json",
    "pb_v6hqa_vs_v6bf16core": SC / "pb" / "pb-pair-v6hqa-vs-v6bf16core.json",
    "pa_v5hqa_vs_v6hqa": SC / "pa" / "pa-pair-v5hqa-vs-v6hqa.json",
    "pa_v5anchor_vs_v6bf16core": SC / "pa" / "pa-pair-v5anchor-vs-v6bf16core.json",
    "pa_v6hqa_vs_v6bf16core": SC / "pa" / "pa-pair-v6hqa-vs-v6bf16core.json",
}
ROWS_EQUAL = {
    "gate5_v6hqa_r0_r1": SC / "pb" / "rows-equal-v6hqa-r0-r1.json",
    "gate6_v6hqa_vs_fp8att": SC / "pb" / "rows-equal-v6hqa-vs-fp8att.json",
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



def static_kl(path: Path) -> dict | None:
    """KL B - A (point, 95% interval) and the A/B levels from a score_pa/score_pb pair file."""
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    o = d["gen"]["overall"] if "gen" in d else d["overall"]
    kl = o["kl"]
    return {"file": str(path), "rows": o.get("rows"), "kl_A": kl["A"], "kl_B": kl["B"],
            "dkl": kl["B_minus_A"], "ci95": kl["ci95"],
            "top1_dB_minus_A": o.get("top1", {}).get("B_minus_A")}


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def gate_s(static: dict, gate5: dict | None) -> dict | None:
    """S = P-B dKL v6-hqa - v5-hqa. r0 against r0; if gate 5 shows r0 != r1, the r0/r1 mean of the point and the
    union of the two intervals (PROTOCOL 4, gate 5)."""
    s0, s1 = static.get("pb_v5hqa_vs_v6hqa_r0"), static.get("pb_v5hqa_vs_v6hqa_r1")
    if s0 is None:
        return None
    if gate5 is None or gate5.get("equal") or s1 is None:
        return {"point": s0["dkl"], "ci95": s0["ci95"], "basis": "r0" if (gate5 or {}).get("equal") else "r0 (gate 5 unavailable)"}
    return {"point": (s0["dkl"] + s1["dkl"]) / 2, "ci95": [min(s0["ci95"][0], s1["ci95"][0]), max(s0["ci95"][1], s1["ci95"][1])],
            "basis": "r0/r1 mean, union of intervals (gate 5: r0 != r1)"}


def parity_ok(c: dict) -> bool:
    return all(v["pairs"] > 0 and v["exact"] == v["pairs"] for v in c["prompt_tokens_parity"].values())


def bridge_read(s: dict | None, t128: dict, t4: dict, parity: bool) -> dict:
    """PROTOCOL 5.1, pre-stated, rows in table order."""
    out = {"S": s, "T128": wording(t128, M_PRIMARY), "T4": wording(t4, M_PRIMARY), "gate4_parity": parity}
    if not parity:
        out["verdict"] = "VOID: gate 4 (prompt-token parity) failed on a primary pair; no bridge read"
        return out
    if s is None:
        out["verdict"] = "incomplete: P-B gate statistic S missing; no bridge read"
        return out
    c128, c4 = classify(t128, M_PRIMARY), classify(t4, M_PRIMARY)
    s_lo, s_hi = s["ci95"]
    s_incl0 = s_lo <= 0 <= s_hi
    s_small = abs(s["point"]) <= S_MARGIN
    t_incl0 = c128 == "includes 0" and c4 == "includes 0"
    if borderline(t128, M_PRIMARY) or borderline(t4, M_PRIMARY) or (s_small and not s_incl0):
        verdict = "borderline: reported as such; Stage 2 re-measures its comparators on v6"
    elif s_small and s_incl0 and t_incl0:
        verdict = "carries over at this power: Stage 2 may pair v6 arms against v5 receipts, with the T bounds stated as the limit"
    elif (not s_small) and (not s_incl0) and t_incl0:
        verdict = "static shift only: v5 task numbers pair at task power, v5 KL numbers do not; Stage 2 re-scores statically on v6"
    elif not t_incl0:
        verdict = "v6 is a new baseline: Stage 2 re-measures every comparator on v6; v5 numbers stay v5-scoped"
    else:
        verdict = f"unanticipated (S {s['point']:+.4f} {s['ci95']}, T128 {c128}, T4 {c4}): reported as such"
    out["verdict"] = verdict
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(P.RUN / "analysis" / "SUMMARY.json"))
    ap.add_argument("--smoke", action="store_true",
                    help="pre-freeze code-path check: v5 compact / exlr8-k4 / k325-fp8 stand in for the three v6 arms; v5 pair files for S")
    a = ap.parse_args()

    sources = dict(SOURCES)
    static_paths = dict(STATIC)
    rows_equal_paths = dict(ROWS_EQUAL)
    if a.smoke:
        sources["v6-hqa"] = [CP / "compact"]
        sources["v6-hqa-fp8att"] = [CP / "exlr8-k4"]
        sources["v6-bf16core"] = [CP / "k325-fp8"]
        static_paths["pb_v5hqa_vs_v6hqa_r0"] = V5SC / "pb" / "pb-pair-hqa-compact.json"
        static_paths["pa_v5hqa_vs_v6hqa"] = V5SC / "pa" / "pa-pair-hqa-vs-compact.json"
        rows_equal_paths = {}

    loaded, pointers = {}, {}
    for arm, roots in sources.items():
        recs, ptrs = load_arm(arm, roots)
        if recs:
            loaded[arm], pointers[arm] = recs, ptrs
    missing = [arm for arm in SOURCES if arm not in loaded]
    if missing:
        sys.exit(f"missing arms: {missing}")

    v6h, v6f, v6b = loaded["v6-hqa"], loaded["v6-hqa-fp8att"], loaded["v6-bf16core"]
    v5h, v5a = loaded["v5-hqa"], loaded["v5-anchor"]
    primary = contrast("v6-hqa - v5-hqa", v5h, v6h, M_PRIMARY)
    secondary = {
        "v6-hqa - v6-hqa-fp8att (decode tier)": contrast("v6-hqa - v6-hqa-fp8att", v6f, v6h, 1),
        "v6-hqa-fp8att - v5-hqa (engine change without the decode tier)": contrast("v6-hqa-fp8att - v5-hqa", v5h, v6f, 1),
        "v6-bf16core - v5-anchor (anchor redefinition)": contrast("v6-bf16core - v5-anchor", v5a, v6b, 1),
        "v6-bf16core - v6-hqa (v6 counterpart of v5 anchor - hqa)": contrast("v6-bf16core - v6-hqa", v6h, v6b, 1),
        "v6-hqa - v5-hqa (unadjusted view)": contrast("v6-hqa - v5-hqa", v5h, v6h, 1),
        "v5-anchor - v5-hqa (context)": contrast("v5-anchor - v5-hqa", v5h, v5a, 1),
    }
    static = {k: static_kl(p) for k, p in static_paths.items()}
    rows_equal = {k: read_json(p) for k, p in rows_equal_paths.items()}
    s = gate_s(static, rows_equal.get("gate5_v6hqa_r0_r1"))
    read = bridge_read(s, primary["all_rep_item_paired"]["at_128k"], primary["all_rep_item_paired"]["at_4k"], parity_ok(primary))
    g6 = rows_equal.get("gate6_v6hqa_vs_fp8att")
    read["gate5_pb_repeat_equal"] = (rows_equal.get("gate5_v6hqa_r0_r1") or {}).get("equal")
    read["gate6_decode_tier_separation"] = None if g6 is None else g6.get("equal")
    read["decomposition"] = ("void: gate 6 failed (ATTENTION_PRECISION changed the prefill path)" if g6 is not None and not g6.get("equal")
                             else "valid" if g6 is not None else "gate 6 unavailable")
    out = {
        "study": "2026-11-19-v6-bridge",
        "smoke": a.smoke,
        "generated_at": P.now_iso(),
        "estimator": "analyze_tasks_dc.py Amendment-1 primary (imported): item unit (n=60), all-rep item means, 10,000-draw item bootstrap (Random(5)), percentile CI; primary family m=2 Bonferroni (128k, 4k)",
        "primary_family_m": M_PRIMARY,
        "receipt_pointers": pointers,
        "descriptives": {arm: descriptive(recs) for arm, recs in loaded.items()},
        "primary": primary,
        "secondary": secondary,
        "static": static,
        "rows_equal": rows_equal,
        "pre_stated_read": read,
    }
    P.write_json_atomic(a.out, out)
    print(f"Wrote {a.out}")
    for k, v in read.items():
        print(f"  {k}: {v}")
    for k, v in static.items():
        if v:
            print(f"  static {k}: dKL {v['dkl']:+.5f} {[round(x, 5) for x in v['ci95']]} (A {v['kl_A']:.5f}, B {v['kl_B']:.5f})")
    for arm, d in out["descriptives"].items():
        for ln in LENGTHS:
            if ln in d:
                x = d[ln]
                print(f"  {arm:14s} {ln:4s} reps {x['reps']} score {x['field_score_all_reps']['estimate']:.4f} {x['field_score_all_reps']['ci95_unadjusted']} fin-only {x['finished_only_field_score']} unf {x['unfinished_total']} by-fam-unf {x['unfinished_by_family']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
