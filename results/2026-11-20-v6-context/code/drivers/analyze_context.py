#!/usr/bin/env python3
"""Analysis for 2026-11-20-v6-context (PROTOCOL.md §5). Frozen before any request.

v6 Stage 2 #1: the 2026-11-10 context-probe comparators re-measured on CuteAFD v6.0.0.
Arms (v6): v6-bf16core (reps 0-1 bridge b0 + reps 2-3 here), v6-hqa (reps 0-3, bridge b0), v6-k6compact and
v6-exlr8-k4 (reps 0-3 here). v5 arms by pointer: anchor, hqa, compact, exlr8-k4 (context-probe m0, reps 0-3).
Estimator functions are imported from the unchanged copy of decision-closure `analyze_tasks_dc.py`; the loader,
descriptives, contrast and wording helpers are copied from 2026-11-19-v6-bridge `analyze_bridge.py` (one change:
contrast() names its rep lists minuend/subtrahend, since the bridge's reps_a/reps_b followed argument order).

Family D (m = 4, Bonferroni): within-arm drop, 128k - 4k, item-paired, for each v6 arm.
Family A (m = 6, Bonferroni): arm - v6-bf16core at 128k and at 4k, for v6-hqa, v6-k6compact, v6-exlr8-k4.
Pre-stated reads: PROTOCOL.md §5.1, in `reads()`.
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
BR = Path("<runs>/2026-11-19-v6-bridge")
NEW = P.RUN / "tasks"
SC = P.RUN / "bf16ref" / "scores"
BRSC = BR / "bf16ref" / "scores"
V5SC = Path("<runs>/2026-11-10-context-probe/bf16ref/scores")
LENGTHS = A.LENGTHS
M_DROP = 4
M_ARM = 6
S_MARGIN = 0.002  # single-pass P-B scatter (local benchmark rule)

V6_ARMS = ["v6-bf16core", "v6-hqa", "v6-k6compact", "v6-exlr8-k4"]
SOURCES = {
    "v6-bf16core": [BR / "tasks" / "v6-bf16core", NEW / "v6-bf16core"],
    "v6-hqa": [BR / "tasks" / "v6-hqa"],
    "v6-k6compact": [NEW / "v6-k6compact"],
    "v6-exlr8-k4": [NEW / "v6-exlr8-k4"],
    "v5-anchor": [CP / "anchor"],
    "v5-hqa": [CP / "hqa"],
    "v5-compact": [CP / "compact"],
    "v5-exlr8-k4": [CP / "exlr8-k4"],
}
V5_OF = {"v6-bf16core": "v5-anchor", "v6-hqa": "v5-hqa", "v6-k6compact": "v5-compact", "v6-exlr8-k4": "v5-exlr8-k4"}
EXPECTED_REPS = {"v6-bf16core": [0, 1, 2, 3], "v6-hqa": [0, 1, 2, 3], "v6-k6compact": [0, 1, 2, 3], "v6-exlr8-k4": [0, 1, 2, 3]}
STATIC = {
    # v5 -> v6, same weights (S-type statistics, one per arm)
    "pb_v5compact_vs_v6k6compact": SC / "pb" / "pb-pair-v5compact-vs-v6k6compact.json",
    "pb_v5exlr8_vs_v6exlr8": SC / "pb" / "pb-pair-v5exlr8-vs-v6exlr8.json",
    "pb_v5hqa_vs_v6hqa": BRSC / "pb" / "pb-pair-v5hqa-vs-v6hqa.json",
    "pb_v5anchor_vs_v6bf16core": BRSC / "pb" / "pb-pair-v5anchor-vs-v6bf16core.json",
    "pa_v5compact_vs_v6k6compact": SC / "pa" / "pa-pair-v5compact-vs-v6k6compact.json",
    "pa_v5exlr8_vs_v6exlr8": SC / "pa" / "pa-pair-v5exlr8-vs-v6exlr8.json",
    "pa_v5hqa_vs_v6hqa": BRSC / "pa" / "pa-pair-v5hqa-vs-v6hqa.json",
    "pa_v5anchor_vs_v6bf16core": BRSC / "pa" / "pa-pair-v5anchor-vs-v6bf16core.json",
    # within v6: arm against the v6 anchor, and hqa against k6compact
    "pb_v6bf16core_vs_v6hqa": BRSC / "pb" / "pb-pair-v6hqa-vs-v6bf16core.json",
    "pb_v6bf16core_vs_v6k6compact": SC / "pb" / "pb-pair-v6bf16core-vs-v6k6compact.json",
    "pb_v6bf16core_vs_v6exlr8": SC / "pb" / "pb-pair-v6bf16core-vs-v6exlr8.json",
    "pb_v6hqa_vs_v6k6compact": SC / "pb" / "pb-pair-v6hqa-vs-v6k6compact.json",
    "pa_v6bf16core_vs_v6hqa": BRSC / "pa" / "pa-pair-v6hqa-vs-v6bf16core.json",
    "pa_v6bf16core_vs_v6k6compact": SC / "pa" / "pa-pair-v6bf16core-vs-v6k6compact.json",
    "pa_v6bf16core_vs_v6exlr8": SC / "pa" / "pa-pair-v6bf16core-vs-v6exlr8.json",
    "pa_v6hqa_vs_v6k6compact": SC / "pa" / "pa-pair-v6hqa-vs-v6k6compact.json",
}
# Bridge pair files are written B - A with A = v6-hqa, B = v6-bf16core; the two keys above that read them are
# flipped in static_kl_oriented() so every within-v6 entry reads "arm - v6-bf16core" or "k6compact - hqa".
FLIP = {"pb_v6bf16core_vs_v6hqa", "pa_v6bf16core_vs_v6hqa"}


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
        "reps_minuend": sorted({k[2] for k in xb}),
        "reps_subtrahend": sorted({k[2] for k in xa}),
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


def wording(b: dict, m: int) -> str:
    lo, hi = interval_for_read(b, m)
    lo_u, hi_u = b["ci95_unadjusted"]
    tag = f"m={m} Bonferroni" if m > 1 else "unadjusted 95%"
    if lo > 0 or hi < 0:
        s = f"detected ({tag} excludes 0): {b['estimate']:+.4f} [{lo:+.3f}, {hi:+.3f}]"
    else:
        s = f"not detected; rules out outside [{lo:+.3f}, {hi:+.3f}] {tag} (unadjusted [{lo_u:+.3f}, {hi_u:+.3f}]; estimate {b['estimate']:+.4f})"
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


def static_kl_oriented(key: str, path: Path) -> dict | None:
    s = static_kl(path)
    if s is None or key not in FLIP:
        return s
    lo, hi = s["ci95"]
    t1 = s["top1_dB_minus_A"]
    return {**s, "kl_A": s["kl_B"], "kl_B": s["kl_A"], "dkl": -s["dkl"], "ci95": [-hi, -lo],
            "top1_dB_minus_A": None if t1 is None else -t1, "oriented": "flipped from the bridge file (A = v6-bf16core)"}


def parity_ok(c: dict) -> bool:
    return all(v["pairs"] > 0 and v["exact"] == v["pairs"] for v in c["prompt_tokens_parity"].values())


def drop(name: str, recs: dict) -> dict:
    """Within-arm 128k - 4k, item-paired on all-rep item means (the v5 'drop')."""
    m4 = A.item_means_by_length(recs, length="4k")
    m128 = A.item_means_by_length(recs, length="128k")
    d = {i: m128[i] - m4[i] for i in set(m4) & set(m128)}
    led4 = A.item_means_by_length(recs, length="4k", family="ledger")
    led128 = A.item_means_by_length(recs, length="128k", family="ledger")
    dl = {i: led128[i] - led4[i] for i in set(led4) & set(led128)}
    return {"arm": name, "reps": sorted({k[2] for k in recs}), "drop_128k_minus_4k": A.boot_interval(d, m_bonf=M_DROP),
            "exploratory_ledger_drop": A.boot_interval(dl, m_bonf=1)}


def drop_change(v5: dict, v6: dict) -> dict:
    """(v6 drop) - (v5 drop) for one checkpoint: the cross-engine interaction, item-paired."""
    def per_item(recs):
        m4 = A.item_means_by_length(recs, length="4k")
        m128 = A.item_means_by_length(recs, length="128k")
        return {i: m128[i] - m4[i] for i in set(m4) & set(m128)}
    a, b = per_item(v5), per_item(v6)
    return A.boot_interval({i: b[i] - a[i] for i in set(a) & set(b)}, m_bonf=1)


def reads(drops: dict, fam_a: dict, parity: dict, reps_ok: dict) -> dict:
    """PROTOCOL 5.1, pre-stated."""
    out = {"gate4_parity": parity, "gate7_reps_complete": reps_ok}
    if not all(parity.values()):
        out["verdict"] = "VOID for the pairs whose parity failed: " + ", ".join(k for k, v in parity.items() if not v)
    d_read = {}
    for arm, d in drops.items():
        b = d["drop_128k_minus_4k"]
        lo, hi = interval_for_read(b, M_DROP)
        if hi < 0:
            d_read[arm] = f"drop present on v6: {wording(b, M_DROP)}"
        elif lo > 0:
            d_read[arm] = f"128k above 4k on v6 (unanticipated): {wording(b, M_DROP)}"
        else:
            d_read[arm] = f"drop not detected on v6 at this power: {wording(b, M_DROP)}"
    out["family_D_drop"] = d_read
    present = [a for a, s in d_read.items() if s.startswith("drop present")]
    absent = [a for a, s in d_read.items() if s.startswith("drop not detected")]
    if len(present) == len(d_read):
        out["question_1"] = "the 4K->128K drop is present on v6 in every arm: it is not specific to v5's prefill path"
    elif present:
        out["question_1"] = f"the drop is present on v6 in {present} and not detected in {absent}: arm-dependent; reported as such"
    else:
        out["question_1"] = "the drop is not detected on v6 in any arm at this power; v5's drop is not reproduced"
    a_read = {}
    for k, b in fam_a.items():
        a_read[k] = wording(b, M_ARM)
    out["family_A_arm_vs_v6_anchor"] = a_read
    sep = [k for k, b in fam_a.items() if classify(b, M_ARM) != "includes 0"]
    out["question_2"] = ("no arm separates from the v6 anchor at 4K or 128K (m=6)" if not sep
                         else f"separates from the v6 anchor (m=6): {sep}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(P.RUN / "analysis" / "SUMMARY.json"))
    ap.add_argument("--smoke", action="store_true",
                    help="pre-freeze code-path check: v5 arms stand in for the v6 arms that have no receipts yet")
    a = ap.parse_args()

    sources = dict(SOURCES)
    if a.smoke:
        sources["v6-k6compact"] = [CP / "k325-fp8"]
        sources["v6-exlr8-k4"] = [CP / "exlr8-k4"]
    loaded, pointers = {}, {}
    for arm, roots in sources.items():
        recs, ptrs = load_arm(arm, roots)
        if recs:
            loaded[arm], pointers[arm] = recs, ptrs
    missing = [arm for arm in SOURCES if arm not in loaded]
    if missing:
        sys.exit(f"missing arms: {missing}")

    anchor = loaded["v6-bf16core"]
    drops = {arm: drop(arm, loaded[arm]) for arm in V6_ARMS}
    fam_a, contrasts = {}, {}
    for arm in ("v6-hqa", "v6-k6compact", "v6-exlr8-k4"):
        c = contrast(f"{arm} - v6-bf16core", anchor, loaded[arm], M_ARM)
        contrasts[arm] = c
        fam_a[f"{arm} - v6-bf16core @128k"] = c["all_rep_item_paired"]["at_128k"]
        fam_a[f"{arm} - v6-bf16core @4k"] = c["all_rep_item_paired"]["at_4k"]
    secondary = {
        "v6-k6compact - v6-hqa": contrast("v6-k6compact - v6-hqa", loaded["v6-hqa"], loaded["v6-k6compact"], 1),
        "v6-exlr8-k4 - v6-hqa": contrast("v6-exlr8-k4 - v6-hqa", loaded["v6-hqa"], loaded["v6-exlr8-k4"], 1),
    }
    cross = {}
    for v6arm, v5arm in V5_OF.items():
        c = contrast(f"{v6arm} - {v5arm}", loaded[v5arm], loaded[v6arm], 1)
        c["drop_change_v6_minus_v5"] = drop_change(loaded[v5arm], loaded[v6arm])
        cross[f"{v6arm} - {v5arm}"] = c
    parity = {k: parity_ok(c) for k, c in {**{f"{a} - v6-bf16core": c for a, c in contrasts.items()}, **cross}.items()}
    reps_ok = {arm: sorted({k[2] for k in loaded[arm]}) == EXPECTED_REPS[arm] for arm in V6_ARMS}
    static = {k: static_kl_oriented(k, p) for k, p in STATIC.items()}
    for k, v in static.items():
        if v and "_v5" in k:
            v["within_single_pass_scatter"] = abs(v["dkl"]) <= S_MARGIN
    out = {
        "study": "2026-11-20-v6-context",
        "smoke": a.smoke,
        "generated_at": P.now_iso(),
        "estimator": "analyze_tasks_dc.py Amendment-1 (imported): item unit (n=60), all-rep item means, 10,000-draw item bootstrap (Random(5)), percentile CI; family D m=4 and family A m=6 Bonferroni",
        "receipt_pointers": pointers,
        "descriptives": {arm: descriptive(recs) for arm, recs in loaded.items()},
        "family_D": drops,
        "family_A": contrasts,
        "secondary_within_v6": secondary,
        "cross_engine_v6_minus_v5": cross,
        "static": static,
        "pre_stated_read": reads(drops, fam_a, parity, reps_ok),
    }
    P.write_json_atomic(a.out, out)
    print(f"Wrote {a.out}")
    r = out["pre_stated_read"]
    for k in ("question_1", "question_2"):
        print(f"  {k}: {r[k]}")
    for k, v in r["family_D_drop"].items():
        print(f"  D {k}: {v}")
    for k, v in r["family_A_arm_vs_v6_anchor"].items():
        print(f"  A {k}: {v}")
    for k, v in static.items():
        if v:
            print(f"  static {k}: dKL {v['dkl']:+.5f} {[round(x, 5) for x in v['ci95']]} (A {v['kl_A']:.5f}, B {v['kl_B']:.5f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
