#!/usr/bin/env python3
"""Stage 2B analyzer (Amendment 1): Paired long-context (4K vs 127K) and cross-engine
(CuteAFD v5 vs vLLM K4) analysis for `2026-11-18-decision-closure`.

Reads new Stage 2B receipts (`kdaoff-best`, `row128-best-partials`, `vllm-k4`) alongside read-only
historical receipts from `<runs>/2026-11-15-fp8-core-contrasts/tasks/{core-fp8,fp8c,k325-fp8c}/`
and `<runs>/2026-11-10-context-probe/tasks/{anchor,hqa,compact,exlr8-k4,k325-fp8}/`.

Amendment 1 fixes (`U1`):
  - Primary `paired_diffs_all_reps()` pairs strictly by `item` (and `length`), averaging ALL available
    reps within each arm (`r0..r3` for 4-rep historical arms, `r0..r1` for 2-pass Stage 2B arms) before
    taking `item_mean(B) - item_mean(A)`. Eliminates `anchor r0` (`0.875` vs 4-rep `0.918`) outlier bias
    and halves `128k` CI width.
  - Strict matched-rep pairing (`rep in shared_reps`) is computed alongside as a secondary sensitivity check.
  - `arm_descriptive()` uses ALL available reps per arm rather than truncating to `(0, 1)`.
  - Both unadjusted 95% CIs and primary-family Bonferroni `(1 - 0.05/m)` (`m = 4`) CIs are reported
    with strict `"not detected; rules out [lo, hi]"` framing.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probelib_dc as P  # noqa: E402

NEW_TASKS = P.RUN / "tasks"
PREV_TASKS_10 = P.PREV_PROBE / "tasks"
PREV_TASKS_15 = Path("<runs>/2026-11-15-fp8-core-contrasts/tasks")
ANALYSIS_DIR = P.RUN / "analysis"
LENGTHS = ["4k", "128k"]
BOOT = 10_000
PRIMARY_M = 4

PRIMARY_CONTRASTS = [
    ("anchor", "kdaoff-best", "kdaoff-best vs anchor (BF16 KDA + FP8 best head & MLA/FFN prefill vs all-BF16 core)"),
    ("kdaoff-best", "row128-best-partials", "row128-best-partials vs kdaoff-best (1-factor Row128 KDA format step at 4K & 127K)"),
    ("core-fp8", "row128-best-partials", "row128-best-partials vs core-fp8 (FP8_SCALES=best + partials vs pow2 + output-shard)"),
    ("vllm-k4", "kdaoff-best", "kdaoff-best vs vllm-k4 [engine + checkpoint: CuteAFD v5 / wrldsuksgo2mars K4 vs vLLM v0.9.2 / brandonmusic tr3-4bpw]"),
]

SECONDARY_CONTRASTS = [
    ("vllm-k4", "fp8c", "fp8c vs vllm-k4 [engine + checkpoint]"),
    ("vllm-k4", "anchor", "anchor vs vllm-k4 [engine + checkpoint]"),
    ("vllm-k4", "hqa", "hqa vs vllm-k4 [engine + checkpoint]"),
    ("vllm-k4", "row128-best-partials", "row128-best-partials vs vllm-k4 [engine + checkpoint]"),
    ("vllm-k4", "compact", "compact vs vllm-k4 [engine + checkpoint]"),
    ("vllm-k4", "exlr8-k4", "exlr8-k4 vs vllm-k4 [engine + checkpoint]"),
    ("vllm-k4", "k325-fp8", "k325-fp8 vs vllm-k4 [engine + checkpoint]"),
    ("kdaoff-best", "fp8c", "fp8c (2026-11-15) vs kdaoff-best"),
    ("row128-best-partials", "fp8c", "fp8c (2026-11-15) vs row128-best-partials"),
]


def load_arm_single(arm: str, set_name: str = "measured") -> dict[tuple[str, str, int], dict]:
    """Load `single` final records `(length, item, rep) -> rec` from new study first, else 11-15 / 11-10."""
    roots = [NEW_TASKS / arm, PREV_TASKS_15 / arm, PREV_TASKS_10 / arm]
    finals: dict[tuple[str, str, int], dict] = {}
    for root in roots:
        if not root.exists():
            continue
        for report in sorted(root.glob("*/*/report.json")):
            rep_doc = json.loads(report.read_text())
            if rep_doc.get("args", {}).get("set") != set_name:
                continue
            cell = report.parent.name.rsplit("-rep", 1)[0]
            if cell != "single":
                continue
            for r in P.read_jsonl(report.parent / "requests.jsonl"):
                if r.get("final") and r.get("status") == "ok" and r["length"] in LENGTHS:
                    finals[(r["length"], r["item"], int(r["rep"]))] = r
        if finals:
            break
    return finals


def field_score(r: dict) -> float:
    s = r.get("score") or {}
    if r["finish_class"] != "stop" or not s.get("fields"):
        return 0.0
    return s["correct"] / s["fields"]


def all_right(r: dict) -> bool:
    return field_score(r) == 1.0


def boot_interval(per_item: dict[str, float], m_bonf: int = 1, seed: int = 5) -> dict | None:
    items = sorted(per_item)
    if not items:
        return None
    vals = [per_item[i] for i in items]
    point = statistics.fmean(vals)
    rng = random.Random(seed)
    n = len(vals)
    draws = sorted(statistics.fmean(vals[rng.randrange(n)] for _ in range(n)) for _ in range(BOOT))
    lo95, hi95 = draws[int(0.025 * BOOT)], draws[int(0.975 * BOOT) - 1]
    out = {
        "estimate": round(point, 6),
        "ci95_unadjusted": [round(lo95, 6), round(hi95, 6)],
        "n_items": n,
    }
    if m_bonf > 1:
        alpha_half = 0.025 / m_bonf
        lo_b = draws[max(0, int(alpha_half * BOOT))]
        hi_b = draws[min(BOOT - 1, int((1.0 - alpha_half) * BOOT) - 1)]
        out[f"ci95_bonferroni_m{m_bonf}"] = [round(lo_b, 6), round(hi_b, 6)]
        detected = lo_b > 0 or hi_b < 0
        out["decision"] = (
            f"detected (Bonferroni m={m_bonf} excludes 0)"
            if detected
            else f"not detected; rules out [{lo95:+.3f}, {hi95:+.3f}] unadjusted / [{lo_b:+.3f}, {hi_b:+.3f}] Bonferroni (m={m_bonf})"
        )
    else:
        detected = lo95 > 0 or hi95 < 0
        out["decision"] = (
            "indicated (unadjusted 95% excludes 0)"
            if detected
            else f"not detected; rules out [{lo95:+.3f}, {hi95:+.3f}] unadjusted"
        )
    return out


def item_means_by_length(recs: dict, length: str | None = None, family: str | None = None) -> dict[str, float]:
    """Average score across ALL available reps for each item (within `length` or pooled across LENGTHS)."""
    by_len_item: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (ln, item, _rep), r in recs.items():
        if length is not None and ln != length:
            continue
        if family is not None and r["family"] != family:
            continue
        by_len_item[(ln, item)].append(field_score(r))
    if length is not None:
        return {item: statistics.fmean(vs) for (_ln, item), vs in by_len_item.items()}
    # Equal weight per length (`4k` and `128k`) for each item present at both lengths
    per_item: dict[str, list[float]] = defaultdict(list)
    for (_ln, item), vs in by_len_item.items():
        per_item[item].append(statistics.fmean(vs))
    return {item: statistics.fmean(vs) for item, vs in per_item.items()}


def paired_diffs_all_reps(xa: dict, xb: dict, length: str | None = None, family: str | None = None) -> dict[str, float]:
    """Primary Amendment-1 pairing: item-paired difference using ALL available reps in each arm."""
    ma = item_means_by_length(xa, length=length, family=family)
    mb = item_means_by_length(xb, length=length, family=family)
    return {item: mb[item] - ma[item] for item in set(ma) & set(mb)}


def paired_diffs_matched_reps(xa: dict, xb: dict, length: str | None = None, family: str | None = None) -> dict[str, float]:
    """Secondary sensitivity pairing: restrict strictly to shared `(length, item, rep)` keys."""
    shared_reps = sorted({k[2] for k in xa} & {k[2] for k in xb})
    acc = defaultdict(list)
    for k in set(xa) & set(xb):
        ln, item, rep = k
        if rep not in shared_reps:
            continue
        if length is not None and ln != length:
            continue
        if family is not None and xa[k]["family"] != family:
            continue
        acc[item].append(field_score(xb[k]) - field_score(xa[k]))
    return {item: statistics.fmean(vs) for item, vs in acc.items()}


def mcnemar(pairs: list[tuple[bool, bool]]) -> dict:
    b = sum(x and not y for x, y in pairs)
    c = sum(y and not x for x, y in pairs)
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (2 ** n))
    return {
        "pairs": len(pairs),
        "a_only": b,
        "b_only": c,
        "discordant_fraction": round(n / len(pairs), 4) if pairs else None,
        "p_exact": round(p, 4),
    }


def arm_descriptive(arm: str, recs: dict) -> dict:
    reps_present = sorted({k[2] for k in recs})
    by_len = {}
    for ln in LENGTHS:
        rs = [r for (l2, _it, _rp), r in recs.items() if l2 == ln]
        if not rs:
            continue
        per_it = item_means_by_length(recs, length=ln)
        per_rep = {}
        for rp in reps_present:
            r_rp = [r for (l2, _it, r2), r in recs.items() if l2 == ln and r2 == rp]
            if r_rp:
                per_rep[f"rep{rp}"] = {
                    "field_score": round(statistics.fmean(field_score(r) for r in r_rp), 4),
                    "unfinished": sum(r["finish_class"] != "stop" for r in r_rp),
                    "n": len(r_rp),
                }
        fc = [r["finish_class"] for r in rs]
        by_len[ln] = {
            "reps_used": reps_present,
            "n_requests": len(rs),
            "field_score": boot_interval(per_it),
            "per_rep_breakdown": per_rep,
            "all_fields_correct_fraction": round(statistics.fmean(float(all_right(r)) for r in rs), 4),
            "finished_only_field_score": round(
                statistics.fmean(field_score(r) for r in rs if r["finish_class"] == "stop"), 4
            )
            if any(r["finish_class"] == "stop" for r in rs)
            else None,
            "finish_counts": {k: fc.count(k) for k in sorted(set(fc))},
            "reasoning_chars_median": statistics.median(r["reasoning_chars"] for r in rs),
            "completion_tokens_median": statistics.median(
                [r["completion_tokens"] for r in rs if r.get("completion_tokens") is not None] or [0]
            ),
            "decode_tok_s_median": round(
                statistics.median([r["decode_tok_s"] for r in rs if r.get("decode_tok_s") is not None] or [0.0]), 2
            ),
            "ttft_s_median": round(
                statistics.median([r["ttft_s"] for r in rs if r.get("ttft_s") is not None] or [0.0]), 2
            ),
        }

    floor = None
    if 0 in reps_present and 1 in reps_present:
        keys01 = sorted((ln, it) for (ln, it, rp) in recs if rp == 0 and (ln, it, 1) in recs)
        floor = {
            "pooled_4k_128k": mcnemar([(all_right(recs[(ln, it, 0)]), all_right(recs[(ln, it, 1)])) for ln, it in keys01]),
            "4k_only": mcnemar([(all_right(recs[(ln, it, 0)]), all_right(recs[(ln, it, 1)])) for ln, it in keys01 if ln == "4k"]),
            "128k_only": mcnemar([(all_right(recs[(ln, it, 0)]), all_right(recs[(ln, it, 1)])) for ln, it in keys01 if ln == "128k"]),
        }
    return {"arm": arm, "reps_present": reps_present, "by_length": by_len, "rep0_vs_rep1_flip_floor": floor}


def evaluate_contrast(arm_a: str, arm_b: str, desc: str, xa: dict, xb: dict, m_bonf: int) -> dict:
    # Primary: all-reps item-level pairing (Amendment 1 / U1)
    d4 = paired_diffs_all_reps(xa, xb, "4k")
    d128 = paired_diffs_all_reps(xa, xb, "128k")
    d_pool = paired_diffs_all_reps(xa, xb, None)
    d_inter = {i: d128[i] - d4[i] for i in set(d4) & set(d128)}
    d_ledger_128 = paired_diffs_all_reps(xa, xb, "128k", family="ledger")

    # Secondary sensitivity: strict matched-rep pairing
    m4 = paired_diffs_matched_reps(xa, xb, "4k")
    m128 = paired_diffs_matched_reps(xa, xb, "128k")
    m_pool = paired_diffs_matched_reps(xa, xb, None)
    m_inter = {i: m128[i] - m4[i] for i in set(m4) & set(m128)}

    reps_a = sorted({k[2] for k in xa})
    reps_b = sorted({k[2] for k in xb})
    shared_reps = sorted(set(reps_a) & set(reps_b))
    mc_by_rep = {}
    for rp in shared_reps:
        keys = sorted(k for k in set(xa) & set(xb) if k[2] == rp)
        mc_by_rep[f"rep{rp}_pooled"] = mcnemar([(all_right(xa[k]), all_right(xb[k])) for k in keys])
        keys128 = [k for k in keys if k[0] == "128k"]
        mc_by_rep[f"rep{rp}_128k"] = mcnemar([(all_right(xa[k]), all_right(xb[k])) for k in keys128])

    # Prompt-token parity check across matched (length, item, rep) pairs at both 4k and 128k (127K)
    parity = {}
    for ln in LENGTHS:
        p_keys = sorted(k for k in set(xa) & set(xb) if k[0] == ln and k[2] in shared_reps)
        deltas = [
            int(xb[k]["prompt_tokens"]) - int(xa[k]["prompt_tokens"])
            for k in p_keys
            if xa[k].get("prompt_tokens") is not None and xb[k].get("prompt_tokens") is not None
        ]
        parity[ln] = {
            "pairs_checked": len(deltas),
            "exact_match_count": sum(d == 0 for d in deltas),
            "exact_parity": bool(deltas) and all(d == 0 for d in deltas),
            "min_delta": min(deltas) if deltas else None,
            "max_delta": max(deltas) if deltas else None,
        }

    return {
        "reference_a": arm_a,
        "candidate_b": arm_b,
        "direction": f"{arm_b} - {arm_a}",
        "description": desc,
        "contrast_scope": "engine + checkpoint" if "vllm-k4" in (arm_a, arm_b) else "same engine & expert checkpoint",
        "reps_a": reps_a,
        "reps_b": reps_b,
        "shared_reps": shared_reps,
        "prompt_tokens_parity": parity,
        "primary_all_reps_item_paired": {
            "pooled_4k_128k": boot_interval(d_pool, m_bonf=m_bonf),
            "at_4k": boot_interval(d4, m_bonf=m_bonf),
            "at_128k": boot_interval(d128, m_bonf=m_bonf),
            "interaction_128k_minus_4k": boot_interval(d_inter, m_bonf=m_bonf),
            "exploratory_ledger_128k": boot_interval(d_ledger_128, m_bonf=1),
        },
        "sensitivity_matched_reps_only": {
            "pooled_4k_128k": boot_interval(m_pool, m_bonf=m_bonf),
            "at_4k": boot_interval(m4, m_bonf=m_bonf),
            "at_128k": boot_interval(m128, m_bonf=m_bonf),
            "interaction_128k_minus_4k": boot_interval(m_inter, m_bonf=m_bonf),
        },
        "mcnemar_all_fields_correct": mc_by_rep,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", default="measured")
    a = ap.parse_args()

    candidate_arms = [
        "anchor",
        "hqa",
        "compact",
        "exlr8-k4",
        "k325-fp8",
        "core-fp8",
        "fp8c",
        "k325-fp8c",
        "kdaoff-best",
        "row128-best-partials",
        "vllm-k4",
    ]
    loaded = {arm: load_arm_single(arm, a.set) for arm in candidate_arms}
    loaded = {arm: recs for arm, recs in loaded.items() if recs}

    descriptives = {arm: arm_descriptive(arm, recs) for arm, recs in loaded.items()}

    primary_out = {}
    for arm_a, arm_b, desc in PRIMARY_CONTRASTS:
        if arm_a in loaded and arm_b in loaded:
            primary_out[f"{arm_b}__minus__{arm_a}"] = evaluate_contrast(
                arm_a, arm_b, desc, loaded[arm_a], loaded[arm_b], m_bonf=PRIMARY_M
            )

    secondary_out = {}
    for arm_a, arm_b, desc in SECONDARY_CONTRASTS:
        if arm_a in loaded and arm_b in loaded:
            secondary_out[f"{arm_b}__minus__{arm_a}"] = evaluate_contrast(
                arm_a, arm_b, desc, loaded[arm_a], loaded[arm_b], m_bonf=1
            )

    out = {
        "generated_at": P.now_iso(),
        "schema": "stage2b-tasks-summary-amend1",
        "set": a.set,
        "lengths": LENGTHS,
        "primary_family_m": PRIMARY_M,
        "arms_loaded": sorted(loaded),
        "descriptives": descriptives,
        "primary_contrasts": primary_out,
        "secondary_contrasts": secondary_out,
    }
    out_path = ANALYSIS_DIR / "STAGE2B_TASKS_SUMMARY.json"
    P.write_json_atomic(out_path, out)
    print(f"Wrote {out_path} (arms loaded: {sorted(loaded)})")
    for k, v in primary_out.items():
        p = v["primary_all_reps_item_paired"]["pooled_4k_128k"]
        i = v["primary_all_reps_item_paired"]["interaction_128k_minus_4k"]
        print(f"  [PRIMARY] {k}: pooled={p['estimate']:+.3f} ({p['decision']}) | 128k-4k={i['estimate']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
