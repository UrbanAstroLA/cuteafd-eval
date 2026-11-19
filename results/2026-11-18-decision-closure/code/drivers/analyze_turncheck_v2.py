#!/usr/bin/env python3
"""Stage 2A analyzer (Amendment 1): Turn Check v2 within-arm geometry contrasts & between-arm recurrent drift.

Computes:
  1. Within-arm Part A contrasts across the 12 turn frontiers (`mid` + `final` of 6 conversations):
       - `cold` vs `cold_b`: within-launch determinism floor (2 frontiers)
       - `cold` vs `cuts`: pure prefill chunk-cut boundary rounding
       - `cuts` vs `decode64`: pure assistant decode-vs-prefill history effect (at matched chunk cuts)
       - `cold` vs `decode64`: net served multi-turn cache history vs single-shot cold prefill
     Both at row 0 (turn-opening logit distribution, 0 token divergence across all 12 frontiers) and
     over the common greedy prefix up to `record_rows=16`.
  2. Between-arm Part A (`decode64` row 0) and Part B (`decode_score`, 384 matched positions across 0-93K
     assistant-decoded multi-turn depth) exact full-vocabulary float64 KL, excess NLL, and top-1 agreement:
       - `kdaoff-best` vs `anchor-best` (FP8 best head + MLA/FFN prefill effect on multi-turn decode)
       - `row128-best-partials` vs `kdaoff-best` (pure Row128 KDA recurrent drift across multi-turn history)
       - `row128-best-partials` vs `anchor-best` (net fast BF16core recipe vs BF16 reference)
       - `fp8c` vs `anchor-best` (HQA fp8-compact recipe vs BF16 reference)
     Includes tail-robust metrics (Amendment 1 / U3): unclipped mean, median, 5%-trimmed mean,
     sure-row (`p_ref >= 0.90`) KL, `>1.0 nat` collapse-row counts, per-conversation trajectories,
     and pure `code-2turn` (`conv-00..02`, n=3) slopes alongside pooled `n=4` (`conv-00,01,02,05`).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probelib_dc as P  # noqa: E402

CONVS_DIR = P.RUN / "turncheck_v2" / "conversations"
RECEIPTS_DIR = P.RUN / "turncheck_v2" / "receipts"
ANALYSIS_DIR = P.RUN / "analysis"
BOOT = 10_000
CODE_ONLY_CONVS = {"conv-00", "conv-01", "conv-02"}

WITHIN_PAIRS = [
    ("cold", "cold_b", "determinism floor: cold twice"),
    ("cold", "cuts", "prefill chunk-cut boundary effect"),
    ("cuts", "decode64", "decode-written vs prefill-written assistant history"),
    ("cold", "decode64", "net multi-turn decode history vs cold one-shot prefill"),
]

BETWEEN_PAIRS = [
    ("anchor-best", "kdaoff-best", "FP8 best head + MLA/FFN prefill (BF16 KDA held fixed)"),
    ("kdaoff-best", "row128-best-partials", "Row128 KDA format recurrent drift (partials, best scales)"),
    ("anchor-best", "row128-best-partials", "row128-best-partials vs BF16 anchor-best"),
    ("anchor-best", "fp8c", "HQA fp8-compact vs BF16 anchor-best"),
]


def common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def trimmed_mean(xs: list[float], trim_frac: float = 0.05) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = int(math.floor(len(s) * trim_frac))
    core = s[k : len(s) - k] if len(s) - 2 * k >= 1 else s
    return statistics.fmean(core)


def summarize_values(xs: list[float]) -> dict | None:
    if not xs:
        return None
    s = sorted(xs)
    return {
        "n": len(s),
        "mean": round(statistics.fmean(s), 8),
        "median": round(statistics.median(s), 8),
        "trimmed5_mean": round(trimmed_mean(s, 0.05), 8),
        "p90": round(s[min(len(s) - 1, int(0.90 * len(s)))], 8),
        "max": round(s[-1], 8),
        "gt_0p1_count": sum(v > 0.1 for v in s),
        "gt_1p0_count": sum(v > 1.0 for v in s),
    }


def cluster_boot(by_conv: dict[str, list[float]], reducer=statistics.fmean, seed: int = 17) -> dict | None:
    keys = sorted(k for k, v in by_conv.items() if v)
    if not keys:
        return None
    conv_vals = [reducer(by_conv[k]) for k in keys]
    point = statistics.fmean(conv_vals)
    if len(conv_vals) < 2:
        return {"mean": round(point, 8), "ci95": [round(point, 8), round(point, 8)], "n_conversations": len(conv_vals)}
    rng = random.Random(seed)
    n = len(conv_vals)
    draws = sorted(statistics.fmean(conv_vals[rng.randrange(n)] for _ in range(n)) for _ in range(BOOT))
    return {
        "mean": round(point, 8),
        "ci95": [round(draws[int(0.025 * BOOT)], 8), round(draws[int(0.975 * BOOT) - 1], 8)],
        "n_conversations": n,
    }


def robust_cluster_summary(by_conv: dict[str, list[float]], subset: set[str] | None = None) -> dict | None:
    filtered = {k: v for k, v in by_conv.items() if v and (subset is None or k in subset)}
    if not filtered:
        return None
    pooled = [x for k in sorted(filtered) for x in filtered[k]]
    return {
        "pooled": summarize_values(pooled),
        "cluster_mean": cluster_boot(filtered, statistics.fmean),
        "cluster_median": cluster_boot(filtered, statistics.median),
        "cluster_trimmed5": cluster_boot(filtered, lambda xs: trimmed_mean(xs, 0.05)),
        "per_conversation": {k: summarize_values(filtered[k]) for k in sorted(filtered)},
    }


def slope_summary(lo_map: dict[str, list[float]], hi_map: dict[str, list[float]], subset: set[str] | None = None) -> dict | None:
    shared = sorted(
        cid for cid in set(lo_map) & set(hi_map)
        if lo_map[cid] and hi_map[cid] and (subset is None or cid in subset)
    )
    if not shared:
        return None
    pooled_lo = [x for c in shared for x in lo_map[c]]
    pooled_hi = [x for c in shared for x in hi_map[c]]
    lo_t5, hi_t5 = trimmed_mean(pooled_lo, 0.05), trimmed_mean(pooled_hi, 0.05)
    lo_med, hi_med = statistics.median(pooled_lo), statistics.median(pooled_hi)
    return {
        "conversations": shared,
        "shallow_lt25k_trimmed5": round(lo_t5, 8),
        "deep_gt50k_trimmed5": round(hi_t5, 8),
        "trimmed5_ratio_gt50k_over_lt25k": round(hi_t5 / lo_t5, 4) if lo_t5 > 1e-12 else None,
        "shallow_lt25k_median": round(lo_med, 8),
        "deep_gt50k_median": round(hi_med, 8),
        "median_ratio_gt50k_over_lt25k": round(hi_med / lo_med, 4) if lo_med > 1e-12 else None,
        "mean_slope": cluster_boot({c: [statistics.fmean(hi_map[c]) - statistics.fmean(lo_map[c])] for c in shared}),
        "median_slope": cluster_boot({c: [statistics.median(hi_map[c]) - statistics.median(lo_map[c])] for c in shared}),
        "trimmed5_slope": cluster_boot(
            {c: [trimmed_mean(hi_map[c], 0.05) - trimmed_mean(lo_map[c], 0.05)] for c in shared}
        ),
        "per_conversation_delta": {
            c: {
                "mean_delta": round(statistics.fmean(hi_map[c]) - statistics.fmean(lo_map[c]), 8),
                "median_delta": round(statistics.median(hi_map[c]) - statistics.median(lo_map[c]), 8),
                "trimmed5_delta": round(trimmed_mean(hi_map[c], 0.05) - trimmed_mean(lo_map[c], 0.05), 8),
                "trimmed5_ratio": round(trimmed_mean(hi_map[c], 0.05) / trimmed_mean(lo_map[c], 0.05), 4)
                if trimmed_mean(lo_map[c], 0.05) > 1e-12 else None,
            }
            for c in shared
        },
    }


def load_arm_receipts(arm: str, run_tag: str = "r0") -> dict[str, dict]:
    d = RECEIPTS_DIR / arm / run_tag
    if not d.exists():
        return {}
    out = {}
    for p in sorted(d.glob("*.json.gz")):
        with gzip.open(p, "rt") as f:
            doc = json.load(f)
        if doc.get("status") == "ok":
            out[doc["unit_key"]] = doc
    return out


def compare_part_a_pair(rx: dict, ry: dict) -> dict:
    n = rx["n_tokens"]
    rows_x = {int(r["position"]): r for r in rx["rows"]}
    rows_y = {int(r["position"]): r for r in ry["rows"]}
    same_tok = common_prefix(rx["generated"], ry["generated"])
    dx = P.dump_index(rx.get("dump_dir"))
    dy = P.dump_index(ry.get("dump_dir"))

    compared = []
    for j in range(same_tok + 1):
        pos = n + j
        if pos not in rows_x or pos not in rows_y:
            break
        kl_lb, kept = P.lumped_kl(rows_x[pos]["top"], rows_y[pos]["top"])
        ex = P.exact_kl_and_metrics(dx[pos], dy[pos]) if (pos in dx and pos in dy) else None
        compared.append(
            {
                "offset": j,
                "position": pos,
                "hash_equal": rows_x[pos]["hash"] == rows_y[pos]["hash"],
                "top1_equal": rows_x[pos]["argmax"] == rows_y[pos]["argmax"],
                "kl_lower": kl_lb,
                "kept": kept,
                "kl_exact": ex["kl_ref_to_cand"] if ex else None,
                "kl_rev_exact": ex["kl_cand_to_ref"] if ex else None,
            }
        )
    if not compared:
        return {"rows_compared": 0}
    r0 = compared[0]
    res = {
        "rows_compared": len(compared),
        "tokens_identical": same_tok,
        "tokens_generated": min(len(rx["generated"]), len(ry["generated"])),
        "row0_hash_equal": r0["hash_equal"],
        "row0_top1_equal": r0["top1_equal"],
        "row0_kl_lower": r0["kl_lower"],
        "row0_kl_exact": r0["kl_exact"],
        "prefix_hash_equal_count": sum(r["hash_equal"] for r in compared),
        "prefix_top1_flip_count": sum(not r["top1_equal"] for r in compared),
        "prefix_kl_lower_mean": statistics.fmean(r["kl_lower"] for r in compared),
    }
    if all(r["kl_exact"] is not None for r in compared):
        res["prefix_kl_exact_mean"] = statistics.fmean(r["kl_exact"] for r in compared)
        res["prefix_kl_exact_median"] = statistics.median(r["kl_exact"] for r in compared)
        res["prefix_kl_exact_max"] = max(r["kl_exact"] for r in compared)
    return res


def analyze_all(run_tag: str = "r0") -> dict:
    convs_idx = json.loads((CONVS_DIR / "index.json").read_text())
    convs_full = {
        e["id"]: json.loads((CONVS_DIR / e["file"]).read_text()) for e in convs_idx["conversations"]
    }
    arms_present = sorted(p.name for p in RECEIPTS_DIR.iterdir() if (p / run_tag).is_dir()) if RECEIPTS_DIR.exists() else []
    loaded = {arm: load_arm_receipts(arm, run_tag) for arm in arms_present}

    within_summary = {}
    for arm, units in loaded.items():
        arm_pairs = {}
        for leg_a, leg_b, desc in WITHIN_PAIRS:
            per_frontier = []
            by_conv_row0 = defaultdict(list)
            for e in convs_idx["conversations"]:
                cid = e["id"]
                for f_name in ("mid", "final"):
                    ka, kb = f"{cid}.{f_name}.{leg_a}", f"{cid}.{f_name}.{leg_b}"
                    if ka not in units or kb not in units:
                        continue
                    c = compare_part_a_pair(units[ka], units[kb])
                    c.update(conv_id=cid, frontier=f_name, assistant_tokens=units[ka]["assistant_tokens"])
                    per_frontier.append(c)
                    if c.get("row0_kl_exact") is not None:
                        by_conv_row0[cid].append(c["row0_kl_exact"])
            if per_frontier:
                arm_pairs[f"{leg_a}__vs__{leg_b}"] = {
                    "description": desc,
                    "n_frontiers": len(per_frontier),
                    "row0_hash_equal_all": sum(x["row0_hash_equal"] for x in per_frontier),
                    "row0_top1_equal_all": sum(x["row0_top1_equal"] for x in per_frontier),
                    "tokens_identical_median": statistics.median(x["tokens_identical"] for x in per_frontier),
                    "row0_kl_exact_robust": robust_cluster_summary(by_conv_row0),
                    "frontiers": per_frontier,
                }
        within_summary[arm] = arm_pairs

    between_summary = {}
    for ref_arm, cand_arm, desc in BETWEEN_PAIRS:
        if ref_arm not in loaded or cand_arm not in loaded:
            continue
        u_ref, u_cand = loaded[ref_arm], loaded[cand_arm]

        pa_by_conv = defaultdict(list)
        pa_frontiers = []
        for e in convs_idx["conversations"]:
            cid = e["id"]
            for f_name in ("mid", "final"):
                k = f"{cid}.{f_name}.decode64"
                if k not in u_ref or k not in u_cand:
                    continue
                c = compare_part_a_pair(u_ref[k], u_cand[k])
                c.update(conv_id=cid, frontier=f_name, assistant_tokens=u_ref[k]["assistant_tokens"])
                pa_frontiers.append(c)
                if c.get("row0_kl_exact") is not None:
                    pa_by_conv[cid].append(c["row0_kl_exact"])

        pb_by_conv_kl = defaultdict(list)
        pb_by_conv_sure_kl = defaultdict(list)
        pb_by_conv_nll = defaultdict(list)
        pb_by_band_kl = {"lt_25k": defaultdict(list), "25k_to_50k": defaultdict(list), "gt_50k": defaultdict(list)}
        pb_by_band_sure = {"lt_25k": defaultdict(list), "25k_to_50k": defaultdict(list), "gt_50k": defaultdict(list)}
        top1_matches, total_pos, sure_pos = 0, 0, 0
        collapse_rows = []

        for cid, conv_doc in convs_full.items():
            k = f"{cid}.partb.decode_score"
            if k not in u_ref or k not in u_cand:
                continue
            d_ref = P.dump_index(u_ref[k].get("dump_dir"))
            d_cand = P.dump_index(u_cand[k].get("dump_dir"))
            ref_rows_meta = {int(r["position"]): r for r in u_ref[k].get("rows", [])}
            full_ids = conv_doc["full_ids"]
            spans = conv_doc["frontiers"]["final"]["reply_spans"]

            def cum_asst_before(pos: int) -> int:
                return sum(max(0, min(pos, e) - s) for s, e in spans if pos > s)

            for pos in conv_doc["part_b_decode_score"]["score_positions"]:
                if pos not in d_ref or pos not in d_cand:
                    continue
                m = P.exact_kl_and_metrics(d_ref[pos], d_cand[pos], target_id=full_ids[pos])
                kl_v = m["kl_ref_to_cand"]
                pb_by_conv_kl[cid].append(kl_v)
                pb_by_conv_nll[cid].append(m["excess_nll"])
                top1_matches += int(m["top1_equal"])
                total_pos += 1
                ca = cum_asst_before(pos)
                band = "lt_25k" if ca < 25_000 else ("25k_to_50k" if ca < 50_000 else "gt_50k")
                pb_by_band_kl[band][cid].append(kl_v)

                # Sure-row check: top-1 probability in reference >= 0.90 (log_prob >= ln(0.90))
                top_list = (ref_rows_meta.get(pos) or {}).get("top") or []
                p_top1 = math.exp(top_list[0][1]) if top_list else 0.0
                if p_top1 >= 0.90:
                    sure_pos += 1
                    pb_by_conv_sure_kl[cid].append(kl_v)
                    pb_by_band_sure[band][cid].append(kl_v)

                if kl_v > 1.0:
                    collapse_rows.append(
                        {"conv_id": cid, "position": pos, "cum_asst_tokens": ca, "band": band, "kl": round(kl_v, 6), "p_top1_ref": round(p_top1, 4)}
                    )

        between_summary[f"{cand_arm}__vs__{ref_arm}"] = {
            "reference": ref_arm,
            "candidate": cand_arm,
            "description": desc,
            "kl_direction": f"KL({ref_arm} || {cand_arm}), nats",
            "part_a_decode64_frontiers": {
                "n_frontiers": len(pa_frontiers),
                "row0_top1_equal": sum(x["row0_top1_equal"] for x in pa_frontiers),
                "tokens_identical_median": statistics.median(x["tokens_identical"] for x in pa_frontiers) if pa_frontiers else None,
                "row0_kl_robust": robust_cluster_summary(pa_by_conv),
                "frontiers": pa_frontiers,
            },
            "part_b_continuous_decode_trajectory": {
                "n_positions": total_pos,
                "sure_positions_p_ge_0p90": sure_pos,
                "top1_agreement": round(top1_matches / total_pos, 6) if total_pos else None,
                "kl_all_robust": robust_cluster_summary(pb_by_conv_kl),
                "kl_sure_rows_robust": robust_cluster_summary(pb_by_conv_sure_kl),
                "excess_nll_cluster": cluster_boot(pb_by_conv_nll),
                "collapse_rows_gt_1p0_nat": collapse_rows,
                "kl_by_cumulative_assistant_tokens": {
                    b: robust_cluster_summary(d_map) for b, d_map in pb_by_band_kl.items()
                },
                "kl_sure_by_cumulative_assistant_tokens": {
                    b: robust_cluster_summary(d_map) for b, d_map in pb_by_band_sure.items()
                },
                "drift_slope_gt50k_minus_lt25k_all_n4": slope_summary(pb_by_band_kl["lt_25k"], pb_by_band_kl["gt_50k"]),
                "drift_slope_gt50k_minus_lt25k_code_only_n3": slope_summary(
                    pb_by_band_kl["lt_25k"], pb_by_band_kl["gt_50k"], subset=CODE_ONLY_CONVS
                ),
            },
        }

    out = {
        "generated_at": P.now_iso(),
        "schema": "turncheck-v2-summary-amend1",
        "run_tag": run_tag,
        "arms_analyzed": arms_present,
        "within_arm_geometry": within_summary,
        "between_arm_recurrent_drift": between_summary,
    }
    out_path = ANALYSIS_DIR / "TURNCHECK_V2_SUMMARY.json"
    P.write_json_atomic(out_path, out)
    print(f"Wrote {out_path} (arms: {arms_present})")
    return out


def clean_dumps(dump_root: Path) -> int:
    if not dump_root.exists():
        print(f"Nothing to clean at {dump_root}")
        return 0
    removed = 0
    for d in sorted(dump_root.iterdir()):
        if d.is_dir():
            shutil.rmtree(d)
            removed += 1
    print(f"Removed {removed} dump directories under {dump_root}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_an = sub.add_parser("analyze")
    p_an.add_argument("--run-tag", default="r0")
    p_cl = sub.add_parser("clean-dumps")
    p_cl.add_argument("--dump-root", required=True)
    a = ap.parse_args()
    if a.cmd == "clean-dumps":
        return clean_dumps(Path(a.dump_root))
    analyze_all(a.run_tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
