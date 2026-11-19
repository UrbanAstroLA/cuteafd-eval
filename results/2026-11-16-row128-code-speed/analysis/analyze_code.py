#!/usr/bin/env python3
"""Pre-registered Stage 2 + Amendment 2 analyzer for `2026-11-16-row128-code-speed` (`PROTOCOL.md` + `AMENDMENT-1.md` + `AMENDMENT-2.md`).
Amended pre-Stage-2 ladder (`l/` empty at amendment time):
  `core-fp8` (+ `core-fp8-ctrl`) -> `row128-best` (scale rule) -> `kdaoff-best` (combined KDA setting:
  `Row128 -> BF16` format + `output-shard -> partials`) -> `fp8c` (Route 1 `K6` KDA + `fp8-compact`)
  -> `bf16kda_winner` (`FP8_PREFILL` off, plus head if `anchor-best`).

Implements:
  - Condition 2: `kdaoff-best / row128-best` (combined KDA setting: `Row128 -> BF16` format + `output-shard -> partials`)
    is primary in RQ3 reasoning length,
    and `kdaoff-best vs row128-best` is Primary 1/4 in RQ4 functional code correctness (`m = 4` two-sided
    Bonferroni over `20,000` prompt-cluster draws, `SEED = 20261116`).
  - Condition 3: Explicit not-detected ruling-out bounds (`"not detected; rules out [lo, hi]"` for both
    unadjusted 95% and `m = 4` Bonferroni intervals; never `"no effect"`).
Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import random
import statistics as st
import sys
from pathlib import Path

sys.dont_write_bytecode = True

RUN_ROOT = Path(__file__).resolve().parent.parent
CT_RUN = Path("<ct-run>")
VLLM_CT_RUN = Path("<vct-run>")
FA_RUN = Path("<runs>/2026-11-06-cuteafd-fp8-ablation")
L_INDEX = CT_RUN / "stage0" / "prompts" / "L" / "index.json"

NB = 4000
NB_ADJ = 20000
SEED = 20261116
M_AMEND1 = 4
M_AMEND2_PAIR = 2
M_DECOMPOSED = 5
SETS = {"primary_p4_p15": range(4, 16), "all_p0_p15": range(16)}


def write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)
        fh.write("\n")
    os.replace(tmp, path)


def load_prompt_ids(index_path: Path) -> dict[int, str]:
    if not index_path.exists():
        return {i: f"CT-code-p{i}" for i in range(16)}
    doc = json.loads(index_path.read_text())
    out = {}
    for p in doc.get("prompts", []):
        if p.get("content") == "code":
            out[int(p["prompt_index"])] = str(p["id"])
    for i in range(16):
        out.setdefault(i, f"CT-code-p{i}")
    return out


def summarize_l(results: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in results:
        groups.setdefault((r["label"], r["stage"], r["content"]), []).append(r)
    out = []
    for (label, stage, content), rs in sorted(groups.items()):
        ok_rs = [r for r in rs if not r.get("error")]
        s: dict = {
            "label": label,
            "stage": stage,
            "content": content,
            "n": len(rs),
            "errors": len(rs) - len(ok_rs),
            "stop": sum(r.get("stop") == "stop" for r in rs),
            "cap": sum(r.get("stop") == "cap" for r in rs),
            "terminal_loops": sum((r.get("loop") or {}).get("onset") is not None for r in rs),
            "content_has_think_close": sum(bool(r.get("content_has_think_close")) for r in rs),
        }
        toks = [r["completion_tokens"] for r in ok_rs if r.get("completion_tokens") is not None]
        if toks:
            s["completion_tokens_median"] = st.median(toks)
            s["completion_tokens_min_max"] = [min(toks), max(toks)]
        rates = [r["decode_tok_s"] for r in ok_rs if r.get("decode_tok_s")]
        if rates:
            s["decode_tok_s_median"] = round(st.median(rates), 2)
        chk = [r.get("check") or {} for r in rs]
        if content == "code":
            s["all_pass"] = sum(bool(c.get("all_pass")) for c in chk)
            s["tests_passed_total"] = sum(c.get("passed") or 0 for c in chk)
        out.append(s)
    return out


def merge_local_analyses(l_dir: Path, arm_order: list[str]) -> dict:
    receipts, all_results, not_started = [], [], []
    for arm in arm_order:
        ap = l_dir / f"{arm}-L3.analysis.json"
        if not ap.exists():
            continue
        doc = json.loads(ap.read_text())
        receipts.extend(doc.get("receipts", []))
        all_results.extend(doc.get("results", []))
        not_started.extend(doc.get("not_started", []))

    labels = sorted({r["label"] for r in all_results})
    pairs = []
    if len(labels) >= 2:
        idx: dict[tuple, dict[str, dict]] = {}
        for r in all_results:
            idx.setdefault((r["stage"], r["content"], r["prompt_index"], r["rep"]), {})[r["label"]] = r
        for k in sorted(idx):
            row: dict = {"stage": k[0], "content": k[1], "prompt_index": k[2], "rep": k[3]}
            for lab in labels:
                r = idx[k].get(lab)
                row[lab] = None if r is None else {
                    "stop": r["stop"],
                    "completion_tokens": r["completion_tokens"],
                    "reasoning_tokens": r.get("reasoning_tokens"),
                    "onset": (r.get("loop") or {}).get("onset"),
                    "period": ((r.get("loop") or {}).get("lag_post_onset") or {}).get("exact_period_m08"),
                    "period_refined": ((r.get("loop") or {}).get("lag_post_onset") or {}).get(
                        "exact_period_m08_divisor_refined"
                    ),
                    "correct": (r.get("check") or {}).get("all_pass"),
                }
            pairs.append(row)

    merged = {
        "receipts": receipts,
        "labels": labels,
        "summary": summarize_l(all_results),
        "not_started": not_started,
        "pairs": pairs,
        "results": all_results,
    }
    write_json_atomic(l_dir / "L-analysis.json", merged)
    return merged


def write_samples_csv(results: list[dict], prompt_ids: dict[int, str], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "arm",
        "prompt",
        "prompt_id",
        "rep",
        "seed",
        "finish_reason",
        "hit_cap",
        "reasoning_tokens",
        "content_tokens",
        "completion_tokens",
        "decode_tok_s",
        "terminal_repetition_onset",
        "tests",
        "tests_passed",
        "all_tests_pass",
    ]
    rows_sorted = sorted(results, key=lambda r: (str(r["label"]), int(r["prompt_index"]), int(r["rep"])))
    tmp = out_csv.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows_sorted:
            chk = r.get("check") or {}
            p_idx = int(r["prompt_index"])
            w.writerow({
                "arm": r["label"],
                "prompt": p_idx,
                "prompt_id": prompt_ids.get(p_idx, f"CT-code-p{p_idx}"),
                "rep": int(r["rep"]),
                "seed": int(r["seed"]),
                "finish_reason": r.get("finish_reason"),
                "hit_cap": bool(r.get("hit_cap")),
                "reasoning_tokens": r.get("reasoning_tokens"),
                "content_tokens": r.get("content_tokens"),
                "completion_tokens": r.get("completion_tokens"),
                "decode_tok_s": round(float(r["decode_tok_s"]), 2) if r.get("decode_tok_s") is not None else "",
                "terminal_repetition_onset": (r.get("loop") or {}).get("onset") is not None,
                "tests": chk.get("tests") if chk.get("tests") is not None else 0,
                "tests_passed": chk.get("passed") if chk.get("passed") is not None else 0,
                "all_tests_pass": bool(chk.get("all_pass")),
            })
    os.replace(tmp, out_csv)


def load_arm_map(analysis_path: Path, keep_labels: tuple[str, ...]) -> dict[str, dict[tuple[int, int], dict]]:
    if not analysis_path.exists():
        return {}
    res = json.loads(analysis_path.read_text()).get("results", [])
    out: dict[str, dict[tuple[int, int], dict]] = {}
    for a in keep_labels:
        rows = {(int(r["prompt_index"]), int(r["rep"])): r for r in res if r.get("label") == a}
        if rows:
            out[a] = rows
    return out


def is_finished(r: dict | None) -> bool:
    return bool(
        r
        and not r.get("error")
        and r.get("finish_reason") == "stop"
        and not r.get("hit_cap")
        and (r.get("reasoning_tokens") or 0) > 0
    )


def reply_outcome_itt(r: dict | None) -> tuple[bool, float]:
    if not is_finished(r):
        return False, 0.0
    chk = r.get("check") or {}
    t = float(chk.get("tests") or 0)
    passed = float(chk.get("passed") or 0)
    return bool(chk.get("all_pass")), (passed / t if t > 0 else 0.0)


def reply_outcome_finished(r: dict) -> tuple[bool, float]:
    chk = r.get("check") or {}
    t = float(chk.get("tests") or 0)
    passed = float(chk.get("passed") or 0)
    return bool(chk.get("all_pass")), (passed / t if t > 0 else 0.0)


def prompt_resamples(keys: list[int], n_draws: int) -> list[list[int]]:
    rng = random.Random(SEED)
    return [[rng.choice(keys) for _ in keys] for _ in range(n_draws)]


def ci95(vals: list[float]) -> tuple[float, float]:
    v = sorted(vals)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def bonferroni_ci(vals: list[float], m_looks: int) -> dict:
    v = sorted(vals)
    alpha_tail = 0.05 / max(1, m_looks) / 2.0
    lo = v[int(alpha_tail * len(v))]
    hi = v[int((1.0 - alpha_tail) * len(v)) - 1]
    ex = bool(lo > 0 or hi < 0)
    return {
        "looks": m_looks,
        "confidence_level": round(1.0 - 0.05 / max(1, m_looks), 6),
        "interval": [lo, hi],
        "excludes_0": ex,
        "reading": (
            f"detected ({'positive' if lo > 0 else 'negative'}, [{lo:+.3f}, {hi:+.3f}])"
            if ex
            else f"not detected; rules out effects outside [{lo:+.3f}, {hi:+.3f}]"
        ),
    }


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def length_units(A: dict[tuple[int, int], dict], B: dict[tuple[int, int], dict], prompts: range) -> dict[int, list[float]]:
    u: dict[int, list[float]] = {}
    for k, ra in sorted(A.items()):
        rb = B.get(k)
        if k[0] in prompts and is_finished(ra) and is_finished(rb):
            u.setdefault(k[0], []).append(math.log(ra["reasoning_tokens"] / rb["reasoning_tokens"]))
    return u


def length_contrast(
    A: dict[tuple[int, int], dict],
    B: dict[tuple[int, int], dict],
    prompts: range,
    what: str,
    tier: str,
    exact_byte_identical: bool = False,
) -> dict:
    u = length_units(A, B, prompts)
    if not u:
        return {"tier": tier, "what": what, "pairs": 0}
    keys = sorted(u)
    draws = [st.fmean(x for p in s for x in u[p]) for s in prompt_resamples(keys, NB)]
    lo_log, hi_log = ci95(draws)
    lo_r, hi_r = math.exp(lo_log), math.exp(hi_log)
    vals = [x for v in u.values() for x in v]
    ratio = math.exp(st.fmean(vals))
    det = bool(lo_log > 0 or hi_log < 0)
    return {
        "tier": tier,
        "what": what,
        "pairs": len(vals),
        "prompts": len(u),
        "exact_byte_identical": exact_byte_identical,
        "ratio": ratio,
        "ratio_ci95_prompts": [lo_r, hi_r],
        "detected": det,
        "reading": (
            f"exact match: {len(vals)}/{len(vals)} byte-identical replies (1.000x)"
            if exact_byte_identical
            else (
                f"detected ({ratio:.3f}x, 95% CI [{lo_r:.3f}, {hi_r:.3f}])"
                if det
                else f"not detected; rules out ratios outside [{lo_r:.3f}, {hi_r:.3f}]"
            )
        ),
        "prompts_above_1": sum(st.fmean(v) > 0 for v in u.values()),
        "per_prompt": {f"p{p}": math.exp(st.fmean(v)) for p, v in sorted(u.items())},
    }


def gap_share(
    arms: dict[str, dict[tuple[int, int], dict]],
    arm_x: str,
    base_arm: str,
    ref_arm: str,
    prompts: range,
) -> dict | None:
    if arm_x not in arms or base_arm not in arms or ref_arm not in arms:
        return None
    ux = length_units(arms[arm_x], arms[base_arm], prompts)
    ug = length_units(arms[ref_arm], arms[base_arm], prompts)
    keys = sorted(set(ux) & set(ug))
    if not keys:
        return None
    sh = []
    for s in prompt_resamples(keys, NB):
        g = st.fmean(x for p in s for x in ug[p])
        x = st.fmean(x_ for p in s for x_ in ux[p])
        sh.append(x / g if g != 0.0 else float("nan"))
    g0 = st.fmean(x for k in keys for x in ug[k])
    x0 = st.fmean(x for k in keys for x in ux[k])
    if g0 == 0.0:
        return None
    lo, hi = ci95(sh) if all(v == v for v in sh) else (None, None)
    return {"share": x0 / g0, "ci95_prompts": [lo, hi], "prompts": len(keys)}


def correctness_contrast(
    A: dict[tuple[int, int], dict],
    B: dict[tuple[int, int], dict],
    mode: str,
    m_primary: int,
    m_all: int,
    what: str,
    exact_byte_identical: bool = False,
) -> dict:
    if mode == "itt64":
        keys = sorted(set(A) & set(B))
        pairs_a = {k: reply_outcome_itt(A[k]) for k in keys}
        pairs_b = {k: reply_outcome_itt(B[k]) for k in keys}
    elif mode == "finished":
        keys = sorted(k for k in (set(A) & set(B)) if is_finished(A[k]) and is_finished(B[k]))
        pairs_a = {k: reply_outcome_finished(A[k]) for k in keys}
        pairs_b = {k: reply_outcome_finished(B[k]) for k in keys}
    else:
        raise ValueError(mode)

    if not keys:
        return {"what": what, "pairs": 0}

    u: dict[int, list[tuple[int, float]]] = {}
    for k in keys:
        u.setdefault(k[0], []).append((int(pairs_a[k][0]) - int(pairs_b[k][0]), pairs_a[k][1] - pairs_b[k][1]))

    prompts = sorted(u)
    samples_4k = prompt_resamples(prompts, NB)
    samples_20k = prompt_resamples(prompts, NB_ADJ)

    only_a = sum(pairs_a[k][0] and not pairs_b[k][0] for k in keys)
    only_b = sum(pairs_b[k][0] and not pairs_a[k][0] for k in keys)
    both_pass = sum(pairs_a[k][0] and pairs_b[k][0] for k in keys)
    neither_pass = sum((not pairs_a[k][0]) and (not pairs_b[k][0]) for k in keys)

    out: dict = {
        "what": what,
        "pairs": len(keys),
        "prompts": len(prompts),
        "exact_byte_identical": exact_byte_identical,
        "all_pass": [sum(pairs_a[k][0] for k in keys), sum(pairs_b[k][0] for k in keys)],
        "both_pass": both_pass,
        "only_first_passes": only_a,
        "only_second_passes": only_b,
        "neither_pass": neither_pass,
        "mcnemar_exact_p_two_sided": mcnemar_exact_two_sided(only_a, only_b),
    }
    for idx_metric, name in ((0, "all_pass_difference"), (1, "share_passed_difference")):
        mu = st.fmean(x[idx_metric] for v in u.values() for x in v)
        lo, hi = ci95([st.fmean(x[idx_metric] for p in s for x in u[p]) for s in samples_4k])
        ex95 = bool(lo > 0 or hi < 0)
        draws_20k = [st.fmean(x[idx_metric] for p in s for x in u[p]) for s in samples_20k]
        bf_prim = bonferroni_ci(draws_20k, m_primary)
        bf_m4 = bonferroni_ci(draws_20k, M_AMEND1)
        bf_m5 = bonferroni_ci(draws_20k, M_DECOMPOSED)
        bf_m2 = bonferroni_ci(draws_20k, M_AMEND2_PAIR)
        bf_all = bonferroni_ci(draws_20k, m_all)
        if exact_byte_identical:
            exact_msg = f"exact match: {len(keys)}/{len(keys)} byte-identical replies (0.000)"
            bf_prim = dict(bf_prim, reading=exact_msg)
            bf_m4 = dict(bf_m4, reading=exact_msg)
            bf_m5 = dict(bf_m5, reading=exact_msg)
            bf_m2 = dict(bf_m2, reading=exact_msg)
            bf_all = dict(bf_all, reading=exact_msg)
        out[name] = {
            "mean": mu,
            "ci95_prompts": [lo, hi],
            "excludes_0": ex95,
            "reading_unadjusted_95": (
                f"exact match: {len(keys)}/{len(keys)} byte-identical replies (0.000)"
                if exact_byte_identical
                else (
                    f"detected ({mu:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}])"
                    if ex95
                    else f"not detected; rules out effects outside [{lo:+.3f}, {hi:+.3f}]"
                )
            ),
            "bonferroni_primary": bf_prim,
            "bonferroni_m4_primary": bf_m4,
            "bonferroni_m5_decomposed": bf_m5,
            "bonferroni_m2_amend2": bf_m2,
            "bonferroni_all_examined": bf_all,
            "ruling_out_bounds": {
                "unadjusted_95": [lo, hi],
                "bonferroni_primary": bf_prim["interval"],
                "bonferroni_m4_amend1": bf_m4["interval"],
                "bonferroni_m5_decomposed": bf_m5["interval"],
                "bonferroni_m2_amend2": bf_m2["interval"],
                "bonferroni_all_examined": bf_all["interval"],
            },
        }
    return out


def per_arm_summary(rows: dict[tuple[int, int], dict]) -> dict:
    fin = [r for r in rows.values() if is_finished(r)]
    fin_p4_15 = [r for (p, _), r in rows.items() if p >= 4 and is_finished(r)]
    itt_outcomes = [reply_outcome_itt(r) for r in rows.values()]
    fin_outcomes = [reply_outcome_finished(r) for r in fin]
    dec_rates = [float(r["decode_tok_s"]) for r in fin if r.get("decode_tok_s")]
    comp_toks = [int(r["completion_tokens"]) for r in fin if r.get("completion_tokens") is not None]
    return {
        "requests": len(rows),
        "finished": len(fin),
        "capped": sum(bool(r.get("hit_cap")) for r in rows.values()),
        "errors": sum(bool(r.get("error")) for r in rows.values()),
        "capped_looping": sum(
            bool(r.get("hit_cap")) and (r.get("loop") or {}).get("onset") is not None for r in rows.values()
        ),
        "finished_with_terminal_repeat": sum((r.get("loop") or {}).get("onset") is not None for r in fin),
        "all_tests_pass_itt": sum(x[0] for x in itt_outcomes),
        "pass_rate_itt": st.fmean(float(x[0]) for x in itt_outcomes) if itt_outcomes else None,
        "mean_share_tests_passed_itt": st.fmean(x[1] for x in itt_outcomes) if itt_outcomes else None,
        "all_tests_pass_of_finished": sum(x[0] for x in fin_outcomes),
        "pass_rate_of_finished": st.fmean(float(x[0]) for x in fin_outcomes) if fin_outcomes else None,
        "mean_share_tests_passed_of_finished": st.fmean(x[1] for x in fin_outcomes) if fin_outcomes else None,
        "median_reasoning_tokens_p4_p15": st.median([r["reasoning_tokens"] for r in fin_p4_15]) if fin_p4_15 else None,
        "median_reasoning_tokens_all16": st.median([r["reasoning_tokens"] for r in fin]) if fin else None,
        "median_completion_tokens_all16": st.median(comp_toks) if comp_toks else None,
        "median_decode_tok_s": round(st.median(dec_rates), 2) if dec_rates else None,
    }


def _load_all_reply_texts(run_dir: Path, label: str) -> dict[tuple[int, int], tuple[str, str, int]]:
    rec_p = run_dir / "l" / f"{label}-L3.json"
    if not rec_p.exists():
        return {}
    doc = json.loads(rec_p.read_text(encoding="utf-8"))
    tdir = run_dir / "l" / doc.get("text_dir", f"{label}-L3-texts")
    out: dict[tuple[int, int], tuple[str, str, int]] = {}
    for st_rec in doc.get("stages", []):
        for req in st_rec.get("requests", []):
            tf = req.get("text_file")
            if not tf:
                continue
            gz_p = tdir / tf
            if not gz_p.exists():
                continue
            with gzip.open(gz_p, "rt", encoding="utf-8") as fh:
                payload = json.load(fh)
            k = (int(req["prompt_index"]), int(req["rep"]))
            out[k] = (payload.get("reasoning", ""), payload.get("content", ""), int(req.get("chunks") or 0))
    return out


def _common_prefix_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def compare_arm_reply_bytes(run_a: Path, label_a: str, run_b: Path, label_b: str, note: str) -> dict | None:
    ma = _load_all_reply_texts(run_a, label_a)
    mb = _load_all_reply_texts(run_b, label_b)
    keys = sorted(set(ma) & set(mb))
    if not keys:
        return None
    r_eq = sum(ma[k][0].encode("utf-8") == mb[k][0].encode("utf-8") for k in keys)
    c_eq = sum(ma[k][1].encode("utf-8") == mb[k][1].encode("utf-8") for k in keys)
    both_eq = sum(
        (ma[k][0].encode("utf-8") == mb[k][0].encode("utf-8"))
        and (ma[k][1].encode("utf-8") == mb[k][1].encode("utf-8"))
        for k in keys
    )
    chunks_eq = sum(ma[k][2] == mb[k][2] for k in keys)
    divs = sorted(_common_prefix_chars(ma[k][0], mb[k][0]) for k in keys if ma[k][0] != mb[k][0])
    return {
        "pairs": len(keys),
        "byte_identical_replies": both_eq,
        "reasoning_byte_identical": r_eq,
        "content_byte_identical": c_eq,
        "sse_chunk_count_identical": chunks_eq,
        "all_byte_identical": both_eq == len(keys),
        "divergence_char_min_med_max": (
            [divs[0], divs[len(divs) // 2], divs[-1]] if divs else None
        ),
        "note": note,
    }


def _load_p3_r3_payload(receipt_path: Path, fallback_gz: Path) -> tuple[dict | None, dict | None]:
    gz_path = fallback_gz
    rec_meta: dict | None = None
    if receipt_path.exists():
        doc = json.loads(receipt_path.read_text(encoding="utf-8"))
        text_dir = receipt_path.parent / doc.get("text_dir", f"{receipt_path.stem}-texts")
        for st_rec in doc.get("stages", []):
            for req in st_rec.get("requests", []):
                if int(req.get("prompt_index", -1)) == 3 and int(req.get("rep", -1)) == 3:
                    rec_meta = req
                    if req.get("text_file"):
                        gz_path = text_dir / req["text_file"]
                    break
    if not gz_path.exists():
        return None, rec_meta
    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        return json.load(fh), rec_meta


def load_control_check(l_dir: Path) -> dict:
    ctrl_receipt = l_dir / "core-fp8-ctrl-L3.json"
    ctrl_fallback = l_dir / "core-fp8-ctrl-L3-texts" / "core-fp8-ctrl-L3-code-p3-r3.json.gz"
    if not ctrl_receipt.exists() and not ctrl_fallback.exists():
        return {"status": "not_run"}
    try:
        ctrl, ctrl_meta = _load_p3_r3_payload(ctrl_receipt, ctrl_fallback)
        if ctrl is None:
            return {"status": "not_run"}
        out: dict = {
            "status": "ok",
            "request": "p3 r3 (seed 2026110803)",
            "ctrl_completion_tokens": ctrl_meta.get("completion_tokens") if ctrl_meta else None,
            "ctrl_reasoning_chars": len(ctrl.get("reasoning", "")),
            "ctrl_content_chars": len(ctrl.get("content", "")),
        }
        main_payload, main_meta = _load_p3_r3_payload(
            l_dir / "core-fp8-L3.json",
            l_dir / "core-fp8-L3-texts" / "core-fp8-L3-code-p3-r3.json.gz",
        )
        if main_payload is not None:
            out["vs_v5_core_fp8_c2"] = {
                "reasoning_identical": ctrl.get("reasoning") == main_payload.get("reasoning"),
                "content_identical": ctrl.get("content") == main_payload.get("content"),
                "main_completion_tokens": main_meta.get("completion_tokens") if main_meta else None,
                "main_reasoning_chars": len(main_payload.get("reasoning", "")),
                "main_content_chars": len(main_payload.get("content", "")),
                "note": "control ran alone (c=1); main queue ran 2 concurrent requests",
            }
        v4_payload, v4_meta = _load_p3_r3_payload(
            CT_RUN / "l" / "C-K6x-L3.json",
            CT_RUN / "l" / "C-K6x-L3-texts" / "C-K6x-L3-code-p3-r3.json.gz",
        )
        if v4_payload is not None:
            out["vs_v4_C_K6x"] = {
                "reasoning_identical": ctrl.get("reasoning") == v4_payload.get("reasoning"),
                "content_identical": ctrl.get("content") == v4_payload.get("content"),
                "v4_completion_tokens": v4_meta.get("completion_tokens") if v4_meta else None,
                "v4_reasoning_chars": len(v4_payload.get("reasoning", "")),
                "v4_content_chars": len(v4_payload.get("content", "")),
                "note": "descriptive cross-version comparison (CuteAFD v5.0.0 vs v4.0.0 C-K6x, c=2)",
            }
        f_ctrl_payload, f_ctrl_meta = _load_p3_r3_payload(
            FA_RUN / "l" / "F-ctrl-L3.json",
            FA_RUN / "l" / "F-ctrl-L3-texts" / "F-ctrl-L3-code-p3-r3.json.gz",
        )
        if f_ctrl_payload is not None:
            out["vs_v4_F_ctrl"] = {
                "reasoning_identical": ctrl.get("reasoning") == f_ctrl_payload.get("reasoning"),
                "content_identical": ctrl.get("content") == f_ctrl_payload.get("content"),
                "f_ctrl_completion_tokens": f_ctrl_meta.get("completion_tokens") if f_ctrl_meta else None,
                "f_ctrl_reasoning_chars": len(f_ctrl_payload.get("reasoning", "")),
                "f_ctrl_content_chars": len(f_ctrl_payload.get("content", "")),
                "note": "descriptive cross-version control comparison (CuteAFD v5.0.0 c=1 vs v4.0.0 F-ctrl c=1)",
            }
        rb_ctrl_rec = l_dir / "row128-best-ctrl-L3.json"
        rb_ctrl_fb = l_dir / "row128-best-ctrl-L3-texts" / "row128-best-ctrl-L3-code-p3-r3.json.gz"
        if rb_ctrl_rec.exists() or rb_ctrl_fb.exists():
            rb_ctrl, rb_ctrl_meta = _load_p3_r3_payload(rb_ctrl_rec, rb_ctrl_fb)
            rb_main, rb_main_meta = _load_p3_r3_payload(
                l_dir / "row128-best-L3.json",
                l_dir / "row128-best-L3-texts" / "row128-best-L3-code-p3-r3.json.gz",
            )
            if rb_ctrl is not None and rb_main is not None:
                r_b = rb_ctrl.get("reasoning", "").encode("utf-8") == rb_main.get("reasoning", "").encode("utf-8")
                c_b = rb_ctrl.get("content", "").encode("utf-8") == rb_main.get("content", "").encode("utf-8")
                out["amend2_row128_best_ctrl"] = {
                    "request": "p3 r3 (seed 2026110803)",
                    "ctrl_completion_tokens": rb_ctrl_meta.get("completion_tokens") if rb_ctrl_meta else None,
                    "main_completion_tokens": rb_main_meta.get("completion_tokens") if rb_main_meta else None,
                    "ctrl_reasoning_chars": len(rb_ctrl.get("reasoning", "")),
                    "ctrl_content_chars": len(rb_ctrl.get("content", "")),
                    "reasoning_byte_identical": r_b,
                    "content_byte_identical": c_b,
                    "pass": bool(r_b and c_b),
                    "note": "Amendment 2 pre-flight control repeating Stage 2 row128-best p3 r3 (c=1 vs c=2; must be byte-identical)",
                }
        return out
    except Exception as exc:
        return {"error": str(exc)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", default=str(RUN_ROOT))
    ap.add_argument("--winner", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--require-all", action="store_true")
    a = ap.parse_args()

    root = Path(a.run_root)
    l_dir = root / "l"
    out_path = Path(a.out) if a.out else (root / "analysis" / "CODE_RESULT.json")

    winner = a.winner
    if not winner:
        gate_p = root / "analysis" / "STAGE1_GATE.json"
        if gate_p.exists():
            winner = json.loads(gate_p.read_text())["selected_stage2_arm"]
        else:
            winner = "bf16kda-best" if (l_dir / "bf16kda-best-L3.analysis.json").exists() else "anchor-best"

    local_main_arms = ["core-fp8", "row128-best", "row128-best-partials", "kdaoff-best", "fp8c", winner]
    local_all_order = ["core-fp8-ctrl", "row128-best-ctrl"] + local_main_arms

    if a.require_all:
        missing = [arm for arm in local_main_arms if not (l_dir / f"{arm}-L3.analysis.json").exists()]
        if missing:
            sys.exit(f"missing Stage 2 analysis files: {missing}")

    merged = merge_local_analyses(l_dir, local_all_order)
    prompt_ids = load_prompt_ids(L_INDEX)
    write_samples_csv(merged["results"], prompt_ids, root / "analysis" / "samples.csv")

    arms: dict[str, dict[tuple[int, int], dict]] = {}
    arms.update(load_arm_map(l_dir / "L-analysis.json", tuple(local_main_arms)))
    arms.update(load_arm_map(CT_RUN / "l" / "L-analysis.json", ("C-K6", "C-K6x")))
    arms.update(load_arm_map(VLLM_CT_RUN / "l" / "L-analysis.json", ("V-BF16", "V-K6")))
    arms.update(load_arm_map(FA_RUN / "l" / "L-analysis.json", ("F-kda", "F-head", "F-pre")))

    # RQ3 length contrasts (primary ladder + secondary/contextual)
    len_specs = [
        ("row128-best", "core-fp8", "primary", "Step 1 (scale rule): `FP8_SCALES=best` vs `pow2` under `Row128` (`output-shard`)"),
        ("row128-best-partials", "row128-best", "primary", "Step 2a (PRIMARY KDA sharding step, Amend 2): `output-shard -> partials` (`GLM5_FLASH_KDA_SPLIT=partials`) under `Row128` at matched `best` scales & `[Mla, Ffn]` prefill"),
        ("kdaoff-best", "row128-best-partials", "primary", "Step 2b (PRIMARY pure `Row128` KDA format step, Amend 2): `Row128 -> BF16` (`GLM5_FLASH_KDA_FP8=off`) at matched `partials` split, `best` scales & `[Mla, Ffn]` prefill"),
        ("kdaoff-best", "row128-best", "primary", "Step 2 combined (Amend 1 combined KDA setting: `Row128->BF16` KDA format + `output-shard->partials`) at matched `best` scales & `[Mla, Ffn]` prefill"),
        (winner, "kdaoff-best", "primary", f"Step 3 (FP8 prefill step): `{winner}` vs `kdaoff-best` (`W8A8 -> W8A16` prefill{', plus BF16 head' if winner == 'anchor-best' else ''})"),
        (winner, "core-fp8", "primary", f"Total BF16-KDA winner vs default: `{winner}` / `core-fp8`"),
        ("fp8c", "core-fp8", "primary", "Route 1 K6-KDA + fp8-compact vs default: `fp8c` / `core-fp8`"),
        (winner, "fp8c", "primary", f"Head-to-head non-Row128 recipes: `{winner}` / `fp8c`"),
        ("row128-best-partials", "core-fp8", "secondary", "Combined `best` scales + `partials` split (keeping `Row128` format & `[Mla, Ffn]` prefill) vs `core-fp8`"),
        ("kdaoff-best", "core-fp8", "secondary", "Combined `best` scales + KDA setting (`Row128->BF16` format + `output-shard->partials`, keeping `[Mla, Ffn]` prefill) vs `core-fp8`"),
        ("kdaoff-best", "fp8c", "secondary", "`kdaoff-best` (BF16 KDA + W8A8 best-FP8 MLA/FFN) vs `fp8c`"),
        ("core-fp8", "C-K6x", "contextual_cross_run", "Matched cross-version check (`Row128` + `pow2` scales): v5.0.0 `core-fp8` vs v4.0.0 `C-K6x`"),
        ("fp8c", "C-K6", "contextual_cross_run", "Confounded cross-version + attention mode (`fp8-compact` vs `hqa`): v5.0.0 `fp8c` vs v4.0.0 `C-K6`"),
        ("kdaoff-best", "F-kda", "contextual_cross_run", "Confounded cross-version + scale rule (`best` vs `pow2`; `1.94M` vs `1.41M` pool): v5.0.0 `kdaoff-best` vs v4.0.0 `F-kda`"),
        (winner, "F-pre", "contextual_cross_run", f"Confounded cross-version + scale rule (`best` vs `pow2` + `4 MiB` cuBLAS workspace; `1.95M` vs `1.22M` pool): v5.0.0 `{winner}` vs v4.0.0 `F-pre`"),
        (winner, "V-BF16", "contextual_cross_run", f"CuteAFD v5.0.0 `{winner}` vs vLLM v0.9.2 `V-BF16`"),
        ("fp8c", "V-K6", "contextual_cross_run", "CuteAFD v5.0.0 `fp8c` vs vLLM v0.9.2 `V-K6`"),
    ]
    byte_checks_raw = {
        ("core-fp8", "C-K6x"): compare_arm_reply_bytes(
            root, "core-fp8", CT_RUN, "C-K6x",
            "Matched Row128 + pow2 settings: 64/64 byte-identical replies & SSE chunk counts despite v5 TP2 DFlash2 (#1436) and 1.93M->2.10M pool.",
        ),
        (winner, "F-pre"): compare_arm_reply_bytes(
            root, winner, FA_RUN, "F-pre",
            "Confounded: v4 F-pre used FP8_SCALES=pow2 (1.22M pool) while v5 anchor-best used FP8_SCALES=best + 4 MiB shared cuBLAS workspace (#1556, 1.95M pool).",
        ),
        ("kdaoff-best", "F-kda"): compare_arm_reply_bytes(
            root, "kdaoff-best", FA_RUN, "F-kda",
            "Confounded: v4 F-kda used FP8_SCALES=pow2 (1.41M pool) while v5 kdaoff-best used FP8_SCALES=best (1.94M pool).",
        ),
        ("fp8c", "C-K6"): compare_arm_reply_bytes(
            root, "fp8c", CT_RUN, "C-K6",
            "Confounded: v4 C-K6 used ATTENTION_MODE=hqa while v5 fp8c used ATTENTION_MODE=fp8-compact.",
        ),
        ("row128-best", "core-fp8"): compare_arm_reply_bytes(
            root, "row128-best", root, "core-fp8",
            "Same-version v5.0.0 scale-rule control (FP8_SCALES=best vs pow2): shows pow2->best alone diverges 0/64 at median char 39 and shortens reasoning to 0.928x.",
        ),
    }
    exact_byte_pairs = {k for k, v in byte_checks_raw.items() if v and v.get("all_byte_identical")}
    cross_version_reproducibility = {
        "summary": (
            "Default Row128+pow2 path reproduces 64/64 byte-identically across CuteAFD v4.0.0 (C-K6x) and v5.0.0 (core-fp8), "
            "including all 64 SSE verify chunk counts. Non-default cross-version pairs (anchor-best vs F-pre, kdaoff-best vs F-kda, "
            "fp8c vs C-K6) do NOT match settings: v4 F-arms ran FP8_SCALES=pow2 (1.22M-1.41M pools under 2.3-2.4 GiB/GPU graph reserves "
            "and TP1 DFlash2) whereas v5 kdaoff-best/anchor-best ran FP8_SCALES=best (~1.94-1.95M pools under 244/228 MiB trace-derived "
            "graph reserves and TP2 DFlash2, plus v5's 4 MiB shared cuBLAS workspace on BF16 lm_head). Within v5.0.0 alone, pow2->best "
            "(row128-best vs core-fp8) diverges 0/64 at median char 39 and shortens p4-p15 reasoning to 0.928x, matching the cross-run "
            "ratios (0.935x, 0.955x). Because no v5 code arm ran BF16 KDA at pow2 scales, pure v5-vs-v4 byte-invariance on the BF16-KDA "
            "path remains unverified, and cross-version non-Row128 ratios are confounded."
        ),
        "pairs": {f"{a} vs {b}": v for (a, b), v in byte_checks_raw.items() if v is not None},
    }

    active_len_specs = [(x, y, tier, w) for x, y, tier, w in len_specs if x in arms and y in arms]

    rq3_length: dict = {"contrasts": {}, "gap_share_vs_winner": {}, "gap_share_vs_fp8c": {}}
    for set_name, p_range in SETS.items():
        rq3_length["contrasts"][set_name] = {
            f"{x} / {y}": length_contrast(arms[x], arms[y], p_range, w, tier, (x, y) in exact_byte_pairs)
            for x, y, tier, w in active_len_specs
        }
        rq3_length["gap_share_vs_winner"][set_name] = {
            x: gap_share(arms, x, "core-fp8", winner, p_range)
            for x in ("row128-best", "row128-best-partials", "kdaoff-best", "fp8c", winner)
            if x in arms
        }
        rq3_length["gap_share_vs_fp8c"][set_name] = {
            x: gap_share(arms, x, "core-fp8", "fp8c", p_range)
            for x in ("row128-best", "row128-best-partials", "kdaoff-best", winner, "fp8c")
            if x in arms
        }

    # RQ4 pre-registered correctness contrasts (`m = |active primary family|`: `m=4` in Stage 2, `m=6` with Amendment 2's 2 split steps)
    primary_corr_specs = [
        ("row128-best-partials", "row128-best", "PRIMARY (Amend 2 sharding step): `row128-best-partials` vs `row128-best` (`output-shard -> partials` under `Row128` at matched `best` scales & `[Mla, Ffn]` prefill)"),
        ("kdaoff-best", "row128-best-partials", "PRIMARY (Amend 2 pure `Row128` format step): `kdaoff-best` vs `row128-best-partials` (`Row128 -> BF16` KDA format alone at matched `partials` split, `best` scales & `[Mla, Ffn]` prefill)"),
        ("kdaoff-best", "row128-best", "PRIMARY (Amend 1 combined KDA setting): `kdaoff-best` vs `row128-best` (`Row128->BF16` KDA format + `output-shard->partials` at matched `best` scales & `[Mla, Ffn]` prefill)"),
        (winner, "core-fp8", f"PRIMARY: `{winner}` vs `core-fp8` (total non-Row128 BF16core winner vs default core-fp8)"),
        ("fp8c", "core-fp8", "PRIMARY: `fp8c` vs `core-fp8` (native K6 KDA + fp8-compact vs default core-fp8)"),
        (winner, "fp8c", f"PRIMARY: `{winner}` vs `fp8c` (non-Row128 BF16core winner vs fp8c)"),
    ]
    secondary_corr_specs = [
        ("row128-best", "core-fp8", "Step 1 (scale rule): `row128-best` vs `core-fp8` (`best` vs `pow2` under Row128)"),
        (winner, "kdaoff-best", f"Step 3 (FP8 prefill step): `{winner}` vs `kdaoff-best` (`W8A8 -> W8A16` prefill)"),
        ("row128-best-partials", "core-fp8", "Combined `best` scales + `partials` split (keeping `Row128`) vs `core-fp8`"),
        ("kdaoff-best", "core-fp8", "Combined `best` scales + KDA setting (`Row128->BF16` format + `output-shard->partials`) vs `core-fp8`"),
        ("kdaoff-best", "fp8c", "`kdaoff-best` vs `fp8c`"),
        (winner, "V-BF16", f"cross-engine reference: `{winner}` vs vLLM `V-BF16`"),
        ("fp8c", "V-K6", "cross-engine reference: `fp8c` vs vLLM `V-K6`"),
        ("core-fp8", "C-K6x", "matched cross-version check (`Row128` + `pow2`): v5 `core-fp8` vs v4 `C-K6x`"),
        ("fp8c", "C-K6", "confounded cross-version + attention mode (`fp8-compact` vs `hqa`): v5 `fp8c` vs v4 `C-K6`"),
        ("kdaoff-best", "F-kda", "confounded cross-version + scale rule (`best` vs `pow2`): v5 `kdaoff-best` vs v4 `F-kda`"),
        (winner, "F-pre", f"confounded cross-version + scale rule (`best` vs `pow2` + cuBLAS workspace): v5 `{winner}` vs v4 `F-pre`"),
    ]
    active_prim = [(x, y, w, True) for x, y, w in primary_corr_specs if x in arms and y in arms]
    active_sec = [(x, y, w, False) for x, y, w in secondary_corr_specs if x in arms and y in arms]
    all_corr_specs = active_prim + active_sec
    m_primary = max(M_AMEND1, len(active_prim))
    m_all = len(all_corr_specs)

    rq4_correctness: dict = {
        "amendment": 2 if "row128-best-partials" in arms else 1,
        "null_reporting_rule": (
            "Any contrast whose interval contains 0 is reported strictly as 'not detected; rules out effects outside "
            f"[lo, hi]' using both unadjusted 95% and m={m_primary} Bonferroni-adjusted bounds (plus m=2 Amend-2 pair, "
            "m=4 Amend-1, and m=5 decomposed bounds in JSON), never as 'no effect'."
        ),
        "bootstrap": {"draws_ci95": NB, "draws_bonferroni": NB_ADJ, "seed": SEED},
        "primary_family_looks": m_primary,
        "amend1_family_looks": M_AMEND1,
        "decomposed_family_looks": M_DECOMPOSED,
        "amend2_pair_looks": M_AMEND2_PAIR,
        "all_examined_looks": m_all,
        "intent_to_treat_all64": {"primary": {}, "secondary": {}},
        "finished_pairs_only": {"primary": {}, "secondary": {}},
    }
    for x, y, w, is_prim in all_corr_specs:
        bucket = "primary" if is_prim else "secondary"
        label = f"{x} vs {y}"
        is_exact = (x, y) in exact_byte_pairs
        rq4_correctness["intent_to_treat_all64"][bucket][label] = correctness_contrast(
            arms[x], arms[y], "itt64", m_primary, m_all, w, is_exact
        )
        rq4_correctness["finished_pairs_only"][bucket][label] = correctness_contrast(
            arms[x], arms[y], "finished", m_primary, m_all, w, is_exact
        )

    out_doc = {
        "study": "2026-11-16-row128-code-speed",
        "amendment": 2 if "row128-best-partials" in arms else 1,
        "selected_bf16kda_winner": winner,
        "local_arms_present": [x for x in local_main_arms if x in arms],
        "reference_arms_present": [x for x in ("V-BF16", "V-K6", "C-K6", "C-K6x", "F-kda", "F-head", "F-pre") if x in arms],
        "per_arm": {k: per_arm_summary(v) for k, v in arms.items()},
        "control": load_control_check(l_dir),
        "cross_version_reproducibility": cross_version_reproducibility,
        "rq3_reasoning_length": rq3_length,
        "rq4_code_correctness": rq4_correctness,
    }
    write_json_atomic(out_path, out_doc)
    print(json.dumps({
        "out": str(out_path),
        "winner": winner,
        "local_arms": out_doc["local_arms_present"],
        "itt_pass_counts": {
            k: f"{out_doc['per_arm'][k]['all_tests_pass_itt']}/{out_doc['per_arm'][k]['requests']}"
            for k in out_doc["local_arms_present"]
        },
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
