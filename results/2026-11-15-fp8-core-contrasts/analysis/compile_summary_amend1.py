#!/usr/bin/env python3
"""Compile complete pre-registered static KL (P-A & P-B), VRAM/KV capacity, speed,
4-pass behavioral contrast tables, and endings breakdown into:
  - SUMMARY.json
  - ENDINGS.json
  - REPORT.md
"""
from __future__ import annotations

import csv
import glob
import json
import os
import random
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True

RUN = Path(__file__).resolve().parent.parent
PREV = Path("<runs>/2026-11-10-context-probe")

LS = ("4k", "16k", "64k", "128k")
FAMS = ("join", "ledger", "trace")
ALLP = tuple(f"single-rep{i}" for i in range(4))
SETS = {"p12": ALLP[:2], "p34": ALLP[2:], "p1234": ALLP}
SCOPES = {**{L: (L,) for L in LS}, "all": None, "4k+16k": ("4k", "16k"), "64k+128k": ("64k", "128k")}
BOOT = 10_000
COPY_THRESH = 0.5
INT_END = ("lines", "chars", "walk_lines", "walk_chars", "step_lines", "step_chars", "reached", "records", "repeat_chars")
KINDS = ("copying, cap", "copying, loop abort", "other, cap", "other, loop abort")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)
        fh.write("\n")
    os.replace(tmp, path)


def read_samples(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("fields", "correct", "prompt_tokens", "completion_tokens", "reasoning_chars", "cached_tokens"):
            if k in r:
                r[k] = int(r[k]) if r[k] != "" else None
        for k in ("ttft_s", "decode_tok_s"):
            if k in r:
                r[k] = float(r[k]) if r[k] != "" else None
    return rows


def value(r: dict) -> float:
    return r["correct"] / r["fields"] if r["finish_class"] == "stop" and r["fields"] else 0.0


def right(r: dict) -> bool:
    return value(r) == 1.0


def boot5_map(per_item: dict) -> list:
    vals = [per_item[i] for i in sorted(per_item)]
    return boot5_list(vals)


def boot5_list(vals: list[float]) -> list:
    rng, n = random.Random(5), len(vals)
    d = sorted(st.fmean(vals[rng.randrange(n)] for _ in range(n)) for _ in range(BOOT))
    return [round(st.fmean(vals), 4), round(d[int(0.025 * BOOT)], 4), round(d[int(0.975 * BOOT) - 1], 4), n]


def summarize_pa(doc: dict) -> dict:
    o = doc["overall"]
    return {
        "kl": o["kl"]["value"],
        "kl_ci95": o["kl"]["ci95"],
        "dnll": o["dnll"]["value"],
        "top1": o["top1"]["value"],
        "confident_top1": o["confident_top1"]["value"],
        "top3": o["top3"]["value"],
        "rows": doc["rows"],
        "errors": doc.get("errors", []),
    }


def summarize_pb(doc: dict, val_doc: dict | None = None) -> dict:
    g = doc["summary"]["gen"]["overall"]
    by_b = doc["summary"]["gen"].get("by_bucket", {})
    out = {
        "kl": g["kl"]["value"],
        "kl_ci95": g["kl"]["ci95"],
        "buckets": {b: by_b[b]["kl"]["value"] for b in ("0-2K", "2-8K", "8-16K") if b in by_b},
        "top1": g["top1"]["value"],
        "dnll": g["dnll"]["value"],
        "confident_top1": g["confident_top1"]["value"],
        "top3": g["top3"]["value"],
        "errors": doc.get("errors", []),
        "verdict_pass": (doc.get("cuteafd_verdict_gen") or {}).get("pass"),
    }
    if val_doc is not None:
        out["validate_pass"] = val_doc.get("pass")
        out["validate_failures"] = val_doc.get("failures", [])
    return out


def parse_server_vram_and_stats() -> dict:
    logs_dir = RUN / "logs"
    vram_records: dict[str, dict] = {}
    for vp in sorted(logs_dir.glob("*.vram.csv")):
        tag = vp.name[: -len(".vram.csv")]
        gpus = []
        for line in vp.read_text(encoding="utf-8").splitlines()[1:]:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                used = int(re.sub(r"[^0-9]", "", parts[2]))
                tot = int(re.sub(r"[^0-9]", "", parts[3]))
                gpus.append({"index": int(parts[0]), "name": parts[1], "used_mib": used, "total_mib": tot})
        rec = vram_records.setdefault(tag, {})
        rec["gpus"] = gpus
        rec["total_used_mib"] = sum(g["used_mib"] for g in gpus)

    for sp in sorted(logs_dir.glob("*.stats.json")):
        tag = sp.name[: -len(".stats.json")]
        try:
            st_doc = read_json(sp)
        except Exception:
            st_doc = None
        vram_records.setdefault(tag, {})["stats"] = st_doc

    kv_re = re.compile(r"(kv[^\n]*pool[^\n]*|pool_tokens[^\n]*|fp8_scales[^\n]*|attention_mode[^\n]*|kda_fp8[^\n]*)", re.I)
    for lp in sorted(logs_dir.glob("*.server.log")):
        tag = lp.name[: -len(".server.log")]
        hits = []
        for line in lp.read_text(encoding="utf-8", errors="replace").splitlines()[:500]:
            if kv_re.search(line):
                hits.append(line[:240])
        vram_records.setdefault(tag, {})["log_highlights"] = hits[:20]

    return vram_records


def collect_bf16ref() -> dict:
    out: dict = {"baseline": {"pa": {}, "pb": {}}, "local": {"pa": {}, "pb": {}, "pb_repeat": {}, "pa_pairs": {}, "pb_pairs": {}}}

    # Baseline P-A & P-B from 2026-11-10-context-probe
    for arm in ("anchor", "hqa", "compact", "exlr8-k4", "k325-fp8"):
        pa_p = PREV / "bf16ref/scores/pa" / f"pa-{arm}.json"
        if pa_p.exists():
            out["baseline"]["pa"][arm] = summarize_pa(read_json(pa_p))
        pb_p = PREV / "bf16ref/scores/pb" / f"pb-{arm}-r0.json"
        val_p = PREV / "bf16ref/scores/pb" / f"validate-{arm}-r0.json"
        if pb_p.exists():
            out["baseline"]["pb"][arm] = summarize_pb(read_json(pb_p), read_json(val_p) if val_p.exists() else None)

    amend2_bf = Path("<contrib>/cuteafd-eval/results/2026-11-10-context-probe/bf16ref/BF16REF-AMEND2.json")
    if "k325-fp8" not in out["baseline"]["pa"] and amend2_bf.exists():
        am = read_json(amend2_bf)["arms"]["k325-fp8"]
        if "teacher_panel" in am:
            tp = am["teacher_panel"]
            out["baseline"]["pa"]["k325-fp8"] = {
                "kl": tp["kl"][0],
                "kl_ci95": tp["kl"][1:],
                "top1": tp.get("top1"),
                "source": str(amend2_bf),
            }
        if "fidelity_set" in am:
            fs = am["fidelity_set"]
            out["baseline"]["pb"]["k325-fp8"] = {
                "kl": fs["kl"][0],
                "kl_ci95": fs["kl"][1:],
                "buckets": {b: v["kl"][0] for b, v in fs.get("by_bucket", {}).items()},
                "top1": fs.get("top1"),
                "dnll": fs.get("nll_above_bf16"),
                "confident_top1": fs.get("confident_top1"),
                "source": str(amend2_bf),
            }

    # Local P-A, P-B, repeat floor & pairs
    pa_dir = RUN / "bf16ref/scores/pa"
    pb_dir = RUN / "bf16ref/scores/pb"
    for p in sorted(pa_dir.glob("pa-*.json")):
        if p.name.endswith(".records.json"):
            continue
        if p.name.startswith("pa-pair-"):
            d = read_json(p)
            out["local"]["pa_pairs"][p.stem[len("pa-pair-"):]] = {
                "A": d["A"],
                "B": d["B"],
                "dKL_B_minus_A": d["overall"]["kl"]["B_minus_A"],
                "ci95": d["overall"]["kl"]["ci95"],
                "top1_discordance": d.get("top1_discordance"),
            }
        else:
            arm = p.stem[len("pa-"):]
            out["local"]["pa"][arm] = summarize_pa(read_json(p))

    for p in sorted(pb_dir.glob("pb-*.json")):
        if p.name.endswith(".records.json"):
            continue
        if p.name.startswith("pb-pair-"):
            stem = p.stem[len("pb-pair-"):]
            d = read_json(p)
            g = d["gen"]["overall"]
            rec = {
                "A": d["A"],
                "B": d["B"],
                "dKL_B_minus_A": g["kl"]["B_minus_A"],
                "ci95": g["kl"]["ci95"],
                "dtop1": g["top1"]["B_minus_A"],
                "top1_ci95": g["top1"]["ci95"],
                "engine_argmax_agreement_gen": d.get("engine_argmax_agreement_gen"),
            }
            if stem.endswith("-r0-r1"):
                out["local"]["pb_repeat"][stem[: -len("-r0-r1")]] = rec
            else:
                out["local"]["pb_pairs"][stem] = rec
        else:
            tag_name = p.stem[len("pb-"):]
            val_p = pb_dir / f"validate-{tag_name}.json"
            out["local"]["pb"][tag_name] = summarize_pb(read_json(p), read_json(val_p) if val_p.exists() else None)

    return out


def compile_endings(arms: tuple[str, ...], F: dict) -> dict:
    # Build (arm, pass, item, length) index of samples
    R: dict[tuple[str, str, str, str], dict] = {}
    for a in arms:
        for ps in ALLP:
            for (item, L), row in F[a][ps].items():
                R[(a, ps, item, L)] = dict(row)

    # Load endings from PREV and local
    loaded = 0
    for ep in (PREV / "analysis/endings.csv", PREV / "analysis/endings-amend2.csv", RUN / "analysis/endings.csv"):
        if not ep.exists():
            continue
        with open(ep, newline="", encoding="utf-8") as fh:
            for e in csv.DictReader(fh):
                key = (e["arm"], e["pass"], e["item"], e["length"])
                if key not in R:
                    continue
                r = R[key]
                if str(r["seed"]) != str(e["seed"]):
                    raise AssertionError(f"Seed mismatch in {ep} for {key}")
                for k in INT_END:
                    r[k] = int(e[k])
                r["run"] = e["run_start_chars"] != ""
                r["run_start"] = int(e["run_start_chars"]) if r["run"] else None
                r["answers_before"] = int(e["answers_before"]) if e["answers_before"] != "" else None
                r["copy_share"] = r["step_chars"] / r["chars"] if r["chars"] else 0.0
                r["repeat_share"] = r["repeat_chars"] / r["chars"] if r["chars"] else 0.0
                r["done"] = r["finish_class"] == "stop"
                r["tok"] = int(r["completion_tokens"] or 0)
                loaded += 1

    # Fallback if an arm didn't have baseline endings
    rows = [r for r in R.values() if "done" in r]
    arms_with_endings = tuple(a for a in arms if any(r["arm"] == a for r in rows))

    def sel(a=None, PS=ALLP, L=None, f=None):
        return [
            r for r in rows
            if (a is None or r["arm"] == a) and r["pass"] in PS and (L is None or r["length"] == L) and (f is None or r["family"] == f)
        ]

    def paired_end(a, b, PS, L, f, g):
        acc: dict[str, list[float]] = defaultdict(list)
        for r in sel(b, PS, L, f):
            acc[r["item"]].append(g(r))
        for r in sel(a, PS, L, f):
            acc[r["item"]].append(-g(r))
        k = len(PS)
        return boot5_list([sum(acc[i]) / k for i in sorted(acc)])

    def ended(rs):
        c = Counter()
        for r in rs:
            if not r["done"]:
                c["reply cap" if r["finish_class"] == "cap" else "loop abort"] += 1
            else:
                w = int(r["fields"]) - int(r["correct"])
                label = ("every field right", "1 wrong", "2 wrong")[w] if w < 3 else "3 or more wrong"
                c[label] += 1
        return {k: c[k] for k in ("every field right", "1 wrong", "2 wrong", "3 or more wrong", "reply cap", "loop abort")}

    def kind(r):
        return ("copying" if r["copy_share"] >= COPY_THRESH else "other") + (", cap" if r["finish_class"] == "cap" else ", loop abort")

    un = [r for r in rows if not r["done"]]
    how_ended = {
        a: {s: {**{L: ended(sel(a, PS, L)) for L in LS}, "all": ended(sel(a, PS))} for s, PS in SETS.items()}
        for a in arms_with_endings
    }

    join_127k = {}
    for a in arms_with_endings:
        for s, PS in SETS.items():
            rs = sel(a, PS, "128k", "join")
            run = [r for r in rs if r["run"]]
            fin_run = [r["correct"] / r["fields"] for r in run if r["done"]]
            fin_norun = [r["correct"] / r["fields"] for r in rs if r["done"] and not r["run"]]
            join_127k.setdefault(a, {})[s] = {
                "requests": len(rs),
                "unfinished": sum(not r["done"] for r in rs),
                "with_copy_run": len(run),
                "copy_run_finished": sum(r["done"] for r in run),
                "copy_run_unfinished": sum(not r["done"] for r in run),
                "unfinished_without_copy_run": sum(not r["done"] and not r["run"] for r in rs),
                "copy_run_finished_score": round(st.fmean(fin_run), 4) if fin_run else None,
                "no_copy_run_finished_score": round(st.fmean(fin_norun), 4) if fin_norun else None,
            }

    finished_tokens = {}
    for a in arms_with_endings:
        finished_tokens[a] = {}
        for L in LS:
            toks = sorted(r["tok"] for r in sel(a, ALLP, L) if r["done"])
            if toks:
                finished_tokens[a][L] = {
                    "n": len(toks),
                    "median": int(st.median(toks)),
                    "p90": toks[min(len(toks) - 1, int(0.90 * len(toks)))],
                    "p99": toks[min(len(toks) - 1, int(0.99 * len(toks)))],
                    "max": max(toks),
                }

    out = {
        "arms": list(arms_with_endings),
        "rows_with_endings": len(rows),
        "how_each_request_ended": how_ended,
        "unfinished": {
            "total": len(un),
            "by_arm_family_length": {
                a: {f: {L: len([r for r in un if r["arm"] == a and r["family"] == f and r["length"] == L]) for L in LS} for f in FAMS}
                for a in arms_with_endings
            },
            "by_arm_kind": {
                a: {s: {k: len([r for r in un if r["arm"] == a and r["pass"] in PS and kind(r) == k]) for k in KINDS} for s, PS in SETS.items()}
                for a in arms_with_endings
            },
        },
        "join_127k": join_127k,
        "finished_reply_tokens": finished_tokens,
    }
    return out


def format_ci(m: list, signed: bool = False) -> str:
    if not m:
        return "n/a"
    if signed:
        return f"{m[0]:+.4f} [{m[1]:+.4f}, {m[2]:+.4f}]"
    return f"{m[0]:.4f} [{m[1]:.4f}, {m[2]:.4f}]"


def build_report(summary: dict, endings: dict, gate: dict) -> str:
    w_arm = summary["stage2_winner"]
    bf = summary["bf16ref"]
    beh = summary["behavioral"]
    cap = summary.get("dryrun_capacity", {})
    vram = summary.get("runtime_vram_and_stats", {})

    lines = [
        "# FP8 & Core/Expert Quantization Contrasts Report (`2026-11-15-fp8-core-contrasts`)",
        "",
        f"- **Stage 1 -> Stage 2 Mechanical Gate Winner:** `{w_arm}`",
        f"- **Gate Criteria (`fp8c` vs `hqa`, p1234):**",
        f"  - Pooled point diff `>= -0.005`: `{gate['criteria']['c1_point_ge_minus_0.005']['observed']:+.4f}` -> **{'PASS' if gate['criteria']['c1_point_ge_minus_0.005']['pass'] else 'FAIL'}**",
        f"  - Paired 95% lower bound `>= -0.010`: `{gate['criteria']['c2_ci95_low_ge_minus_0.010']['observed']:+.4f}` -> **{'PASS' if gate['criteria']['c2_ci95_low_ge_minus_0.010']['pass'] else 'FAIL'}**",
        f"  - `128k` unfinished `<= hqa + 4`: `{gate['criteria']['c3_128k_unfinished_le_hqa_plus_4']['fp8c_128k_unfinished']}` vs `{gate['criteria']['c3_128k_unfinished_le_hqa_plus_4']['hqa_128k_unfinished']}` (limit `{gate['criteria']['c3_128k_unfinished_le_hqa_plus_4']['limit']}`) -> **{'PASS' if gate['criteria']['c3_128k_unfinished_le_hqa_plus_4']['pass'] else 'FAIL'}**",
        "",
        "## 1. Static Divergence Matrix vs BF16 (`P-B` Fidelity CLI & `P-A` Full-Vocab Teacher Panel)",
        "",
        "| Arm | Source | P-B KL (nats) | P-B 95% CI | P-B Top-1 | P-A KL (nats) | P-A 95% CI | P-A Top-1 | P-B r0==r1? |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    all_static = []
    for arm in ("hqa", "compact", "anchor", "exlr8-k4", "k325-fp8"):
        pb = bf["baseline"]["pb"].get(arm)
        pa = bf["baseline"]["pa"].get(arm)
        if pb or pa:
            all_static.append((arm, "2026-11-10", pb, pa, None))
    for arm in ("anchor-amax", "fp8c", "core-fp8", "k325-hqa", "k325-fp8c"):
        pb = bf["local"]["pb"].get(f"{arm}-r0")
        pa = bf["local"]["pa"].get(arm)
        rep = bf["local"]["pb_repeat"].get(arm)
        if pb or pa:
            all_static.append((arm, "local", pb, pa, rep))

    for arm, src, pb, pa, rep in all_static:
        pb_kl = f"{pb['kl']:.4f}" if pb else "n/a"
        pb_ci = f"[{pb['kl_ci95'][0]:.4f}, {pb['kl_ci95'][1]:.4f}]" if pb else "n/a"
        pb_t1 = f"{pb['top1']:.4f}" if (pb and pb.get("top1") is not None) else "n/a"
        pa_kl = f"{pa['kl']:.4f}" if pa else "n/a"
        pa_ci = f"[{pa['kl_ci95'][0]:.4f}, {pa['kl_ci95'][1]:.4f}]" if pa else "n/a"
        pa_t1 = f"{pa['top1']:.4f}" if (pa and pa.get("top1") is not None) else "n/a"
        if rep is not None:
            rep_s = f"dKL={rep['dKL_B_minus_A']:.6g}, agr={rep['engine_argmax_agreement_gen']:.5f}"
        elif src == "2026-11-10":
            rep_s = "0.0 / 1.0000"
        else:
            rep_s = "r0 only"
        lines.append(f"| `{arm}` | {src} | {pb_kl} | {pb_ci} | {pb_t1} | {pa_kl} | {pa_ci} | {pa_t1} | {rep_s} |")

    lines.extend([
        "",
        "## 2. Key Paired Static KL Contrasts (`b - a`, Negative = `b` Closer to BF16)",
        "",
        "| Pair (`b - a`) | P-B dKL [95% CI] | P-A dKL [95% CI] |",
        "| :--- | :---: | :---: |",
    ])
    for name in sorted(set(bf["local"]["pb_pairs"]) | set(bf["local"]["pa_pairs"])):
        pbp = bf["local"]["pb_pairs"].get(name)
        pap = bf["local"]["pa_pairs"].get(name)
        pbs = f"{pbp['dKL_B_minus_A']:+.5f} [{pbp['ci95'][0]:+.5f}, {pbp['ci95'][1]:+.5f}]" if pbp else "n/a"
        pas = f"{pap['dKL_B_minus_A']:+.5f} [{pap['ci95'][0]:+.5f}, {pap['ci95'][1]:+.5f}]" if pap else "n/a"
        label = (pbp or pap)
        lines.append(f"| `{name}` (`{label['B']} - {label['A']}`) | {pbs} | {pas} |")

    lines.extend([
        "",
        "## 3. 4-Pass Behavioral Performance (`p1234`, 960 Requests/Arm = 240 × 4 Passes)",
        "",
        "| Arm | All [95% CI] | 4k | 16k | 64k | 128k | 128k Unfinished | 128k Decode tok/s | 128k TTFT (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for arm in beh["arms"]:
        bl = beh["by_length"][arm]["p1234"]
        lines.append(
            f"| `{arm}` | {format_ci(bl['all']['score'])} | {bl['4k']['score'][0]:.4f} | {bl['16k']['score'][0]:.4f} "
            f"| {bl['64k']['score'][0]:.4f} | {bl['128k']['score'][0]:.4f} | {bl['128k']['unfinished']} "
            f"| {bl['128k']['decode_tok_s_median']} | {bl['128k']['ttft_s_median']} |"
        )

    lines.extend([
        "",
        "## 4. Key Paired 4-Pass Contrasts (`b - a`, Paired Item Bootstrap `N=60`, `10,000` Resamples, Seed 5)",
        "",
        "| Contrast (`b - a`) | All Lengths (`p1234`) | `64k+128k` | `128k` | Strict All |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for k, pd in beh["paired"].items():
        s = pd["p1234"]
        lines.append(
            f"| `{k}` | {format_ci(s['score']['all'], True)} | {format_ci(s['score']['64k+128k'], True)} "
            f"| {format_ci(s['score']['128k'], True)} | {format_ci(s['every_field_right']['all'], True)} |"
        )

    lines.extend([
        "",
        "## 5. CPU `--dry-run --total-capacity` & Observed Launch VRAM",
        "",
    ])
    if cap:
        lines.append("| Config Variant | Exit | Summary |")
        lines.append("| :--- | :---: | :--- |")
        for k, v in cap.items():
            txt = (v.get("stdout") or "").strip().replace("\n", " ; ")[:180]
            lines.append(f"| `{k}` | {v.get('returncode')} | `{txt}` |")
        lines.append("")
    if vram:
        lines.append("| Launch Tag | Total Used VRAM (MiB) | GPUs |")
        lines.append("| :--- | :---: | :--- |")
        for k, v in sorted(vram.items()):
            if "total_used_mib" in v:
                per = ", ".join(f"GPU{g['index']}: {g['used_mib']}/{g['total_mib']}" for g in v.get("gpus", []))
                lines.append(f"| `{k}` | {v['total_used_mib']} | {per} |")
    lines.append("")
    return "\n".join(lines) + "\n"



def summarize_dryrun_capacity(raw_cap: dict) -> dict:
    """Extract compact capacity metrics from run.sh --dry-run --total-capacity outputs."""
    out: dict[str, dict] = {}
    for name, entry in raw_cap.items():
        stdout = entry.get("stdout") or ""
        info: dict = {"returncode": entry.get("returncode")}
        brace = stdout.find("{")
        if brace >= 0:
            try:
                plan = json.loads(stdout[brace:])
                est = plan.get("estimated_placement") or {}
                tp2 = est.get("tp2") or {}
                items = est.get("items") or []
                wt_mib = [
                    round(sum(it["bytes"] for it in dev if it.get("category") == "weights") / (1024 * 1024), 1)
                    for dev in items
                ]
                exp_mib = [round(b / (1024 * 1024), 1) for b in (tp2.get("peak_bytes") or [])]
                pool_tok = est.get("pool_tokens")
                info.update(
                    pool_tokens=pool_tok,
                    onboard_layers=est.get("onboard_layers"),
                    expert_arena_mib=exp_mib,
                    weight_arena_mib=wt_mib,
                    stdout=f"pool_tokens={pool_tok}, expert_arena_mib={exp_mib}, weight_arena_mib={wt_mib}",
                )
            except Exception:
                info["stdout"] = stdout.splitlines()[0][:160] if stdout else ""
        else:
            info["stdout"] = stdout.splitlines()[0][:160] if stdout else ""
        out[name] = info
    return out


def main() -> int:
    gate = read_json(RUN / "analysis/STAGE1_GATE.json")
    winner = gate["selected_stage2_arm"]
    arms = ("anchor", "hqa", "compact", "exlr8-k4", "k325-fp8", "fp8c", "core-fp8", winner)

    rows: list[dict] = []
    for name in ("samples.csv", "samples-reference.csv", "samples-extension.csv", "samples-amend2.csv"):
        p = PREV / "analysis" / name
        if p.exists():
            rows.extend(r for r in read_samples(p) if r["pass"] in ALLP and r["final"] == "1")
    rows.extend(r for r in read_samples(RUN / "analysis/samples.csv") if r["pass"] in ALLP and r["final"] == "1")

    F = {
        a: {ps: {(r["item"], r["length"]): r for r in rows if r["arm"] == a and r["pass"] == ps} for ps in ALLP}
        for a in arms
    }

    checks = {}
    for a in ("fp8c", "core-fp8", winner):
        reqs = {ps: len(F[a][ps]) for ps in ALLP}
        errs = sum(r["status"] != "ok" for ps in ALLP for r in F[a][ps].values())
        assert sum(reqs.values()) == 960, f"{a}: expected 960 requests, got {reqs}"
        assert errs == 0, f"{a}: expected 0 errors, got {errs}"
        checks[a] = {
            "requests": reqs,
            "errors": errs,
            "seed_equal_to_anchor": sum(r["seed"] == F["anchor"][ps][k]["seed"] for ps in ALLP for k, r in F[a][ps].items()),
            "prompt_tokens_equal_to_anchor": sum(
                r["prompt_tokens"] == F["anchor"][ps][k]["prompt_tokens"] for ps in ALLP for k, r in F[a][ps].items()
            ),
            "cached_tokens_nonzero": sum(bool(r["cached_tokens"]) for ps in ALLP for r in F[a][ps].values()),
        }

    fam = {r["item"]: r["family"] for r in F["anchor"][ALLP[0]].values()}

    def get_rows(a: str, ps_list: tuple[str, ...], L: str | None = None, f: str | None = None) -> list[dict]:
        return [
            r for ps in ps_list for (_i, l), r in F[a][ps].items()
            if (L is None or l == L) and (f is None or fam[r["item"]] == f)
        ]

    def mean(a: str, ps_list: tuple[str, ...], Ls: tuple[str, ...] | None = None, f: str | None = None) -> list:
        acc: dict[str, list[float]] = defaultdict(list)
        for ps in ps_list:
            for (i, l), r in F[a][ps].items():
                if (Ls is None or l in Ls) and (f is None or fam[i] == f):
                    acc[i].append(value(r))
        return boot5_map({i: st.fmean(v) for i, v in acc.items()})

    def diff(a: str, b: str, ps_list: tuple[str, ...], Ls: tuple[str, ...] | None = None, f: str | None = None, strict: bool = False) -> list:
        g = (lambda r: float(right(r))) if strict else value
        acc: dict[str, list[float]] = defaultdict(list)
        for ps in ps_list:
            for (i, l), ra in F[a][ps].items():
                if (Ls is None or l in Ls) and (f is None or fam[i] == f):
                    acc[i].append(g(F[b][ps][(i, l)]) - g(ra))
        return boot5_map({i: st.fmean(v) for i, v in acc.items()})

    by_length: dict = {}
    for a in arms:
        for s, PS in SETS.items():
            for L in LS + (None,):
                rs = get_rows(a, PS, L)
                fin_vals = [value(r) for r in rs if r["finish_class"] == "stop"]
                dec = [r["decode_tok_s"] for r in rs if r["decode_tok_s"]]
                ttft = [r["ttft_s"] for r in rs if r["ttft_s"] is not None]
                ctok = [r["completion_tokens"] for r in rs if r["completion_tokens"] is not None]
                rchr = [r["reasoning_chars"] for r in rs if r["reasoning_chars"] is not None]
                by_length.setdefault(a, {}).setdefault(s, {})[L or "all"] = {
                    "n": len(rs),
                    "score": mean(a, PS, None if L is None else (L,)),
                    "right": sum(right(r) for r in rs),
                    "finish": dict(Counter(r["finish_class"] for r in rs)),
                    "unfinished": sum(r["finish_class"] != "stop" for r in rs),
                    "score_finished_only": round(st.fmean(fin_vals), 4) if fin_vals else None,
                    "completion_tokens_median": st.median(ctok) if ctok else None,
                    "reasoning_chars_median": st.median(rchr) if rchr else None,
                    "decode_tok_s_median": round(st.median(dec), 1) if dec else None,
                    "ttft_s_median": round(st.median(ttft), 1) if ttft else None,
                }
        by_length[a]["score_by_pass"] = {
            L or "all": [round(st.fmean(value(r) for r in get_rows(a, (ps,), L)), 4) for ps in ALLP]
            for L in LS + (None,)
        }

    by_family = {
        a: {
            f: {
                L: {
                    s: {
                        "n": len(get_rows(a, PS, L, f)),
                        "right": sum(right(r) for r in get_rows(a, PS, L, f)),
                        "unfinished": sum(r["finish_class"] != "stop" for r in get_rows(a, PS, L, f)),
                        "score": round(st.fmean(value(r) for r in get_rows(a, PS, L, f)), 4),
                    }
                    for s, PS in SETS.items()
                }
                for L in LS
            }
            for f in FAMS
        }
        for a in arms
    }

    contrast_pairs = [
        ("hqa", "fp8c"),
        ("compact", "fp8c"),
        ("anchor", "fp8c"),
        ("anchor", "core-fp8"),
        ("hqa", "core-fp8"),
        ("fp8c", "core-fp8"),
        ("k325-fp8", winner),
        ("hqa", winner),
        ("compact", winner),
        ("fp8c", winner),
        ("exlr8-k4", winner),
        ("anchor", winner),
        ("core-fp8", winner),
    ]
    paired: dict = {}
    for a, b in contrast_pairs:
        e = paired.setdefault(f"{b} - {a}", {})
        for s, PS in SETS.items():
            e[s] = {
                "score": {k: diff(a, b, PS, v) for k, v in SCOPES.items()},
                "every_field_right": {k: diff(a, b, PS, SCOPES[k], strict=True) for k in LS + ("all", "64k+128k")},
                "ledger_64k+128k_score": diff(a, b, PS, ("64k", "128k"), "ledger"),
                "by_family_all_lengths": {f: diff(a, b, PS, None, f) for f in FAMS},
            }

    endings_doc = compile_endings(arms, F)
    write_json_atomic(RUN / "ENDINGS.json", endings_doc)

    cap_path = RUN / "prep/dryrun_capacity.json"
    man_path = RUN / "prep/k325_hqa_manifest.json"
    summary_doc = {
        "study": "2026-11-15-fp8-core-contrasts",
        "stage2_winner": winner,
        "gate": gate,
        "checkpoint_manifest": read_json(man_path) if man_path.exists() else None,
        "dryrun_capacity": summarize_dryrun_capacity(read_json(cap_path)) if cap_path.exists() else None,
        "runtime_vram_and_stats": parse_server_vram_and_stats(),
        "bf16ref": collect_bf16ref(),
        "behavioral": {
            "arms": list(arms),
            "checks": checks,
            "by_length": by_length,
            "by_family": by_family,
            "paired": paired,
        },
    }
    write_json_atomic(RUN / "SUMMARY.json", summary_doc)
    report_txt = build_report(summary_doc, endings_doc, gate)
    tmp_rep = RUN / "REPORT.md.tmp"
    tmp_rep.write_text(report_txt, encoding="utf-8")
    os.replace(tmp_rep, RUN / "REPORT.md")
    print(f"Wrote SUMMARY.json, ENDINGS.json, and REPORT.md for winner={winner}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
