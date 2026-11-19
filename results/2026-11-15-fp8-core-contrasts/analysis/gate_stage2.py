#!/usr/bin/env python3
"""Pre-registered mechanical Stage 1 -> Stage 2 gate and 4-pass Stage 1 analysis.

Reproduces exact fourpass.py bootstrap scoring (BOOT = 10_000, random.Random(5)), compares Stage 1B arms
(`fp8c`, `core-fp8`) against read-only baseline arms (`anchor`, `hqa`, `compact`, `exlr8-k4`, `k325-fp8`),
evaluates the 3 gate rules for selecting `k325-fp8c` vs `k325-hqa`, and writes:
  - analysis/STAGE1_GATE.json
  - analysis/FOURPASS_STAGE1.json
"""
from __future__ import annotations

import csv
import json
import os
import random
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True

RUN = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
PREV_ANALYSIS = Path("<runs>/2026-11-10-context-probe/analysis")

LS = ("4k", "16k", "64k", "128k")
FAMS = ("join", "ledger", "trace")
ALLP = tuple(f"single-rep{i}" for i in range(4))
SETS = {"p12": ALLP[:2], "p34": ALLP[2:], "p1234": ALLP}
SCOPES = {**{L: (L,) for L in LS}, "all": None, "4k+16k": ("4k", "16k"), "64k+128k": ("64k", "128k")}
BOOT = 10_000
STAGE1_ARMS = ("anchor", "hqa", "compact", "exlr8-k4", "k325-fp8", "fp8c", "core-fp8")


def read_csv_rows(path: Path) -> list[dict]:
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


def boot5(per_item: dict) -> list:
    vals = [per_item[i] for i in sorted(per_item)]
    rng, n = random.Random(5), len(vals)
    d = sorted(st.fmean(vals[rng.randrange(n)] for _ in range(n)) for _ in range(BOOT))
    return [round(st.fmean(vals), 4), round(d[int(0.025 * BOOT)], 4), round(d[int(0.975 * BOOT) - 1], 4), n]


def write_json_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)
        fh.write("\n")
    os.replace(tmp, path)


def main() -> int:
    rows: list[dict] = []
    for name in ("samples.csv", "samples-reference.csv", "samples-extension.csv", "samples-amend2.csv"):
        p = PREV_ANALYSIS / name
        if p.exists():
            rows.extend(r for r in read_csv_rows(p) if r["pass"] in ALLP and r["final"] == "1")
    rows.extend(r for r in read_csv_rows(HERE / "samples.csv") if r["pass"] in ALLP and r["final"] == "1")

    F = {
        a: {ps: {(r["item"], r["length"]): r for r in rows if r["arm"] == a and r["pass"] == ps} for ps in ALLP}
        for a in STAGE1_ARMS
    }

    checks = {}
    for a in ("fp8c", "core-fp8"):
        reqs = {ps: len(F[a][ps]) for ps in ALLP}
        total = sum(reqs.values())
        errs = sum(r["status"] != "ok" for ps in ALLP for r in F[a][ps].values())
        assert total == 960, f"{a}: expected 960 requests, got {total} ({reqs})"
        assert errs == 0, f"{a}: expected 0 errors, got {errs}"
        seed_eq = sum(
            r["seed"] == F["anchor"][ps][k]["seed"]
            for ps in ALLP
            for k, r in F[a][ps].items()
        )
        prompt_eq = sum(
            r["prompt_tokens"] == F["anchor"][ps][k]["prompt_tokens"]
            for ps in ALLP
            for k, r in F[a][ps].items()
        )
        cached_nz = sum(bool(r["cached_tokens"]) for ps in ALLP for r in F[a][ps].values())
        assert seed_eq == 960, f"{a}: seed mismatches vs anchor ({seed_eq}/960)"
        assert prompt_eq == 960, f"{a}: prompt_tokens mismatches vs anchor ({prompt_eq}/960)"
        checks[a] = {
            "requests": reqs,
            "total": total,
            "errors": errs,
            "seed_equal_to_anchor": seed_eq,
            "prompt_tokens_equal_to_anchor": prompt_eq,
            "cached_tokens_nonzero": cached_nz,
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
        return boot5({i: st.fmean(v) for i, v in acc.items()})

    def diff(
        a: str,
        b: str,
        ps_list: tuple[str, ...],
        Ls: tuple[str, ...] | None = None,
        f: str | None = None,
        strict: bool = False,
    ) -> list:
        g = (lambda r: float(right(r))) if strict else value
        acc: dict[str, list[float]] = defaultdict(list)
        for ps in ps_list:
            for (i, l), ra in F[a][ps].items():
                if (Ls is None or l in Ls) and (f is None or fam[i] == f):
                    acc[i].append(g(F[b][ps][(i, l)]) - g(ra))
        return boot5({i: st.fmean(v) for i, v in acc.items()})

    by_length: dict = {}
    for a in STAGE1_ARMS:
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

    pairs = [
        ("hqa", "fp8c"),
        ("compact", "fp8c"),
        ("anchor", "fp8c"),
        ("anchor", "core-fp8"),
        ("hqa", "core-fp8"),
        ("fp8c", "core-fp8"),
        ("k325-fp8", "fp8c"),
        ("k325-fp8", "core-fp8"),
        ("exlr8-k4", "fp8c"),
        ("exlr8-k4", "core-fp8"),
    ]
    paired: dict = {}
    for a, b in pairs:
        e = paired.setdefault(f"{b} - {a}", {})
        for s, PS in SETS.items():
            e[s] = {
                "score": {k: diff(a, b, PS, v) for k, v in SCOPES.items()},
                "every_field_right": {k: diff(a, b, PS, SCOPES[k], strict=True) for k in LS + ("all", "64k+128k")},
                "ledger_64k+128k_score": diff(a, b, PS, ("64k", "128k"), "ledger"),
                "by_family_all_lengths": {f: diff(a, b, PS, None, f) for f in FAMS},
            }

    fp8c_vs_hqa_all = paired["fp8c - hqa"]["p1234"]["score"]["all"]
    fp8c_128k_unf = by_length["fp8c"]["p1234"]["128k"]["unfinished"]
    hqa_128k_unf = by_length["hqa"]["p1234"]["128k"]["unfinished"]

    c1_point = fp8c_vs_hqa_all[0] >= -0.005
    c2_lower = fp8c_vs_hqa_all[1] >= -0.010
    c3_unf128 = fp8c_128k_unf <= hqa_128k_unf + 4
    selected = "k325-fp8c" if (c1_point and c2_lower and c3_unf128) else "k325-hqa"

    gate_doc = {
        "selected_stage2_arm": selected,
        "criteria": {
            "c1_point_ge_minus_0.005": {"pass": c1_point, "observed": fp8c_vs_hqa_all[0], "threshold": -0.005},
            "c2_ci95_low_ge_minus_0.010": {"pass": c2_lower, "observed": fp8c_vs_hqa_all[1], "threshold": -0.010},
            "c3_128k_unfinished_le_hqa_plus_4": {
                "pass": c3_unf128,
                "fp8c_128k_unfinished": fp8c_128k_unf,
                "hqa_128k_unfinished": hqa_128k_unf,
                "limit": hqa_128k_unf + 4,
            },
        },
        "fp8c_vs_hqa": paired["fp8c - hqa"]["p1234"],
        "fp8c_vs_compact": paired["fp8c - compact"]["p1234"],
        "core_fp8_vs_anchor": paired["core-fp8 - anchor"]["p1234"],
        "core_fp8_vs_hqa": paired["core-fp8 - hqa"]["p1234"],
        "checks": checks,
    }
    fourpass_doc = {
        "sign": "b - a",
        "arms": list(STAGE1_ARMS),
        "checks": checks,
        "by_length": by_length,
        "paired": paired,
    }

    write_json_atomic(HERE / "STAGE1_GATE.json", gate_doc)
    write_json_atomic(HERE / "FOURPASS_STAGE1.json", fourpass_doc)

    print(
        f"Stage 1 Gate -> {selected} "
        f"(fp8c - hqa p1234 all={fp8c_vs_hqa_all}; "
        f"128k unfinished fp8c={fp8c_128k_unf} vs hqa={hqa_128k_unf})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
