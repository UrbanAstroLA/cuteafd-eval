#!/usr/bin/env python3
"""Mechanical Stage 1 -> Stage 2 gate (`PROTOCOL.md` §3) for `2026-11-16-row128-code-speed`.
Selects `bf16kda-best` as `selected_stage2_arm` iff:
  1. KL_PA(bf16kda-best) - KL_PA(anchor-best) <= +0.0010 nats, AND
  2. KL_PB(bf16kda-best) - KL_PB(anchor-best) <= +0.0010 nats, AND
  3. Block T `1024:code:c1` decode_med(bf16kda-best) / decode_med(anchor-best) >= 1.03.
Otherwise selects `anchor-best`. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

RUN_ROOT = Path(__file__).resolve().parent.parent


def write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)
        fh.write("\n")
    os.replace(tmp, path)


def load_pair_dkl(pair_dir: Path, prefix: str, a_arm: str, b_arm: str, pb: bool = False) -> dict | None:
    # Check both orderings: a-vs-b (B - A = b - a) or b-vs-a (negate B - A)
    p1 = pair_dir / f"{prefix}-pair-{a_arm}-vs-{b_arm}.json"
    p2 = pair_dir / f"{prefix}-pair-{b_arm}-vs-{a_arm}.json"
    if p1.exists():
        d = json.loads(p1.read_text())
        node = d["gen"]["overall"]["kl"] if pb else d["overall"]["kl"]
        return {"dKL_b_minus_a": float(node["B_minus_A"]), "ci95": list(node["ci95"]), "source": str(p1)}
    if p2.exists():
        d = json.loads(p2.read_text())
        node = d["gen"]["overall"]["kl"] if pb else d["overall"]["kl"]
        ci = node["ci95"]
        return {"dKL_b_minus_a": -float(node["B_minus_A"]), "ci95": [-float(ci[1]), -float(ci[0])], "source": str(p2)}
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", default=str(RUN_ROOT))
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    root = Path(a.run_root)
    out_path = Path(a.out) if a.out else (root / "analysis" / "STAGE1_GATE.json")

    pa_dir = root / "bf16ref" / "scores" / "pa"
    pb_dir = root / "bf16ref" / "scores" / "pb"
    speed_path = root / "analysis" / "SPEED_COMPARE.json"

    pa_bf16 = json.loads((pa_dir / "pa-bf16kda-best.json").read_text())
    pa_anch = json.loads((pa_dir / "pa-anchor-best.json").read_text())
    pb_bf16 = json.loads((pb_dir / "pb-bf16kda-best-r0.json").read_text())
    pb_anch = json.loads((pb_dir / "pb-anchor-best-r0.json").read_text())
    speed = json.loads(speed_path.read_text())

    kl_pa_bf16 = float(pa_bf16["overall"]["kl"]["value"])
    kl_pa_anch = float(pa_anch["overall"]["kl"]["value"])
    kl_pa_diff = kl_pa_bf16 - kl_pa_anch

    kl_pb_bf16 = float(pb_bf16["summary"]["gen"]["overall"]["kl"]["value"])
    kl_pb_anch = float(pb_anch["summary"]["gen"]["overall"]["kl"]["value"])
    kl_pb_diff = kl_pb_bf16 - kl_pb_anch

    cell = speed["cells"]["1024:code:c1"]
    dec_bf16 = float(cell["bf16kda-best"]["decode_med"])
    dec_anch = float(cell["anchor-best"]["decode_med"])
    dec_ratio = dec_bf16 / dec_anch

    c1_pass = kl_pa_diff <= 0.0010
    c2_pass = kl_pb_diff <= 0.0010
    c3_pass = dec_ratio >= 1.03
    promote_bf16kda = bool(c1_pass and c2_pass and c3_pass)
    winner = "bf16kda-best" if promote_bf16kda else "anchor-best"

    gate_doc = {
        "study": "2026-11-16-row128-code-speed",
        "selected_stage2_arm": winner,
        "all_criteria_passed_for_bf16kda_best": promote_bf16kda,
        "criteria": {
            "c1_pa_kl_diff_le_0.0010": {
                "bf16kda_best_pa_kl": kl_pa_bf16,
                "anchor_best_pa_kl": kl_pa_anch,
                "observed_diff": kl_pa_diff,
                "limit": 0.0010,
                "paired": load_pair_dkl(pa_dir, "pa", "anchor-best", "bf16kda-best", pb=False),
                "pass": c1_pass,
            },
            "c2_pb_kl_diff_le_0.0010": {
                "bf16kda_best_pb_kl": kl_pb_bf16,
                "anchor_best_pb_kl": kl_pb_anch,
                "observed_diff": kl_pb_diff,
                "limit": 0.0010,
                "paired": load_pair_dkl(pb_dir, "pb", "anchor-best", "bf16kda-best", pb=True),
                "pass": c2_pass,
            },
            "c3_code_1k_c1_decode_ratio_ge_1.03": {
                "cell": "1024:code:c1",
                "bf16kda_best_decode_med": dec_bf16,
                "anchor_best_decode_med": dec_anch,
                "observed_ratio": dec_ratio,
                "threshold": 1.03,
                "pass": c3_pass,
            },
        },
    }
    write_json_atomic(out_path, gate_doc)
    print(json.dumps({
        "selected_stage2_arm": winner,
        "pa_kl_diff": round(kl_pa_diff, 6),
        "pb_kl_diff": round(kl_pb_diff, 6),
        "code_1k_c1_decode_ratio": round(dec_ratio, 4),
        "c1_pass": c1_pass,
        "c2_pass": c2_pass,
        "c3_pass": c3_pass,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
