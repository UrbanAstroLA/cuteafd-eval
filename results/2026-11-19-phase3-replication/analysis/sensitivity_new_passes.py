#!/usr/bin/env python3
"""Exploratory sensitivity, added 2026-11-19 after the run (not part of the frozen protocol).

The summary's `new_reps_only_contrast` pairs kdaoff-best passes 2-3 with anchor's seed-matched passes 2-3 (anchor ran no
new passes; its four passes are from 2026-11-10). This script adds the other pairing: kdaoff-best passes 2-3 against all
four anchor passes, item-paired at 127K, with the analyzer's own functions (item means over each arm's passes,
item bootstrap 10,000 draws, random.Random(5)). It also lists anchor's per-pass 127K scores.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
D = Path(__file__).resolve().parents[1] / "drivers"
sys.path.insert(0, str(D))
import analyze_replication as R  # noqa: E402
import analyze_tasks_dc as A  # noqa: E402

kd, _ = R.load_arm("kdaoff-best", R.SOURCES["kdaoff-best"], {2, 3})
an, _ = R.load_arm("anchor", R.SOURCES["anchor"])
an23, _ = R.load_arm("anchor", R.SOURCES["anchor"], {2, 3})
per_pass = {}
for rep in range(4):
    vals = [A.field_score(r) for (ln, _i, rp), r in an.items() if ln == "128k" and rp == rep]
    per_pass[f"rep{rep}"] = round(sum(vals) / len(vals), 4)
out = {
    "label": "exploratory sensitivity, added after the run; not part of the frozen protocol",
    "estimator": "analyze_tasks_dc.paired_diffs_all_reps + boot_interval (10,000 draws, random.Random(5))",
    "anchor_per_pass_128k": per_pass,
    "kdaoff_r23_minus_anchor_all4_128k": A.boot_interval(A.paired_diffs_all_reps(an, kd, "128k")),
    "kdaoff_r23_minus_anchor_r23_128k": A.boot_interval(A.paired_diffs_all_reps(an23, kd, "128k")),
}
for k in ("kdaoff_r23_minus_anchor_all4_128k", "kdaoff_r23_minus_anchor_r23_128k"):
    out[k].pop("decision", None)
p = Path(__file__).resolve().parent / "SENSITIVITY_NEW_PASSES.json"
p.write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
