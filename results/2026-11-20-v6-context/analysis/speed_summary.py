#!/usr/bin/env python3
"""Per-request speed, descriptive (written 2026-11-20 at publication, after the run; not part of the frozen analysis).

Reads the published per-request tables (analysis/samples.csv of each run, columns decode_tok_s and ttft_s, as the
driver computed them per request) and writes, per arm x length x pass, the median decode rate and median time to first
token over the single-message requests that have a value. Concurrency 8 in every source.
Usage: speed_summary.py <cuteafd-eval repo root> <out.json>
"""
import csv, json, statistics, sys
from pathlib import Path

ROOT = Path(sys.argv[1])
SOURCES = [  # (group, engine, lengths per pass, file, arms)
    ("v6", "CuteAFD v6.0.0", 2, "results/2026-11-19-v6-bridge/analysis/samples.csv", ["v6-hqa", "v6-hqa-fp8att", "v6-bf16core"]),
    ("v6", "CuteAFD v6.0.0", 2, "results/2026-11-20-v6-context/analysis/samples.csv", ["v6-bf16core", "v6-k6compact", "v6-exlr8-k4"]),
    ("v5-four-length", "CuteAFD v5.0.0", 4, "results/2026-11-10-context-probe/analysis/samples.csv", ["anchor", "hqa", "compact"]),
    ("v5-four-length", "CuteAFD v5.0.0", 4, "results/2026-11-10-context-probe/analysis/samples-reference.csv", ["exlr8-k4"]),
    ("v5-four-length", "CuteAFD v5.0.0", 4, "results/2026-11-10-context-probe/analysis/samples-extension.csv",
     ["anchor", "hqa", "compact", "exlr8-k4"]),
    ("v5-two-length", "CuteAFD v5.0.0", 2, "results/2026-11-18-decision-closure/analysis/samples.csv", ["kdaoff-best", "row128-best-partials"]),
    ("v5-two-length", "CuteAFD v5.0.0", 2, "results/2026-11-19-phase3-replication/analysis/samples.csv", ["kdaoff-best", "row128-best-partials"]),
    ("v5-two-length", "CuteAFD v5.0.0", 2, "results/2026-11-19-head-prefill-ablation/analysis/samples.csv", ["headoff-best", "prefilloff-best"]),
]
LENGTHS = ("4k", "128k")
cells = {}
for group, engine, lpp, f, arms in SOURCES:
    for r in csv.DictReader(open(ROOT / f)):
        if r["cell"] != "single" or r["arm"] not in arms or r["length"] not in LENGTHS:
            continue
        key = (group, r["arm"], r["length"], int(r["rep"]))
        c = cells.setdefault(key, {"source": f, "engine": engine, "lengths_per_pass": lpp, "dec": [], "ttft": [], "n": 0})
        c["n"] += 1
        if r["decode_tok_s"]: c["dec"].append(float(r["decode_tok_s"]))
        if r["ttft_s"]: c["ttft"].append(float(r["ttft_s"]))
out = {"about": __doc__.strip().splitlines()[0], "definition": {
           "decode_tok_s": "(completion_tokens - 1) / (time of the last non-empty streamed delta - time of the first), per "
                           "request, client clock; completion_tokens is the engine's usage count of generated tokens",
           "ttft_s": "time from sending the request to the first non-empty streamed delta, per request, client clock"},
       "groups": {}}
for (group, arm, length, rep), c in sorted(cells.items()):
    g = out["groups"].setdefault(group, {}).setdefault(arm, {"engine": c["engine"], "lengths_per_pass": c["lengths_per_pass"],
                                                             "sources": [], "by_length": {}})
    if c["source"] not in g["sources"]: g["sources"].append(c["source"])
    g["by_length"].setdefault(length, {"per_pass": {}})["per_pass"][f"rep{rep}"] = {
        "n": c["n"], "decode_tok_s_median": round(statistics.median(c["dec"]), 2),
        "ttft_s_median": round(statistics.median(c["ttft"]), 2)}
for group in out["groups"].values():
    for arm in group.values():
        for L in arm["by_length"].values():
            d = [v["decode_tok_s_median"] for v in L["per_pass"].values()]
            t = [v["ttft_s_median"] for v in L["per_pass"].values()]
            L["decode_tok_s_median_range"] = [min(d), max(d)]
            L["ttft_s_median_range"] = [min(t), max(t)]
rng = lambda grp, L: [min(a["by_length"][L]["decode_tok_s_median_range"][0] for a in out["groups"][grp].values()),
                      max(a["by_length"][L]["decode_tok_s_median_range"][1] for a in out["groups"][grp].values())]
out["ranges"] = {grp: {L: rng(grp, L) for L in LENGTHS} for grp in out["groups"]}
Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out["ranges"], indent=1))
for grp, arms in out["groups"].items():
    for arm, a in arms.items():
        print(grp, arm, {L: (v["decode_tok_s_median_range"], v["ttft_s_median_range"]) for L, v in a["by_length"].items()})
