"""Groups receipts/scale_rule_check.json by projection kind -> SUMMARY.json. Layers carrying q_b_proj are the MLA
layers; layer 45 is the MTP layer; every other o_proj in layers 0-44 is a KDA output projection."""
import json, statistics, sys
d = json.load(open(sys.argv[1]))
mla = {t["layer"] for t in d["tensors"] if "q_b_proj" in t["tensor"] and t["layer"] != 45}
def kind(t):
    p = "q_b_proj" if "q_b_proj" in t["tensor"] else "o_proj"
    if t["layer"] == 45: return f"mtp {p}"
    return f"mla {p}" if t["layer"] in mla else f"kda {p}"
groups = {}
for t in d["tensors"]: groups.setdefault(kind(t), []).append(t)
out = {"source": "receipts/scale_rule_check.json", "mla_layers": sorted(mla), "mtp_layer": 45, "groups": {}}
for g, ts in sorted(groups.items()):
    row = {"tensors": len(ts)}
    for r in ("amax", "pow2", "best"):
        v = [t[r]["rel_rms"] for t in ts]; x = [t[r]["exact_fraction"] for t in ts]
        row[r] = {"rel_rms_median": statistics.median(v), "rel_rms_min": min(v), "rel_rms_max": max(v),
                  "exact_fraction_median": statistics.median(x)}
    row["best"]["pow2_block_fraction_median"] = statistics.median(t["best"]["pow2_block_fraction"] for t in ts)
    row["amax_over_pow2_rel_rms_median"] = statistics.median(t["amax"]["rel_rms"] / t["pow2"]["rel_rms"] for t in ts)
    out["groups"][g] = row
json.dump(out, open(sys.argv[2], "w"), indent=1)
for g, r in out["groups"].items():
    print(g, r["tensors"], {k: round(r[k]["rel_rms_median"], 6) for k in ("amax", "pow2", "best")},
          "exact pow2", round(r["pow2"]["exact_fraction_median"], 4), "ratio", round(r["amax_over_pow2_rel_rms_median"], 2))
