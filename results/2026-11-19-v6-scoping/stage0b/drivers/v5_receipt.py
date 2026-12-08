#!/usr/bin/env python3
"""Stage 0b, CuteAFD v5.0.0 part only (written 2026-11-20 at publication; reads out/joined.json, writes two files):
out/v5-replay.csv (one row per v5.0.0 task reply: the engine's ending and what the replayed detector did) and
out/v5-summary.json (the counts the Stage 0b report states for the v5.0.0 corpus). Reply texts are not included.
"""
import csv, json, sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
d = [x for x in json.loads((S / "out/joined.json").read_text()) if x["corpus"] == "v5-tasks"]
g = lambda x, k: (x.get(k) or {})
cols = ["run", "arm", "unit", "mode", "rep", "turn", "seed", "duplicate_of_earlier", "finish_class", "finish_detail",
        "max_tokens", "completion_tokens", "stream_tokens", "guard_rule", "guard_at", "guard_period", "copies4_rule",
        "copies4_at", "r50_onset", "r50_final", "exact_period_m08", "top_lag_match"]
with open(S / "out/v5-replay.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(cols)
    for x in d:
        o = g(x, "ours_recomputed")
        w.writerow([x["run"], x["arm"], x["unit"], x["mode"], x["rep"], x["turn"], x["seed"], int(x["duplicate_of_earlier"]),
                    x["finish_class"], x["finish_detail"] or "", x["max_tokens"], x["completion_tokens"], x["stream_tokens"],
                    g(x, "guard").get("rule", ""), g(x, "guard").get("at", ""), g(x, "guard").get("period", ""),
                    g(x, "guard_copies4").get("rule", ""), g(x, "guard_copies4").get("at", ""),
                    o.get("onset", ""), o.get("R50_final", ""), o.get("exact_period_m08", ""), o.get("top_lag_match", "")])
ab = [x for x in d if x["finish_detail"] == "repetition"]
rest = [x for x in d if x["finish_detail"] != "repetition"]
caps = [x for x in d if x["finish_class"] == "cap"]
term = [x for x in caps if (g(x, "ours_recomputed").get("R50_final") or 0) >= 0.5]
out = {
    "about": "CuteAFD v5.0.0 task replies replayed through the shipped RepeatGuard (repeat_guard.rs blob d65d07d9, the same "
             "in v5.0.0 and v6.0.0), default knobs: rule R run 512 / 8 copies, rule F span 1024 / 8 copies. "
             "Duplicate texts were replayed once.",
    "replies": len(d), "unique_texts": sum(1 for x in d if not x["duplicate_of_earlier"]),
    "runs": sorted({x["run"] for x in d}), "max_tokens": sorted({x["max_tokens"] for x in d}),
    "longest_stream_tokens": max(x["stream_tokens"] for x in d),
    "engine_aborts": len(ab),
    "engine_aborts_replay_fired": sum(1 for x in ab if g(x, "guard")),
    "engine_aborts_replay_fired_at_engine_completion_tokens": sum(1 for x in ab if g(x, "guard").get("at") == x["completion_tokens"]),
    "engine_aborts_by_rule": {r: sum(1 for x in ab if g(x, "guard").get("rule") == r) for r in ("F", "R")},
    "not_aborted": len(rest), "not_aborted_replay_fired": sum(1 for x in rest if g(x, "guard")),
    "cap_hits": len(caps), "cap_hits_replay_fired": sum(1 for x in caps if g(x, "guard")),
    "cap_hits_replay_fired_with_4_copies": sum(1 for x in caps if g(x, "guard_copies4")),
    "cap_hits_terminal_by_r50": [{"run": x["run"], "arm": x["arm"], "unit": x["unit"], "rep": x["rep"],
                                  "r50_onset": g(x, "ours_recomputed")["onset"], "r50_final": g(x, "ours_recomputed")["R50_final"],
                                  "exact_period_m08": g(x, "ours_recomputed").get("exact_period_m08"),
                                  "top_lag_match": g(x, "ours_recomputed").get("top_lag_match")} for x in term],
}
(S / "out/v5-summary.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
