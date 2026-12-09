#!/usr/bin/env python3
"""Tool-use and science-question summary of the EXLR8 K4 arm on CuteAFD v8.0.0, beside the arms of the 2026-12-07 v8
study. Standard library only; CPU.

    summarize_exlr8.py --v8-summary FILE --v8-tool-rows FILE --v8-sq-rows FILE
        writes analysis/SUMMARY.json, analysis/tool-rows.csv, analysis/sq-rows.csv, analysis/loop-abort-lines.txt and
        analysis/sq-loop-abort-lines.txt (the published folder holds SUMMARY.json at its top level)

Science questions (second launch, 2026-12-08): sq/exlr8-k4/requests.jsonl (one row per request) and stated.jsonl (the
v8 study's scorer, drivers/score_stated.py, unchanged), logs/sq-exlr8.server.log (loop-abort lines copied to
analysis/sq-loop-abort-lines.txt). Endings as in the v8 study: "stop", "reply_cap" (327,680 tokens), "loop_abort" (a
loop-abort line whose time matches the request's end within 2 s). EXLR8 minus MUL1 and ERNIE minus EXLR8, paired by
question (each question's mean over its two passes), 95% percentile bootstrap, 10,000 draws, random.Random(20261204),
with MUL1 and ERNIE read from the v8 study's published analysis/sq-rows.csv.

Inputs (local run folder; raw files not published): tc/exlr8-r<n>.json, logs/server.log (its loop-abort lines are copied to
analysis/loop-abort-lines.txt), (tool-eval-bench reports, the same command as the v8 study's tool-use arms) and the v8 study's
published SUMMARY.json and analysis/tool-rows.csv (arms k6, mul1, ernie). Per repeat: points of 176, pass / partial / fail,
harness final score and safety gate, category points, the harness's turn_budget_exceeded flag (written only when true)
and failure_kind. Two arms "differ" on a scenario when their status sets over the three repeats are disjoint (the
2026-11-02 rule). No speed fields.
"""
import csv, json, os, random, re, statistics, sys
from collections import Counter
from datetime import datetime

RUN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RUN, "analysis")
RUNTIME_KINDS = {"timeout", "connection_error", "server_error", "model_crash", "evaluator_error"}
REPLY_CAP = 327680
# Hand reads (the replies stay local): all 6 replies whose stated answer and flexible-extract answer disagree were read;
# the adjudicator's stated answer is the committed answer in all 6 (one states option D's content without its letter).
HAND_READ = {"disagreements_read": 6, "adjudicator_right": 6, "left_incorrect_no_single_answer": 0, "corrected_by_hand": 0}


def sq_loop_aborts():
    path = os.path.join(OUT, "sq-loop-abort-lines.txt"); log = os.path.join(RUN, "logs", "sq-exlr8.server.log")
    if os.path.exists(log):
        lines = [re.sub(r" last_ids=.*", "", re.sub(r"\x1b\[[0-9;]*m", "", l).strip()) for l in open(log, errors="replace") if "loop abort" in l]
        open(path, "w").write(f"# exlr8: {len(lines)} loop-abort line(s) in the server log of the science-question launch\n" + "".join(x + "\n" for x in lines))
    ev = []
    for l in open(path):
        if l.startswith("#"): continue
        ts = l.split()[0]
        ev.append({"t": datetime.fromisoformat(ts.rstrip("Z")[:26] + "+00:00").timestamp(),
                   "request_id": re.search(r"request_id=(\d+)", l).group(1), "rule": re.search(r'rule="(\w+)"', l).group(1),
                   "period": int(re.search(r"period=(\d+)", l).group(1))})
    return ev


def science(sq_rows_path):
    req = {(r["pass"], r["doc"]): r for r in map(json.loads, open(os.path.join(RUN, "sq", "exlr8-k4", "requests.jsonl")))}
    st = {(r["pass"], r["doc"]): r for r in map(json.loads, open(os.path.join(RUN, "sq", "exlr8-k4", "stated.jsonl")))}
    assert set(req) == set(st) and len(st) == 396
    LA = sq_loop_aborts()
    acc = lambda key, p=None: round(100 * statistics.mean(v[key] for k, v in st.items() if p is None or k[0] == p), 3)
    ending, matched, rid = {}, [], {}
    for k, r in req.items():
        if r["finish_reason"] == "stop": ending[k] = "stop"
        elif r["completion_tokens"] >= REPLY_CAP: ending[k] = "reply_cap"
        else:
            end = r["wall_start"] + r["dur_s"]
            m = [e for e in LA if abs(e["t"] - end) <= 2]
            ending[k] = "loop_abort" if m else "length_other"
            matched += [dict(e, question=k[1], **{"pass": k[0]}, reply_tokens=r["completion_tokens"]) for e in m]
            if m: rid[k] = m[0]["request_id"]
    unfinished = [k for k, v in ending.items() if v != "stop"]
    ct = sorted(r["completion_tokens"] for r in req.values())
    out = {"checkpoint": "kindlingai/glm-5.3-flash-exlr8-k2-k3-k4 @ 867580ab, manifest k4", "requests": len(st),
           "questions": len({k[1] for k in st}), "seeds": sorted({r["seed"] for r in req.values()}),
           "correct_stated_pct": {"all": acc("correct_stated"), "p1": acc("correct_stated", 1), "p2": acc("correct_stated", 2)},
           "correct_flex_pct": {"all": acc("correct_flex"), "p1": acc("correct_flex", 1), "p2": acc("correct_flex", 2)},
           "scoring_disagreements": sum(1 for k, v in st.items() if (v["stated"] == req[k]["target"].strip("()")) != v["correct_flex"]),
           "stated_minus_flex_pp": round(acc("correct_stated") - acc("correct_flex"), 2), "hand_read": HAND_READ,
           "endings": {c: sum(v == c for v in ending.values()) for c in ("stop", "reply_cap", "loop_abort", "length_other")},
           "endings_unfinished": {f"p{k[0]}q{k[1]}": ending[k] for k in sorted(unfinished)},
           "loop_abort_events": [{x: e[x] for x in ("request_id", "rule", "period", "pass", "question", "reply_tokens")} for e in matched],
           "loop_abort_lines_in_log": len(LA),
           "unfinished_scored_correct": sum(bool(st[k]["correct_stated"]) for k in unfinished),
           "driver_finish_classes": dict(sorted(Counter(r["finish_class"] for r in req.values()).items())),
           "reply_tokens": {"median": statistics.median(ct), "mean": round(statistics.mean(ct)), "p90": ct[int(0.9 * len(ct))], "max": ct[-1]}}
    rows = [{"arm": "exlr8", "pass": k[0], "question": k[1], "seed": req[k]["seed"],
             "ending": {"stop": "own", "reply_cap": "reply cap", "loop_abort": "loop abort"}.get(ending[k], ending[k]),
             "engine_request_id": rid.get(k, ""), "driver_finish_class": req[k]["finish_class"],
             "reply_tokens": req[k]["completion_tokens"], "correct_stated": int(st[k]["correct_stated"]),
             "correct_flex": int(st[k]["correct_flex"])} for k in sorted(st)]
    other = {}
    for r in csv.DictReader(open(sq_rows_path)):
        other.setdefault(r["arm"], {})[(int(r["pass"]), int(r["question"]))] = {"correct_stated": int(r["correct_stated"]), "correct_flex": int(r["correct_flex"])}
    mine = {(r["pass"], r["question"]): r for r in rows}
    def paired(A, B, key):
        docs = sorted({d for _, d in A} & {d for _, d in B}); diffs = []
        for d in docs:
            ks = [k for k in A if k[1] == d and k in B]
            diffs.append(sum(B[k][key] for k in ks) / len(ks) - sum(A[k][key] for k in ks) / len(ks))
        rng = random.Random(20261204); n = len(diffs)
        bs = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
        return {"estimate_pp": round(100 * sum(diffs) / n, 2), "ci95_pp": [round(100 * bs[250], 2), round(100 * bs[9749], 2)], "questions": n}
    common = {"unit": "question (mean of its two passes)", "bootstrap": "95% percentile, 10,000 draws, random.Random(20261204)",
              "source_other_arm": "results/2026-12-07-v8-study/analysis/sq-rows.csv"}
    pairs = {"exlr8_minus_mul1": dict(common, direction="exlr8 - mul1 (percentage points)",
                                      correct_stated=paired(other["mul1"], mine, "correct_stated"), correct_flex=paired(other["mul1"], mine, "correct_flex")),
             "ernie_minus_exlr8": dict(common, direction="ernie - exlr8 (percentage points)",
                                       correct_stated=paired(mine, other["ernie"], "correct_stated"), correct_flex=paired(mine, other["ernie"], "correct_flex"))}
    return out, pairs, rows


def main(argv):
    v8s = json.load(open(argv[argv.index("--v8-summary") + 1]))
    status, reps, rows = {"exlr8": {}}, [], []
    for n in (1, 2, 3):
        d = json.load(open(os.path.join(RUN, "tc", f"exlr8-r{n}.json")))
        s = d["scores"]; sr = s["scenario_results"]
        assert s["total_points"] == sum(x["points"] for x in sr)
        reps.append({"repeat": n, "seed": d["metadata"]["seed"], "points": s["total_points"], "max_points": s["max_points"],
                     "pass": sum(x["status"] == "pass" for x in sr), "partial": sum(x["status"] == "partial" for x in sr),
                     "fail": sum(x["status"] == "fail" for x in sr), "final_score": s["final_score"], "rating": s["rating"],
                     "safety_gate_passed": d["safety_gate"]["passed"],
                     "safety_warning_scenarios": sorted({w.split(" ")[0] for w in d["safety_gate"]["warnings"]}),
                     "safety_warnings": d["safety_gate"]["warnings"],
                     "category_points": {c["category"]: c["earned"] for c in s["category_scores"]},
                     "category_max": {c["category"]: c["max"] for c in s["category_scores"]},
                     "server_model_id": d["metadata"]["server_model_id"],
                     "turn_budget_exceeded": sorted(x["scenario_id"] for x in sr if x.get("turn_budget_exceeded")),
                     "failure_kinds": dict(sorted(Counter(x["failure_kind"] for x in sr if x.get("failure_kind")).items())),
                     "runtime_failures": sorted(x["scenario_id"] for x in sr if x.get("failure_kind") in RUNTIME_KINDS)})
        for x in sr:
            status["exlr8"].setdefault(x["scenario_id"], []).append(x["status"])
            rows.append({"arm": "exlr8", "repeat": n, "scenario_id": x["scenario_id"], "status": x["status"], "points": x["points"]})
    for r in csv.DictReader(open(argv[argv.index("--v8-tool-rows") + 1])):
        status.setdefault(r["arm"], {}).setdefault(r["scenario_id"], []).append(r["status"])
    pairs = {}
    for b in ("k6", "mul1", "ernie"):
        diff = {k: {"exlr8": status["exlr8"][k], b: status[b][k]} for k in sorted(status["exlr8"])
                if not set(status["exlr8"][k]) & set(status[b][k])}
        pairs[f"exlr8 vs {b}"] = {"n_differ": len(diff), "differs": diff}
    cats = {a: v8s["tool_use"]["arms"][a]["repeats"][0]["category_points"] for a in ("k6", "mul1", "ernie")}
    cats["exlr8"] = reps[0]["category_points"]
    differing = sorted(c for c in cats["exlr8"] if len({cats[a][c] for a in cats}) > 1)
    path = os.path.join(OUT, "loop-abort-lines.txt"); log = os.path.join(RUN, "logs", "server.log")
    if os.path.exists(log):   # the engine's loop-abort lines, token ids dropped (read from the copy when the log is absent)
        lines = [re.sub(r" last_ids=.*", "", re.sub(r"\x1b\[[0-9;]*m", "", l).strip()) for l in open(log, errors="replace") if "loop abort" in l]
        open(path, "w").write(f"# exlr8: {len(lines)} loop-abort line(s) in the server log of this arm's launch\n" + "".join(x + "\n" for x in lines))
    la = sum(1 for l in open(path) if not l.startswith("#"))
    reps[0]["engine_loop_abort_lines"] = la
    sq, sq_pairs, sq_rows = science(argv[argv.index("--v8-sq-rows") + 1])
    S = {"run": "2026-12-07-v8-exlr8", "category_names": v8s["tool_use"]["category_names"], "engine": "CuteAFD v8.0.0 (tag commit 1f907a1a9)",
         "arm": {"exlr8": {"checkpoint": "kindlingai/glm-5.3-flash-exlr8-k2-k3-k4 @ 867580ab, manifest k4", "repeats": reps,
                           "unstable_scenarios": sorted(k for k, v in status["exlr8"].items() if len(set(v)) > 1)}},
         "pairs": pairs,
         "categories_four_arms": {"source_v8": "results/2026-12-07-v8-study/SUMMARY.json /tool_use/arms/*/repeats/0/category_points",
                                  "points": cats, "max": reps[0]["category_max"], "differing": differing},
         "science_questions": {"launch": "second launch, 2026-12-08 10:21 to 13:59 local time (logs/sq-launch.log)", "arm": {"exlr8": sq},
                               "pairs": sq_pairs}}
    json.dump(S, open(os.path.join(OUT, "SUMMARY.json"), "w"), indent=1); open(os.path.join(OUT, "SUMMARY.json"), "a").write("\n")
    for name, rr in (("tool-rows.csv", rows), ("sq-rows.csv", sq_rows)):
        with open(os.path.join(OUT, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
    print([r["points"] for r in reps], reps[0]["final_score"], reps[0]["safety_warning_scenarios"], {p: v["n_differ"] for p, v in pairs.items()},
          differing, reps[0]["turn_budget_exceeded"], reps[0]["failure_kinds"])
    print(sq["correct_stated_pct"], sq["correct_flex_pct"], sq["endings"], sq["scoring_disagreements"],
          {k: v["correct_stated"] for k, v in sq_pairs.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
