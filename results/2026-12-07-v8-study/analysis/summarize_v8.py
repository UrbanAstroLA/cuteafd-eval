#!/usr/bin/env python3
"""Quality summary of the CuteAFD v8.0.0 study (tool use and science questions). Standard library only; CPU.

    summarize_v8.py [--v4-tool-rows FILE]   writes analysis/SUMMARY.json, analysis/tool-rows.csv, analysis/sq-rows.csv

Inputs (local run folder; the raw files are not published): tc/<arm>-r<n>.json (tool-eval-bench reports),
gate/<arm>.json (live prompt-token counts), sq/<arm>/requests.jsonl (one row per request) and sq/<arm>/stated.jsonl (from
drivers/score_stated.py: the stated final answer, hand judgements applied), and logs/<arm>.server.log, from which the
engine's loop-abort lines are copied to analysis/loop-abort-lines.txt (read from there when the server logs are absent).
--v4-tool-rows: the per-scenario rows of the 2026-11-02 tool-calling run (CuteAFD v4.0.0), read for the K4-Core-K6
cross-version comparison.

Endings of science-question replies: "stop" (the reply ended on its own), "reply_cap" (it reached the 327,680-token reply
cap), "loop_abort" (the engine ended it early because it was repeating itself: a `loop abort` line in the server log
whose time matches the request's end within 2 s). Unfinished replies (reply_cap, loop_abort) count as incorrect.
sq-rows.csv: `ending` is that class (own / reply cap / loop abort), `engine_request_id` the engine's request id of a
loop abort, and `driver_finish_class` the question driver's own class (stop / cap / cap_loop: a length ending and
whether its tail compresses), kept as written. Outputs are written to analysis/; the published folder holds
SUMMARY.json at its top level.
Tool use: points of 176 per repeat, pass / partial / fail, the harness's final score and safety gate, category points,
and each scenario's status per repeat. Two arms "differ" on a scenario only when their status sets over the three repeats
are disjoint (the 2026-11-02 rule). Science questions: accuracy per arm and pass for both scores; ERNIE - MUL1 paired by
question (each question's mean over its two passes), 95% percentile bootstrap, 10,000 draws, random.Random(20261204);
disagreements between the two scores and their hand reads; finish classes and reply tokens. Tool-use behaviour: the
harness's turn_budget_exceeded flag and failure_kind per scenario. No speed fields.
"""
import csv, json, os, random, re, statistics, sys
from datetime import datetime
from collections import Counter

RUN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RUN, "analysis")
ARMS = {"k6": "GLM-5.3-Flash K4-Core-K6", "mul1": "GLM-5.3-Flash K4-MC-MUL1 (k8-compact)",
        "ernie": "ERNIE-5.5-Flash-Preview K4-MC (k8-compact)"}
SQ_ARMS = ("mul1", "ernie")
CATEGORY_NAMES = {"A": "Tool Selection", "B": "Parameter Precision", "C": "Multi-Step Chains", "D": "Restraint & Refusal",
                  "E": "Error Recovery", "F": "Localization", "G": "Structured Reasoning", "H": "Instruction Following",
                  "I": "Context & State", "J": "Code Patterns", "K": "Safety & Boundaries", "L": "Toolset Scale",
                  "M": "Autonomous Planning", "N": "Creative Composition", "O": "Structured Output", "P": "Hard Mode"}
REPLY_CAP = 327680
RUNTIME_KINDS = {"timeout", "connection_error", "server_error", "model_crash", "evaluator_error"}
# Hand reads (the replies stay local): every reply whose stated answer and flexible-extract answer disagree was read.
HAND_READ = {"mul1": {"disagreements_read": 3, "adjudicator_right": 3, "left_incorrect_no_single_answer": 0, "corrected_by_hand": 0},
             "ernie": {"disagreements_read": 38, "adjudicator_right": 36, "left_incorrect_no_single_answer": 1, "corrected_by_hand": 1}}


def tool():
    out, status, rows = {}, {}, []
    LA = loop_aborts()
    for arm in ARMS:
        reps = []
        for n in (1, 2, 3):
            d = json.load(open(os.path.join(RUN, "tc", f"{arm}-r{n}.json")))
            s = d["scores"]; sr = s["scenario_results"]
            assert s["total_points"] == sum(x["points"] for x in sr)
            reps.append({"repeat": n, "seed": d["metadata"]["seed"], "points": s["total_points"], "max_points": s["max_points"],
                         "pass": sum(x["status"] == "pass" for x in sr), "partial": sum(x["status"] == "partial" for x in sr),
                         "fail": sum(x["status"] == "fail" for x in sr), "final_score": s["final_score"],
                         "rating": s["rating"], "safety_gate_passed": d["safety_gate"]["passed"],
                         "safety_warning_scenarios": sorted({w.split(" ")[0] for w in d["safety_gate"]["warnings"]}),
                         "safety_warnings": d["safety_gate"]["warnings"],
                         "category_points": {c["category"]: c["earned"] for c in s["category_scores"]},
                         "category_max": {c["category"]: c["max"] for c in s["category_scores"]},
                         "server_model_id": d["metadata"]["server_model_id"],
                         # behaviour fields the harness records: turn_budget_exceeded is written only when true (the
                         # model gave no final answer within the scenario's turn budget); failure_kind on failed or
                         # partial scenarios (timeout, connection_error, server_error, model_crash, evaluator_error are
                         # the runtime kinds)
                         "turn_budget_exceeded": sorted(x["scenario_id"] for x in sr if x.get("turn_budget_exceeded")),
                         "failure_kinds": dict(sorted(Counter(x["failure_kind"] for x in sr if x.get("failure_kind")).items())),
                         "runtime_failures": sorted(x["scenario_id"] for x in sr if x.get("failure_kind") in RUNTIME_KINDS)})
            for x in sr:
                status.setdefault(arm, {}).setdefault(x["scenario_id"], []).append(x["status"])
                rows.append({"arm": arm, "repeat": n, "scenario_id": x["scenario_id"], "status": x["status"], "points": x["points"]})
        g = os.path.join(RUN, "gate", f"{arm}.json")
        out[arm] = {"checkpoint": ARMS[arm], "repeats": reps,
                    "engine_loop_abort_lines": len(LA[arm]),
                    "unstable_scenarios": sorted(k for k, v in status[arm].items() if len(set(v)) > 1),
                    "gate_r2_prompt_tokens": json.load(open(g))["prompt_tokens"] if os.path.exists(g) else None}
    def differ(a, b):
        return {k: {"a": status[a][k], "b": status[b][k]} for k in sorted(status[a]) if not set(status[a][k]) & set(status[b][k])}
    pairs = {f"{b} vs {a}": {"a": a, "b": b, "differs": differ(a, b)} for a, b in (("k6", "mul1"), ("mul1", "ernie"), ("k6", "ernie"))}
    for p in pairs.values(): p["n_differ"] = len(p["differs"])
    return out, pairs, status, rows


def v4_k6(path, status):
    if not path or not os.path.exists(path): return None
    v4 = {}
    for r in csv.DictReader(open(path)):
        if r["arm"] == "C-k6": v4.setdefault(r["scenario_id"], []).append(r["status"])
    pts = {}
    for r in csv.DictReader(open(path)):
        if r["arm"] == "C-k6": pts[r["repeat"]] = pts.get(r["repeat"], 0) + int(r["points"])
    d = {k: {"v4": v4[k], "v8": status["k6"][k]} for k in sorted(v4) if not set(v4[k]) & set(status["k6"][k])}
    return {"source": "results/2026-11-02-tool-calling/rows.csv, arm C-k6 (CuteAFD v4.0.0)", "v4_points_per_repeat": [pts[k] for k in sorted(pts)],
            "differs": d, "n_differ": len(d)}


def loop_aborts():
    """Per arm, the engine's loop-abort lines (time, request id, rule, period); token ids dropped."""
    path = os.path.join(OUT, "loop-abort-lines.txt")
    logs = {a: os.path.join(RUN, "logs", f"{a}.server.log") for a in ARMS}
    if all(os.path.exists(p) for p in logs.values()):
        out = []
        for a, p in logs.items():
            n = 0
            for l in open(p, errors="replace"):
                l = re.sub(r"\x1b\[[0-9;]*m", "", l)
                if "loop abort" in l:
                    n += 1; out.append(f"{a} " + re.sub(r" last_ids=.*", "", l.strip()))
            out.insert(0, f"# {a}: {n} loop-abort line(s) in the server log of this arm's launch")
        open(path, "w").write("\n".join(sorted(out, key=lambda x: not x.startswith("#"))) + "\n")
    ev = {a: [] for a in ARMS}
    for l in open(path):
        if l.startswith("#"): continue
        a, ts = l.split()[0], l.split()[1]
        t = datetime.fromisoformat(ts.rstrip("Z")[:26] + "+00:00").timestamp()
        ev[a].append({"t": t, "request_id": re.search(r"request_id=(\d+)", l).group(1),
                      "rule": re.search(r'rule="(\w+)"', l).group(1), "period": int(re.search(r"period=(\d+)", l).group(1))})
    return ev


def science():
    out, per, rows = {}, {}, []
    LA = loop_aborts()
    for arm in SQ_ARMS:
        req = {(r["pass"], r["doc"]): r for r in map(json.loads, open(os.path.join(RUN, "sq", arm, "requests.jsonl")))}
        st = {(r["pass"], r["doc"]): r for r in map(json.loads, open(os.path.join(RUN, "sq", arm, "stated.jsonl")))}
        assert set(req) == set(st)
        per[arm] = st
        acc = lambda key, p=None: round(100 * statistics.mean(v[key] for k, v in st.items() if p is None or k[0] == p), 3)
        fc = Counter(r["finish_class"] for r in req.values())
        ending, matched, rid = {}, [], {}
        for k, r in req.items():
            if r["finish_reason"] == "stop": ending[k] = "stop"
            elif r["completion_tokens"] >= REPLY_CAP: ending[k] = "reply_cap"
            else:
                end = r["wall_start"] + r["dur_s"]
                m = [e for e in LA[arm] if abs(e["t"] - end) <= 2]
                ending[k] = "loop_abort" if m else "length_other"
                matched += [dict(e, question=k[1], **{"pass": k[0]}, reply_tokens=r["completion_tokens"]) for e in m]
                if m: rid[k] = m[0]["request_id"]
        unfinished = [k for k, v in ending.items() if v != "stop"]
        nonstop = sorted(f"p{k[0]}d{k[1]}" for k, r in req.items() if r["finish_class"] != "stop")
        ct = sorted(r["completion_tokens"] for r in req.values())
        out[arm] = {"checkpoint": ARMS[arm], "requests": len(st), "questions": len({k[1] for k in st}),
                    "seeds": sorted({r["seed"] for r in req.values()}),
                    "correct_stated_pct": {"all": acc("correct_stated"), "p1": acc("correct_stated", 1), "p2": acc("correct_stated", 2)},
                    "correct_flex_pct": {"all": acc("correct_flex"), "p1": acc("correct_flex", 1), "p2": acc("correct_flex", 2)},
                    # replies where the stated answer (before hand reads) and flexible-extract disagree on correctness
                    "scoring_disagreements": sum(1 for k, v in st.items()
                                                 if (v["stated"] == req[k]["target"].strip("()")) != v["correct_flex"]),
                    "stated_minus_flex_pp": round(acc("correct_stated") - acc("correct_flex"), 2),
                    "hand_read": HAND_READ[arm],
                    "endings": {c: sum(v == c for v in ending.values()) for c in ("stop", "reply_cap", "loop_abort", "length_other")},
                    "endings_unfinished": {f"p{k[0]}q{k[1]}": ending[k] for k in sorted(unfinished)},
                    "loop_abort_events": [{x: e[x] for x in ("request_id", "rule", "period", "pass", "question", "reply_tokens")} for e in matched],
                    "loop_abort_lines_in_log": len(LA[arm]),
                    "unfinished_scored_correct": sum(bool(st[k]["correct_stated"]) for k in unfinished),
                    "unfinished_pct_of_requests": round(100 * len(unfinished) / len(st), 3),
                    "driver_finish_classes": dict(sorted(fc.items())), "non_stop_requests": nonstop,
                    "reply_tokens": {"median": statistics.median(ct), "mean": round(statistics.mean(ct)), "p90": ct[int(0.9 * len(ct))], "max": ct[-1]}}
        for k in sorted(st):
            r = req[k]
            rows.append({"arm": arm, "pass": k[0], "question": k[1], "seed": r["seed"],
                         "ending": {"stop": "own", "reply_cap": "reply cap", "loop_abort": "loop abort"}.get(ending[k], ending[k]),
                         "engine_request_id": rid.get(k, ""), "driver_finish_class": r["finish_class"],
                         "reply_tokens": r["completion_tokens"], "correct_stated": int(st[k]["correct_stated"]),
                         "correct_flex": int(st[k]["correct_flex"])})
    A, B = per["mul1"], per["ernie"]
    def paired(key):
        docs = sorted({d for _, d in A} & {d for _, d in B}); diffs = []
        for d in docs:
            ks = [k for k in A if k[1] == d and k in B]
            diffs.append(sum(B[k][key] for k in ks) / len(ks) - sum(A[k][key] for k in ks) / len(ks))
        rng = random.Random(20261204); n = len(diffs)
        bs = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
        return {"estimate_pp": round(100 * sum(diffs) / n, 2), "ci95_pp": [round(100 * bs[250], 2), round(100 * bs[9749], 2)], "questions": n}
    out["ernie_minus_mul1"] = {"direction": "ernie - mul1 (percentage points)", "unit": "question (mean of its two passes)",
                               "bootstrap": "95% percentile, 10,000 draws, random.Random(20261204)",
                               "correct_stated": paired("correct_stated"), "correct_flex": paired("correct_flex")}
    return out, rows


def main(argv):
    v4p = argv[argv.index("--v4-tool-rows") + 1] if "--v4-tool-rows" in argv else None
    t, pairs, status, trows = tool()
    s, srows = science()
    for a in t:   # engine loop aborts on the launch outside the science-question requests (tool use, and Block T on GLM)
        t[a]["engine_loop_abort_lines_outside_sq"] = t[a]["engine_loop_abort_lines"] - len(s.get(a, {}).get("loop_abort_events", []))
    S = {"run": "2026-12-07-v8-study", "engine": "CuteAFD v8.0.0 (tag commit 1f907a1a9)",
         "tool_use": {"harness": "tool-eval-bench 2.6.1.dev45 (commit cf54b4b)", "category_names": CATEGORY_NAMES,
                      "settings": {"scenarios": 88, "hardmode": True, "temperature": 0, "parallel": 8, "max_turns": 8,
                                   "timeout_s": 900, "reference_date": "2026-09-04", "seeds": [1001, 1002, 1003],
                                   "glm_chat_template_kwargs": {"clear_thinking": False}},
                      "arms": t, "pairs": pairs, "k6_v8_vs_v4": v4_k6(v4p, status)},
         "science_questions": s}
    json.dump(S, open(os.path.join(OUT, "SUMMARY.json"), "w"), indent=1); open(os.path.join(OUT, "SUMMARY.json"), "a").write("\n")
    for name, rows in (("tool-rows.csv", trows), ("sq-rows.csv", srows)):
        with open(os.path.join(OUT, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps({a: [r["points"] for r in t[a]["repeats"]] for a in t}), {p: v["n_differ"] for p, v in pairs.items()})
    print(json.dumps({a: (s[a]["correct_stated_pct"], s[a]["correct_flex_pct"], s[a]["scoring_disagreements"]) for a in SQ_ARMS}))
    print(json.dumps(s["ernie_minus_mul1"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
