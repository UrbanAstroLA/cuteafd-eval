#!/usr/bin/env python3
"""Summary of the agentic and long-context panel on CuteAFD v8.0.0: GLM K4-MC-MUL1 (k8-compact) and EXLR8 K4.
Standard library only; CPU. Reads the frozen scorers (score_longctx.py for MRCR; per_item.py's CSVs for BFCL and LOCA).

    summarize_panel.py      writes analysis/panel/SUMMARY.json, mrcr-rows.csv, bfcl-rows.csv, loca-rows.csv and
                            loop-abort-lines.txt (the published folder holds SUMMARY.json at its top level)

Inputs (local run folder; raw files not published): panel/mrcr/<arm>/ (requests.jsonl, reply texts), panel/bfcl/
per_item-<arm>.csv and requests-<arm>.jsonl, panel/loca/out/per_item-<arm>-<size>.csv, <arm>-<size>.requests.jsonl and
the per-task trajectory.json (trim events only), logs/panel-<arm>.server.log (loop-abort and prefix-cache lines) and
logs/panel-chain.log (each step's start and end, to attribute server-log lines to a test).

Reading rules (PANEL-PROTOCOL.md, stated before the first request): paired bootstrap, 10,000 resamples, seed 20261204,
unit = MRCR question (mean of its two passes) / BFCL entry / LOCA task and environment seed; EXLR8 minus MUL1. Behaviour
beside every score. The ERNIE arm of the protocol is not in this summary.

Endings (MRCR): "stop" (finish_reason stop), "reply_cap" (262,144 reply tokens), "loop_abort" (a loop-abort line in the
arm's server log whose time matches the request's end within 2 s), "length_other". LOCA behaviour per task-state: model
requests and HTTP outcomes; "unknown_tool_refusals" = HTTP 500 "native response selected an unavailable tool" (the
engine refuses to return a call to a tool that is not in the request; LOCA retries with a new seed); "tool_budget_
exhausted" = the episode's tool calls reached LOCA's --max-tool-uses default of 500, after which LOCA executes no tool
and sends the assistant turn without tool results (the engine rejects that history with HTTP 400 and the episode ends
with reward 0); "trims" = LOCA context-trim events (oldest turns dropped to fit 128,000 cl100k tokens minus the 32,768
reply reserve).
"""
import csv, glob, json, os, re, sys
from collections import Counter
from datetime import datetime

PANEL = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.dirname(PANEL)
OUT = os.path.join(RUN, "analysis", "panel")
sys.path.insert(0, PANEL)
import score_longctx as S  # noqa: E402  (the frozen MRCR scorer)

ARMS = {"mul1": "GLM-5.3-Flash K4-MC-MUL1 (k8-compact)", "exlr8-k4": "kindlingai EXLR8 K4 of GLM-5.3-Flash"}
A, B = "mul1", "exlr8-k4"
MRCR_CAP = 262144
ts = lambda s: datetime.fromisoformat(s.rstrip("Z")[:26] + "+00:00").timestamp()


def windows():
    """(arm, test) -> (start, end) from the chain log's step lines."""
    w, cur = {}, None
    for l in open(os.path.join(RUN, "logs", "panel-chain.log")):
        m = re.match(r"(\S+) \+ .*?(panel_longctx\.py --bench mrcr .*?--out \S+/mrcr/(\S+)|run_agentic\.sh (\w+) (\S+))", l)
        if m:
            t = datetime.fromisoformat(m.group(1)).timestamp()
            cur = (m.group(3), "mrcr") if m.group(3) else (m.group(5), m.group(4)); w[cur] = [t, None]
        elif cur and re.match(r"\S+   exit ", l):
            w[cur][1] = datetime.fromisoformat(l.split()[0]).timestamp(); cur = None
    return w


def server_lines(arm):
    p = os.path.join(RUN, "logs", f"panel-{arm}.server.log")
    la, cache = [], []
    for l in open(p, errors="replace"):
        l = re.sub(r"\x1b\[[0-9;]*m", "", l)
        if "loop abort" in l: la.append(re.sub(r" last_ids=.*", "", l.strip()))
        elif "prefix cache hit tokens=" in l:
            cache.append((ts(l.split()[0]), int(re.search(r"hit tokens=(\d+)", l).group(1))))
    return la, cache


def boot(diffs):
    b = S.bootstrap([[d] for d in diffs], __import__("random").Random(S.BOOT_SEED))
    return {"estimate": round(b["diff"], 4), "ci95": [round(x, 4) for x in b["ci95"]], "share_b_gt_a": b["share_b_gt_a"], "units": b["units"]}


def mrcr(LA):
    meta, items = S.load_items("mrcr")
    cmp_ = S.compare("mrcr", os.path.join(PANEL, "mrcr", A), os.path.join(PANEL, "mrcr", B), [1, 2], False)
    rows, ends = [], {}
    for arm, side in ((A, "a"), (B, "b")):
        req = {}
        for l in open(os.path.join(PANEL, "mrcr", arm, "requests.jsonl")):
            r = json.loads(l)
            if r["status"] == "ok": req[(r["pass"], r["item"])] = r
        ev = [(ts(x.split()[0]), re.search(r"request_id=(\d+)", x).group(1)) for x in LA[arm]]
        c = Counter()
        for key, v in sorted(cmp_["per_request"][side].items()):
            p, iid = int(key[1]), key.split(":", 1)[1]; r = req[(p, iid)]
            if r["finish_reason"] == "stop": e = "stop"
            elif r["completion_tokens"] >= MRCR_CAP: e = "reply_cap"
            else:
                end = r["wall_start"] + r["dur_s"]
                e = "loop_abort" if any(abs(t - end) <= 2 for t, _ in ev) else "length_other"
            c[e] += 1
            rows.append({"arm": arm, "pass": p, "item": iid, "bin": items[iid]["bin"], "seed": r["seed"],
                         "prompt_tokens": r["prompt_tokens"], "score": round(v["score"], 6), "ending": e,
                         "driver_finish_class": v["finish_class"], "reply_tokens": r["completion_tokens"],
                         "cached_tokens": r.get("cached_tokens")})
        ends[arm] = dict(c)
    per_pass = {arm: {p: round(sum(x["score"] for x in rows if x["arm"] == arm and x["pass"] == p) / 90, 4) for p in (1, 2)} for arm in (A, B)}
    out = {"items": len(items), "passes": [1, 2], "bins": dict(Counter(it["bin"] for it in items.values())),
           "scorer": "score_longctx.py (frozen): reference grader on reply content", "dropped_missing": cmp_["dropped_missing"],
           "mean": {A: round(cmp_["overall"]["mean_a"], 4), B: round(cmp_["overall"]["mean_b"], 4)}, "mean_per_pass": per_pass,
           "exlr8_minus_mul1": {"overall": {k: (round(v, 4) if isinstance(v, float) else ([round(x, 4) for x in v] if isinstance(v, list) else v))
                                             for k, v in cmp_["overall"].items()},
                                "bins": {s: {k: (round(v, 4) if isinstance(v, float) else ([round(x, 4) for x in v] if isinstance(v, list) else v))
                                             for k, v in d.items()} for s, d in cmp_["strata"].items()}},
           "endings": ends,
           "driver_finish_classes": {A: cmp_["descriptive"]["a"]["finish_class"], B: cmp_["descriptive"]["b"]["finish_class"]},
           "reply_tokens_p50_p90_max": {A: cmp_["descriptive"]["a"]["completion_tokens_p50_p90_max"],
                                        B: cmp_["descriptive"]["b"]["completion_tokens_p50_p90_max"]},
           "requests_with_cached_tokens": {A: cmp_["descriptive"]["a"]["requests_with_cached_tokens"],
                                           B: cmp_["descriptive"]["b"]["requests_with_cached_tokens"]},
           "prompt_tokens_delta_nonzero": {arm: sum(1 for x in rows if x["arm"] == arm and x["prompt_tokens"] != items[x["item"]]["glm_prompt_tokens"]) for arm in (A, B)}}
    return out, rows


def bfcl():
    rows, per = [], {}
    for arm in (A, B):
        reqs = Counter(); empty = Counter()
        for l in open(os.path.join(PANEL, "bfcl", f"requests-{arm}.jsonl")):
            r = json.loads(l); reqs[r["id"]] += 1
        per[arm] = {}
        for r in csv.DictReader(open(os.path.join(PANEL, "bfcl", f"per_item-{arm}.csv"))):
            per[arm][r["item"]] = int(r["pass"])
            rows.append({"arm": arm, "subset": r["subset"], "entry": r["item"], "pass": int(r["pass"]),
                         "failure": r["detail"].replace("multi_turn:", "") if r["pass"] == "0" else "", "requests": reqs[r["item"]]})
    sub = {r["entry"]: r["subset"] for r in rows}
    out = {"entries": len(per[A]), "subsets": dict(Counter(sub.values())), "scorer": "bfcl evaluate (upstream), per entry",
           "arms": {}, "exlr8_minus_mul1": {}}
    for arm in (A, B):
        out["arms"][arm] = {"passed": {s: sum(per[arm][e] for e in per[arm] if sub[e] == s) for s in sorted(set(sub.values()))},
                            "failures": dict(Counter(r["failure"] for r in rows if r["arm"] == arm and r["failure"])),
                            "requests": sum(r["requests"] for r in rows if r["arm"] == arm)}
    for s in sorted(set(sub.values())):
        ids = [e for e in per[A] if sub[e] == s]
        out["exlr8_minus_mul1"][s] = dict(boot([per[B][e] - per[A][e] for e in ids]), unit="entry", n=len(ids))
    return out, rows


def loca():
    rows, out = [], {"task_states": 45, "sizes": {}}
    for size in ("32k", "128k"):
        per = {}
        for arm in (A, B):
            req = [json.loads(l) for l in open(os.path.join(PANEL, "loca", "out", f"{arm}-{size}.requests.jsonl"))]
            by = {}
            for x in req: by.setdefault((x["task"], x["env_seed"]), []).append(x)
            per[arm] = {}
            for r in csv.DictReader(open(os.path.join(PANEL, "loca", "out", f"per_item-{arm}-{size}.csv"))):
                task, seed = r["item"].split("/seed"); seed = int(seed)
                xs = by.get((task, seed), [])
                state = {42: 0, 123: 1, 456: 2}[seed]
                traj = os.path.join(PANEL, "loca", "out", f"{arm}-{size}", "tasks", task, f"state{state}", "trajectory.json")
                trims = len(json.load(open(traj))["events"]["trim"]) if os.path.exists(traj) else None
                ok = [x for x in xs if x.get("status") == 200]
                calls = sum(x.get("n_tool_calls") or 0 for x in ok)
                row = {"arm": arm, "size": size, "task": task, "env_seed": seed, "pass": int(r["pass"]), "steps": int(r["steps"] or 0),
                       "requests": len(xs), "http_200": len(ok),
                       "unknown_tool_refusals": sum(1 for x in xs if x.get("status") == 500 and "unavailable tool" in (x.get("body_head") or "")),
                       "http_400": sum(1 for x in xs if x.get("status") == 400),
                       "other_errors": sum(1 for x in xs if x.get("status") not in (200, 400, 500)) +
                                       sum(1 for x in xs if x.get("status") == 500 and "unavailable tool" not in (x.get("body_head") or "")),
                       "tool_calls": calls, "tool_budget_exhausted": int(calls >= 500),
                       "length_finishes": sum(1 for x in ok if x.get("finish_reason") == "length"), "trims": trims,
                       "max_prompt_tokens": max((x.get("prompt_tokens") or 0 for x in ok), default=0)}
                rows.append(row); per[arm][(task, seed)] = row
        keys = sorted(per[A])
        agg = lambda arm, f: sum(per[arm][k][f] for k in keys)
        out["sizes"][size] = {
            "passed": {arm: agg(arm, "pass") for arm in (A, B)},
            "exlr8_minus_mul1": dict(boot([per[B][k]["pass"] - per[A][k]["pass"] for k in keys]), unit="task and environment seed", n=len(keys)),
            "behaviour": {arm: {"requests": agg(arm, "requests"), "unknown_tool_refusals": agg(arm, "unknown_tool_refusals"),
                                "http_400": agg(arm, "http_400"), "other_errors": agg(arm, "other_errors"),
                                "tool_budget_exhausted": agg(arm, "tool_budget_exhausted"), "length_finishes": agg(arm, "length_finishes"),
                                "task_states_trimmed": sum(1 for k in keys if per[arm][k]["trims"]),
                                "trim_events": agg(arm, "trims"), "max_prompt_tokens": max(per[arm][k]["max_prompt_tokens"] for k in keys)}
                          for arm in (A, B)}}
    return out, rows


def main():
    os.makedirs(OUT, exist_ok=True)
    LA, CACHE = {}, {}
    for arm in (A, B): LA[arm], CACHE[arm] = server_lines(arm)
    W = windows()
    m, mrows = mrcr(LA); b, brows = bfcl(); l, lrows = loca()
    la_by_test, cache_by_test = {}, {}
    for arm in (A, B):
        la_by_test[arm] = Counter(); cache_by_test[arm] = {}
        for x in LA[arm]:
            t = ts(x.split()[0]); tests = [k[1] for k, (s, e) in W.items() if k[0] == arm and s <= t <= (e or 1e12)]
            la_by_test[arm][tests[0] if tests else "outside"] += 1
        for t, n in CACHE[arm]:
            tests = [k[1] for k, (s, e) in W.items() if k[0] == arm and s <= t <= (e or 1e12)]
            d = cache_by_test[arm].setdefault(tests[0] if tests else "outside", {"hit_lines": 0, "hit_tokens": 0})
            d["hit_lines"] += 1; d["hit_tokens"] += n
    with open(os.path.join(OUT, "loop-abort-lines.txt"), "w") as f:
        for arm in (A, B):
            f.write(f"# {arm}: {len(LA[arm])} loop-abort line(s) in the server log of this arm's panel launch\n")
            f.writelines(f"{arm} {x}\n" for x in LA[arm])
    S_ = {"run": "2026-12-08-v8-panel", "engine": "CuteAFD v8.0.0 (tag commit 1f907a1a9)", "arms": ARMS,
          "direction": "exlr8-k4 - mul1", "bootstrap": {"resamples": S.BOOT_N, "seed": S.BOOT_SEED, "interval": "95% percentile"},
          "mrcr": m, "bfcl": b, "loca": l,
          "engine_loop_aborts_by_test": {arm: dict(v) for arm, v in la_by_test.items()},
          "prefix_cache_hits_by_test": cache_by_test,
          "not_in_this_summary": "the protocol's third arm (ERNIE-5.5-Flash-Preview K4-MC)"}
    json.dump(S_, open(os.path.join(OUT, "SUMMARY.json"), "w"), indent=1); open(os.path.join(OUT, "SUMMARY.json"), "a").write("\n")
    for name, rr in (("mrcr-rows.csv", mrows), ("bfcl-rows.csv", brows), ("loca-rows.csv", lrows)):
        with open(os.path.join(OUT, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
    print(json.dumps({"mrcr": {k: m[k] for k in ("mean", "endings")}, "mrcr_diff": m["exlr8_minus_mul1"]["overall"],
                      "bfcl": {a: b["arms"][a]["passed"] for a in (A, B)}, "bfcl_diff": b["exlr8_minus_mul1"],
                      "loca": {s: {"passed": v["passed"], "diff": v["exlr8_minus_mul1"]} for s, v in l["sizes"].items()},
                      "loop_aborts": S_["engine_loop_aborts_by_test"], "cache": cache_by_test}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
