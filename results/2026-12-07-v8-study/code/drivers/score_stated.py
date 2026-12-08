#!/usr/bin/env python3
"""correct_stated for this study (the local-inference-evals science-question protocol v1, secondary score): the 2026-10-08 audit's stated-final-answer
adjudicator, loaded unchanged from <setup>/eval/export_evals.py, plus hand judgements (HAND) after every reply whose
stated answer disagrees with flexible-extract has been read privately. Writes sq/<arm>/stated.jsonl (pass, doc, stated,
correct_stated, correct_flex) and prints accuracy per pass, the disagreements to read, and the paired difference when both
arms are present.   score_stated.py [arm ...]   (default: mul1 ernie, whichever exist)"""
import gzip, json, os, random, re, sys
RUN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open("<setup>/eval/export_evals.py").read()
G = {"re": re}; exec(src[src.index("NOTLAB = "):src.index("# Replies read by hand")], G)
# Hand reads (2026-12-07): every reply listed as a disagreement was read; the replies stay local. MUL1: 3 read, the
# adjudicator is right on all 3. ERNIE: 38 read, right on 36; one reply names two options and commits to neither (left
# incorrect); one commits to a final option after naming another, which the adjudicator took (corrected below).
# The adjudicator's code is in a local export script and is not published here; per-reply verdicts are in
# analysis/sq-rows.csv.
HAND = {("ernie", 2, 149): True}  # (arm, pass, doc) -> correct, where the adjudicator is wrong
ARMS = [a for a in (sys.argv[1:] or ["mul1", "ernie"]) if os.path.exists(f"{RUN}/sq/{a}/requests.jsonl")]
data = {}
for arm in ARMS:
    out = {}
    for l in open(f"{RUN}/sq/{arm}/requests.jsonl"):
        r = json.loads(l); k = (r["pass"], r["doc"])
        p = f"{RUN}/sq/{arm}/texts/p{k[0]}/doc{k[1]:03d}.json.gz"
        c = (json.load(gzip.open(p))["content"] if os.path.exists(p) else "") or ""
        st = G["final_answer"](c) if c.strip() else None
        ok = HAND.get((arm,) + k, st == r["target"].strip("()"))
        out[k] = {"pass": k[0], "doc": k[1], "stated": st, "correct_stated": ok, "correct_flex": bool(r["correct_flex"]),
                  "flex": r.get("flex_answer"), "target": r["target"], "finish": r["finish_class"]}
    data[arm] = out
    with open(f"{RUN}/sq/{arm}/stated.jsonl", "w") as f:
        for k in sorted(out): f.write(json.dumps({x: out[k][x] for x in ("pass", "doc", "stated", "correct_stated", "correct_flex")}) + "\n")


def paired(A, B, key):
    docs = sorted({d for _, d in A} & {d for _, d in B}); diffs = []
    for d in docs:
        ks = [k for k in A if k[1] == d and k in B]
        diffs.append(sum(B[k][key] for k in ks) / len(ks) - sum(A[k][key] for k in ks) / len(ks))
    rng = random.Random(20261204); n = len(diffs)
    bs = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
    return 100 * sum(diffs) / n, 100 * bs[250], 100 * bs[9749]


for arm in ARMS:
    o = data[arm]; n = len(o)
    for key in ("correct_flex", "correct_stated"):
        ps = " ".join(f"p{p} {100*sum(v[key] for k, v in o.items() if k[0] == p)/sum(1 for k in o if k[0] == p):.1f}%" for p in (1, 2))
        print(f"{arm:6s} {key:15s} {100*sum(v[key] for v in o.values())/n:.1f}%  ({ps})  n={n}")
    dis = [v for v in o.values() if v["correct_stated"] != v["correct_flex"]]
    print(f"{arm:6s} disagreements to read: {len(dis)}  " + " ".join(f"p{v['pass']}d{v['doc']}:{v['stated']}/{v['flex']}>{v['target']}" for v in dis))
if len(ARMS) == 2:
    for key in ("correct_flex", "correct_stated"):
        m, lo, hi = paired(data[ARMS[0]], data[ARMS[1]], key)
        print(f"{ARMS[1]} - {ARMS[0]} {key:15s} {m:+.1f} pp  95% CI [{lo:+.1f}, {hi:+.1f}]")
