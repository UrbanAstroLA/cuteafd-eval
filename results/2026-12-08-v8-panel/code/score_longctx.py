#!/usr/bin/env python3
"""Score the long-context panel and compare two arms (paired bootstrap). Standard library + python3-dateutil (system
package; Oolong DATE answers only). Scores message `content` only, never reasoning.

    python3 -I score_longctx.py --bench mrcr --arm-a <A>/mrcr --arm-b <B>/mrcr [--passes 1 2] [--out scores.json]
    python3 -I score_longctx.py --selftest            # gold-as-reply and edge cases, no arm data needed

Graders (ported verbatim in logic; sources in SETUP-LONGCTX.md section 3):
  mrcr        OpenAI MRCR README grade(): reply must start with random_string_to_prepend (no stripping), else 0; then
              difflib.SequenceMatcher(None, reply minus prefix, answer minus prefix).ratio().
  graphwalks  OpenAI Graphwalks README @be6cc6ec: last line of the reply ("\n" split) must contain "Final Answer:";
              list = first-to-last bracket span on that line, comma split, stripped, empties dropped; set F1;
              unparseable -> 0; both sets empty -> 1.
  oolong      abertsch72/oolong@0bb7eabe src/eval/eval_helpers.py synth_attempt_answer_parse + synth_process_response:
              exact string match, comparison-phrase match, NUMERIC partial credit 0.75**|gold - pred|, DATE via
              dateutil.parser.parse equality.
A request with status != ok or no record counts as missing; the comparison refuses to run with missing rows unless
--allow-missing (then those items are dropped from the paired set and listed). Capped / empty replies are scored as
the grader scores their content (normally 0) and are not missing.
Item score = mean over passes. Paired difference = B - A per question (MRCR, Graphwalks) with 10,000 bootstrap
resamples of questions; Oolong resamples context windows (cluster bootstrap: all selected questions of a drawn window).
RNG random.Random(20261204). Reported: means, difference, percentile 95% interval, share of resamples with B > A.
"""
import argparse, ast, difflib, gzip, json, os, random, re, sys
from collections import Counter, defaultdict
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
BOOT_N, BOOT_SEED = 10000, 20261204


# ------------------------------------------------------------------ graders ----
def grade_mrcr(response, answer, prefix):
    """OpenAI MRCR README grade(), unchanged."""
    if not response.startswith(prefix):
        return 0.0
    response = response.removeprefix(prefix)
    answer = answer.removeprefix(prefix)
    return float(difflib.SequenceMatcher(None, response, answer).ratio())


def gw_get_list(response):
    """OpenAI Graphwalks README get_list() @be6cc6ec."""
    line = response.split("\n")[-1]
    if "Final Answer:" not in line:
        return [], True
    list_part = re.search(r"\[.*\]", line)
    if list_part:
        result_list = list_part.group(0).strip("[]").split(",")
        result_list = [item.strip() for item in result_list if item.strip()]
        return result_list, False
    return [], True


def grade_graphwalks(response, answer_nodes):
    sampled_list, failed = gw_get_list(response)
    sampled, truth = set(sampled_list), set(answer_nodes)
    if failed:
        return 0.0, {"parsed": False}
    if len(truth) == len(sampled) == 0:
        return 1.0, {"parsed": True, "n_sampled": 0}
    ov = len(sampled & truth)
    recall = ov / len(truth) if truth else 0
    precision = ov / len(sampled) if sampled else 0
    f1 = 2 * (recall * precision) / (recall + precision) if recall + precision > 0 else 0
    return float(f1), {"parsed": True, "n_sampled": len(sampled), "recall": recall, "precision": precision}


def oolong_parse(answer):
    """eval_helpers.synth_attempt_answer_parse, unchanged."""
    parse_confidence = "low"
    if ":" not in answer:
        if len(answer) < 20:
            return answer, parse_confidence
        else:
            return answer.split()[-1], parse_confidence
    candidate_answer = answer.split(":")[-1].strip()
    candidate_answer = candidate_answer.replace("*", "")
    candidate_answer = candidate_answer.replace("[", "")
    candidate_answer = candidate_answer.replace("]", "")
    parse_confidence = "med"
    if "User:" in answer or "Answer:" in answer or "Date:" in answer or "Label" in answer:
        parse_confidence = "high"
    if len(candidate_answer) < 20:
        parse_confidence = "vhigh"
    elif "more common" in candidate_answer:
        candidate_answer = "more common"
    elif "less common" in candidate_answer:
        candidate_answer = "less common"
    elif "same frequency" in candidate_answer:
        candidate_answer = "same frequency"
    return candidate_answer, parse_confidence


def oolong_gold(answer):
    # ast.literal_eval parses literals only (no code); the DATE form is not a literal and uses strptime, as upstream.
    return (ast.literal_eval(answer)[0] if "datetime" not in answer
            else datetime.strptime(answer, "[datetime.date(%Y, %m, %d)]"))


def grade_oolong(output, answer, answer_type):
    """eval_helpers.synth_process_response scoring, unchanged except `import dateutil.parser` is explicit (upstream's
    bare `import dateutil` only exposes .parser on python-dateutil >= 2.9, which its unpinned requirements install)."""
    score = 0
    gold = oolong_gold(answer)
    trimmed_output, parse_confidence = oolong_parse(output)
    if str(trimmed_output) == str(gold):
        score = 1
    elif str(trimmed_output) in ["more common", "less common", "same frequency"]:
        if str(trimmed_output) in str(gold):
            score = 1
    elif answer_type == "ANSWER_TYPE.NUMERIC":
        try:
            trimmed_output = int(trimmed_output)
            gold = int(gold)
            score = 0.75 ** (abs(gold - trimmed_output))
        except Exception:
            parse_confidence = "low"
    elif answer_type == "ANSWER_TYPE.DATE":
        try:
            import dateutil.parser
            trimmed_output = dateutil.parser.parse(trimmed_output)
            score = trimmed_output == gold
        except Exception:
            parse_confidence = "low"
    return float(score), {"attempted_parse": str(trimmed_output), "parse_confidence": parse_confidence}


def grade(bench, item, content):
    if bench == "mrcr":
        s = grade_mrcr(content, item["answer"], item["random_string_to_prepend"])
        return s, {"prefix_ok": content.startswith(item["random_string_to_prepend"]),
                   "prefix_ok_lstrip": content.lstrip().startswith(item["random_string_to_prepend"])}
    if bench == "graphwalks":
        s, d = grade_graphwalks(content, item["answer_nodes"])
        d["f1_if_rstripped"] = grade_graphwalks(content.rstrip(), item["answer_nodes"])[0]   # diagnostic only
        return s, d
    return grade_oolong(content, item["answer"], item["answer_type"])


# ------------------------------------------------------------------ arms ----
def load_items(bench):
    meta = json.load(open(os.path.join(HERE, "items", f"{bench}.json")))
    return meta, {it["id"]: it for it in meta["items"]}


def safe(item_id):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", item_id)


def load_arm(bench, d, items, passes):
    recs = {}
    for line in open(os.path.join(d, "requests.jsonl")):
        r = json.loads(line)
        if r["bench"] == bench and r["pass"] in passes and r["status"] == "ok":
            recs[(r["pass"], r["item"])] = r                           # last ok record wins (resume semantics)
    rows, missing = {}, []
    for iid, it in items.items():
        for p in passes:
            r = recs.get((p, iid))
            if r is None:
                missing.append((p, iid)); continue
            t = json.load(gzip.open(os.path.join(d, "texts", f"p{p}", f"{safe(iid)}.json.gz"), "rt"))
            assert t["item"] == iid and t["seed"] == r["seed"] == 1233 + p
            s, det = grade(bench, it, t["content"])
            rows[(p, iid)] = {"score": s, "detail": det, "finish_class": r["finish_class"], "outcome": r["outcome"],
                              "completion_tokens": r["completion_tokens"], "prompt_tokens_delta": r["prompt_tokens_delta"],
                              "cached_tokens": r.get("cached_tokens"), "seed": r["seed"]}
    return rows, missing


def describe(rows):
    ct = sorted(v["completion_tokens"] or 0 for v in rows.values())
    n = len(ct)
    return {"n": n, "finish_class": dict(Counter(v["finish_class"] for v in rows.values())),
            "outcome": dict(Counter(v["outcome"] for v in rows.values())),
            "completion_tokens_p50_p90_max": [ct[n // 2], ct[int(n * 0.9)], ct[-1]] if n else None,
            "prompt_tokens_delta": dict(Counter(v["prompt_tokens_delta"] for v in rows.values())),
            "requests_with_cached_tokens": sum(1 for v in rows.values() if v["cached_tokens"])}


def bootstrap(diffs_by_unit, rng):
    """diffs_by_unit: list of lists (cluster -> per-question diffs). Returns mean diff over questions + interval."""
    units = diffs_by_unit
    flat = [x for u in units for x in u]
    obs = sum(flat) / len(flat)
    stats = []
    for _ in range(BOOT_N):
        tot = cnt = 0
        for _ in range(len(units)):
            u = units[rng.randrange(len(units))]
            tot += sum(u); cnt += len(u)
        stats.append(tot / cnt)
    stats.sort()
    return {"diff": obs, "ci95": [stats[int(0.025 * BOOT_N)], stats[int(0.975 * BOOT_N) - 1]],
            "share_b_gt_a": sum(s > 0 for s in stats) / BOOT_N, "units": len(units), "questions": len(flat)}


def compare(bench, a_dir, b_dir, passes, allow_missing):
    meta, items = load_items(bench)
    ra, ma = load_arm(bench, a_dir, items, passes)
    rb, mb = load_arm(bench, b_dir, items, passes)
    drop = sorted({iid for _, iid in ma + mb})
    if drop and not allow_missing:
        sys.exit(f"missing ok rows: A {len(ma)}, B {len(mb)} (e.g. {(ma + mb)[:5]}); rerun the driver or pass --allow-missing")
    keep = [iid for iid in items if iid not in drop]
    per_item = {}
    for iid in keep:
        sa = sum(ra[(p, iid)]["score"] for p in passes) / len(passes)
        sb = sum(rb[(p, iid)]["score"] for p in passes) / len(passes)
        it = items[iid]
        per_item[iid] = {"a": sa, "b": sb, "diff": sb - sa,
                         "a_passes": [ra[(p, iid)]["score"] for p in passes], "b_passes": [rb[(p, iid)]["score"] for p in passes],
                         "stratum": it.get("bin") or it.get("problem_type") or it.get("task_group"),
                         "window": it.get("context_window_id")}
    rng = random.Random(BOOT_SEED)

    def units(ids):
        if bench == "oolong":
            g = defaultdict(list)
            for i in ids:
                g[per_item[i]["window"]].append(per_item[i]["diff"])
            return [g[w] for w in sorted(g)]
        return [[per_item[i]["diff"]] for i in ids]

    def summary(ids):
        return {"n": len(ids), "mean_a": sum(per_item[i]["a"] for i in ids) / len(ids),
                "mean_b": sum(per_item[i]["b"] for i in ids) / len(ids), **bootstrap(units(ids), rng)}

    out = {"bench": bench, "arm_a": a_dir, "arm_b": b_dir, "passes": passes, "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED,
           "unit": "context window (cluster)" if bench == "oolong" else "question"},
           "dropped_missing": drop, "overall": summary(keep), "strata": {}}
    for s in sorted({v["stratum"] for v in per_item.values()}):
        out["strata"][s] = summary([i for i in keep if per_item[i]["stratum"] == s])
    out["descriptive"] = {"a": describe(ra), "b": describe(rb)}
    out["per_item"] = per_item
    out["per_request"] = {"a": {f"p{p}:{i}": v for (p, i), v in ra.items()}, "b": {f"p{p}:{i}": v for (p, i), v in rb.items()}}
    return out


# ------------------------------------------------------------------ selftest ----
def gold_reply(bench, it):
    if bench == "mrcr":
        return it["answer"]
    if bench == "graphwalks":
        return "Reasoning about the graph...\nFinal Answer: [" + ", ".join(it["answer_nodes"]) + "]"
    g = oolong_gold(it["answer"])
    if isinstance(g, datetime):
        return "Answer: " + g.strftime("%B %d, %Y").replace(" 0", " ")
    lead = {"ANSWER_TYPE.LABEL": "Label", "ANSWER_TYPE.USER": "User"}.get(it["answer_type"], "Answer")
    return f"{lead}: {g}"


def selftest():
    ok = True
    for bench in ("mrcr", "graphwalks", "oolong"):
        meta, items = load_items(bench)
        scores = [grade(bench, it, gold_reply(bench, it))[0] for it in items.values()]
        bad = [i for i, s in zip(items, scores) if s != 1.0]
        print(f"{bench}: gold-as-reply on {len(items)} frozen items -> min {min(scores)}, mean {sum(scores)/len(scores)}; not 1.0: {bad}")
        ok &= not bad
    # edge cases: expected values follow the reference code, quirks included
    _, mi = load_items("mrcr"); it = next(iter(mi.values())); pre = it["random_string_to_prepend"]
    _, gi = load_items("graphwalks"); g = next(iter(gi.values())); nodes = g["answer_nodes"]
    cases = [
        ("mrcr: missing prefix -> 0", grade_mrcr(it["answer"][len(pre):], it["answer"], pre), 0.0),
        ("mrcr: leading space before prefix -> 0 (reference does not strip)", grade_mrcr(" " + it["answer"], it["answer"], pre), 0.0),
        ("mrcr: prefix only -> ratio 0", grade_mrcr(pre, it["answer"], pre), 0.0),
        ("mrcr: half the answer -> ratio 2/3", round(grade_mrcr(it["answer"][:len(pre) + (len(it['answer']) - len(pre)) // 2], it["answer"], pre), 2), 0.67),
        ("graphwalks: trailing newline -> unparseable 0 (reference)", grade_graphwalks("Final Answer: [" + ", ".join(nodes) + "]\n", nodes)[0], 0.0),
        ("graphwalks: no 'Final Answer:' -> 0", grade_graphwalks("[" + ", ".join(nodes) + "]", nodes)[0], 0.0),
        ("graphwalks: empty vs empty -> 1", grade_graphwalks("Final Answer: []", [])[0], 1.0),
        ("graphwalks: empty vs non-empty -> 0", grade_graphwalks("Final Answer: []", ["a"])[0], 0.0),
        ("graphwalks: half the nodes -> F1 2/3", round(grade_graphwalks("Final Answer: [a, b]", ["a", "b", "c", "d"])[0], 4), 0.6667),
        ("graphwalks: duplicates collapse to a set", grade_graphwalks("Final Answer: [a, a, b]", ["a", "b"])[0], 1.0),
        ("oolong numeric off by 2 -> 0.75^2", grade_oolong("Answer: 1474", "[1476]", "ANSWER_TYPE.NUMERIC")[0], 0.5625),
        ("oolong numeric bolded -> parsed", grade_oolong("Answer: **1476**", "[1476]", "ANSWER_TYPE.NUMERIC")[0], 1.0),
        ("oolong numeric with trailing period -> 0 (reference)", grade_oolong("Answer: 1476.", "[1476]", "ANSWER_TYPE.NUMERIC")[0], 0.0),
        ("oolong label after reasoning", grade_oolong("Counting...\n\nLabel: informal", "['informal']", "ANSWER_TYPE.LABEL")[0], 1.0),
        ("oolong comparison long form", grade_oolong("Answer: informal is more common than formal", "['more common than']", "ANSWER_TYPE.COMPARISON")[0], 1.0),
        ("oolong comparison wrong", grade_oolong("Answer: informal is less common than formal", "['more common than']", "ANSWER_TYPE.COMPARISON")[0], 0.0),
        ("oolong user id", grade_oolong("User: 65954", "[65954]", "ANSWER_TYPE.USER")[0], 1.0),
        ("oolong date ISO", grade_oolong("Answer: 2023-01-13", "[datetime.date(2023, 1, 13)]", "ANSWER_TYPE.DATE")[0], 1.0),
        ("oolong date wrong", grade_oolong("Answer: 2023-01-14", "[datetime.date(2023, 1, 13)]", "ANSWER_TYPE.DATE")[0], 0.0),
        ("oolong empty reply -> 0", grade_oolong("", "[5]", "ANSWER_TYPE.NUMERIC")[0], 0.0),
    ]
    for name, got, want in cases:
        flag = "ok " if got == want else "BAD"
        ok &= got == want
        print(f"  {flag} {name}: {got}")
    # bootstrap sanity: identical arms -> 0 [0, 0]; constant shift -> exact shift
    rng = random.Random(BOOT_SEED)
    b0 = bootstrap([[0.0]] * 50, rng); b1 = bootstrap([[0.1, 0.1], [0.1]] * 10, rng)
    print(f"  bootstrap identical arms: {b0['diff']} {b0['ci95']}; constant +0.1 clustered: {round(b1['diff'], 12)} {[round(x, 12) for x in b1['ci95']]}")
    ok &= b0["ci95"] == [0.0, 0.0] and abs(b1["ci95"][0] - 0.1) < 1e-12
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["mrcr", "graphwalks", "oolong"])
    ap.add_argument("--arm-a"); ap.add_argument("--arm-b")
    ap.add_argument("--passes", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    res = compare(a.bench, a.arm_a, a.arm_b, a.passes, a.allow_missing)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    o = res["overall"]
    print(f"{a.bench}: n={o['n']} A={o['mean_a']:.4f} B={o['mean_b']:.4f} B-A={o['diff']:+.4f} "
          f"95% [{o['ci95'][0]:+.4f}, {o['ci95'][1]:+.4f}] P(B>A)={o['share_b_gt_a']:.3f} ({res['bootstrap']['unit']})")
    for s, v in res["strata"].items():
        print(f"  {s}: n={v['n']} A={v['mean_a']:.4f} B={v['mean_b']:.4f} B-A={v['diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    for arm in ("a", "b"):
        print(f"  {arm}: {json.dumps(res['descriptive'][arm])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
