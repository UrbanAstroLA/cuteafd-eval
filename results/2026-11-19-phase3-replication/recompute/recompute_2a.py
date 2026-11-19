#!/usr/bin/env python3
"""Independent recompute of decision-closure Stage 2A (Turn Check v2) headline numbers from the raw F32
log-prob dumps and receipts. Own implementation. numpy via the pilot2 venv. python -I.
Writes recompute/dc_2a_recompute.json."""
import gzip, json, math, random, statistics, struct, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

DC = Path("<runs>/2026-11-18-decision-closure/turncheck_v2")
OUT = Path("<runs>/2026-11-19-phase3-replication/recompute/dc_2a_recompute.json")
ARMS = ["anchor-best", "kdaoff-best", "row128-best-partials", "fp8c"]
CODE = {"conv-00", "conv-01", "conv-02"}
B = 10_000


def row(path):
    raw = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    meta = json.loads(raw[8:8 + n])["log_probs"]
    assert meta["dtype"] == "F32"
    lo, hi = meta["data_offsets"]
    return np.frombuffer(raw, dtype="<f4", count=(hi - lo) // 4, offset=8 + n + lo).astype(np.float64)


def kl(lr, lc, tgt=None):
    pr = np.exp(lr)
    m = pr > 0
    k = float(np.sum(pr[m] * (lr[m] - lc[m])))
    o = {"kl": max(k, 0.0), "top1": int(np.argmax(lr)) == int(np.argmax(lc))}
    if tgt is not None:
        o["xnll"] = float(-lc[tgt] + lr[tgt])
    return o


def dumps(d):
    d = Path(d)
    return {int(json.loads(l)["position"]): d / json.loads(l)["file"] for l in (d / "manifest.jsonl").read_text().splitlines()}


def receipts(arm):
    out = {}
    for p in sorted((DC / "receipts" / arm / "r0").glob("*.json.gz")):
        doc = json.load(gzip.open(p, "rt"))
        if doc.get("status") == "ok":
            out[doc["unit_key"]] = doc
    return out


def trim5(xs):
    s = sorted(xs); k = int(math.floor(len(s) * 0.05))
    return statistics.fmean(s[k:len(s) - k] if len(s) - 2 * k >= 1 else s)


def cboot(vals, seed=17):
    n = len(vals)
    if n < 2:
        return [vals[0], vals[0]]
    rng = random.Random(seed)
    dr = sorted(statistics.fmean(vals[rng.randrange(n)] for _ in range(n)) for _ in range(B))
    return [round(dr[int(0.025 * B)], 6), round(dr[int(0.975 * B) - 1], 6)]


def summ(xs):
    return {"n": len(xs), "mean": round(statistics.fmean(xs), 6), "median": round(statistics.median(xs), 7),
            "trim5": round(trim5(xs), 6), "max": round(max(xs), 6), "gt1": sum(x > 1.0 for x in xs)}


def main():
    idx = json.loads((DC / "conversations" / "index.json").read_text())
    convs = {e["id"]: json.loads((DC / "conversations" / e["file"]).read_text()) for e in idx["conversations"]}
    R = {a: receipts(a) for a in ARMS}
    out = {"within": {}, "between": {}}

    # Within-arm Part A: row-0 exact KL over 12 frontiers for each leg pair, plus prefix tokens and top-1.
    pairs = [("cold", "cold_b"), ("cold", "cuts"), ("cuts", "decode64"), ("cold", "decode64")]
    for a in ARMS:
        out["within"][a] = {}
        for la, lb in pairs:
            kls, top1, hasheq, tok_ident = [], 0, 0, []
            for cid in convs:
                for fr in ("mid", "final"):
                    ka, kb = f"{cid}.{fr}.{la}", f"{cid}.{fr}.{lb}"
                    if ka not in R[a] or kb not in R[a]:
                        continue
                    ra, rb = R[a][ka], R[a][kb]
                    n = ra["n_tokens"]
                    da, db = dumps(ra["dump_dir"]), dumps(rb["dump_dir"])
                    m = kl(row(da[n]), row(db[n]))
                    kls.append(m["kl"]); top1 += m["top1"]
                    ha = {int(r["position"]): r["hash"] for r in ra["rows"]}; hb = {int(r["position"]): r["hash"] for r in rb["rows"]}
                    hasheq += ha[n] == hb[n]
                    t = 0
                    for x, y in zip(ra["generated"], rb["generated"]):
                        if x != y: break
                        t += 1
                    tok_ident.append(t)
            out["within"][a][f"{la}_vs_{lb}"] = {"n": len(kls), "row0_kl_mean": round(statistics.fmean(kls), 6), "row0_kl_median": round(statistics.median(kls), 6),
                                                "row0_kl_max": round(max(kls), 6), "top1_eq": top1, "hash_eq": hasheq, "tok_ident_median": statistics.median(tok_ident), "tok_ident_all16": all(t >= 16 for t in tok_ident)}

    # Between-arm: Part A decode64 row 0; Part B 384 positions.
    bp = [("anchor-best", "kdaoff-best"), ("kdaoff-best", "row128-best-partials"), ("anchor-best", "row128-best-partials"), ("anchor-best", "fp8c")]
    for ref, cand in bp:
        pa = []; pa_top1 = 0; pa_tok = []
        for cid in convs:
            for fr in ("mid", "final"):
                k = f"{cid}.{fr}.decode64"
                rr, rc = R[ref][k], R[cand][k]; n = rr["n_tokens"]
                m = kl(row(dumps(rr["dump_dir"])[n]), row(dumps(rc["dump_dir"])[n]))
                pa.append(m["kl"]); pa_top1 += m["top1"]
                t = 0
                for x, y in zip(rr["generated"], rc["generated"]):
                    if x != y: break
                    t += 1
                pa_tok.append(t)
        by_conv = defaultdict(list); sure = []; xn = defaultdict(list); top1 = 0; tot = 0
        band = {"lt25": defaultdict(list), "25_50": defaultdict(list), "gt50": defaultdict(list)}
        for cid, cd in convs.items():
            k = f"{cid}.partb.decode_score"
            rr, rc = R[ref][k], R[cand][k]
            dr, dc = dumps(rr["dump_dir"]), dumps(rc["dump_dir"])
            meta = {int(r["position"]): r for r in rr.get("rows", [])}
            spans = cd["frontiers"]["final"]["reply_spans"]; ids = cd["full_ids"]
            for pos in cd["part_b_decode_score"]["score_positions"]:
                if pos not in dr or pos not in dc: continue
                m = kl(row(dr[pos]), row(dc[pos]), ids[pos])
                by_conv[cid].append(m["kl"]); xn[cid].append(m["xnll"]); top1 += m["top1"]; tot += 1
                ca = sum(max(0, min(pos, e) - s) for s, e in spans if pos > s)
                b = "lt25" if ca < 25000 else ("25_50" if ca < 50000 else "gt50")
                band[b][cid].append(m["kl"])
                top = (meta.get(pos) or {}).get("top") or []
                if top and math.exp(top[0][1]) >= 0.90:
                    sure.append(m["kl"])
        allk = [x for c in sorted(by_conv) for x in by_conv[c]]
        def slope(subset=None):
            cs = sorted(c for c in set(band["lt25"]) & set(band["gt50"]) if band["lt25"][c] and band["gt50"][c] and (subset is None or c in subset))
            lo = [x for c in cs for x in band["lt25"][c]]; hi = [x for c in cs for x in band["gt50"][c]]
            per = [trim5(band["gt50"][c]) - trim5(band["lt25"][c]) for c in cs]
            return {"convs": cs, "trim5_ratio": round(trim5(hi) / trim5(lo), 4), "median_ratio": round(statistics.median(hi) / statistics.median(lo), 4),
                    "trim5_slope": round(statistics.fmean(per), 6), "trim5_slope_ci": cboot(per)}
        xnll_conv = [statistics.fmean(xn[c]) for c in sorted(xn)]
        out["between"][f"{cand} vs {ref}"] = {
            "partA": {"n": len(pa), "top1_eq": pa_top1, "tok_ident_median": statistics.median(pa_tok), "row0_kl_mean": round(statistics.fmean(pa), 6)},
            "partB": {"n": tot, "top1_agreement": round(top1 / tot, 4), **summ(allk), "sure_n": len(sure), "sure": summ(sure) if sure else None,
                      "xnll_cluster_mean": round(statistics.fmean(xnll_conv), 6), "xnll_ci": cboot(xnll_conv),
                      "slope_n4": slope(), "slope_code_n3": slope(CODE)},
        }
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT)
    for a, d in out["within"].items():
        print("WITHIN", a, json.dumps(d))
    for k, d in out["between"].items():
        print("BETWEEN", k, json.dumps(d))


if __name__ == "__main__":
    main()
