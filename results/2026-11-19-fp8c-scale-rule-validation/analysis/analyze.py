"""Frozen analysis for 2026-11-19-fp8c-scale-rule-validation (see PROTOCOL.md).
Reuses the 11-15 scorers: score_pb.paired with a window-cluster SplitMix64 bootstrap
(5,000 draws, seed 20260829); the primary family (m = 2) is read on 98.75/1.25 bounds."""
import json, sys, os
K = "<run>/stage0/scorers"
sys.path.insert(0, K)
import score_pb as P  # noqa: E402

R = "<runs>/2026-11-19-fp8c-scale-rule-validation"
O = f"{R}/bf16ref/scores"
FC = "<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores"
PREV = "<runs>/2026-11-10-context-probe/bf16ref/scores"
ARMS = ("w-pow2", "w-best")


def rows(path):
    return P.load_rows(path)


def kl(res):
    g = res["gen"]["overall"]
    return {"B_minus_A": g["kl"]["B_minus_A"], "interval": g["kl"]["ci95"], "A": g["kl"]["A"], "B": g["kl"]["B"],
            "top1_B_minus_A": g["top1"]["B_minus_A"], "argmax_agreement_gen": res["engine_argmax_agreement_gen"]}


def pair(a, b, lo=0.025, hi=0.975):
    spec = P.C.BootSpec(5000, 20260829, "splitmix", lo, hi)
    return kl(P.paired(rows(a), rows(b), spec))


def read(iv):
    lo, hi = iv
    return "lower KL detected" if hi < 0 else "higher KL detected" if lo > 0 else "not detected"


def main():
    out = {"protocol": "PROTOCOL.md", "bootstrap": {"draws": 5000, "seed": 20260829, "rng": "splitmix",
                                                   "primary_bounds": [0.0125, 0.9875], "secondary_bounds": [0.025, 0.975]}}
    fp8c = f"{FC}/pb/pb-fp8c-r0.rows.npz"
    w = {a: f"{O}/pb/pb-{a}-r0.rows.npz" for a in ("w-amax",) + ARMS}
    g0 = pair(fp8c, w["w-amax"])
    exact = g0["B_minus_A"] == 0.0 and g0["interval"] == [0.0, 0.0] and g0["top1_B_minus_A"] == 0.0 \
        and g0["argmax_agreement_gen"] == 1.0
    out["gate0"] = {"contrast": "w-amax - published fp8c r0 (P-B)", **g0, "exact": exact}
    g1 = pair(w["w-amax"], w["w-pow2"])
    out["gate1"] = {"contrast": "w-pow2 - w-amax (P-B)", **g1,
                    "rule_took_effect": not (g1["B_minus_A"] == 0.0 and g1["argmax_agreement_gen"] == 1.0)}
    if not out["gate1"]["rule_took_effect"]:
        out["stop"] = "gate 1 failed: FP8_SCALES had no effect under fp8-compact in the patched build"
    base_name, base = ("published fp8c r0", fp8c) if exact else ("w-amax r0", w["w-amax"])
    out["baseline"] = base_name
    out["primary"] = {}
    for a in ARMS:
        r = pair(base, w[a], 0.0125, 0.9875)
        out["primary"][f"{a} - baseline"] = {**r, "read": read(r["interval"])}
    out["secondary"] = {}
    for a in ("w-amax",) + ARMS:
        r = pair(f"{PREV}/pb/pb-hqa-r0.rows.npz", w[a])
        out["secondary"][f"{a} - hqa (P-B)"] = {**r, "read": read(r["interval"])}
    r = pair(w["w-pow2"], w["w-best"])
    out["secondary"]["w-best - w-pow2 (P-B)"] = {**r, "read": read(r["interval"])}
    for a in ARMS:
        p = f"{O}/pa/pa-pair-fp8c-vs-{a}.json"
        if os.path.exists(p):
            d = json.load(open(p))
            out["secondary"][f"{a} - fp8c (P-A, scorer output)"] = d.get("overall", d).get("kl", d.get("overall"))
    json.dump(out, open(f"{R}/analysis/SUMMARY.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("gate0", "gate1", "baseline", "primary")}, indent=1))


if __name__ == "__main__":
    main()
