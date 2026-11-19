"""Offline E4M3 conversion error of the HQA checkpoint's BF16 attention projections under three scale rules.

Usage: python scale_rule_check.py <HQA snapshot dir> <output.json>

Reads every BF16 tensor in the checkpoint's hqa-attention shards (46 self_attn.o_proj, 12 self_attn.q_b_proj),
splits it into 128x128 blocks, and converts each block to E4M3 (round to nearest even, saturating at 448, subnormals
down to 2^-9) with three scale rules, as the engine documents them:
  amax  scale = max|block| / 448
  pow2  scale = the smallest power of two >= max|block| / 448
  best  per block, whichever of amax and pow2 leaves the smaller squared error
For each tensor it records the relative RMS error ||W - Q(W)|| / ||W|| and the fraction of entries reproduced exactly.
This is an independent implementation, not the engine's kernel; it reads the stored BF16 values only.
"""
import json, struct, sys
import numpy as np

snap, out_path = sys.argv[1], sys.argv[2]
SHARDS = ("hqa-attention-00001-of-00002.safetensors", "hqa-attention-00002-of-00002.safetensors")


def header(f):
    with open(f, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        return json.loads(h.read(n)), 8 + n


def tensors():
    for f in SHARDS:
        hd, off = header(f"{snap}/{f}")
        for name, m in sorted(hd.items()):
            if name == "__metadata__": continue
            assert m["dtype"] == "BF16", name
            a, b = m["data_offsets"]
            raw = np.memmap(f"{snap}/{f}", dtype=np.uint16, mode="r", offset=off + a, shape=((b - a) // 2,))
            yield name, (raw.astype(np.uint32) << 16).view(np.float32).reshape(m["shape"])


def e4m3(y):
    ay = np.abs(y)
    e = np.maximum(np.floor(np.log2(np.where(ay > 0, ay, 1.0))), -6.0)
    step = np.exp2(e - 3)
    return np.clip(np.rint(y / step) * step, -448, 448)


def check(w):
    n, k = w.shape
    b = w.reshape(n // 128, 128, k // 128, 128).transpose(0, 2, 1, 3).reshape(-1, 128 * 128).astype(np.float64)
    amax = np.abs(b).max(1, keepdims=True); amax[amax == 0] = 1
    res = {}
    for rule, s in (("amax", amax / 448), ("pow2", np.exp2(np.ceil(np.log2(amax / 448))))):
        res[rule] = e4m3(b / s) * s
    se = {r: ((q - b) ** 2).sum(1) for r, q in res.items()}
    res["best"] = np.where((se["pow2"] < se["amax"])[:, None], res["pow2"], res["amax"])
    norm = (b ** 2).sum()
    out = {r: {"rel_rms": float(np.sqrt(((q - b) ** 2).sum() / norm)), "exact_fraction": float((q == b).mean())}
           for r, q in res.items()}
    out["best"]["pow2_block_fraction"] = float((se["pow2"] < se["amax"]).mean())
    return out


rows = []
for name, w in tensors():
    layer = int(name.split(".layers.")[1].split(".")[0])
    rows.append({"tensor": name, "layer": layer, "shape": list(w.shape), **check(w)})
    print(name, {r: round(rows[-1][r]["rel_rms"], 6) for r in ("amax", "pow2", "best")}, flush=True)
json.dump({"snapshot": snap.rstrip("/").split("/")[-1], "rules": ["amax", "pow2", "best"], "block": [128, 128],
           "tensors": rows}, open(out_path, "w"), indent=1)
