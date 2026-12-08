#!/usr/bin/env python3
"""Index-level identity checks (CPU, metadata only), written 2026-11-20 at publication from the same files Stage 0 read.

1. K4-MC's k6-compact view index against K4-Core-K6's index: sha256 of both files, tensor counts, shard maps.
2. HQA's compact-attention view index against K4-Core-K6's index: every tensor resolved to the content blob (LFS sha256)
   its shard file points at, in each snapshot.
3. The HQA overlay used on v6: which keys differ between the published quantize_config.json / config.json and the overlay's.
Usage: index_check.py <hub-root> <out.json>
"""
import hashlib, json, os, sys
from pathlib import Path

HUB = Path(sys.argv[1])
K6 = HUB / "models--wrldsuksgo2mars--GLM-5.3-Flash-EXL3-K4-Core-K6/snapshots/5d3fffe1df9c4a109bbbdafb60dc19df9fac019d"
HQA = HUB / "models--wrldsuksgo2mars--GLM-5.3-Flash-EXL3-K4-Core-K6-HQA/snapshots/e0ecc3d55d117e656a03d5790521cad0c4fcb624"
HERE = Path(__file__).resolve().parents[1]
MC = HERE / "k4mc-metadata/model.k6.safetensors.index.json"
OVL = HERE / "hqa-noview"


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def blobs(snap, index):
    wm = json.loads((snap / index).read_text())["weight_map"]
    shard_blob = {s: os.path.basename(os.readlink(snap / s)) for s in set(wm.values())}
    return {t: shard_blob[s] for t, s in wm.items()}, wm


def diff_keys(a, b, path=""):
    out = []
    for k in sorted(set(a) | set(b)):
        p = f"{path}/{k}"
        if k not in b: out.append({"key": p, "change": "removed"})
        elif k not in a: out.append({"key": p, "change": "added"})
        elif isinstance(a[k], dict) and isinstance(b[k], dict): out += diff_keys(a[k], b[k], p)
        elif a[k] != b[k]: out.append({"key": p, "change": "value differs"})
    return out


k6_idx, mc_idx = json.loads((K6 / "model.safetensors.index.json").read_text()), json.loads(MC.read_text())
k6_blobs, k6_wm = blobs(K6, "model.safetensors.index.json")
hqa_blobs, hqa_wm = blobs(HQA, "model.compact-attention.safetensors.index.json")
same = sum(1 for t in k6_blobs if hqa_blobs.get(t) == k6_blobs[t])
out = {
    "about": "Index-level identity checks, metadata only; no shard bytes hashed here (the content blob name is the LFS sha256).",
    "k4mc_k6_vs_k4corek6": {
        "k4mc_revision": "558931fe", "k4corek6_revision": "5d3fffe1",
        "sha256_k4mc_model_k6_index": sha(MC), "sha256_k4corek6_model_index": sha(K6 / "model.safetensors.index.json"),
        "index_files_identical": sha(MC) == sha(K6 / "model.safetensors.index.json"),
        "tensors_k4mc": len(mc_idx["weight_map"]), "tensors_k4corek6": len(k6_idx["weight_map"]),
        "same_shard_map": mc_idx["weight_map"] == k6_idx["weight_map"]},
    "hqa_compact_view_vs_k4corek6": {
        "hqa_revision": "e0ecc3d5", "k4corek6_revision": "5d3fffe1",
        "tensors_hqa_compact_view": len(hqa_wm), "tensors_k4corek6": len(k6_wm),
        "same_tensor_names": set(hqa_wm) == set(k6_wm),
        "tensors_on_the_same_blob": same,
        "distinct_blobs_k4corek6": len(set(k6_blobs.values())), "distinct_blobs_hqa_compact_view": len(set(hqa_blobs.values()))},
    "hqa_overlay_metadata_diff": {
        "quantize_config.json": diff_keys(json.loads((HQA / "quantize_config.json").read_text()),
                                          json.loads((OVL / "quantize_config.json").read_text())),
        "config.json": diff_keys(json.loads((HQA / "config.json").read_text()), json.loads((OVL / "config.json").read_text()))},
}
Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
