#!/usr/bin/env python3
"""Build and verify the surgical graft checkpoint:
  derived/GLM-5.3-Flash-EXL3-K3.25-Core-K6-HQA

Combines:
  - Routed EXL3 K3/K4 experts (layers 3..45) from wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-Core-FP8
  - Native K6 core, head, dense/shared MLPs, and HQA / compact-attention views from
    wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-Core-K6-HQA

Writes atomically/idempotently under <hf-hub>/models--derived--GLM-5.3-Flash-EXL3-K3.25-Core-K6-HQA/
with zero modifications to either donor snapshot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True

K325_REV = "d31ebc921f1f098b4a56d37aaccb3cdef4096184"
HQA_REV = "e0ecc3d55d117e656a03d5790521cad0c4fcb624"
K325_SNAP = Path(f"<hf-hub>/models--wrldsuksgo2mars--GLM-5.3-Flash-EXL3-K3.25-Core-FP8/snapshots/{K325_REV}")
HQA_SNAP = Path(f"<hf-hub>/models--wrldsuksgo2mars--GLM-5.3-Flash-EXL3-K4-Core-K6-HQA/snapshots/{HQA_REV}")
OUT_REPO = Path("<hf-hub>/models--derived--GLM-5.3-Flash-EXL3-K3.25-Core-K6-HQA")
REV = hashlib.sha1(
    f"GLM-5.3-Flash-EXL3-K3.25-Core-K6-HQA:{K325_REV}+{HQA_REV}:v1".encode()
).hexdigest()
DEFAULT_MANIFEST = Path("<runs>/2026-11-15-fp8-core-contrasts/prep/k325_hqa_manifest.json")

CHUNK = 16 * 1024 * 1024
LAYER_RE = re.compile(r"\.layers\.(\d+)\.")

SKIP_HQA_FILES = {
    "config.json",
    "config.compact-attention.json",
    "quantize_config.json",
    "quantize_config.compact-attention.json",
    "quantization_config.json",
    "quantization_config.compact-attention.json",
    "hf_quant_config.json",
    "model.safetensors.index.json",
    "model.compact-attention.safetensors.index.json",
    "README.md",
}
DROP_QUANT_KEYS = (
    "mtp_bits",
    "expert_bits",
    "expert_bits_by_layer",
    "retained_native_tensors",
    "fused_expert_layout",
    "native_quantization_config",
)


def read_st_header(path: Path) -> tuple[int, dict, dict]:
    with open(path, "rb") as f:
        (hdr_len,) = struct.unpack("<Q", f.read(8))
        raw_hdr = f.read(hdr_len)
    header = json.loads(raw_hdr)
    meta = header.pop("__metadata__", {}) or {}
    return 8 + hdr_len, meta, header


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(CHUNK)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def hardlink_real(src: Path, dst: Path) -> None:
    real = Path(os.path.realpath(src))
    if dst.exists():
        if os.stat(dst).st_ino == os.stat(real).st_ino and os.stat(dst).st_dev == os.stat(real).st_dev:
            return
        dst.unlink()
    os.link(real, dst)


def pack_safetensors_subset(
    out_path: Path,
    entries: list[tuple[str, Path, int, dict]],
    metadata: dict[str, str] | None = None,
) -> dict:
    """Stream selected tensors from donor shards into a new safetensors file with read-back SHA-256 check."""
    entries_sorted = sorted(entries, key=lambda x: x[0])
    new_hdr: dict[str, object] = {}
    if metadata:
        new_hdr["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    total_payload = 0
    for tname, _shard, _data_start, info in entries_sorted:
        lo, hi = info["data_offsets"]
        nbytes = hi - lo
        new_hdr[tname] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
        total_payload += nbytes

    hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    pad = -(8 + len(hdr_bytes)) % 8
    hdr_bytes += b" " * pad
    prefix = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    h_write = hashlib.sha256()
    h_write.update(prefix)

    # Group reads per source shard handle for clean sequential-ish access while writing sequentially
    open_files: dict[Path, object] = {}
    try:
        with open(tmp, "wb") as fout:
            fout.write(prefix)
            for _tname, shard_path, data_start, info in entries_sorted:
                real = Path(os.path.realpath(shard_path))
                fin = open_files.get(real)
                if fin is None:
                    fin = open(real, "rb")
                    open_files[real] = fin
                lo, hi = info["data_offsets"]
                rem = hi - lo
                fin.seek(data_start + lo)
                while rem > 0:
                    buf = fin.read(min(CHUNK, rem))
                    if not buf:
                        raise RuntimeError(f"Unexpected EOF reading {real}")
                    fout.write(buf)
                    h_write.update(buf)
                    rem -= len(buf)
            fout.flush()
            os.fsync(fout.fileno())
    finally:
        for fin in open_files.values():
            fin.close()

    expected_sha = h_write.hexdigest()
    actual_sha = sha256_file(tmp)
    if actual_sha != expected_sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Read-back SHA-256 mismatch on {out_path.name}: {actual_sha} != {expected_sha}")
    os.replace(tmp, out_path)
    return {
        "file": out_path.name,
        "tensors": len(entries_sorted),
        "bytes": out_path.stat().st_size,
        "payload_bytes": total_payload,
        "sha256": actual_sha,
    }


def write_json_compact(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"))
    os.replace(tmp, path)


def write_json_pretty(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def build_quantize_config(hqa_qcfg: dict, k325_qcfg: dict, derived_note: str) -> dict:
    q = {k: v for k, v in hqa_qcfg.items() if k not in DROP_QUANT_KEYS}
    q["bits"] = 3
    q["core_bits"] = 6.0
    q["head_bits"] = 6.0
    q["lm_head"] = True
    q["codebook"] = "mcg"
    q["out_scales"] = "auto"
    q["group_size"] = -1
    q["desc_act"] = False
    q["sym"] = True
    q["method"] = "exl3"
    q["format"] = "exl3"
    q["checkpoint_format"] = "exl3"
    q["quant_method"] = "exl3"

    hqa_ts = hqa_qcfg["tensor_storage"]
    k325_ts = k325_qcfg["tensor_storage"]

    merged_ts = {}
    for stem, val in hqa_ts.items():
        if ".mlp.experts." not in stem:
            merged_ts[stem] = val
    routed_count = 0
    for stem, val in k325_ts.items():
        if ".mlp.experts." in stem:
            merged_ts[stem] = val
            routed_count += 1
    assert routed_count == 43 * 288 * 3, f"Expected 37152 routed expert stems, got {routed_count}"

    for stem, val in merged_ts.items():
        if ".mlp.experts." in stem:
            continue
        if stem == "lm_head" or stem.endswith(".lm_head"):
            assert val["bits_per_weight"] == 6, f"Expected lm_head K6, got {val}"
            continue
        if stem.startswith("mtp.") or ".mtp." in stem:
            continue
        m = LAYER_RE.search(stem)
        if m and int(m.group(1)) >= 45:
            continue
        assert val["bits_per_weight"] == 6, f"Expected backbone non-routed {stem} to be K6, got {val}"

    q["tensor_storage"] = dict(sorted(merged_ts.items()))
    meta = dict(q.get("meta") or {})
    meta["derived"] = derived_note
    q["meta"] = meta
    return q


def verify_snapshot(snap: Path) -> dict:
    for forbidden in ("quantization_config.json", "quantization_config.compact-attention.json", "hf_quant_config.json"):
        assert not (snap / forbidden).exists(), f"Forbidden metadata file exists: {forbidden}"

    results = {}
    shard_headers: dict[str, dict] = {}
    for view_name, cfg_name, idx_name, qcfg_name in [
        ("hqa", "config.json", "model.safetensors.index.json", "quantize_config.json"),
        ("compact", "config.compact-attention.json", "model.compact-attention.safetensors.index.json", "quantize_config.compact-attention.json"),
    ]:
        cfg = json.loads((snap / cfg_name).read_text())
        idx = json.loads((snap / idx_name).read_text())
        qcfg = json.loads((snap / qcfg_name).read_text())
        qc = cfg["quantization_config"]
        assert qc["bits"] == 3 and isinstance(qc["bits"], int)
        assert qc["core_bits"] == 6.0 and qc["head_bits"] == 6.0
        for k, v in qc.items():
            if k == "per_module_metadata":
                assert v == f"{qcfg_name}:tensor_storage"
            else:
                assert qcfg.get(k) == v, f"{view_name}: config vs {qcfg_name} mismatch on {k}"
        for k in DROP_QUANT_KEYS:
            assert k not in qcfg and k not in qc, f"{view_name}: unexpected key {k}"

        wm = idx["weight_map"]
        # Verify every indexed tensor exists in its shard header and EXL3 stems match tensor_storage
        torch_to_st = {
            "int16": "I16", "torch.int16": "I16",
            "int32": "I32", "torch.int32": "I32",
            "uint32": "U32", "torch.uint32": "U32",
            "int64": "I64", "torch.int64": "I64",
            "float16": "F16", "torch.float16": "F16",
            "bfloat16": "BF16", "torch.bfloat16": "BF16",
            "float32": "F32", "torch.float32": "F32",
        }
        ts = qcfg["tensor_storage"]
        derived_tensors: dict[str, dict[str, tuple[str, list[int], int]]] = {}
        indexed_bytes = 0
        for tname, shard in wm.items():
            if shard not in shard_headers:
                _, _, hdr = read_st_header(snap / shard)
                shard_headers[shard] = hdr
            hdr = shard_headers[shard]
            assert tname in hdr, f"{view_name}: {tname} missing from {shard} header"
            info = hdr[tname]
            lo, hi = info["data_offsets"]
            indexed_bytes += hi - lo
            if "." in tname:
                stem, suffix = tname.rsplit(".", 1)
                if suffix in ("trellis", "suh", "svh", "mcg"):
                    derived_tensors.setdefault(stem, {})[suffix] = (info["dtype"], info["shape"], hi - lo)

        assert set(derived_tensors) == set(ts), (
            f"{view_name}: derived EXL3 stems ({len(derived_tensors)}) != tensor_storage ({len(ts)})"
        )
        for stem, tmap in derived_tensors.items():
            assert set(tmap) == {"trellis", "suh", "svh", "mcg"}, f"{view_name}: incomplete EXL3 {stem}: {set(tmap)}"
            t_dtype, t_shape, t_nbytes = tmap["trellis"]
            suh_dtype, suh_shape, _ = tmap["suh"]
            svh_dtype, svh_shape, _ = tmap["svh"]
            mcg_dtype, mcg_shape, _ = tmap["mcg"]
            assert t_dtype == "I16" and len(t_shape) == 3 and t_shape[2] % 16 == 0, f"{view_name}: bad trellis {stem}: {t_dtype} {t_shape}"
            bits = t_shape[2] // 16
            assert suh_dtype == "F16" and len(suh_shape) == 1 and svh_dtype == "F16" and len(svh_shape) == 1
            in_f, out_f = suh_shape[0], svh_shape[0]
            assert in_f % 16 == 0 and out_f % 16 == 0
            assert t_shape == [in_f // 16, out_f // 16, 16 * bits], f"{view_name}: trellis shape mismatch {stem}: {t_shape} vs [{in_f//16}, {out_f//16}, {16*bits}]"
            assert t_nbytes == in_f * out_f * bits // 8, f"{view_name}: trellis nbytes mismatch {stem}"
            assert mcg_dtype in ("I32", "U32") and (mcg_shape == [] or mcg_shape == [1]), f"{view_name}: bad mcg {stem}: {mcg_dtype} {mcg_shape}"

            entry = ts[stem]
            assert entry["bits_per_weight"] == bits, f"{view_name}: bits mismatch {stem}"
            assert entry.get("quant_format") == "exl3", f"{view_name}: quant_format mismatch {stem}"
            if "in_features" in entry:
                assert entry["in_features"] == in_f, f"{view_name}: in_features mismatch {stem}"
            if "out_features" in entry:
                assert entry["out_features"] == out_f, f"{view_name}: out_features mismatch {stem}"
            stored = entry.get("stored_tensors") or entry.get("tensors")
            assert isinstance(stored, dict) and len(stored) == 4, f"{view_name}: stored_tensors missing on {stem}"
            for suffix, (hdr_dtype, hdr_shape, _) in tmap.items():
                st_meta = stored.get(f"{stem}.{suffix}")
                assert st_meta is not None, f"{view_name}: {stem}.{suffix} missing from stored_tensors"
                decl_dtype = st_meta.get("torch_dtype") or st_meta.get("dtype")
                assert torch_to_st.get(decl_dtype) == hdr_dtype, f"{view_name}: dtype mismatch {stem}.{suffix}: {decl_dtype} vs {hdr_dtype}"
                assert st_meta["shape"] == hdr_shape, f"{view_name}: shape mismatch {stem}.{suffix}: {st_meta['shape']} vs {hdr_shape}"

        if view_name == "hqa":
            nat = qcfg["native_attention"]
            assert len(nat) == 58, f"Expected 58 native_attention modules, got {len(nat)}"
            for mod, entry in nat.items():
                assert entry["format"] == "bf16"
                wname = f"{mod}.weight"
                assert wm.get(wname) == entry["shard"]
                info = shard_headers[entry["shard"]][wname]
                assert info["dtype"] == "BF16" and info["shape"] == entry["tensors"][wname]["shape"]

        results[view_name] = {
            "tensors": len(wm),
            "shards": len(set(wm.values())),
            "exl3_stems": len(derived_tensors),
            "indexed_bytes": indexed_bytes,
            "total_size_meta": idx["metadata"]["total_size"],
        }
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-out", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--rebuild-new-shards", action="store_true", help="Force rewriting core-k6 & compact-attention-k6")
    a = ap.parse_args()

    for p in (K325_SNAP, HQA_SNAP):
        if not p.is_dir():
            raise SystemExit(f"Donor snapshot missing: {p}")

    snap = OUT_REPO / "snapshots" / REV
    snap.mkdir(parents=True, exist_ok=True)
    refs_dir = OUT_REPO / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Hardlink K3.25 routed shards (00001..00018)
    k325_shards = sorted(K325_SNAP.glob("model-*-of-00018.safetensors"))
    assert len(k325_shards) == 18, f"Expected 18 K3.25 shards, found {len(k325_shards)}"
    for s in k325_shards:
        hardlink_real(s, snap / s.name)

    # 2. Hardlink HQA native attention shards (00001..00002)
    hqa_att_shards = sorted(HQA_SNAP.glob("hqa-attention-*.safetensors"))
    assert len(hqa_att_shards) == 2, f"Expected 2 hqa-attention shards, found {len(hqa_att_shards)}"
    for s in hqa_att_shards:
        hardlink_real(s, snap / s.name)

    # 3. Hardlink non-config/non-quant/non-index/non-shard tokenizer/processor files from HQA
    linked_misc = []
    for p in sorted(HQA_SNAP.iterdir()):
        if p.is_dir() or p.name.endswith(".safetensors") or p.name.endswith(".index.json") or p.name in SKIP_HQA_FILES:
            continue
        if p.name.startswith("config") or p.name.startswith("quantize"):
            continue
        hardlink_real(p, snap / p.name)
        linked_misc.append(p.name)

    # 4. Read donor indices
    k325_idx = json.loads((K325_SNAP / "model.safetensors.index.json").read_text())
    hqa_idx = json.loads((HQA_SNAP / "model.safetensors.index.json").read_text())
    hqa_cmp_idx = json.loads((HQA_SNAP / "model.compact-attention.safetensors.index.json").read_text())

    # Cache donor safetensors headers needed for streaming core-k6 & compact-attention-k6
    donor_hdr_cache: dict[Path, tuple[int, dict, dict]] = {}

    def get_hdr(p: Path) -> tuple[int, dict, dict]:
        if p not in donor_hdr_cache:
            donor_hdr_cache[p] = read_st_header(p)
        return donor_hdr_cache[p]

    core_entries: list[tuple[str, Path, int, dict]] = []
    core_names: set[str] = set()
    for tname, shard in hqa_idx["weight_map"].items():
        if ".mlp.experts." in tname or shard.startswith("hqa-attention-"):
            continue
        sp = HQA_SNAP / shard
        dstart, _m, hdr = get_hdr(sp)
        core_entries.append((tname, sp, dstart, hdr[tname]))
        core_names.add(tname)

    cmp_entries: list[tuple[str, Path, int, dict]] = []
    cmp_names: set[str] = set()
    for tname, shard in hqa_cmp_idx["weight_map"].items():
        if tname in hqa_idx["weight_map"]:
            continue
        sp = HQA_SNAP / shard
        dstart, _m, hdr = get_hdr(sp)
        cmp_entries.append((tname, sp, dstart, hdr[tname]))
        cmp_names.add(tname)
    assert len(cmp_entries) == 58 * 4, f"Expected 232 compact-attention tensors, got {len(cmp_entries)}"

    core_path = snap / "core-k6.safetensors"
    cmp_path = snap / "compact-attention-k6.safetensors"
    shard_reports = {}

    def need_pack(path: Path, expected_names: set[str]) -> bool:
        if a.rebuild_new_shards or not path.exists():
            return True
        try:
            _, _, hdr = read_st_header(path)
            return set(hdr) != expected_names
        except Exception:
            return True

    if need_pack(core_path, core_names):
        print(f"Packing {core_path.name} ({len(core_entries)} tensors)...", flush=True)
        shard_reports["core-k6.safetensors"] = pack_safetensors_subset(core_path, core_entries, {"format": "pt"})
    else:
        shard_reports["core-k6.safetensors"] = {
            "file": core_path.name,
            "tensors": len(core_entries),
            "bytes": core_path.stat().st_size,
            "sha256": sha256_file(core_path),
            "reused": True,
        }

    if need_pack(cmp_path, cmp_names):
        print(f"Packing {cmp_path.name} ({len(cmp_entries)} tensors)...", flush=True)
        shard_reports["compact-attention-k6.safetensors"] = pack_safetensors_subset(cmp_path, cmp_entries, {"format": "pt"})
    else:
        shard_reports["compact-attention-k6.safetensors"] = {
            "file": cmp_path.name,
            "tensors": len(cmp_entries),
            "bytes": cmp_path.stat().st_size,
            "sha256": sha256_file(cmp_path),
            "reused": True,
        }

    # 5. Build model.safetensors.index.json and model.compact-attention.safetensors.index.json
    wm_default: dict[str, str] = {}
    for tname, shard in k325_idx["weight_map"].items():
        if ".mlp.experts." in tname:
            wm_default[tname] = shard
    native_att_names: set[str] = set()
    for tname, shard in hqa_idx["weight_map"].items():
        if shard.startswith("hqa-attention-"):
            wm_default[tname] = shard
            native_att_names.add(tname)
    for tname in core_names:
        wm_default[tname] = "core-k6.safetensors"

    wm_compact = {tname: shard for tname, shard in wm_default.items() if tname not in native_att_names}
    for tname in cmp_names:
        wm_compact[tname] = "compact-attention-k6.safetensors"

    def calc_indexed_size(wm: dict[str, str]) -> int:
        cache: dict[str, dict] = {}
        total = 0
        for tname, shard in wm.items():
            if shard not in cache:
                _, _, hdr = read_st_header(snap / shard)
                cache[shard] = hdr
            lo, hi = cache[shard][tname]["data_offsets"]
            total += hi - lo
        return total

    write_json_pretty(
        snap / "model.safetensors.index.json",
        {"metadata": {"total_size": calc_indexed_size(wm_default)}, "weight_map": dict(sorted(wm_default.items()))},
    )
    write_json_pretty(
        snap / "model.compact-attention.safetensors.index.json",
        {"metadata": {"total_size": calc_indexed_size(wm_compact)}, "weight_map": dict(sorted(wm_compact.items()))},
    )

    # 6. Build quantize_config*.json and config*.json
    hqa_qcfg = json.loads((HQA_SNAP / "quantize_config.json").read_text())
    hqa_cmp_qcfg = json.loads((HQA_SNAP / "quantize_config.compact-attention.json").read_text())
    k325_qcfg = json.loads((K325_SNAP / "quantize_config.json").read_text())

    derived_note = (
        f"Local derived surgical graft for study 2026-11-15-fp8-core-contrasts: "
        f"routed EXL3 K3.25 experts from wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-Core-FP8@{K325_REV} + "
        f"K6 core/head/HQA-and-compact attention from wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-Core-K6-HQA@{HQA_REV}."
    )
    q_default = build_quantize_config(hqa_qcfg, k325_qcfg, derived_note)
    q_compact = build_quantize_config(hqa_cmp_qcfg, k325_qcfg, derived_note)

    write_json_compact(snap / "quantize_config.json", q_default)
    write_json_compact(snap / "quantize_config.compact-attention.json", q_compact)

    cfg_default = json.loads((HQA_SNAP / "config.json").read_text())
    cfg_default["quantization_config"] = {
        "attention_view": q_default["attention_view"],
        "bits": 3,
        "checkpoint_format": "exl3",
        "core_bits": 6.0,
        "format": "exl3",
        "head_bits": 6.0,
        "per_module_metadata": "quantize_config.json:tensor_storage",
        "quant_method": "exl3",
    }
    write_json_pretty(snap / "config.json", cfg_default)

    cfg_compact = json.loads((HQA_SNAP / "config.compact-attention.json").read_text())
    cfg_compact["quantization_config"] = {
        "bits": 3,
        "checkpoint_format": "exl3",
        "core_bits": 6.0,
        "format": "exl3",
        "head_bits": 6.0,
        "per_module_metadata": "quantize_config.compact-attention.json:tensor_storage",
        "quant_method": "exl3",
    }
    write_json_pretty(snap / "config.compact-attention.json", cfg_compact)

    # 7. Write refs/main and verify snapshot headers + manifests
    tmp_ref = refs_dir / "main.tmp"
    tmp_ref.write_text(REV + "\n")
    os.replace(tmp_ref, refs_dir / "main")

    verified = verify_snapshot(snap)
    manifest = {
        "model_id": "derived/GLM-5.3-Flash-EXL3-K3.25-Core-K6-HQA",
        "revision": REV,
        "snapshot": str(snap),
        "donors": {
            "routed_experts": {"id": "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-Core-FP8", "revision": K325_REV},
            "core_and_attention": {"id": "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-Core-K6-HQA", "revision": HQA_REV},
        },
        "hardlinked_k325_shards": [s.name for s in k325_shards],
        "hardlinked_hqa_attention_shards": [s.name for s in hqa_att_shards],
        "hardlinked_misc_files": linked_misc,
        "packed_shards": shard_reports,
        "verified_views": verified,
    }
    a.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    write_json_pretty(a.manifest_out, manifest)
    print(f"Verified derived checkpoint {REV}: {json.dumps(verified)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
