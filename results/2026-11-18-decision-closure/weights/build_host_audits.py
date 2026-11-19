#!/usr/bin/env python3
"""Parse Step 1 CPU host-check outputs (fp8-scale-report.py on BF16core and HQA)
and verify CuteAFD v5.0.0 source lines for native_attention.rs and draft_confidence.
Writes structured JSON artifacts into host-checks/.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_summary_lines(txt_path: Path) -> list[dict]:
    lines = txt_path.read_text().splitlines()
    in_summary = False
    rows = []
    for line in lines:
        if line.startswith("summary by tensor kind"):
            in_summary = True
            continue
        if not in_summary or not line.strip():
            continue
        parts = line.split()
        rows.append(
            {
                "tensor_kind": parts[0],
                "n_tensors": int(parts[1]),
                "n_weights": int(parts[2]),
                "exact_amax": float(parts[3]),
                "exact_pow2": float(parts[4]),
                "exact_best": float(parts[5]),
                "rel_rms_amax": float(parts[6]),
                "rel_rms_pow2": float(parts[7]),
                "rel_rms_best": float(parts[8]),
            }
        )
    return rows


def parse_per_layer_oproj(txt_path: Path) -> dict:
    lines = txt_path.read_text().splitlines()
    kda, mla = [], []
    for line in lines:
        if not line.startswith("model.language_model.layers."):
            continue
        parts = line.split()
        name, shape = parts[0], parts[1]
        if shape not in ("4096x8192", "4096x16384"):
            continue
        layer = int(name.split(".")[3])
        rec = {
            "layer": layer,
            "tensor": name,
            "shape": shape,
            "exact_amax": float(parts[2]),
            "exact_pow2": float(parts[3]),
            "exact_best": float(parts[4]),
            "rel_rms_amax": float(parts[5]),
            "rel_rms_pow2": float(parts[6]),
            "rel_rms_best": float(parts[7]),
        }
        if shape == "4096x8192":
            kda.append(rec)
        else:
            mla.append(rec)
    kda.sort(key=lambda r: r["layer"])
    mla.sort(key=lambda r: r["layer"])

    def agg(items: list[dict]) -> dict:
        n = len(items)
        return {
            "n_layers": n,
            "layers": [r["layer"] for r in items],
            "shape": items[0]["shape"],
            "weights_per_layer": math.prod(map(int, items[0]["shape"].split("x"))),
            "total_weights": n * math.prod(map(int, items[0]["shape"].split("x"))),
            "mean_exact_amax": round(sum(r["exact_amax"] for r in items) / n, 6),
            "mean_exact_pow2": round(sum(r["exact_pow2"] for r in items) / n, 6),
            "mean_exact_best": round(sum(r["exact_best"] for r in items) / n, 6),
            "rms_amax": round(math.sqrt(sum(r["rel_rms_amax"] ** 2 for r in items) / n), 6),
            "rms_pow2": round(math.sqrt(sum(r["rel_rms_pow2"] ** 2 for r in items) / n), 6),
            "rms_best": round(math.sqrt(sum(r["rel_rms_best"] ** 2 for r in items) / n), 6),
            "all_best_equals_pow2": all(abs(r["rel_rms_best"] - r["rel_rms_pow2"]) < 1e-9 for r in items),
            "all_best_equals_amax": all(abs(r["rel_rms_best"] - r["rel_rms_amax"]) < 1e-9 for r in items),
        }

    return {"kda_o_proj_34_layers": agg(kda), "mla_o_proj_11_layers": agg(mla), "per_layer": kda + mla}


def main() -> int:
    row128_txt = HERE / "bf16core-row128-scales.txt"
    block128_txt = HERE / "bf16core-block128-scales.txt"
    oproj_txt = HERE / "bf16core-oproj-per-layer.txt"
    hqa_txt = HERE / "hqa-block128-scales.txt"

    row128 = parse_summary_lines(row128_txt)
    block128 = parse_summary_lines(block128_txt)
    oproj_split = parse_per_layer_oproj(oproj_txt)
    hqa_block128 = parse_summary_lines(hqa_txt)

    # Compute exact w_aux = [f_a; g_a; b] footprint
    aux_kinds = {
        "model.language_model.layers.N.self_attn.f_a_proj.weight",
        "model.language_model.layers.N.self_attn.g_a_proj.weight",
        "model.language_model.layers.N.self_attn.b_proj.weight",
    }
    aux_rows = [r for r in row128 if r["tensor_kind"] in aux_kinds]
    aux_weights = sum(r["n_weights"] for r in aux_rows)
    qkvo_weights = (
        sum(
            r["n_weights"]
            for r in row128
            if r["tensor_kind"].endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight"))
        )
        + oproj_split["kda_o_proj_34_layers"]["total_weights"]
    )

    native_attn_rs = Path("<stacks>/cuteafd-v5/rust/crates/cuteafd-daemon/src/shared/native_attention.rs")
    na_lines = native_attn_rs.read_text().splitlines()
    line74 = na_lines[73].strip()
    assert "AttentionMode::Fp8Compact" in line74 and "Fp8Scales::Amax" in line74, line74

    scale_audit = {
        "script": "<stacks>/cuteafd-v5/scripts/qualify/fp8-scale-report.py",
        "script_sha256": sha256_file(Path("<stacks>/cuteafd-v5/scripts/qualify/fp8-scale-report.py")),
        "checkpoints": {
            "bf16core": "<hf-hub>/models--derived--GLM-5.3-Flash-EXL3-K4-Core-K6-BF16core/snapshots/049c0180c693ebbad90190dca8d5f0a7ca4d3753",
            "hqa": "<hf-hub>/models--wrldsuksgo2mars--GLM-5.3-Flash-EXL3-K4-Core-K6-HQA/snapshots/e0ecc3d55d117e656a03d5790521cad0c4fcb624",
        },
        "raw_reports_sha256": {
            row128_txt.name: sha256_file(row128_txt),
            block128_txt.name: sha256_file(block128_txt),
            oproj_txt.name: sha256_file(oproj_txt),
            hqa_txt.name: sha256_file(hqa_txt),
        },
        "bf16core_row128_summary": row128,
        "bf16core_block128_summary": block128,
        "bf16core_o_proj_kda_vs_mla_split": oproj_split,
        "hqa_block128_summary": hqa_block128,
        "key_findings": {
            "S1_A1_three_distinct_weight_populations": {
                "population_1_pow2_fp8_grid_kda_qkvo": {
                    "tensors": "34 KDA layers x {q_proj, k_proj, v_proj, o_proj} = 136 matrices",
                    "total_weights": qkvo_weights,
                    "bf16_bytes_mib": round(qkvo_weights * 2 / (1024 ** 2), 2),
                    "exact_pow2_share_range": [0.8191, 0.8565],
                    "rel_rms_pow2_range": [3.86e-4, 6.24e-4],
                    "rel_rms_amax_range": [2.33e-2, 2.77e-2],
                    "pow2_over_amax_error_reduction_x": 52.0,
                    "best_selects_pow2_universally": True,
                    "grid_note": "Weights sit on a pow2-scaled E4M3 FP8 grid (82%-86% bit-exact under pow2).",
                },
                "population_2_block128_amax_fp8_grid_mla_and_ffn": {
                    "tensors": "11 MLA layers x {q_a_proj, q_b_proj, kv_a_proj_with_mqa, o_proj} + 3 dense MLP x 3 + 42 shared_experts x 3 = 179 matrices",
                    "total_weights": 2617245696,
                    "bf16_bytes_mib": 4992.0,
                    "rel_rms_amax_range": [1.55e-3, 1.76e-3],
                    "rel_rms_pow2_range": [2.28e-2, 2.50e-2],
                    "amax_over_pow2_error_reduction_x": 15.0,
                    "best_selects_amax_universally": True,
                    "grid_note": (
                        "Weights sit on a 128x128-block amax/448 FP8 grid dequantized to BF16 (0.16% relRMS is 15x below "
                        "E4M3's ~2.5% floor for full 7-mantissa-bit BF16 weights and matches BF16's dequantization floor)."
                    ),
                    "explains_anchor_best_equals_anchor_amax_bit_identical": True,
                },
                "population_3_full_bf16_kda_gates_and_lm_head": {
                    "kda_gate_tensors": "34 KDA layers x {f_a_proj, g_a_proj, b_proj} = 102 matrices",
                    "kda_gate_total_weights": aux_weights,
                    "kda_gate_bf16_checkpoint_mib": round(aux_weights * 2 / (1024 ** 2), 2),
                    "kda_gate_bf16_2gpu_resident_mib": 153.0,
                    "kda_gate_fp8_checkpoint_savings_mib": round((aux_weights - aux_weights / 128 * 4) / (1024 ** 2), 2),
                    "kda_gate_fp8_2gpu_resident_savings_mib": 74.1,
                    "kda_gate_share_of_kda_weights": round(aux_weights / (qkvo_weights + aux_weights), 6),
                    "kda_gate_rel_rms_best_range": [2.491e-2, 2.496e-2],
                    "lm_head_rel_rms_best": 2.4964e-2,
                    "error_vs_kda_qkvo_ratio_x": 55.0,
                    "w_aux_hypothesis": (
                        "Hypothesis (untested directly without an engine split): f_a_proj, g_a_proj, and b_proj "
                        "carry full 7-mantissa-bit BF16 precision (2.50% relRMS in E4M3, 55x higher than q/k/v/o), "
                        "saving only 41.2 MiB single-copy / 74.1 MiB (37.1 MiB/GPU) 2-GPU resident VRAM when quantized. "
                        "Note counter-evidence scope: lm_head carries the exact same ~2.50% E4M3 relRMS error, yet "
                        "switching lm_head between FP8 and BF16 showed no detected thinking-length effect (1.037x [0.998, 1.083] "
                        "combined with W8A16 prefill), so 2.5% E4M3 error alone is insufficient unless recurrent gate propagation drives it."
                    ),
                },
            },
            "S1_B_fp8_compact_fixed_amax_rule": {
                "source_file": str(native_attn_rs),
                "line": 74,
                "code": line74,
                "observation": (
                    "AttentionMode::Fp8Compact replaces --fp8-scales with Fp8Scales::Amax. "
                    "On HQA (which bundles BF16 copies of all 34 pow2-grid KDA o_proj matrices plus 12 BF16 MLA/MTP o_proj matrices), "
                    "forcing Amax inflates quantization error on all 34 KDA o_proj matrices ~50x (relRMS 5.0e-4 -> 2.65e-2; "
                    "overall 46-layer o_proj relRMS 4.49e-3 under Best vs 2.03e-2 under Amax; layers 0..44 relRMS 1.12e-3 under Best vs 2.00e-2 under Amax). "
                    "Not tested as a cause of any measured difference."
                ),
            },
        },
    }

    serve_rs = Path("<stacks>/cuteafd-v5/rust/crates/cuteafd-daemon/src/families/glm5_flash/serve.rs")
    cal_py = Path("<stacks>/cuteafd-v5/scripts/bench/calibrate-draft-confidence.py")
    dflash_rs = Path("<stacks>/cuteafd-v5/rust/crates/cuteafd-loader/src/formats/dflash.rs")
    serve_text = serve_rs.read_text()
    cal_text = cal_py.read_text()
    assert '"draft_confidence"' not in serve_text
    assert 'row.get("type") != "draft_confidence"' in cal_text

    draft_audit = {
        "status": "NOT_RUNNABLE_ON_STOCK_V5_0_0",
        "wall_time_saved_hours": 0.5,
        "calibrator_script": str(cal_py),
        "calibrator_sha256": sha256_file(cal_py),
        "calibrator_expectation_line_48": 'if row.get("type") != "draft_confidence": continue  # requires history, features[4], proposed==7, accepted',
        "loader_consumer": f"{dflash_rs}:1071 SelectorFit::load(&self.confidence_directory, &self.confidence_key(\"glm5_flash\", fp8_head))",
        "daemon_trace_emitter": f"{serve_rs}:1670-1683 writes {{\"round\", \"spec\", \"request_ids\", \"lengths\", \"accepted\", \"neural_tokens\"}} without type=\"draft_confidence\" or d.features",
        "grep_verification": "Zero occurrences of \"draft_confidence\" exist anywhere under <stacks>/cuteafd-v5/rust/",
        "decision": "Omit the 0.5 h calibrate-draft-confidence.py step on stock v5.0.0; keep generic GLM-5.3 selector fit across all CuteAFD arms.",
    }

    (HERE / "scale_audit.json").write_text(json.dumps(scale_audit, indent=2) + "\n")
    (HERE / "draft_confidence_source_audit.json").write_text(json.dumps(draft_audit, indent=2) + "\n")
    print("Wrote scale_audit.json and draft_confidence_source_audit.json")
    print(f"  KDA q/k/v/o weights: {qkvo_weights:,} ({qkvo_weights*2/1024**2:.1f} MiB BF16)")
    print(f"  KDA f_a/g_a/b weights: {aux_weights:,} ({aux_weights*2/1024**2:.1f} MiB BF16)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
