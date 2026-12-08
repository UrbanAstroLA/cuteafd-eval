# CuteAFD v6.0.0: launch, planner and metadata checks before any v6 measurement (2026-11-19)

No GPU was used. Every check below reads the v6.0.0 release image, its CPU planner, the upstream source at tag
`v6.0.0` (15148d339) or checkpoint metadata. This file was written on 2026-11-20 from the receipts named in each
section; the checks themselves ran on 2026-11-19, except `index_check.py` and `source_lines.py`, which were run on
2026-11-20 against the same files.

## 1. Image

`ghcr.io/tpurtell/cuteafd-coordinator:v6.0.0@sha256:f2bd29c76f8810e078eff0e1aed390427908fae944932cc6ca7dfb98071fa415`
(index; amd64 manifest `sha256:9257353c…`). Receipt: `IMAGE.txt`.

## 2. v6.0.0 refuses the published HQA checkpoint

A dry launch of `wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-Core-K6-HQA` @ e0ecc3d5 stops with "EXL3 manifest has
unexpected key attention_view" (`logs/dryrun-hqa.log`), and the CPU planner returns "NOT servable by this build" for
the same reason (`logs/plan-hqa.txt`). The source check is a closed list of allowed manifest keys
(`exl3_contract.rs:219-227`, quoted in `source-lines.txt`); the HQA checkpoint's `quantize_config.json` carries two
keys outside it, `attention_view` and `native_attention`.

## 3. The overlay used to serve HQA on v6.0.0

The overlay is a local derivation, not a producer release: a snapshot whose files are links to the same content
blobs as HQA @ e0ecc3d5, except `quantize_config.json` (the two keys above removed) and `config.json`
(`quantization_config/attention_view` removed). The differences are listed in `index_check.json`
(`hqa_overlay_metadata_diff`); the overlay's file list with sha256 is `hqa-noview.manifest.txt`. The planner returns
"READY to serve" for it (`logs/plan-hqa-noview.txt`), with attention tensors `bf16 x395, exl3-k6 x124` against
K4-Core-K6's `bf16 x339, exl3-k6 x180` (`logs/plan-k4k6.txt`). v6.0.0's own test of this shape (BF16 `q_b_proj` and
`o_proj` on a native core, `attention_view` removed, then `validate_native_attention`) is `glm5/core.rs:866-897`
(quoted in `source-lines.txt`).

## 4. Index identities

`index_check.json`, from `drivers/index_check.py` (metadata only; a content blob's name is its LFS sha256):

- K4-MC's `model.k6.safetensors.index.json` (@558931fe) and K4-Core-K6's `model.safetensors.index.json` (@5d3fffe1)
  are the same file (same sha256): 151,198 tensors, the same shard map.
- HQA's `model.compact-attention.safetensors.index.json` (@e0ecc3d5), the view that CuteAFD v5.0.0 served under
  `ATTENTION_MODE=compact`, resolves all 151,198 tensors to the same content blobs as K4-Core-K6's index. The
  checkpoint v6.0.0 serves as K4-Core-K6 therefore holds the same tensors as v5.0.0's compact mode.

## 5. Precision of a BF16 core under v6.0.0 defaults (planner)

For the BF16-core checkpoint (derived K4-Core-K6-BF16core @ 049c0180), the planner lists the core tensors as
`CheckpointPrecision (checkpoint declaration)` and reports `fp8-prefill mla: Unchanged` and `fp8-prefill ffn:
Unchanged` (`logs/plan-bf16core.txt`): no FP8 copies of the BF16 MLA and FFN weights are planned. This is the
planner's statement, not a measurement of the running engine.

## 6. KV pools at v6.0.0 defaults (planner)

Two RTX PRO 6000, local experts, KV maximum unbounded; planner estimates, not runtime admission:

| Checkpoint | Pool (tokens) | Receipt |
|---|---|---|
| BF16core | 1,636,352 | `logs/plan-bf16core.txt` |
| BF16core with `--kda-fp8 row128` | 2,366,976 | `logs/plan-bf16core-row128.txt` |
| K4-Core-K6 | 3,320,320 | `logs/plan-k4k6.txt` |
| HQA overlay | 2,907,136 | `logs/plan-hqa-noview.txt` |
| K3.25-Core-FP8 | 6,990,336 | `logs/plan-k325fp8.txt` |
| EXLR8 K4 | 2,970,624 | `logs/plan-exlr8.txt` |

v5.0.0 bounded the pool at 2,097,152 tokens. The BF16core checkpoint does not reach that bound at v6.0.0 defaults.
