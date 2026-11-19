# fp8-compact scale-rule validation (2026-11-19)

## Question
Under `ATTENTION_MODE=fp8-compact`, CuteAFD v5.0.0 converts the HQA checkpoint's BF16 attention projections
(per GPU: 34 KDA o_proj, 11 MLA q_b, 11 MLA o_proj) to FP8 block-128 with a fixed amax/448 rule
(`shared/native_attention.rs:74`), ignoring `FP8_SCALES`, whose GLM-Flash default is pow2. Does the scale rule
change fidelity to BF16, everything else held fixed?

## Build (local validation only; not an upstream release)
- Source: v5.0.0 + local commit 092f2168b (configs, infiniband guard) + d314131fe (removes the override at
  native_attention.rs:74, so fp8-compact uses the configured `FP8_SCALES`). Tree: <stacks>/cuteafd-v5-scale-rule.
- Built with upstream `./wip.sh --slot scale-rule --role coordinator`; dev image
  ghcr.io/tpurtell/cuteafd-dev:tc-ba6d37fa779d93e8-amd64; submodules at the v5.0.0 pins.
- Served with `./run.sh --wip scale-rule`. The launch log's fp8_recipe string still names amax448 (identity is
  unchanged by the patch), so the rule used is recorded per arm here, and gate 1 proves it took effect.

## Arms (HQA checkpoint, `glm53-flash-exl3-k4-core-k6-hqa-2rtx-score.config`, `ATTENTION_MODE=fp8-compact`)
| arm | FP8_SCALES |
|---|---|
| w-amax | amax (what the release does) |
| w-pow2 | pow2 (GLM-Flash default) |
| w-best | best (per block, whichever of amax/pow2 leaves the smaller error) |
One score launch per arm, in this order. Each: teacher panel (P-A, `glmf-teacher-kl.py --path prefill`) and fidelity set
(P-B, `cuteafd bench fidelity run --tier full --score-path prefill`, dataset glm5_flash-v2_20261005_bf16root @
a7e7d1b4), scored with the 11-15 scorers (`stage0/scorers`). Driver: `run_validation.sh stage1` (helpers copied
unchanged from 2026-11-15-fp8-core-contrasts/run_stage.sh). The machine's usual serving setup restored on every exit path.

## Gates
- **Gate 0 (patch changes nothing else):** w-amax P-B rows against the published fp8c r0 rows: KL difference 0.0 with
  interval [0, 0], top-1 difference 0.0 and argmax agreement 1.0. If exact, the baseline is the published fp8c r0.
  If not exact, the baseline is w-amax (same build), `run_validation.sh repeat` runs w-amax r1 to establish whether the
  WIP build is run-to-run deterministic, and the report states that the WIP build does not reproduce release bits.
- **Gate 1 (rule took effect):** w-pow2 − w-amax on P-B must not be identical (KL difference 0.0 and argmax agreement
  1.0). If identical: stop; no reading.

## Primary (family m = 2), P-B coarse KL vs the BF16 reference, generated positions (53 windows, 15,104 positions)
- w-pow2 − baseline, w-best − baseline; window-cluster SplitMix64 bootstrap, 5,000 draws, seed 20260829
  (score_pb.paired), read on the Bonferroni bounds 1.25% / 98.75%.
- Read per contrast: upper bound < 0 → "lower KL detected"; lower bound > 0 → "higher KL detected"; else "not detected".

## Secondary (unadjusted 95%)
- Each arm − hqa on P-B (hqa r0 from 2026-11-10-context-probe): how much of fp8c's +0.0025 [+0.0011, +0.0038] each
  rule leaves.
- w-best − w-pow2 on P-B. Each arm − fp8c on P-A (scorer output).

## Stated in advance
- Expectation: pow2 lowers conversion error on the 34 KDA o_proj (offline ≈2.5% → ≈0.05% relative RMS) and raises it
  on the MLA projections (≈0.16% → ≈2.5%); best takes the smaller per block, so best ≤ either rule is expected. The
  most either can recover is about fp8c − hqa = +0.0025.
- At this power a P-B difference of roughly 0.0015 is the smallest that can be detected (half-width of the published
  fp8c − hqa interval). A "not detected" result is reported as such, not as "no effect".
- Task accuracy (4K/128K) is not part of this protocol; it would be proposed separately only if a primary contrast
  shows lower KL.
- Analysis: `analysis/analyze.py` (frozen with this file); output `analysis/SUMMARY.json`.
