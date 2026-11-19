# FP8 conversions and K3.25 experts on CuteAFD v5.0.0 (2026-11-15/16)

Follows [`results/2026-11-10-context-probe`](../2026-11-10-context-probe/). It asks whether converting HQA's BF16 attention projections to FP8 at load
(`ATTENTION_MODE=fp8-compact`, arm `fp8c`) or running the BF16-core checkpoint with the engine's default FP8
conversions (`core-fp8`) moves graded long-context accuracy or distance from BF16. It also asks whether the K3.25
configuration's loss at 127K comes from its experts, by grafting K3.25 experts under the HQA core (`k325-hqa`,
`k325-fp8c`). Same 60 items, lengths, seeds and estimator as the context probe; its arms are read unchanged.

- `REPORT.md`: the result tables as written at the end of the run. `SUMMARY.json`: every number the findings cite.
- `protocol/`: the protocol and amendment 1 as frozen, with their hash manifests.
- `analysis/`: `samples.csv` (one row per request: seed, finish, fields scored, tokens, timing; no text),
  `endings.csv`, the gate script and its outputs (`STAGE1_GATE.json`, `FOURPASS_STAGE1.json`), and the summary builders.
- `bf16ref/`: distance-from-BF16 score and pair files for the fidelity set and the teacher panel (per-position rows
  stay local; the fidelity-set pair files use 5,000 SplitMix64 draws, seed 20260829, and the teacher-panel files
  20,000 draws, seed 20260929).
- `code/`: the drivers and the stage scripts (launch checks before any request). `configs/`, `prep/`: the K3.25 graft
  configs, its build script and manifest, and the launcher's capacity dry runs.

Not published: reply and reasoning texts, per-request receipts, launch logs, per-position score rows.
