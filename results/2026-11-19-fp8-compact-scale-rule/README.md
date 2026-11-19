# The scale rule of fp8-compact (source check, 2026-11-19)

`ATTENTION_MODE=fp8-compact` converts the HQA checkpoint's BF16 attention projections (46 `o_proj`, 12 `q_b_proj`) to
E4M3 at load. This check records which scale rule that conversion uses on CuteAFD v5.0.0 and v6.0.0, and how large the
conversion error of each rule is on those matrices. It also records the source lines showing that every v5.0.0
GLM-5.3-Flash configuration runs its MLA and shared/dense FFN weights as FP8 copies made at load.

- `SOURCE.md`: the source lines read, with file and line at each tag, and the recipe string in the fp8c launch logs of
  [`results/2026-11-15-fp8-core-contrasts`](../2026-11-15-fp8-core-contrasts/).
- `scale_rule_check.py`: an independent E4M3 converter (not the engine's kernel), 128x128 blocks, three rules;
  `receipts/scale_rule_check.json`: per-tensor relative RMS error and exact fraction; `SUMMARY.json` (from
  `summarize.py`): medians by projection kind.
- `amax_check_first4.py`, `receipts/amax_check_first4.out`: the first, four-tensor version of the same check.

Public files are sanitised copies (local paths replaced); the export keeps a log of every edit.

No engine was run and no accuracy effect was measured. A local build in which fp8-compact uses the configured rule
was scored afterwards: [`results/2026-11-19-fp8c-scale-rule-validation`](../2026-11-19-fp8c-scale-rule-validation/).
