# Code reasoning length, code correctness and speed on CuteAFD v5.0.0 (2026-11-16/18)

Follows [`results/2026-11-06-cuteafd-fp8-ablation`](../2026-11-06-cuteafd-fp8-ablation/), where switching off parts of
CuteAFD v4.0.0's FP8 path lengthened code reasoning. On v5.0.0 this run splits that effect into steps (scale rule,
output sharding, KDA weight format, FP8 head and prefill), tests whether any step changes how often the code passes
its hidden tests (pre-registered, unlike the earlier post hoc lead), and measures what each setting costs in decode and
prefill speed. Same 16 code prompts, seeds and cap as the code study
([`results/2026-11-05-code-thinking`](../2026-11-05-code-thinking/)).

- `REPORT.md`: the result tables as written at the end of the run. `SUMMARY.json`: every number the findings cite.
- `protocol/`: the protocol and both amendments, with the hash manifest frozen before each stage.
- `analysis/`: `samples.csv` (one row per code reply: seed, finish, reasoning tokens, decode speed, tests passed; no
  text), `CODE_RESULT.json`, `SPEED_COMPARE.json`, the gate and analysis scripts.
- `speed/`: the speed-grid receipts (per-request timestamps and token counts; GPU process lists reduced).
- `bf16ref/`: distance-from-BF16 score and pair files (the fidelity-set pair files use 5,000 SplitMix64 draws, seed
  20260829; the teacher-panel files 20,000 draws, seed 20260929). Pair files named `<A>-vs-<B>` store B - A.
- `code/`: the drivers (launch check, speed grid, code run) and the stage script; `prep/`: capacity dry runs.

Not published: reply, reasoning and code texts, launch logs, per-position score rows.
