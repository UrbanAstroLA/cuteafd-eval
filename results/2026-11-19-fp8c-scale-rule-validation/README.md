# fp8-compact under each scale rule, local validation build (2026-11-19)

Follows [`results/2026-11-19-fp8-compact-scale-rule`](../2026-11-19-fp8-compact-scale-rule/), which found that
`ATTENTION_MODE=fp8-compact` converts with a fixed amax rule and ignores `FP8_SCALES`. This run changes one line so
that fp8-compact uses the configured rule (**local validation change, not an upstream release**:
`code/local-change.diff`), and scores the HQA checkpoint in fp8-compact mode under amax (`w-amax`), pow2 (`w-pow2`) and
best (`w-best`), one score launch each, against BF16 on the fidelity set and the teacher panel. Gate 0 requires
`w-amax` to reproduce the release's published fp8c rows exactly.

- `REPORT.md`: the result as written. `SUMMARY.json`: every number the findings cite.
- `protocol/`: the protocol and its hash manifest. `code/`: the run, chain and freeze scripts and the local change;
  `analysis/analyze.py`.
- `bf16ref/`: score and pair files (fidelity-set pairs: 5,000 SplitMix64 draws, seed 20260829; pair files named
  `<A>-vs-<B>` store B − A).
- `logs/`: the run chain log, each launch's attention-mode and recipe line (the recipe string names amax448 in every
  arm because the local change does not alter the bundle identity; the rule per arm is in the chain log), engine stats,
  and GPU snapshots reduced to memory per GPU.

Not published: log-probability dumps, per-position rows, full server and build logs, the benchmark key.

Public files are sanitised copies: local paths, machine and tool names and housekeeping lines are replaced, and the listed edits are applied, so their sha256 differ from the hashes in `protocol/FROZEN.json`; the export keeps a log of every edit and its reason.
