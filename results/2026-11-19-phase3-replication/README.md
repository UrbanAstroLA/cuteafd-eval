# Two more passes of two BF16-core configurations on CuteAFD v5.0.0 (2026-11-18/19)

Follows [`results/2026-11-18-decision-closure`](../2026-11-18-decision-closure/), where kdaoff-best scored below anchor at 127K over two passes. This run adds
passes 2 and 3 of kdaoff-best and row128-best-partials (the seeds the earlier arms used for their passes 2 and 3) and
reads the four-pass contrasts under a rule written before the first request, which expected the difference to shrink.

- `REPORT.md`: the report as written, with one cross-engine phrase removed and one paragraph added (marked) on how the
  new-passes contrast pairs its passes. `SUMMARY.json`: every number the findings cite (estimator functions imported
  unchanged from the decision closure's analyzer; earlier passes read by pointer).
- `analysis/sensitivity_new_passes.py`, `analysis/SENSITIVITY_NEW_PASSES.json`: an exploratory sensitivity added after the
  run (the new kdaoff-best passes against all four anchor passes), with the analyzer's own functions.
- `protocol/`: the protocol and its hash manifest. `analysis/samples.csv`: one row per request of the two new passes.
- `code/`: the drivers (byte-identical to the decision closure's, `SOURCE-SHA256.txt`), the run and freeze scripts.
- `recompute/`: an independent recompute of the decision closure's tables from raw receipts (`recompute_2a.py`, both
  outputs and `RECONCILE-DC.md`); lines and keys on the cross-engine arm are removed.

Not published (local only): reply and reasoning texts, launch logs, the staging drafts written for this site, and
`recompute/recompute_2b.py` (the task-table recompute script, which also reads the cross-engine arm).

Public files are sanitised copies: local paths, machine and tool names and housekeeping lines are replaced, and the listed edits are applied, so their sha256 differ from the hashes in `protocol/FROZEN.json`; the export keeps a log of every edit and its reason.
