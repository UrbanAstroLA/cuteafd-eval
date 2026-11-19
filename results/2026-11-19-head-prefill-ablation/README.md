# FP8 head and FP8 prefill, one at a time, on CuteAFD v5.0.0 (2026-11-19)

Follows [`results/2026-11-19-phase3-replication`](../2026-11-19-phase3-replication/), where kdaoff-best scored 0.031 below anchor at 127K over four passes.
kdaoff-best differs from anchor in three settings: FP8 head, FP8 (W8A8) MLA/FFN prefill and the best scale rule. This
run switches the head off (`headoff-best`) or the prefill off (`prefilloff-best`), one at a time, four passes each on the
same 60 items and seeds, and reads both against kdaoff-best (m = 2) under a rule written before the first request.

- `REPORT.md`: the report as written, with one sentence reworded (a post hoc note kept, without a follow-up) and the
  local file list removed. `SUMMARY.json`: every number the findings cite.
- `protocol/`: the protocol and its hash manifest. `analysis/samples.csv`: one row per request; no text.
- `code/`: the drivers (five byte-identical to the decision closure's, `SOURCE-SHA256.txt`), the run and freeze scripts.

Not published: reply and reasoning texts, launch logs.

Public files are sanitised copies: local paths, machine and tool names and housekeeping lines are replaced, and the listed edits are applied, so their sha256 differ from the hashes in `protocol/FROZEN.json`; the export keeps a log of every edit and its reason.
