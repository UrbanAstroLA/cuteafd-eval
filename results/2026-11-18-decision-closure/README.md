# Weight grids, multi-turn history and two BF16-core configurations on CuteAFD v5.0.0 (2026-11-18)

Three questions on CuteAFD v5.0.0 with two RTX PRO 6000. (M) Which of GLM-5.3-Flash's non-expert matrices already sit
on an FP8 grid, and under which scale rule: a CPU audit of the BF16-core and HQA checkpoints. (T) Does history written
by the model's own decode steps, or Row128 FP8 KDA, move the next turn's opening distribution as a conversation grows to
about 90K tokens: four arms, six conversations, full-vocabulary rows. (L) Do kdaoff-best and row128-best-partials keep
anchor's graded accuracy at 4K and 127K: two passes each on the 60 items of
[`results/2026-11-10-context-probe`](../2026-11-10-context-probe/), whose arms are read unchanged. Two further passes of
both arms are in [`results/2026-11-19-phase3-replication`](../2026-11-19-phase3-replication/).

- `REPORT.md`: the report as written at the end of the run, with local housekeeping removed, three 127K intervals
  corrected to the run's own summary JSON (marked ¹) and every cross-engine line removed (marked).
  Its §5.2 reading of kdaoff-best at 127K ("not separated from noise", two passes) is followed by the four-pass reading
  in [`results/2026-11-19-phase3-replication`](../2026-11-19-phase3-replication/).
- `protocol/`: the protocol and amendment 1, with the hash manifests frozen before each stage.
- `analysis/`: `STAGE2B_TASKS_SUMMARY.json` (graded tasks; cross-engine keys removed), `TURNCHECK_V2_SUMMARY.json`
  (multi-turn check), `samples.csv` (one row per graded request; no text).
- `weights/`: the weight-grid audit (`scale_audit.json` and the per-tensor reports it summarises) and its script.
- `code/`: the drivers and the stage script.
- `uploaded-not-analysed/vllm-k4-samples.csv`: per-request rows of the run's cross-engine arm (vLLM fork v0.9.2 serving
  brandonmusic/GLM-5.3-Flash-tr3-4bpw, two launches). Uploaded, not analysed: no finding, judgement or page on this
  site reads it. The pre-registered m = 4 family included one contrast against this arm; it is not reported here.

Not published: reply, reasoning and conversation texts, probe receipts and log-probability dumps, launch logs.

Public files are sanitised copies: local paths, machine and tool names and housekeeping lines are replaced, and the listed edits are applied, so their sha256 differ from the hashes in `protocol/FROZEN.json`; the export keeps a log of every edit and its reason.
