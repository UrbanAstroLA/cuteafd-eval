# CuteAFD v5.0.0 to v6.0.0 on the HQA weights (2026-11-19/20)

Measured on CuteAFD v6.0.0, paired against CuteAFD v5.0.0 receipts of
[`results/2026-11-10-context-probe`](../2026-11-10-context-probe/) (its `hqa` and `anchor` task passes 0-3 and BF16
scores, read by pointer and not copied here). v6.0.0 refuses the published HQA checkpoint; the arms `v6-hqa` and
`v6-hqa-fp8att` serve the same weight files through a local overlay with two manifest keys removed
([`results/2026-11-19-v6-scoping`](../2026-11-19-v6-scoping/), `stage0/CHECKS.md`).

- `RESULTS.md`: the result as written, with the pre-stated read. `SUMMARY.json`: every number the findings cite
  (from `code/drivers/analyze_bridge.py`).
- `protocol/`: the protocol and its hash manifest (frozen before the first request).
- `analysis/samples.csv`: one row per graded request of the three v6 arms (no text).
- `bf16ref/`: distance-from-BF16 score, pair, validation and rows-equal files, and the scorer logs. Pair files named
  `<A>-vs-<B>` store B − A; the v5.0.0 side of a cross-engine pair is the context probe's published row file.
- `code/`: the run script, the freeze script and the drivers (`SOURCE-SHA256.txt` lists the copied ones);
  `configs/`: the launch configs.
- `logs/`: each launch's parsed launch check (`logs/launch/*.launch.json`), `/v1/bench/status`, the smoke reply,
  GPU memory before each launch (reduced), and the launch, gate, scoring and task lines of the run log
  (`logs/run-steps.log`, which holds the first-request times the protocol refers to as `logs/run.log`).

Reading notes:
- The pre-stated read is **borderline**: the rule's row "a T bound within 0.005 of 0" fired, because the 4K
  interval at m = 2 is [−0.0042, +0.0104] for v6-hqa − v5-hqa (estimate +0.0026), and its lower bound lies within 0.005
  of 0 (the rule takes the bound nearer 0). It is stated as the frozen rule produced it.
- In `SUMMARY.json`, `contrast()` labels `reps_a` / `reps_b` by argument position (the subtrahend first), not in the
  order of `direction`; the estimates follow `direction` (B − A as written there). Noted in `RESULTS.md`.
- v6.0.0 scores prefill in streamed mode only and v5.0.0 scored it in full; in every v6 − v5 distance this is not
  separable from v6.0.0's prefill-kernel change. The v5.0.0 passes ran on 2026-11-10 with four lengths per pass, so
  the co-running batch differs in every v6 − v5 task contrast.
- Per-request speed is reported descriptively, not as a controlled comparison: per arm, length and pass, the median decode rate and time to first token at concurrency 8, in the context run's `analysis/SPEED.json` (written at publication by `analysis/speed_summary.py` from each run's `analysis/samples.csv`). The draft policy differs between the engines (`analysis/draft-policy-lines.txt` in the context run: v5.0.0 adaptive draft length, logged as `draft length policy selected mode="simple"`; v6.0.0 `draft policy policy=history block=7`); no cause of a rate difference has been tested.
- `logs/launch/v6-bf16core-serve-012553.weights.txt`: the loader's weight-validation line and the dual-format entry of
  each memory-ledger report of the v6-bf16core serve launch.
- Distance from BF16 on the fidelity set is the mean over its 15,104 generated-token positions (of 32,768 rows), in 53
  windows.

Labels used in the protocols and in `RESULTS.md`, which were written for the run and are published as written:
- *Stage 0 / 0b*: [`results/2026-11-19-v6-scoping`](../2026-11-19-v6-scoping/). *Stage 1*, the bridge (run tag `b0`):
  [`results/2026-11-19-v6-bridge`](../2026-11-19-v6-bridge/). *Stage 2*: the follow-up the bridge's read called for;
  *Stage 2 #1* (run tag `c0`): [`results/2026-11-20-v6-context`](../2026-11-20-v6-context/). *Stage 2 #2 to #5* and
  *scoping §4*: further items, not run (the v6 page lists them under "Not yet measured").
- *Decision-closure Amendment-1*: the task estimator of
  [`results/2026-11-18-decision-closure`](../2026-11-18-decision-closure/) (`protocol/AMENDMENT-1.md`), imported unchanged.
- *c45*: correction c45 on the site's audit page.
- *Decode tier* (bridge): `ATTENTION_PRECISION` bf16 (the v6.0.0 default) against fp8. Gate 6 shows that score-mode
  prefill rows do not change with it; in serve mode, prefill, decode and verification are not separated.
- *SparkNest store*, *user unit `sparknestd`*: the one-host content-addressed store from which CuteAFD loads native
  EXLR8 experts, as in the v5.0.0 context probe. *systemd-run --user*: how the run was detached on the machine.
  *Two real requests*: two requests to the machine's usual serving setup after it was restored, outside the measurement.

Not published: P-A dump shards, P-B dumps, per-position rows (`*.rows.npz`), per-record and CLI receipts over 2 MB,
reply texts, full server logs, telemetry, the benchmark key.

Public files are sanitised copies: local paths, machine and tool names and housekeeping lines are replaced, and the listed edits are applied, so their sha256 differ from the hashes in `protocol/FROZEN.json`; the export keeps a log of every edit and its reason.
