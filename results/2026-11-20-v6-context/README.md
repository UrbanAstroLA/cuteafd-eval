# CuteAFD v6.0.0: the 4K to 127K drop and four configurations against the v6 anchor (2026-11-20)

Measured on CuteAFD v6.0.0. Asks whether the accuracy drop from 4K to 127K seen on v5.0.0 is present on v6.0.0, and
whether any of three configurations separates from the v6.0.0 BF16-core anchor. New here: `v6-k6compact` (the
published K4-Core-K6, the same tensors v5.0.0's compact mode served), `v6-exlr8-k4`, and passes 2-3 of `v6-bf16core`.
Passes 0-3 of `v6-hqa` and passes 0-1 of `v6-bf16core` are read from
[`results/2026-11-19-v6-bridge`](../2026-11-19-v6-bridge/); the v5.0.0 comparators from
[`results/2026-11-10-context-probe`](../2026-11-10-context-probe/) (by pointer, not copied).

- `RESULTS.md`: the result as written, with the pre-stated reads. `SUMMARY.json`: every number the findings cite
  (from `code/drivers/analyze_context.py`).
- `protocol/`: the protocol and its hash manifest (frozen before the first request; it also hashes every reused
  receipt).
- `analysis/samples.csv`: one row per graded request of this run's passes (no text).
- `bf16ref/`: distance-from-BF16 score and pair files, and the scorer logs (pair files `<A>-vs-<B>` store B − A).
- `code/`, `configs/`, `logs/` as in the bridge run; `logs/launch/v6-exlr8-k4-score-075018.start.log` is the
  first EXLR8 probe launch, which failed before the store route was set (protocol §3).

Reading notes:
- The reused bridge passes were read before this protocol was frozen (protocol §2).
- `v6-bf16core` mixes passes from two launches on 2026-11-20 (01:27-03:01 in the bridge run, 15:27-17:02 here); the
  protocol's §5.2 says "two days", which is not accurate: both launches were on 2026-11-20.
- Finished-only scores are descriptive and conditional on finishing.
- v6.0.0 scores prefill in streamed mode only and v5.0.0 scored it in full; in every v6 − v5 distance this is not
  separable from v6.0.0's prefill-kernel change. The v5.0.0 passes ran on 2026-11-10 with four lengths per pass, so
  the co-running batch differs in every v6 − v5 task contrast.
- Per-request speed is reported descriptively, not as a controlled comparison: per arm, length and pass, the median decode rate and time to first token at concurrency 8, in the context run's `analysis/SPEED.json` (written at publication by `analysis/speed_summary.py` from each run's `analysis/samples.csv`). The draft policy differs between the engines (`analysis/draft-policy-lines.txt` in the context run: v5.0.0 adaptive draft length, logged as `draft length policy selected mode="simple"`; v6.0.0 `draft policy policy=history block=7`); no cause of a rate difference has been tested.
- `logs/launch/v6-bf16core-serve-152551.weights.txt`: the loader's weight-validation line and the dual-format entry of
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

Not published: P-A dump shards, P-B dumps, per-position rows, per-record and CLI receipts over 2 MB, reply texts,
full server logs, telemetry, the benchmark key.

Public files are sanitised copies: local paths, machine and tool names and housekeeping lines are replaced, and the listed edits are applied, so their sha256 differ from the hashes in `protocol/FROZEN.json`; the export keeps a log of every edit and its reason.
