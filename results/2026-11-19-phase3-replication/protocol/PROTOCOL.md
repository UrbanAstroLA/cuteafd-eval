# Pre-Registered Protocol: Phase 3 Replication (`2026-11-19-phase3-replication`)

**Label: replication of a two-pass difference read after the data. Expect regression toward the mean.**

**Status:** frozen before any request (`FROZEN.json`, `0444`; sha256 of this file, the orchestrator, the analysis
script and every driver). The first request's wall-clock time is recorded in `tasks/<arm>/m1/single-rep<r>/report.json`
(`started`) and in `logs/run.log`; both must be later than `FROZEN.json` `frozen_at`.

**Scope and segregation:** self-contained study directory `<runs>/2026-11-19-phase3-replication`. Reads
`<runs>/2026-11-18-decision-closure` (reps 0–1 receipts, drivers), `<runs>/2026-11-10-context-probe`
(items, `anchor` receipts) and `<run>/stage0/drivers/client.py` strictly read-only.
Writes nothing outside this directory. Makes zero edits to `<contrib>`, `<data>/config`, `<recipes>`,
`<stacks>` or any earlier `<runs>/2026-*` directory.

---

## 1. Question

`2026-11-18-decision-closure` Stage 2B (reps 0–1) found `kdaoff-best` at `0.881` on the 60 graded `128k` items against
the 4-rep `anchor` at `0.918`, concentrated in `ledger`, and Gate 1(a) was not met (pooled `kdaoff-best - anchor`
unadjusted `[-0.040, -0.001]`; `m = 4` Bonferroni `[-0.045, +0.004]`). Two-thirds of the `128k` `ledger` gap was three
unfinished replies (`ledger-104` rep 1 cap, `ledger-105` rep 1 cap, `ledger-119` rep 0 repetition abort). The only
factors separating `kdaoff-best` from `anchor` are FP8 head, FP8 MLA/FFN prefill and `FP8_SCALES=best`;
`row128-best-partials` carries all three and showed no dip (`0.916`). The economical reading is noise. This study adds
reps 2 and 3 on both new arms so that every CuteAFD contrast is 4-rep against 4-rep.

This is a replication of a difference that was noticed after the data were in. The result is expected to move toward the
anchor; that expectation is stated here so it cannot be presented afterwards as a finding.

## 2. Design (identical to decision-closure Stage 2B except the rep numbers)

| Element | Value | Source |
|---|---|---|
| Arms | `kdaoff-best`, `row128-best-partials` | decision-closure `run_step2.sh` `cute_arm_cfg` |
| Engine / stack | CuteAFD `v5.0.0`, `<stacks>/cuteafd-v5`, `serve` form (no bench key, no probe dumps) | same |
| Launch, `kdaoff-best` | `./run.sh --config local/glm53-flash-exl3-k4-core-k6-bf16core-2rtx.config --set GLM5_FLASH_KDA_FP8=off --set FP8_SCALES=best` | `logs/step2.log` 15:54:56 |
| Launch, `row128-best-partials` | `./run.sh --config local/glm53-flash-exl3-k4-core-k6-bf16core-2rtx.config --set GLM5_FLASH_KDA_SPLIT=partials --set FP8_SCALES=best` | `logs/step2.log` 17:22:39 |
| Launch gate | `drivers/check_launch_dc.py --arm <arm> --form serve` must pass (image digest `6194637e…`, argv, `kda_fp8`, `head`, `fp8_prefill`, `fp8_scales`, pool range) before any request | copied unchanged |
| Items | `<runs>/2026-11-10-context-probe/items/measured` (60 items: 20 `ledger`, 20 `join`, 20 `trace`), per-item sha256 verified | `FROZEN.json` external input |
| Lengths | `4k`, `128k` (127K rendered tokens) — 120 requests per rep | same |
| Reps | **2 and 3** (run tag `m1`, one container launch per arm, both reps inside it, as reps 0–1 ran inside `m0`) | this study |
| Seeds | `seed_for("single", rep, family, index, length)` with `SALT = "CONTEXT-PROBE-2026-11-10"`, `SEED_BASE 900_000_000`; rep 2 → `902…`, rep 3 → `903…`, which are the seeds the historical 4-rep arms (`anchor`, `hqa`, `compact`, `exlr8-k4`, `k325-fp8`, `core-fp8`, `fp8c`, `k325-fp8c`) used for their reps 2–3 | `probelib_dc.py` |
| Sampling | `temperature 1.0`, `top_p 0.95`, `top_k -1`, `seed` per request, `chat_template_kwargs {enable_thinking: true, clear_thinking: false}` | `probelib_dc.py` |
| `max_tokens` | `32768` | same |
| Concurrency | `8` | same |
| Driver | `drivers/run_tasks_dc.py --arm <arm> --run-tag m1 --set measured --rep <2|3> --lengths 4k 128k --concurrency 8 --max-tokens 32768` | copied unchanged; sha256 in `drivers/SOURCE-SHA256.txt` |
| Scoring | `drivers/tasklib_dc.py` (vendored verbatim from 2026-11-10), per-field exact match; unfinished replies (`cap`, `repetition`) score 0 | same |
| Order | `kdaoff-best` (rep 2, rep 3) → `row128-best-partials` (rep 2, rep 3) → restore the machine's usual serving setup | `run_replication.sh` |

**Pre-request checks:** the machine's usual serving setup (`<serving-recipe>`,
`127.0.0.1:8001`) is stopped by the stack's own `stop.sh`; GPUs are checked with `nvidia-smi --query-compute-apps`
after excluding the known desktop/graphics clients (`nvidia-smi --query-compute-apps` does not list graphics clients,
so the full `nvidia-smi` memory column is also recorded in `logs/nvidia-smi-before-<tag>.txt`).

**Restore:** at the end, and on any error or signal exit, `restore_standing_vllm` — copied verbatim from
decision-closure `run_step2.sh` — restarts the machine's usual serving setup from its recipe, waits for `container is ready`, and
sends a real chat request (`Reply with the single word: ready`). The orchestrator then sends a second independent
request and records the reply in `logs/run.log`. Restore failure is reported, not improvised around.

**Budget:** `~1.45 h` per arm (decision-closure measured `87.6` and `85.9 min` for 240 requests), `~3.0 h` total plus
`~0.1 h` restore. Runs detached under `systemd-run --user` in its own cgroup.

## 3. Analysis (`drivers/analyze_replication.py`, frozen)

- **Receipts:** reps 0–1 are read **by pointer** from
  `<runs>/2026-11-18-decision-closure/tasks/<arm>/m0/single-rep{0,1}/requests.jsonl` (sha256 of each recorded in
  the summary; nothing copied). Reps 2–3 from this study's `tasks/<arm>/m1/single-rep{2,3}/`. `anchor` reps 0–3 from
  `<runs>/2026-11-10-context-probe/tasks/anchor/m0/`. `core-fp8` and `fp8c` reps 0–3 from
  `<runs>/2026-11-15-fp8-core-contrasts/tasks/` (secondary only).
- **Estimator:** exactly `analyze_tasks_dc.py`'s Amendment-1 primary — item is the unit (`n = 60` per length), each
  item's score is the mean field score over all reps within the arm, paired difference `item_mean(B) - item_mean(A)`,
  10,000-draw item bootstrap with `random.Random(5)` over items sorted by id, percentile interval; the functions are
  imported from the copied module so the arithmetic cannot drift. Pooled = equal weight per length. Bonferroni `m = 4`
  interval = `(1 - 0.05/4)` percentile interval, as in the source module.
- **Finished-only and unfinished counts** are reported beside every item-paired number: per arm × length × rep
  (`cap` / `repetition` counts) and a finished-only field score; also the item-paired contrast restricted to
  (item, length) cells where every rep of both arms finished, labelled as conditional and exploratory.
- **Descriptive metrics** per arm × length × rep: median reasoning chars, median completion tokens, finish classes,
  field score, all-fields-correct fraction, median decode tok/s, median TTFT.
- **Rep-2/3-only block:** the new reps' own 128k and 4k scores are also shown alone, so a reader can see whether the
  replication alone reproduces the dip (descriptive; the pre-stated read is the 4-rep estimate).

### 3.1 Primary endpoint and pre-stated read

Primary endpoint: **`kdaoff-best − anchor` at `128k`, 4-rep vs 4-rep, all-rep item-paired.** One pre-specified
endpoint, so the read is on its **unadjusted 95% interval**; the `m = 4` interval is shown beside it.

- Interval spans 0 → **"not separated from noise"**; written as `not detected; rules out outside [lo, hi]`.
- Interval excludes 0 → write **"indicated"** and **propose** (do not run) an FP8-head / FP8-prefill ablation for
  maintainer approval: two arms on `BF16core`, `FP8_SCALES=best`, `KDA_FP8=off`, one with `FP8_HEAD=off` only and one
  with `FP8_PREFILL=off` only, same 60 items × `4k`+`128k` × 4 reps, same seeds. No GPU is used for it in this study.

Also reported, labelled secondary: the same contrast pooled, at `4k`, and `128k − 4k`, and Gate 1(a) re-evaluated
with 4 reps (`pooled` unadjusted lower bound vs `−0.030`; `128k − 4k` interval).

### 3.2 Secondary: `row128-best-partials − kdaoff-best`, 4 vs 4

Pooled, `4k`, `128k`, `128k − 4k`, each with the unadjusted 95% and the Bonferroni `m = 4` interval, same wording rule.
`row128-best-partials − anchor` and `row128-best-partials − core-fp8` are reported alongside at 4 vs 4 for context.

### 3.3 What this study cannot show

It cannot attribute any `kdaoff-best` difference to one of its three factors (head, prefill, scales); that is the
ablation it may propose. It says nothing about `vllm-k4` (not re-run). It inherits the family-specific, tokenizer-
specific nature of the fixtures: numbers are not comparable across model families.
