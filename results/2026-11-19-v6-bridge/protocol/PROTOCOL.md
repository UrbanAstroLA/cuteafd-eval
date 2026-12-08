# Protocol: CuteAFD v5 → v6 bridge on HQA (`2026-11-19-v6-bridge`)

**Status:** GPU time approved by the maintainer on 2026-11-19. Before the first request, `FROZEN.json` (0444)
records the sha256 of this file, the orchestrator, the analysis script, the launch-check wrapper and the copied drivers.
The first-request time in `logs/run.log` must be later than `frozen_at`.

**Scope:** a self-contained directory. It reads the following strictly read-only:
- `2026-11-10-context-probe`: items, `hqa` and `anchor` task reps 0–3, and the `bf16ref` P-A/P-B rows;
- `2026-11-18-decision-closure`: the drivers and the Amendment-1 estimator;
- `2026-11-19-v6-scoping/stage0`: `check_launch_v6.py`.

It writes nothing outside this directory except the stop and restore of the machine's usual serving setup.

## 1. Question

Do our v5.0.0 measurements on the HQA checkpoint carry over to v6.0.0? This decides whether Stage 2 can pair v6 arms
against existing v5 receipts, or must re-measure every comparator on v6. Published data is already scoped to ≤ v5.0.0,
so no published number depends on the answer.

On HQA, v6 changes four things at once:
- MLA prefill kernel: `e4m3-p2` → `e4m3-q2p2`;
- KDA chunked-prefill beta rounded to BF16;
- sparse-MLA decode tier: FP8-QK → BF16 (`ATTENTION_PRECISION=bf16`);
- speculation policy: adaptive → `history`.

Prefill scoring is also streamed only, which applies to P-A/P-B only. KDA and head stay native K6 on HQA under both
engines, so HQA is the checkpoint least changed by v6 defaults.

Stated in advance: four task passes give 128K half-widths of about 0.03. Shifts smaller than that will be neither shown
nor excluded.

## 2. Arms

| Arm | Checkpoint | Settings | Work |
|---|---|---|---|
| `v6-hqa` | overlay `derived/…-K4-Core-K6-HQA-noview` @1080e0af (same files as HQA e0ecc3d5, two manifest keys removed) | v6 defaults; `KV_MAX_TOKENS=2097152` (= v5 hqa pool) | P-A + P-B (r0); tasks reps 0–3; P-B r1 in a separate launch |
| `v6-hqa-fp8att` | same | `ATTENTION_PRECISION=fp8`, `KV_MAX_TOKENS=2097152` | P-B r0; tasks reps 0–1 |
| `v6-bf16core` | derived BF16core @049c0180 | v6 defaults (every core matrix BF16); `KV_MAX_TOKENS` default (planner 1.64M) | P-A + P-B (r0); tasks reps 0–1 |

Comparators are referenced by pointer, not copied:
- `v5-hqa`: tasks `context-probe/tasks/hqa/m0` reps 0–3; P-A/P-B `context-probe/bf16ref/scores/{pa,pb}/*hqa*`.
- `v5-anchor`: tasks `context-probe/tasks/anchor/m0` reps 0–3; P-A/P-B likewise.

v5 anchor ran MLA/FFN as FP8 W8A16 copies (c45). v6 BF16core runs them in BF16, so `v6-bf16core − v5-anchor`
measures the anchor redefinition. It is not an engine-only effect.

Removed from the scoping draft:
- **Row128 scoring arm:** moved to Stage 2 #2.
- **c1/c4 speed block:** moved to Stage 2 #4. No v5 hqa speed receipt exists to pair against, and same-day speed
  pairing needs a v5 launch.

## 3. Fixed settings

| Element | Value |
|---|---|
| Stack | `<stacks>/cuteafd-v6`, branch `local-v6` @19f5b9096; launcher unmodified except the infiniband guard |
| Image | `cuteafd-coordinator:v6.0.0@sha256:f2bd29c7…` |
| Score launches | `*-score.config` (`ENABLE_BENCH=on`, `PREFIX_CACHE_ENTRIES=0`) |
| Task launches | `*.config` (serve form) |
| P-B | the v6 binary's `cuteafd bench fidelity run --tier full --score-path prefill`; same dataset config and revision as v5 (`glm5_flash-v2_20261005_bf16root` @a7e7d1b4) |
| P-A | the v6 copy of `scripts/bench/glmf-teacher-kl.py` with the v5 `pa` plan |
| Scorers | `stage0/scorers` `score_pa.py` / `score_pb.py` / `validate_pb.py`, unchanged |
| Items | `context-probe/items/measured`: 60 items (20 join / 20 ledger / 20 trace) at `4k` and `128k`; per-item sha256 verified |
| Seeds and sampling | `seed_for("single", rep, …)`, salt `CONTEXT-PROBE-2026-11-10`: per item and rep, the same seeds as the v5 reps. T 1.0, top_p 0.95, top_k −1, `max_tokens 32768`, concurrency 8, thinking on, `clear_thinking false` |
| Driver | `run_tasks_dc.py`, `tasklib_dc.py`, byte-identical copies (sha in `drivers/SOURCE-SHA256.txt`); run tag `b0` |
| Scoring | unfinished replies (`cap`, `repetition`) score 0 |
| Loop abort | v6 default; unchanged from v5 (same `repeat_guard.rs` blob). Stage 0b's 65.7K map-cap miss cannot bind at `max_tokens 32768` |

## 4. Gates

Gates 1–3 stop the run: on failure, the machine's usual serving setup is restored and the maintainer is told. Gates 4–6 are checked in the analysis
and reported with the result.

1. **Pre-request.** The machine's usual serving setup is stopped with its `stop.sh`. Nothing else is on the GPUs: `--query-compute-apps`
   plus the full `nvidia-smi` saved, because graphics clients are not listed.
2. **Launch check.** `check_launch_v6.py` runs with arms from `drivers/arms.json`. It checks:
   - the image digest;
   - core view `original`;
   - on the hqa arms, coordinator weights 4.49–4.51 GiB: v5 hqa logged 4.50 GiB with BF16 `q_b`/`o`, and v5 compact
     3.24 GiB. The probe logged 4.496;
   - KDA off; `fp8_head="false"`; head K6 on the hqa arms (recorded on BF16core);
   - the attention precision, in argv and in the `resolved attention precision … effective=` line;
   - draft policy `history`, in the log;
   - the pool: 2,097,152 on hqa arms; ≥ 1,318,400 (v5 anchor's, which held 8 × 127K) on BF16core.

   Before the freeze, a probe launch (`run_bridge.sh probe`: `v6-hqa` score form, no requests) verifies the checker's
   patterns against a real v6 log. The expected values in `arms.json` are taken from it and then frozen.
3. **Smoke.** `/v1/bench/status` reports `prefill_scoring=streamed`. One request (`7 × 6`) returns a correct answer.
4. **Parity.** Prompt tokens are equal on every v6/v5 item pair, at both lengths.
5. **P-B repeat floor.** `v6-hqa` r0 against r1, two launches. Expected bit-equal, as on v5. If not, the floor is
   reported, and S uses the r0/r1 mean of the point with the union of the two intervals.
6. **Decode-tier separation.** `v6-hqa-fp8att` P-B r0 against `v6-hqa` P-B r0 must be row-hash-equal. The prefill path
   should not see the decode tier. If not, the decomposition in §5 is void and is reported as such.

## 5. Analysis (`drivers/analyze_bridge.py`, frozen)

**Tasks.** The decision-closure Amendment-1 estimator, imported unchanged:
- the item is the unit (n = 60 per length), and an item's score is its mean over all reps within the arm;
- contrasts are paired `item_mean(B) − item_mean(A)`;
- 10,000-draw item bootstrap, `random.Random(5)`, percentile interval;
- pooled = equal weight per length.

Beside every number, report finished-only results and unfinished counts by family, and the contrast restricted to
cells that finished in every rep (exploratory).

**Static.** Report paired row-bootstrap dKL with a 95% interval, P-A and P-B, as in v5's `score_pb.py pair`.

**Primary.** Family m = 2, read on the Bonferroni (97.5%) interval:
1. `v6-hqa − v5-hqa` at 128K;
2. `v6-hqa − v5-hqa` at 4K.

**Gate statistic, not in the family:** P-B dKL, `v6-hqa − v5-hqa` (r0 against r0).

**Secondary (unadjusted 95%):**
- `v6-hqa − v6-hqa-fp8att` at 4K, 128K and 128K−4K: the decode tier alone;
- `v6-hqa-fp8att − v5-hqa`: the engine change without the decode tier (prefill kernel, KDA beta, speculation; not separable);
- `v6-bf16core − v5-anchor`: tasks, P-A and P-B;
- `v6-bf16core − v6-hqa`: tasks, the v6 counterpart of v5's `anchor − hqa`;
- `v6-hqa − v5-hqa`: pooled and 128K−4K; P-A dKL.

**Descriptive:**
- per arm × length × rep: finish classes (`stop` / `cap` / `repetition`), reasoning chars, completion tokens, decode
  tok/s at c8, TTFT;
- unfinished counts in `ledger` at 128K: the v5 127K-drop signal.

Wording rule: an interval that includes 0 is written "not detected; rules out outside [lo, hi]". Never "no effect".

### 5.1 Bridge read (implemented verbatim in `bridge_read()`)

Let:
- S = P-B dKL `v6-hqa − v5-hqa` (point and 95% interval);
- T128 and T4 = the primary task intervals (97.5%).

| Pattern | Read |
|---|---|
| a T bound within 0.005 of 0, or \|S\| ≤ 0.002 with S's interval excluding 0 | **borderline**, reported as such; Stage 2 re-measures its comparators on v6 |
| \|S\| ≤ 0.002 (S's interval includes 0), and T128 and T4 both include 0 | **carries over at this power**: Stage 2 may pair v6 arms against v5 receipts, with the T bounds stated as the limit |
| \|S\| > 0.002 and S's interval excludes 0; T128 and T4 both include 0 | **static shift only**: v5 task numbers pair at task power, v5 KL numbers do not; Stage 2 re-scores statically on v6 |
| T128 or T4 excludes 0 | **v6 is a new baseline**: Stage 2 re-measures every comparator on v6; v5 numbers stay v5-scoped |
| anything else | **unanticipated**, reported as such |

The secondary decomposition (decode tier against the rest) is reported whatever the read. It ranks no arm and names no
winner. Follow-up GPU work is for the maintainer.

### 5.2 Limits stated in advance
- The prefill kernel, KDA beta and speculation change together; v6 has no switch to separate them.
- Streamed against full prefill scoring is confounded with the kernel change in S.
- Same checkpoint bytes, but metadata differ (overlay against published).
- One item set, one model family.
- Cross-engine task pairs use byte-identical prompts (gate 4) and the same chat template (blob 14180451).
- v5's reps ran 2026-11-10; this is not a same-day pairing.
- v5 reps ran four lengths per pass (4K/16K/64K/128K) and v6 runs two, so the co-running batch differs. The head/prefill ablation had the same mismatch against `anchor`.

## 6. Order, budget, restore

| Step | Launch | Work | Estimate |
|---|---|---|---|
| 1 | `v6-hqa` score | gates 1–3, P-A, P-B r0 | 0.3 h |
| 2 | `v6-hqa` serve | tasks reps 0–3 | 3.0 h |
| 3 | `v6-hqa` score | P-B r1 | 0.2 h |
| 4 | `v6-hqa-fp8att` score | P-B r0 (gate 6) | 0.2 h |
| 5 | `v6-hqa-fp8att` serve | tasks reps 0–1 | 1.5 h |
| 6 | `v6-bf16core` score | P-A, P-B r0 | 0.3 h |
| 7 | `v6-bf16core` serve | tasks reps 0–1 | 1.5 h |
| — | restore | the machine's usual serving setup, then two real requests | 0.1 h |

- **Total:** about 7.1 GPU-h, wall about 7.5 h.
- **Disk:** about 150 GB of dumps; 1,013 GB is free. The dumps are listed for maintainer rm after scoring.
- **Job control:** detached under `systemd-run --user`.
- **Restore:** `restore_standing_vllm` is the same as decision-closure `run_step2.sh` (from the recipe, wait for ready,
  real request), plus an independent second request. It runs on completion and on every error or signal exit.
- **Analysis:** CPU-only after restore.
