# Replication report (`2026-11-19-phase3-replication`)

**Label: replication of a two-pass difference read after the data; regression toward the mean was expected and written down before any request.**

- Protocol frozen `2026-11-18T22:03:57-0800` (`FROZEN.json`, 0444). First request `2026-11-18T22:06:13-0800`
  (kdaoff-best rep 2 driver start). Last request finished `2026-11-19T00:59:33`. The machine's usual serving setup restored and verified
  by two real requests at `01:05:36` (`reply='ready'`; `7×6 → '42'`). Engines active 2.93 h wall; 480 requests, 0 errors,
  all 4 launches passed `check_launch_dc.py` (kdaoff-best pool 2,025,472; row128-best-partials 2,097,152).
- Reps 2–3 use the seeds the historical arms used for their reps 2–3 (verified against anchor receipts before the
  freeze); prompt-token parity exact on all 240 pairs per length.
- Analysis: `drivers/analyze_replication.py` → `analysis/REPLICATION_SUMMARY.json`; estimator functions imported
  unchanged from decision-closure `analyze_tasks_dc.py`; reps 0–1 read by pointer (sha256 recorded).

## Pre-stated read (PROTOCOL §3.1)

Primary endpoint: **kdaoff-best − anchor at 128K, 4 reps vs 4 reps, item-paired.**

| | estimate | unadjusted 95% | m = 4 Bonferroni |
|---|---:|---|---|
| 128K (primary) | **−0.0312** | **[−0.065, −0.001]** | [−0.074, +0.007] |
| pooled 4K+128K | −0.0174 | [−0.034, −0.002] | [−0.040, +0.002] |
| 4K | −0.0036 | [−0.011, +0.004] | [−0.013, +0.006] |
| 128K − 4K | −0.0276 | [−0.062, +0.005] | [−0.074, +0.013] |

**The unadjusted interval excludes 0 by 0.0005 → by the pre-stated rule the read is "indicated", not "not separated
from noise".** The m = 4 interval spans 0. The difference did not fully regress: the new reps alone give −0.041
[−0.093, +0.007] at 128K (rep 2 0.881, rep 3 0.902 against anchor's rep 2 0.923, rep 3 0.942), same direction, not
detected on their own. *[Added in the published copy: this pairs kdaoff-best passes 2-3 with anchor's seed-matched passes 2-3 from 2026-11-10 (same seeds per pass; anchor ran no new passes). Anchor's four passes at 128K scored 0.875, 0.931, 0.923 and 0.942, so its passes 2-3 include its highest. Against all four anchor passes, kdaoff-best passes 2-3 give -0.026 [-0.074, +0.018] (exploratory sensitivity added after the run: analysis/SENSITIVITY_NEW_PASSES.json).]*

Per the protocol, the consequence is a **proposal, not a run**: an FP8-head / FP8-prefill ablation for maintainer
approval — two arms on `BF16core`, `FP8_SCALES=best`, `KDA_FP8=off`: (a) `FP8_HEAD=off` only, (b) `FP8_PREFILL=off`
only; same 60 items × {4K, 128K} × 4 reps, same seeds (~6 h GPU). It would separate the three factors that distinguish
kdaoff-best from anchor. **Not run here; no GPU time used for it.**

Gate 1(a) re-evaluated with 4 reps: pooled lower bound −0.034 < −0.030 → still not met; 128K−4K spans 0.

## Where the difference sits (descriptive, beside the rule)

| arm (4 reps) | 128K ITT [CI] | fin-only | unfinished /240 (cap / rep) | join / ledger / trace | 4K ITT |
|---|---|---:|---:|---|---:|
| anchor | 0.9177 [0.889, 0.944] | 0.9453 | 7 (5/2) | .945 / .839 / .969 | 0.9854 |
| kdaoff-best | **0.8865** [0.848, 0.921] | 0.9290 | **11 (9/2)** | .939 / **.767** / .953 | 0.9818 |
| row128-best-partials | 0.9130 [0.890, 0.935] | 0.9324 | 5 (4/1) | .953 / .848 / .938 | 0.9786 |
| core-fp8 | 0.9156 [0.888, 0.941] | 0.9391 | 6 (6/0) | .950 / .831 / .966 | 0.9792 |
| fp8c | 0.9276 [0.904, 0.949] | 0.9433 | 4 (4/0) | .967 / .852 / .964 | 0.9807 |

kdaoff-best per rep at 128K: 0.883 (2 unf), 0.879 (3), 0.881 (5), 0.902 (1). Ledger-only 128K contrast vs anchor
(exploratory, n = 20): −0.072 [−0.131, −0.014]. Restricting to (item, length) cells where every rep of both arms
finished (47 of 60 at 128K; conditional on finishing, exploratory): −0.014 [−0.033, +0.003], not detected. So the
kdaoff-best − anchor difference is carried mostly by its extra unfinished replies (11 vs 7 at 128K, 9 caps) and sits in
the ledger family; the finished replies are within a few thousandths. Reasoning length at 128K (median chars):
kdaoff-best 8.9K / 10.2K / 11.8K / 12.7K per rep vs anchor 11.5K / 10.9K / 10.2K / 9.9K; decode 33–37 tok/s vs anchor
38–41; TTFT 21.2–21.5 s on both.

## Secondary (PROTOCOL §3.2), 4 vs 4

| contrast | pooled | 4K | 128K | 128K − 4K |
|---|---|---|---|---|
| row128-best-partials − kdaoff-best | +0.0117 [−0.008, +0.032] m4 [−0.012, +0.037] | −0.0031 [−0.016, +0.007] m4 [−0.019, +0.009] | +0.0266 [−0.010, +0.065] m4 [−0.019, +0.076] | +0.0297 [−0.008, +0.071] m4 [−0.018, +0.081] |
| row128-best-partials − anchor | −0.0057 [−0.021, +0.010] | −0.0068 [−0.017, +0.002] | −0.0047 [−0.032, +0.024] | +0.0021 [−0.026, +0.031] |
| row128-best-partials − core-fp8 | −0.0016 [−0.015, +0.013] | −0.0005 [−0.013, +0.009] | −0.0026 [−0.027, +0.022] | −0.0021 [−0.027, +0.023] |
| kdaoff-best − core-fp8 | −0.0133 [−0.029, +0.002] | +0.0026 [−0.005, +0.011] | −0.0292 [−0.060, +0.001] | −0.0318 [−0.065, −0.001] |
| fp8c − kdaoff-best | +0.0201 [+0.004, +0.038] | −0.0010 [−0.009, +0.006] | +0.0411 [+0.009, +0.076] | +0.0422 [+0.010, +0.078] |

All row128-best-partials contrasts: not detected; rules out a 128K loss vs anchor worse than −0.032 and vs core-fp8
worse than −0.027 (unadjusted). The pure format step (row128 − kdaoff) at 128K: not detected; rules out outside
[−0.010, +0.065] unadjusted / [−0.019, +0.076] m = 4 — the two-pass +0.034 moved to +0.027 with a narrower interval.

## What this study does not show

Which of FP8 head, FP8 MLA/FFN prefill or FP8_SCALES=best carries the kdaoff-best difference (that is the proposed
ablation); whether the difference is in the model's accuracy or in its propensity to run out of budget on ledger
items (the finished-cells contrast suggests the latter, but it is conditional); anything about 16K/64K, or
other task families. The fixtures are family- and tokenizer-specific; numbers are not comparable across model families.
