# Stage 1 bridge (run b0) — results, 2026-11-20

Protocol frozen 2026-11-19T20:05:17-0800 (`FROZEN.json`). Run 20:05 → 03:15, exit 0, the machine's usual serving setup restored and
re-checked. Numbers: `analysis/SUMMARY.json`. Scope: CuteAFD v6.0.0 against v5.0.0 receipts (2026-11-10), one item
set, one model family.

## Pre-stated read (§5.1, as implemented): **borderline**

| Quantity | Value |
|---|---|
| S = P-B dKL v6-hqa − v5-hqa | +0.00083, 95% [−0.00043, +0.00231] (r0; r1 rows bit-equal) |
| T128 (v6-hqa − v5-hqa, field score) | −0.0052; not detected; rules out outside [−0.034, +0.023] (m=2) |
| T4 | +0.0026; not detected; rules out outside [−0.004, +0.010] (m=2) |
| Rule that fired | "a T bound within 0.005 of 0": T4's lower bound is −0.0042 |

As frozen, the consequence is: Stage 2 re-measures its comparators on v6. (Corrected 2026-11-20 in review: two
sentences that restated the read as "every other condition matched carries over" and "not an estimate approaching
detection" were removed; the read is the rule's output, stated with its numbers above.)

## Gates
- 1–3: passed on all 7 launches (weights, KDA off, fp8_head false, attention precision argv+log, draft history, pool,
  bench status streamed, 42).
- 4: prompt-token parity exact, every pair (4K and 128K).
- 5: P-B r0 vs r1 bit-equal (17 arrays, 32,768 rows).
- 6: v6-hqa vs v6-hqa-fp8att P-B rows bit-equal → decomposition valid (score-mode prefill rows are bit-equal under both ATTENTION_PRECISION settings).

## Secondary (reported whatever the read; ranks nothing)
Field-score differences, item-paired, unadjusted 95%:

| Contrast | 4K | 128K |
|---|---|---|
| v6-hqa − v6-hqa-fp8att (ATTENTION_PRECISION bf16 − fp8) | +0.006 [−0.002, +0.015] | +0.015 [−0.027, +0.061] |
| v6-hqa-fp8att − v5-hqa | −0.004 [−0.015, +0.007] | −0.020 [−0.065, +0.020] |
| v6-bf16core − v5-anchor (anchor redefinition) | +0.003 [−0.005, +0.010] | +0.004 [−0.033, +0.038] |
| v6-bf16core − v6-hqa | +0.002 [−0.004, +0.008] | +0.003 [−0.038, +0.039] |

Static (KL to the BF16 reference): P-B anchor→bf16core −0.0014 [−0.0032, +0.0004]; P-A anchor→bf16core −0.0016
[−0.0030, −0.0002] (v6 bf16core slightly closer to the reference on P-A); P-A v5-hqa→v6-hqa −0.0003 [−0.0015, +0.0012].

## Descriptives (128K)
| Arm | reps | score | unfinished (cap / repetition) | ledger score |
|---|---|---|---|---|
| v6-hqa | 4 | 0.919 | 4 / 1 | 0.856 |
| v6-hqa-fp8att | 2 | 0.904 | 4 / 2 | 0.819 |
| v6-bf16core | 2 | 0.922 | 2 / 1 | 0.863 |
| v5-hqa | 4 | 0.924 | 4 / 1 | 0.836 |
| v5-anchor | 4 | 0.918 | 5 / 2 | 0.839 |

Speed was not compared in the run's analysis; per-request decode rates are in the per-request receipts, and a
descriptive summary added at publication is in the context run's `analysis/SPEED.json`. The draft policy
differs between the engines (launch logs: v5.0.0 "draft length policy selected mode=simple", v6.0.0 "draft policy
policy=history"); the cause of any rate difference is not tested. (Corrected 2026-11-20 in review: this line first
attributed the v6/v5 rate difference to batch mix; that explanation is withdrawn, the cause is not tested.)

## Notes
- (Corrected 2026-11-20 in review: gate 6 and the first secondary row were labelled "decode tier"; the arm varies
  `ATTENTION_PRECISION`, which covers prefill, decode and verification, and gate 6 shows only score-mode prefill rows.)
- `contrast()` labels `reps_a`/`reps_b` by argument position (subtrahend first), not by the order in `direction`.
  Estimates follow `direction` (checked against the arm means). Cosmetic; not changed after freeze.
