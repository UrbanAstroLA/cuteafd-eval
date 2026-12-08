# Results: Stage 2 #1, the 4K→128K drop on CuteAFD v6.0.0 (`2026-11-20-v6-context`)

**Status:** complete 2026-11-20 17:14. Frozen 08:05:58 (`FROZEN.json`), before the first request at 08:16:28.
Analysis is `drivers/analyze_context.py` (frozen), output `analysis/SUMMARY.json`.
Engine scope: CuteAFD v6.0.0. One item set (60 items: join/ledger/trace), one model family (GLM-5.3-Flash).

## Gates
| Gate | Result |
|---|---|
| 1 pre-request | passed before every launch (GPU0 22 MiB, GPU1 2.9 GiB resident at each check; full `nvidia-smi` saved) |
| 2 launch check | pass on all 5 launches (k6compact pool 2,097,152; exlr8 pool 2,097,152, SparkNest namespace route; bf16core pool 1,683,968) |
| 3 smoke | `7 × 6` = 42 on all 5 launches |
| 4 prompt-token parity | exact on every pair (240/240 per length) |
| 7 reps complete | reps 0–3 in all four v6 arms (bf16core reps 0–1 from the bridge, 2–3 new) |
| restore | the machine's usual serving setup ready 17:08, two real requests |

P-B r0: 32,768 rows, 0 failed, on k6compact and exlr8.

## Pre-stated reads (PROTOCOL §5.1)
- **Question 1:** the 4K→128K drop is present on v6 in every arm, so it is not specific to v5's prefill path.
- **Question 2:** no arm separates from the v6 anchor (`v6-bf16core`) at 4K or 128K (m = 6).

### Family D: drop = 128K − 4K per arm (Bonferroni m = 4)
| Arm | Drop | 98.75% interval | Ledger drop (exploratory) |
|---|---|---|---|
| v6-bf16core | −0.071 | [−0.112, −0.036] | −0.148 |
| v6-hqa | −0.067 | [−0.098, −0.040] | −0.123 |
| v6-k6compact | −0.079 | [−0.116, −0.046] | −0.150 |
| v6-exlr8-k4 | −0.075 | [−0.117, −0.040] | −0.138 |

### Family A: arm − v6-bf16core (Bonferroni m = 6)
| Contrast | 4K | 128K |
|---|---|---|
| v6-hqa | −0.0005 [−0.008, +0.007] | +0.004 [−0.040, +0.051] |
| v6-k6compact | −0.007 [−0.018, +0.002] | −0.015 [−0.055, +0.023] |
| v6-exlr8-k4 | −0.009 [−0.020, +0.002] | −0.013 [−0.057, +0.036] |

All are "not detected". At 4K, the *unadjusted* intervals for k6compact ([−0.015, −0.001]) and exlr8 ([−0.017, −0.001])
exclude 0. That falls outside the family read and is reported as an indication only.

## Secondary (unadjusted 95%)
| Contrast | 4K | 128K | 128K−4K |
|---|---|---|---|
| v6-k6compact − v6-hqa | −0.007 [−0.014, 0.000] | −0.019 [−0.049, +0.011] | −0.012 [−0.043, +0.018] |
| v6-exlr8-k4 − v6-hqa | −0.008 [−0.017, 0.000] | −0.016 [−0.047, +0.014] | −0.008 [−0.041, +0.025] |

### Cross-engine, v6 − v5, same checkpoint (unadjusted; not a same-day pairing; v5 ran four lengths per pass)
| Checkpoint | 4K | 128K | Drop change |
|---|---|---|---|
| anchor (bf16core vs v5 FP8 W8A16 anchor) | +0.002 [−0.005, +0.008] | −0.002 [−0.029, +0.024] | −0.004 [−0.031, +0.023] |
| hqa | +0.003 [−0.003, +0.009] | −0.005 [−0.030, +0.019] | −0.008 [−0.034, +0.017] |
| K4-Core-K6 (compact) | −0.002 [−0.010, +0.006] | +0.014 [−0.021, +0.051] | +0.015 [−0.020, +0.052] |
| EXLR8 K4 | −0.005 [−0.013, +0.004] | −0.017 [−0.052, +0.016] | −0.013 [−0.048, +0.022] |

Not detected anywhere; changes in the drop outside about ±0.03–0.05 at 128K are ruled out. (Corrected 2026-11-20 in
review: this line first said the engine change "does not move the drop at this power".)

## Static KL against the BF16 reference (paired row bootstrap, 95%)
| Pair (B − A) | P-B dKL | P-A dKL |
|---|---|---|
| v6-k6compact − v5-compact | −0.0006 [−0.0019, +0.0007] | −0.0002 [−0.0007, +0.0003] |
| v6-exlr8 − v5-exlr8 | −0.0002 [−0.0017, +0.0014] | −0.0002 [−0.0011, +0.0008] |
| v6-hqa − v6-bf16core | −0.0003 [−0.0018, +0.0012] | +0.0009 [−0.0013, +0.0034] |
| v6-k6compact − v6-bf16core | −0.0006 [−0.0022, +0.0009] | −0.0009 [−0.0044, +0.0016] |
| **v6-exlr8 − v6-bf16core** | **+0.0045 [+0.0023, +0.0066]** | −0.0001 [−0.0036, +0.0027] |
| v6-k6compact − v6-hqa | −0.0003 [−0.0017, +0.0010] | −0.0018 [−0.0059, +0.0014] |

Levels (P-B mean KL over the 15,104 generated-token positions in 53 windows): bf16core 0.0314, hqa 0.0311, k6compact
0.0308, exlr8 0.0359. EXLR8 K4 against bf16core on P-B is the one interval of these 12 unadjusted static intervals
that excludes 0 (static scoring is descriptive in the protocol); it is not detected on P-A, and its task numbers do
not separate. (Corrected 2026-11-20 in review: three interval ends above were mis-rounded (−0.0019, +0.0035, −0.0037;
now −0.0018, +0.0034, −0.0036, as in SUMMARY.json), and "EXLR8's experts" named a cause that was not tested: EXLR8 K4
also differs from the anchor in its head.)

## Descriptives (all reps; unfinished = cap / repetition, scored 0)
| Arm | 4K | 128K | 128K finished-only | 128K unfinished | Ledger unfinished | Decode tok/s (per-rep medians) |
|---|---|---|---|---|---|---|
| v6-bf16core | 0.987 | 0.916 | 0.939 | 5/1 | 1 | 30–32 |
| v6-hqa | 0.986 | 0.919 | 0.939 | 4/1 | 2 | 27–30 |
| v6-k6compact | 0.980 | 0.901 | 0.944 | 11/0 | 4 | 29–32 |
| v6-exlr8-k4 | 0.978 | 0.903 | 0.938 | 9/0 | 3 | 25–29 |
| v5-anchor | 0.985 | 0.918 | 0.945 | 5/2 | 3 | 38–41 |
| v5-hqa | 0.984 | 0.924 | 0.944 | 4/1 | 3 | 34–36 |
| v5-compact | 0.981 | 0.887 | 0.942 | 13/1 | 4 | 37–38 |
| v5-exlr8-k4 | 0.983 | 0.920 | 0.936 | 4/0 | 3 | 31–34 |

Finished-only 128K scores sit within 0.936–0.945 in every arm on both engines; the arms differ more in unfinished
counts than in finished-only scores. This is descriptive: it conditions on finishing. (Corrected 2026-11-20 in review:
this paragraph first said the 128K differences "come from" the unfinished count, a cause for differences that were
not detected.)

Speed was not compared in the run's analysis; per-request decode rates are in the per-request receipts, and a
descriptive summary added at publication is in the context run's `analysis/SPEED.json`, and the column above
is descriptive. The draft policy differs between the engines (launch logs: v5.0.0 "draft length policy selected
mode=simple", v6.0.0 "draft policy policy=history"); the cause of any rate difference is not tested. (Corrected
2026-11-20 in review: this paragraph first attributed the rate difference to batch mix; that explanation is withdrawn,
the cause is not tested.)

## Limits
- At 128K the family intervals are about ±0.04–0.05, so arm differences smaller than that are neither shown nor excluded.
- Reused receipts (v6-hqa reps 0–3, v6-bf16core reps 0–1, bridge P-A/P-B) were read before the freeze; disclosed in PROTOCOL.md.
- The bf16core reps come from two launches on 2026-11-20: reps 0–1 in the bridge run (01:27–03:01), reps 2–3 in this run
  (15:27–17:02). (Corrected 2026-11-20: this line first said "two days (11-19 and 11-20)"; the protocol's §5.2 says "two days".)
- The NLL/KL numbers are for this tokenizer and model family only.

