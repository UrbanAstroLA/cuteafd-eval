# FP8 head / FP8 prefill ablation — report (`2026-11-19-head-prefill-ablation`)

- **Protocol:** `PROTOCOL.md`, frozen `2026-11-19T02:53:25-0800` (`FROZEN.json` 0444, 11 run files + 18 external
  inputs). First request `02:55:52` (headoff-best rep 0). Maintainer approval for the GPU run was given.
- **Execution:** 02:53:43 -> 08:50:01. Two serve launches,
  both passed `check_launch_abl.py` before any request: `headoff-best` head `BF16` (1,210 MiB), prefill `[Mla, Ffn]`,
  KDA `Off`, scales `best`, pool 2,025,472; `prefilloff-best` head `FP8` (624 MiB), prefill `[None]`, KDA `Off`,
  scales `best`, pool 2,025,472. 960 requests (2 arms x 4 reps x 120), 0 errors, all `complete = true`. Engines active
  5.84 h wall. No LOWMEM. The machine's usual serving setup restored `08:50:01` and verified by two real requests (`'ready'`; `7x6 -> '42'`).
- **Analysis:** `drivers/analyze_ablation.py` (frozen) -> `analysis/SUMMARY.json`. Estimator functions imported
  unchanged from decision-closure `analyze_tasks_dc.py`; comparators by pointer (kdaoff-best reps 0-1 from
  decision-closure, reps 2-3 from phase3-replication; anchor reps 0-3 from 2026-11-10), sha256 recorded.
  Prompt-token parity exact on all 240 pairs per length for every contrast.

## 1. Pre-stated read (PROTOCOL 3.1-3.2)

Primary family m = 2, read on the Bonferroni (97.5%) percentile interval. Expected sign if a factor carries the
kdaoff-best dip: positive.

| primary contrast, 128K | estimate | m = 2 interval | unadjusted 95% | read |
|---|---:|---|---|---|
| headoff-best - kdaoff-best | +0.0057 | [-0.035, +0.045] | [-0.030, +0.040] | not detected; rules out outside [-0.035, +0.045] |
| prefilloff-best - kdaoff-best | +0.0068 | [-0.035, +0.047] | [-0.030, +0.043] | not detected; rules out outside [-0.035, +0.047] |

| secondary, 128K (unadjusted) | estimate | 95% | read |
|---|---:|---|---|
| headoff-best - anchor | -0.0255 | [-0.060, +0.007] | not detected |
| prefilloff-best - anchor | -0.0245 | [-0.056, +0.006] | not detected |
| kdaoff-best - anchor (context, from the replication) | -0.0312 | [-0.065, -0.001] | indicated; borderline (bound within 0.005 of 0) |
| prefilloff-best - headoff-best (exploratory) | +0.0010 | [-0.044, +0.044] | not detected |

**Verdict (pre-stated table row "H and Pf both include 0, Ha or Pa includes 0"): neither detected.** Neither turning the
FP8 head off nor turning the FP8 MLA/FFN prefill off detectably moved 128K accuracy relative to kdaoff-best, and neither
ablation arm is detectably different from anchor either: not detected for either; neither is excluded as carrying the
gap. No primary bound is borderline (nearest 0.030); the half-widths are about 0.04.

What the intervals exclude: a head effect larger than +0.045 or a prefill effect larger than +0.047 at 128K (the
kdaoff-best - anchor gap is 0.031, so a single factor carrying the whole gap is not excluded, only one carrying
substantially more than it). Differences of 1-3 points -- the size of the deficit itself -- are neither shown nor excluded.

## 2. Other cells (secondary, unadjusted unless marked)

| contrast | pooled 4K+128K | 4K | 128K - 4K | ledger-only 128K (expl.) | finished cells only, 128K (expl.) |
|---|---|---|---|---|---|
| headoff - kdaoff | +0.0049 [-0.013, +0.023] (m2 [-0.016, +0.025]) | +0.0042 [-0.003, +0.011] | +0.0016 [-0.034, +0.037] | +0.003 [-0.078, +0.081] | +0.006 [-0.009, +0.024] (45 cells) |
| prefilloff - kdaoff | +0.0029 [-0.016, +0.021] (m2 [-0.019, +0.023]) | -0.0010 [-0.012, +0.008] | +0.0078 [-0.031, +0.046] | +0.052 [-0.005, +0.111] | +0.009 [-0.006, +0.023] (44) |
| headoff - anchor | -0.0125 [-0.029, +0.004] | +0.0005 [-0.008, +0.009] | -0.0260 [-0.063, +0.008] | -0.069 [-0.147, -0.005] | -0.008 [-0.020, +0.003] (46) |
| prefilloff - anchor | -0.0146 [-0.031, +0.001] | -0.0047 [-0.016, +0.004] | -0.0198 [-0.054, +0.013] | -0.020 [-0.081, +0.041] | -0.005 [-0.022, +0.011] (46) |

## 3. Descriptive (beside the rule): accuracy, finish classes by family, length, speed

| arm (4 reps) | 128K ITT [95%] | 128K fin-only | unfinished /240 (join / ledger / trace) | 128K by family (join / ledger / trace) | 4K ITT | 128K median reasoning chars per rep | decode tok/s | TTFT s |
|---|---|---:|---|---|---:|---|---|---|
| anchor (BF16 head, W8A16, pow2) | 0.9177 [0.889, 0.944] | 0.9453 | 7 (4 / 3 / 0): 5 cap, 2 rep | .945 / .839 / .969 | 0.9854 | 11.5K / 10.9K / 10.2K / 9.9K | 38-41 | 21.8 |
| headoff-best (BF16 head, FP8 prefill, best) | 0.8922 [0.856, 0.924] | 0.9310 | 10 (2 / 7 / 1): 10 cap | .964 / .770 / .942 | 0.9859 | 10.7K / 11.1K / 11.4K / 10.6K | 35-37 | 21.1 |
| prefilloff-best (FP8 head, W8A16, best) | 0.8932 [0.856, 0.927] | 0.9402 | 12 (7 / 5 / 0): 11 cap, 1 rep | .905 / .819 / .956 | 0.9807 (1 rep abort) | 10.6K / 10.1K / 12.3K / 11.8K | 34-36 | 22.0 |
| kdaoff-best (FP8 head, FP8 prefill, best) | 0.8865 [0.848, 0.921] | 0.9290 | 11 (4 / 7 / 0): 9 cap, 2 rep | .939 / .767 / .953 | 0.9818 | 8.9K / 10.2K / 11.8K / 12.7K | 33-37 | 21.3 |

Per-rep 128K scores: headoff-best 0.858 (5 unf), 0.917 (1), 0.885 (2), 0.908 (2); prefilloff-best 0.871 (4), 0.940 (1),
0.881 (4), 0.881 (4). Run-to-run spread within an arm (0.06-0.07) is twice the between-arm differences.

**Post hoc observation, not a finding (noticed after the data were read; no test was pre-stated for it):** the three
arms that share BF16 KDA + `FP8_SCALES=best` + at least one FP8 path (kdaoff-best 0.887, headoff-best 0.892,
prefilloff-best 0.893) all sit 2.5-3.1 points below anchor (0.918) with 10-12 unfinished 128K replies against anchor's
7, while the two Row128 arms (row128-best-partials 0.913, 5 unfinished; core-fp8 0.916, 6) do not. Every one of those
pairwise differences is inside its interval. The factor these arms share and anchor lacks is `FP8_SCALES=best`
with BF16 KDA; anchor-best (BF16 KDA, BF16 head, W8A16, best) has not run the 4K/128K task set. Recorded, not tested.

## 4. Limits (stated in PROTOCOL 3.3, unchanged)

`FP8_SCALES=best` is shared by both ablation arms and kdaoff-best, and absent from anchor (pow2); so "neither" leaves
the scale rule, its interaction with BF16 KDA, the arm combination, or noise as candidates. Four passes per arm give
128K half-widths of ~0.035-0.045 for the primary contrasts. One item set (60 synthetic graded items), one model family,
one engine, GPU 1 beside ~3 GiB of desktop clients. Nothing here ranks arms or chooses a recipe.

