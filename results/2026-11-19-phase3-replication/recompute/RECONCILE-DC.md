# Reconciliation of `2026-11-18-decision-closure` REPORT.md headline tables (recompute from raw receipts)

Inputs pinned in `INPUT-SHA256.txt` (REPORT.md `1073c6cd…`, STAGE2B_TASKS_SUMMARY.json `caacaf35…`,
TURNCHECK_V2_SUMMARY.json `82f62ecb…`). "Their value" = REPORT.md text. "My value" = own implementation in
`recompute_2b.py` (stdlib; requests.jsonl of 11 arms) and `recompute_2a.py` (numpy; 992 F32 log-prob rows per arm
from `turncheck_v2/dumps/`, receipts `turncheck_v2/receipts/`). Neither script imports the study's analyzers.
Full outputs: `dc_2b_recompute.json`, `dc_2a_recompute.json`.

Match rule: `exact` = equal at the published precision; `MISMATCH` otherwise.

## Stage 2B — §4.2 per-arm descriptives (all reps)

| arm | quantity | their | mine | match |
|---|---|---|---|---|
| fp8c | 4K / 128K ITT [CI] / fin-only / unf / family / tok·s / TTFT | 0.9807 / 0.9276 [0.903, 0.950] / 0.9433 / 4 (4/0) / .967 .852 .964 / 35.0 / 25.0 | 0.9807 / 0.9276 [0.9042, 0.9495] / 0.9433 / 4 (4/0) / .9672 .8516 .9641 / 35.0 / 25.0 | exact |
| hqa | same | 0.9839 / 0.9245 [0.897, 0.949] / 0.9441 / 5 (4/1) / .972 .836 .966 / 35.0 / 25.1 | 0.9839 / 0.9245 [0.8969, 0.9495] / 0.9441 / 5 (4/1) / .9719 .8359 .9656 / 35.0 / 25.1 | exact |
| exlr8-k4 | same | 0.9828 / 0.9203 [0.890, 0.947] / 0.9359 / 4 (4/0) / .980 .828 .953 / 32.8 / 34.2 | 0.9828 / 0.9203 [0.8896, 0.9469] / 0.9359 / 4 / .9797 .8281 .9531 / 32.8 / 34.2 | exact |
| anchor | same | 0.9854 / 0.9177 [0.889, 0.944] / 0.9453 / 7 (5/2) / .945 .839 .969 / 39.5 / 21.8 ; reps .875(4) .931(1) .923(1) .942(1) | 0.9854 / 0.9177 [0.8891, 0.9438] / 0.9453 / 7 (5/2) / .9453 .8391 .9688 / 39.5 / 21.8 ; .875(4) .9313(1) .9229(1) .9417(1) | exact |
| core-fp8 | same | 0.9792 / 0.9156 [0.888, 0.941] / 0.9391 / 6 (6/0) / .950 .831 .966 / 38.6 / 21.3 | 0.9792 / 0.9156 [0.8880, 0.9411] / 0.9391 / 6 / .950 .8313 .9656 / 38.6 / 21.3 | exact |
| row128-best-partials | same | 0.9740 / 0.9156 [0.879, 0.948] / 0.9311 / 2 (2/0) / .966 .831 .950 / 34.0 / 22.1 ; reps .929(0) .902(2) | 0.9740 / 0.9156 [0.8854, 0.9427] / 0.9311 / 2 / .9656 .8313 .950 / 34.0 / 22.1 ; .9292(0) .9021(2) | **CI MISMATCH** (see note 1) |
| compact | same | 0.9812 / 0.8870 [0.851, 0.919] / 0.9419 / 14 (13/1) / 37.2 / 25.4 | 0.9812 / 0.8870 [0.8505, 0.9193] / 0.9419 / 14 (13/1) / 37.2 / 25.4 | exact |
| kdaoff-best | same | 0.9833 / 0.8812 [0.838, 0.921] / 0.9196 / 5 (4/1) / .941 .747 .956 / 35.4 / 21.4 ; reps .883(2) .879(3) | 0.9833 / 0.8812 [0.8354, 0.9219] / 0.9196 / 5 (4/1) / .9406 .7469 .9563 / 35.4 / 21.4 ; .8833(2) .8792(3) | **CI MISMATCH** (note 1) |
| k325-fp8c | same | 0.9885 / 0.8703 [0.832, 0.905] / 0.9325 / 16 (14/2) / 37.7 / 24.6 | 0.9885 / 0.8703 [0.8271, 0.9083] / 0.9325 / 16 (14/2) / 37.7 / 24.6 | **CI MISMATCH** (note 1) |
| k325-fp8 | same | 0.9849 / 0.8667 [0.829, 0.902] / 0.9286 / 16 (16/0) / 40.2 / 20.9 | 0.9849 / 0.8667 [0.8292, 0.9016] / 0.9286 / 16 / 40.2 / 20.9 | exact |

Note 1 — the 128K per-arm CIs that differ (a fourth, on the cross-engine arm, is not shown in this copy): the REPORT's bracketed CIs for `row128-best-partials` `[0.879, 0.948]`,
`kdaoff-best` `[0.838, 0.921]` and `k325-fp8c` `[0.832, 0.905]` do not equal the study's own
`STAGE2B_TASKS_SUMMARY.json` `descriptives.<arm>.by_length.128k.field_score.ci95_unadjusted` values
(`[0.8854, 0.9427]`, `[0.8354, 0.9219]`, `[0.8271, 0.9083]`), which my recompute reproduces exactly.
The other seven arms' CIs match. The differences are 2–6 thousandths at the bounds; point estimates all match. Source of
the four REPORT values not located (not the Bonferroni interval, not a matched-rep interval). Treat the JSON/recompute
values as correct.

## Stage 2B — §4.3 primary contrasts (all-rep item-paired, m = 4)

| contrast | cell | their | mine | match |
|---|---|---|---|---|
| kdaoff-best − anchor | pooled | −0.0193 [−0.040, −0.001] m4 [−0.045, +0.004] | −0.0193 [−0.0396, −0.0005] m4 [−0.0451, +0.0042] | exact |
| | 4K | −0.0021 [−0.012, +0.007] m4 [−0.015, +0.010] | −0.0021 [−0.0120, +0.0073] m4 [−0.0151, +0.0099] | exact |
| | 128K | −0.0365 [−0.077, +0.000] m4 [−0.087, +0.008] | −0.0365 [−0.0766, +0.0000] m4 [−0.0870, +0.0083] | exact |
| | 128K−4K | −0.0344 [−0.076, +0.004] m4 [−0.087, +0.012] | −0.0344 [−0.0755, +0.0036] m4 [−0.0870, +0.0120] | exact |
| row128-best-partials − kdaoff-best | pooled / 4K / 128K / int | +0.0125 [−0.009, +0.035] m4 [−0.015, +0.041] / −0.0094 [−0.031, +0.007] m4 [−0.040, +0.010] / +0.0344 [−0.003, +0.074] m4 [−0.014, +0.086] / +0.0437 [+0.001, +0.087] m4 [−0.009, +0.102] | +0.0125 [−0.0094, +0.0349] m4 [−0.0151, +0.0411] / −0.0094 [−0.0313, +0.0073] m4 [−0.0401, +0.0099] / +0.0344 [−0.0031, +0.0740] m4 [−0.0135, +0.0865] / +0.0437 [+0.0010, +0.0875] m4 [−0.0094, +0.1021] | exact |
| row128-best-partials − core-fp8 | pooled / 4K / 128K / int | −0.0026 [−0.022, +0.015] m4 [−0.027, +0.020] / −0.0052 [−0.027, +0.010] m4 [−0.035, +0.014] / +0.0000 [−0.032, +0.030] m4 [−0.042, +0.039] / +0.0052 [−0.031, +0.041] m4 [−0.041, +0.052] | −0.0026 [−0.0216, +0.0154] m4 [−0.0271, +0.0198] / −0.0052 [−0.0271, +0.0104] m4 [−0.0354, +0.0141] / +0.0000 [−0.0318, +0.0302] m4 [−0.0417, +0.0385] / +0.0052 [−0.0307, +0.0411] m4 [−0.0411, +0.0516] | exact |
| all contrasts | prompt_tokens parity | 120/120 exact at 4K and 128K, min = max = 0 | 60/60 pairs per rep per length, delta 0 everywhere, both reps | exact |

Gate 1(a): pooled unadjusted lower bound −0.0396 < −0.030 → NOT MET; 128K−4K interval spans 0 — reproduced.

## Stage 2B — §4.4 secondary contrasts (unadjusted)

Every row on the CuteAFD arms reproduces exactly (pooled / 4K / 128K / interaction), e.g. `fp8c − kdaoff-best` +0.0219 [+0.003, +0.043] / −0.0026 / +0.0464
[+0.009, +0.087] / +0.0490 [+0.011, +0.090]; `row128-best-partials − anchor` 4K −0.0115 [−0.031, +0.003], 128K
−0.0021 [−0.037, +0.030]; `fp8c − anchor` 128K +0.0099 [−0.015, +0.035].

§5.2 `kdaoff-best` 128K ledger 0.7469 ITT / 0.8074 fin-only, unfinished = ledger-119 r0 (repetition), ledger-105 r1
(cap), ledger-104 r1 (cap) — reproduced. If those three were scored at the arm's finished-ledger mean the ITT would be
0.8074 vs anchor 0.8391: about two-thirds of the 9.2 pp ledger gap is the three unfinished replies.

## Stage 2A — §3.1 within-arm geometry (12 frontiers; row-0 exact KL mean / median / max; top-1; prefix tokens)

| arm | pair | their | mine | match |
|---|---|---|---|---|
| anchor-best | cold vs cold_b | 0.0 (2/2 hash-eq, 16/16 tok) | 0.0, hash-eq 2/2, all 16 tokens identical | exact |
| anchor-best | cold vs cuts / cuts vs decode64 / cold vs decode64 | .000934/.000122/.00582 ; .000462/.000053/.00220 ; .000915/.000082/.00373 ; 12/12 top-1, 16.0 tok | .000934/.000122/.005823 ; .000462/.000053/.002195 ; .000915/.000082/.003728 ; 12/12, 16.0 | exact |
| kdaoff-best | same three | .000963/.000299/.00366 ; .001280/.000452/.00575 ; .001103/.000306/.00454 ; 12/12, 12.5/16 tok | .000963/.000299/.003662 ; .001280/.000452/.005747 ; .001103/.000306/.004539 ; 12/12, 12.5 | exact |
| row128-best-partials | same | .001979/.000782/.00758 ; .001789/.000364/.01016 ; .001230/.000385/.00696 ; 12/12, 16.0 | .001979/.000782/.007578 ; .001789/.000364/.010155 ; .001230/.000385/.006958 ; 12/12, 16.0 | exact |
| fp8c | same | .001141/.000605/.00583 ; .002595/.000908/.01136 ; .001657/.000112/.00987 ; 12/12, 16.0 | .001141/.000605/.005830 ; .002595/.000908/.011363 ; .001657/.000112/.009873 ; 12/12, 16.0 | exact |
| all four | cold vs cold_b floor | 0.0 exact, 16/16 | 0.0, hash-equal rows, 16 identical tokens on both frontiers | exact |

## Stage 2A — §3.2 between-arm recurrent drift (Part A decode64 row 0; Part B n = 384)

| pair | quantity | their | mine | match |
|---|---|---|---|---|
| row128-best-partials vs kdaoff-best | Part A top-1 / tok med / mean KL | 12/12 / 16.0 / 0.000733 | 12/12 / 16.0 / 0.000733 | exact |
| | Part B top-1 / mean / med / trim5 / >1.0 | 0.9870 / 0.00705 / 1.1e-5 / 0.00343 / 0 | 0.9870 / 0.007054 / 1.08e-5 / 0.003432 / 0 | exact |
| | sure rows (p ≥ .90) mean / med / trim5 | 0.00094 / 2e-6 / 0.00024 | 0.000940 / 1.7e-6 / 0.000241 (n = 295) | exact |
| | depth n=4 trim5 ratio / med ratio / trim5 slope [CI] | 0.720× / 0.151× / −0.00316 [−0.00555, −0.00032] | 0.7204 / 0.1512 / −0.003165 [−0.005546, −0.000320] | exact |
| | depth code n=3 | 0.670× / 0.105× / −0.00287 [−0.00633, +0.00093] | 0.6703 / 0.1046 / −0.002866 [−0.006330, +0.000928] | exact |
| | excess NLL cluster [CI] | +0.00606 [−0.00112, +0.01371] | +0.006056 [−0.001122, +0.013706] | exact |
| kdaoff-best vs anchor-best | Part A / Part B / sure / n=4 / n=3 / xNLL | 0.001358 ; 0.9844 / 0.00626 / 7.6e-6 / 0.00264 / 0 ; 0.00085 / 1e-6 / 0.00018 ; 0.885× / 0.270× / −0.00091 [−0.00753, +0.00621] ; 0.872× / 0.259× / +0.00014 [−0.01047, +0.00964] ; +0.00176 [−0.00354, +0.00634] | 0.001358 ; 0.9844 / 0.006256 / 7.6e-6 / 0.002637 / 0 ; 0.000849 / 1.5e-6 / 0.000181 ; 0.8852 / 0.270 / −0.000907 [−0.007535, +0.006214] ; 0.8718 / 0.2592 / +0.000144 [−0.010467, +0.009638] ; +0.001756 [−0.003537, +0.006338] | exact |
| row128-best-partials vs anchor-best | same | 0.001423 ; 0.9922 / 0.00663 / 1.2e-5 / 0.00331 / 0 ; 0.00120 / 2e-6 / 0.00037 ; 0.890× / 0.061× / −0.00135 [−0.00472, +0.00291] ; 0.868× / 0.026× / −0.00063 [−0.00592, +0.00506] ; +0.00781 [+0.00234, +0.01452] | 0.001423 ; 0.9922 / 0.006626 / 1.2e-5 / 0.003310 / 0 ; 0.001196 / 1.9e-6 / 0.000366 ; 0.8899 / 0.061 / −0.001349 [−0.004716, +0.002913] ; 0.8682 / 0.0262 / −0.000627 [−0.005917, +0.005056] ; +0.007812 [+0.002341, +0.014519] | exact |
| fp8c vs anchor-best | same | 0.003167 ; 0.9792 / 0.00746 / 9.0e-6 / 0.00324 / 0 ; 0.00127 / 1e-6 / 0.00034 ; 0.887× / 0.501× / −0.00225 [−0.00586, +0.00280] ; 0.863× / 0.063× / −0.00207 [−0.00641, +0.00550] ; −0.00268 [−0.00992, +0.00712] | 0.003167 ; 0.9792 / 0.007455 / 9.2e-6 / 0.003240 / 0 ; 0.001269 / 1.3e-6 / 0.000341 ; 0.8866 / 0.5006 / −0.002249 [−0.005856, +0.002798] ; 0.8629 / 0.0631 / −0.002071 [−0.006405, +0.005499] ; −0.002681 [−0.009915, +0.007120] | exact |

Gates 1(b), 3A, 3B as stated in §1 — values reproduced; verdicts unchanged.

## §2 wall-time / health

Per-rep `report.json`: kdaoff-best 2,597 + 2,532 s; row128-best-partials 2,516 + 2,490 s; all `complete = true`, 120/120 units, 0 errors. REPORT's minutes (87.6, 85.9) are
launch-to-finish from `step2.log` timestamps (include container start), not request wall time (85.5, 83.4
min). Ambiguity flagged, not a mismatch.

## Estimator ambiguities (Stage 2B)

- Unit: item (n = 60 per length), item score = mean over all available reps; pooled = equal weight per length.
  Balanced designs, so point estimates equal request means; request-unit CIs would differ (not reported here).
- "Finished-only" in §5.1 contrasts = per-item mean over finished reps only (reproduces their numbers); not defined
  in the text. The per-arm "fin-only" column is a request-level mean over finished requests.
- Unfinished replies score 0 and stay in the ITT estimates; `cap` and `repetition` are distinct classes
  (`finish_detail == "repetition"`).
- Sign: candidate − reference, as labelled.
- Bootstrap: 10,000 draws, `random.Random(5)`, items sorted by id, percentile at sorted indices `int(0.025·B)` and
  `int(0.975·B) − 1`; Bonferroni m = 4 at `int(0.00625·B)` / `int(0.99375·B) − 1`.
- 4K ITT in §4.2 has no CI shown; 128K CI is the per-arm item bootstrap (see Note 1 for the four discrepant rows).
