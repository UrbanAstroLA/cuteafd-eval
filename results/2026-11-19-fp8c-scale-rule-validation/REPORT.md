# fp8-compact scale-rule validation — report (2026-11-19)

Protocol: PROTOCOL.md, frozen 2026-11-19T10:16:21-0800 (FROZEN.json) before the first request. Build: v5.0.0 +
one-line local change so fp8-compact uses the configured `FP8_SCALES` (local validation only). Arms: HQA checkpoint,
`ATTENTION_MODE=fp8-compact`, one score launch each: w-amax, w-pow2, w-best. Analysis: analysis/analyze.py →
analysis/SUMMARY.json. Standing serving restored and checked after the run.

## Gates
- Gate 0 passed exactly: w-amax − published fp8c r0 on the fidelity set: KL difference 0.0 [0.0, 0.0], top-1
  difference 0.0, argmax agreement 1.0. At the amax rule the local build reproduces the release exactly on prefill scoring; the baseline is the published fp8c.
- Gate 1 passed: w-pow2 differs from w-amax (argmax agreement 0.9544 on generated positions), so the rule took effect.

## Primary (fidelity set, 53 windows / 15,104 generated positions; m = 2, Bonferroni 1.25–98.75%)
| contrast | KL difference | interval | read |
|---|---:|---|---|
| w-pow2 − fp8c (amax) | −0.00021 | [−0.00189, +0.00153] | not detected |
| w-best − fp8c (amax) | −0.00002 | [−0.00132, +0.00133] | not detected |

KL: fp8c (amax) 0.03269, w-pow2 0.03247, w-best 0.03266.

## Secondary (unadjusted 95%)
| contrast | KL difference | interval | read |
|---|---:|---|---|
| w-amax − hqa | +0.00246 | [+0.00110, +0.00385] | higher KL detected (reproduces FC-fp8c-kl) |
| w-pow2 − hqa | +0.00224 | [+0.00097, +0.00353] | higher KL detected |
| w-best − hqa | +0.00244 | [+0.00125, +0.00373] | higher KL detected |
| w-best − w-pow2 | +0.00019 | [−0.00107, +0.00150] | not detected |
| w-pow2 − fp8c, teacher panel | −0.00043 | [−0.00224, +0.00150] | not detected |
| w-best − fp8c, teacher panel | −0.00159 | [−0.00337, +0.00009] | not detected |

## Reading
- Changing fp8-compact's scale rule from the fixed amax to pow2 or best moved fidelity-set KL by less than this design
  detects (bounds about ±0.0013 to ±0.0019). The large difference in conversion error on the KDA output projections
  (about 2.5% under amax against about 0.05% under pow2) did not reach the scored output detectably.
- fp8-compact stays farther from BF16 than hqa under every rule (+0.0022 to +0.0025, intervals exclude 0), so that
  difference is not explained by the scale rule at this power.
- The rules change which token ranks first at about 4.5% of generated positions while leaving KL level.
- Not measured: task accuracy, long-context or decode-shaped scoring, speed. One launch per arm (run-to-run
  repeatability of this scoring path was shown exact in FC-pb-repeat and again by gate 0).
