# Protocol: v6 Stage 2 #1, the context-probe comparators on v6 (`2026-11-20-v6-context`)

**Status:** Stage 2 GPU time approved by the maintainer on 2026-11-20. This file covers Stage 2 #1 only. Before the first request,
`FROZEN.json` (0444) records the sha256 of this file, the orchestrator, the analysis script, the launch-check wrapper,
the copied drivers and every reused receipt. The first-request time in `logs/run.log` must be later than `frozen_at`.

**Scope:** a self-contained directory. It reads the following strictly read-only:
- `2026-11-10-context-probe`: items; `anchor`, `hqa`, `compact`, `exlr8-k4` task reps 0–3; `bf16ref` P-A/P-B rows;
- `2026-11-19-v6-bridge` (run `b0`): `v6-hqa` task reps 0–3, `v6-bf16core` task reps 0–1, their P-A/P-B rows and pairs;
- the bridge's drivers (byte-identical copies here).

It writes nothing outside this directory except the stop and restore of the machine's usual serving setup.

## 1. Question

The Stage 1 bridge read was **borderline** (`2026-11-19-v6-bridge/RESULTS.md`), so Stage 2 re-measures its comparators
on v6 instead of pairing against v5 receipts. Stage 2 #1 does that for the 11-10 context-probe arms, which carry the
"accuracy falls from 4K to 127K in every arm" and "no arm separates from the BF16-core anchor" judgements.

1. **Is the 4K→128K drop present on v6?** If it is, it is not an artefact of v5's MLA prefill path (`e4m3-p2`), KDA beta
   handling or FP8-QK decode tier, all of which v6 changed.
2. **On v6, does any of `hqa`, `k6compact`, `exlr8-k4` separate from the v6 anchor (`bf16core`) at 4K or 128K?**

Stated in advance: four passes per arm give 128K half-widths of about 0.03 for an arm difference (Bonferroni widens
them); a smaller difference is neither shown nor excluded. The v5 drops were about −0.06 to −0.07.

## 2. Arms

| Arm | Checkpoint | Settings | Source of reps |
|---|---|---|---|
| `v6-bf16core` (v6 anchor) | derived BF16core @049c0180 | v6 defaults (every core matrix BF16); pool default | reps 0–1: bridge `b0`; reps 2–3: here |
| `v6-hqa` | overlay `…-K4-Core-K6-HQA-noview` @1080e0af | v6 defaults; `KV_MAX_TOKENS=2097152` | reps 0–3: bridge `b0` |
| `v6-k6compact` | `wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-Core-K6` @5d3fffe1, as published | v6 defaults; `KV_MAX_TOKENS=2097152` | reps 0–3: here |
| `v6-exlr8-k4` | `kindlingai/glm-5.3-flash-exlr8-k2-k3-k4` @867580ab, manifest `k4` | v6 defaults; `KV_MAX_TOKENS=2097152` | reps 0–3: here |

- `v6-k6compact` is the v5 `compact` weights: every one of the 151,198 tensors in K4-Core-K6's index maps to the same
  blob as in HQA's `model.compact-attention.safetensors.index.json`, the view v5 `ATTENTION_MODE=compact` served.
  v6 has no `ATTENTION_MODE`; it serves the published K4-Core-K6 directly.
- **Reused receipts.** The bridge launches used the same stack, image, configs, `--set` values, driver, seeds and
  sampling as this protocol, so their reps are reps of the same arms here. They were read before this freeze
  (bridge secondary: `v6-bf16core − v6-hqa` +0.003 [−0.038, +0.039] at 128K). That is stated, not hidden; the reads
  below are fixed before any new request.
- v5 comparators by pointer (context-probe `m0`, reps 0–3): `v5-anchor`, `v5-hqa`, `v5-compact`, `v5-exlr8-k4`.
- `k325-fp8` is not part of Stage 2 #1 (scoping §4). It can be added by amendment.

## 3. Fixed settings

As the bridge (`2026-11-19-v6-bridge/PROTOCOL.md` §3), with these differences:

| Element | Value |
|---|---|
| Stack | `<stacks>/cuteafd-v6`, branch `local-v6` @2159c766a (adds the K4-Core-K6 configs) |
| Configs | `glm53-flash-exl3-k4-core-k6-2rtx{,-score}.config`, `glm53-flash-exlr8-k4-2rtx{,-score}.config`, `glm53-flash-exl3-k4-core-k6-bf16core-2rtx.config` |
| EXLR8 store | `v6-exlr8-k4` reads its snapshot through the one-host SparkNest store (`CUTEAFD_NAMESPACE_ROOT=<stacks>/sparknest/mnt`, user unit `sparknestd`), as v5 did: native EXLR8 experts load only by push. The first probe without it failed at launch ("native TP2 expert destination missing", `logs/v6-exlr8-k4-score-075018.start.log`) |
| Driver | run tag `c0`; `run_tasks_dc.py --set measured --lengths 4k 128k --concurrency 8 --max-tokens 32768` |

Unchanged: image `cuteafd-coordinator:v6.0.0@sha256:f2bd29c7…`; items `context-probe/items/measured` (60 items, 20 per
family, `4k` and `128k`); seeds `seed_for("single", rep, …)` (same per item and rep in every arm, v5 and v6); T 1.0,
top_p 0.95, top_k −1, thinking on, `clear_thinking false`; unfinished replies score 0; loop abort at the v6 default;
P-A (`glmf-teacher-kl.py`, v5 `pa` plan) and P-B (`cuteafd bench fidelity run --tier full --score-path prefill`,
`glm5_flash-v2_20261005_bf16root` @a7e7d1b4) with the unchanged stage0 scorers.

## 4. Gates

Gates 1–3 stop the run (the machine's usual serving setup is restored and the maintainer told). Gates 4 and 7 are checked in the analysis.

1. **Pre-request.** The machine's usual serving setup stopped; nothing else on the GPUs (`--query-compute-apps` plus the full `nvidia-smi`).
2. **Launch check.** `check_launch_v6.py` against `drivers/arms.json`. Expected values for the two new arms come from the
   pre-freeze probe launches (`run_context.sh probe …`: score form, no requests): `ok/v6-k6compact-score-074858` (coordinator
   weights 3.242 GiB = v5 compact's 3.24; head K6; KDA off) and `ok/v6-exlr8-k4-score-075757` (2.822 GiB; head row-FP8;
   FP8 prefill off; KDA off). Pool 2,097,152 on both. `v6-bf16core` keeps the bridge's frozen values.
3. **Smoke.** `/v1/bench/status` reports `prefill_scoring=streamed` (score launches); one `7 × 6` request returns 42.
4. **Parity.** Prompt tokens equal on every item pair used in family A and in the v6/v5 contrasts, at both lengths.
5. *(P-B repeat floor: not repeated. The bridge showed v6 P-B r0/r1 bit-equal on 32,768 rows.)*
6. *(Decode-tier separation: not applicable.)*
7. **Completeness.** Each v6 arm has reps 0–3, every request `final` and `ok`.

## 5. Analysis (`drivers/analyze_context.py`, frozen)

Estimator: decision-closure Amendment-1 (imported unchanged from `analyze_tasks_dc.py`): item unit (n = 60), all-rep
item means, 10,000-draw item bootstrap (`Random(5)`), percentile intervals.

- **Family D (m = 4, Bonferroni):** within-arm drop, 128K − 4K, item-paired, for each of the four v6 arms.
- **Family A (m = 6, Bonferroni):** arm − `v6-bf16core` at 128K and at 4K, for `v6-hqa`, `v6-k6compact`, `v6-exlr8-k4`.
- **Secondary (unadjusted, ranks nothing):** `v6-k6compact − v6-hqa`, `v6-exlr8-k4 − v6-hqa`; per checkpoint, v6 − v5
  at 4K, at 128K, and the change in drop (v6 drop − v5 drop); exploratory ledger-only drops and 128K cells; finished-only
  cells.
- **Static (descriptive):** P-A/P-B KL to the BF16 reference for each v6 arm; dKL v6 − v5 per checkpoint (flagged
  when |dKL| ≤ 0.002, the single-pass scatter); dKL arm − `v6-bf16core` and `k6compact − hqa` within v6.
- **Descriptives:** score by arm, length, family and rep; unfinished by class and family (ledger at 128K is the v5
  127K-drop signal); reasoning length; completion tokens; decode tok/s and TTFT (not a speed comparison).

Wording rule: an interval that includes 0 is written "not detected; rules out outside [lo, hi]". Never "no effect".

### 5.1 Pre-stated reads (implemented in `reads()`)

| Pattern | Read |
|---|---|
| Family D: an arm's Bonferroni interval lies below 0 | **drop present on v6** in that arm |
| Family D: includes 0 | **drop not detected on v6 at this power** in that arm, bounds stated |
| Family D: above 0 | unanticipated, reported as such |
| Question 1 | present in every arm → "not specific to v5's prefill path"; present in some → "arm-dependent"; in none → "v5's drop not reproduced" |
| Family A: any interval excludes 0 | that arm **separates from the v6 anchor** at that length |
| Family A: all include 0 | **no arm separates from the v6 anchor at 4K or 128K (m = 6)**, bounds stated |

A parity failure (gate 4) voids the reads that use that pair. Follow-up GPU work is for the maintainer.

### 5.2 Limits stated in advance
- One item set, one model family, synthetic tasks, contexts 4K and 128K only (the v5 probe also had 16K and 64K).
- v6 runs two lengths per pass and v5 ran four, so the co-running batch differs in every v6 − v5 contrast.
- `v6-bf16core` mixes reps from two days (bridge 11-20 01:27–03:01 and this run); same launch settings.
- Reused bridge receipts were read before this freeze (§2).
- `v6-k6compact` serves the published checkpoint; v5 served the same tensors as a view of HQA (different metadata).
- `v6-bf16core` is a redefined anchor: v5 anchor ran MLA/FFN as FP8 W8A16 copies (c45); v6 runs them in BF16.
- v6 changes the prefill kernel, KDA beta and speculation together; nothing here separates them.

## 6. Order, budget, restore

| Step | Launch | Work | Estimate |
|---|---|---|---|
| 1 | `v6-k6compact` score | gates 1–3, P-A, P-B r0 | 0.3 h |
| 2 | `v6-k6compact` serve | tasks reps 0–3 | 3.3 h |
| 3 | `v6-exlr8-k4` score | gates 1–3, P-A, P-B r0 | 0.3 h |
| 4 | `v6-exlr8-k4` serve | tasks reps 0–3 | 3.3 h |
| 5 | `v6-bf16core` serve | tasks reps 2–3 | 1.6 h |
| — | restore | the machine's usual serving setup, then two real requests | 0.1 h |

- **Total:** about 8.9 GPU-h, wall about 9.3 h. Pre-freeze probes: about 0.2 GPU-h.
- **Disk:** about 45 GB of dumps; listed for maintainer rm after scoring.
- **Job control:** detached under `systemd-run --user` (unit `v6-context`); restore on completion and on every error or
  signal exit; analysis CPU-only after restore. Each step leaves `ok/step-N`, so a re-run resumes.
