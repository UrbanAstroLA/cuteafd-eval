# Pre-Registered Protocol: FP8 head / FP8 prefill ablation (`2026-11-19-head-prefill-ablation`)

**Status:** frozen before any request (`FROZEN.json`, `0444`: sha256 of this file, the orchestrator, the analysis
script, the launch-check wrapper and the byte-identical copies of the decision-closure drivers). First-request time is
recorded in `tasks/<arm>/a0/single-rep<r>/report.json` (`started`) and `logs/run.log`; both must be later than
`frozen_at`. Maintainer approval for this GPU run was given on 2026-11-19 after the replication's pre-stated
read came out "indicated".

**Scope and segregation:** self-contained directory `<runs>/2026-11-19-head-prefill-ablation`. Reads
`2026-11-18-decision-closure` (kdaoff-best reps 0–1), `2026-11-19-phase3-replication` (kdaoff-best reps 2–3),
`2026-11-10-context-probe` (items, anchor reps 0–3) and the stage0 `client.py` strictly read-only. Writes nothing
outside this directory; no edits to `<contrib>`, `<data>/config`, `<recipes>`, `<stacks>` or earlier runs.

## 1. Question

Over four passes, `kdaoff-best` (BF16 KDA, FP8 head, FP8 MLA/FFN prefill, `FP8_SCALES=best`) scored 0.031 below
`anchor` (BF16 KDA, BF16 head, W8A16 prefill, pow2 scales) at 128K: unadjusted [−0.065, −0.001], m=4 [−0.074, +0.007];
the gap sits in `ledger` and mostly in extra unfinished replies (finished cells: −0.014 [−0.033, +0.003]). Three
settings separate the arms. This study turns off the FP8 head and the FP8 prefill one at a time, keeping `best` scales
and BF16 KDA, to ask which of the two carries the difference — if either does.

Stated in advance: the difference is borderline (one bound at −0.0005), so the most likely outcome is that neither ablation
arm separates from `kdaoff-best` or from `anchor` after correction. That outcome is informative (it says the dip is not
attributable to head or prefill at this power) and will be reported as such, not as "no effect".

## 2. Design

| Element | Value |
|---|---|
| Arms (new) | `headoff-best`: `--set GLM5_FLASH_KDA_FP8=off --set GLM5_FLASH_FP8_HEAD=off --set FP8_SCALES=best` (expect log `head="BF16"`, `fp8_prefill=[Mla, Ffn]`); `prefilloff-best`: `--set GLM5_FLASH_KDA_FP8=off --set GLM5_FLASH_FP8_PREFILL=off --set FP8_SCALES=best` (expect `head="FP8"`, `fp8_prefill=[None]`) |
| Config / stack | `local/glm53-flash-exl3-k4-core-k6-bf16core-2rtx.config`, `<stacks>/cuteafd-v5` (CuteAFD v5.0.0, unmodified launcher), `serve` form |
| Launch gate | `drivers/check_launch_abl.py` (wrapper registering the two expected configurations, delegating to the unchanged `check_launch_dc.py`): image digest `6194637e…`, argv scales, `kda_fp8=Off`, head, prefill, attention mode `hqa`, pool in [1.5M, 2.097M]. Must pass before any request. |
| Comparators (by pointer, not copied) | `kdaoff-best` reps 0–1 (`decision-closure/tasks/kdaoff-best/m0`) + reps 2–3 (`phase3-replication/tasks/kdaoff-best/m1`); `anchor` reps 0–3 (`2026-11-10-context-probe/tasks/anchor/m0`) |
| Items / lengths | `items/measured`, 60 items (20 join, 20 ledger, 20 trace), `4k` and `128k` (127K rendered); per-item sha256 verified |
| Reps | 0, 1, 2, 3 (run tag `a0`, one container launch per arm, all four reps inside it) |
| Seeds / sampling | `seed_for("single", rep, …)`, `SALT CONTEXT-PROBE-2026-11-10`; T 1.0, top_p 0.95, top_k −1, `max_tokens 32768`, concurrency 8, `enable_thinking true, clear_thinking false` — identical to every paired arm |
| Driver | `drivers/run_tasks_dc.py` unchanged (sha in `drivers/SOURCE-SHA256.txt`); `--arm <arm> --run-tag a0 --set measured --rep <r> --lengths 4k 128k --concurrency 8 --max-tokens 32768` |
| Scoring | `tasklib_dc.py` unchanged; unfinished (`cap`, `repetition`) score 0 |
| Order | `headoff-best` reps 0–3 → `prefilloff-best` reps 0–3 → restore the machine's usual serving setup |
| Pre-request checks | the machine's usual serving setup stopped via the stack's `stop.sh`; `nvidia-smi --query-compute-apps` after excluding desktop clients (graphics clients are not listed, so the full `nvidia-smi` is also saved) |
| Restore | `restore_standing_vllm` verbatim from decision-closure `run_step2.sh` (restart from recipe, wait for ready, real request `ready`), then a second independent request (`7 × 6`); on completion and on any error/signal exit |
| Budget | ~2.9 h per arm (4 reps), ~6 h total + 0.1 h restore; detached under `systemd-run --user` |

## 3. Analysis (`drivers/analyze_ablation.py`, frozen)

Estimator: decision-closure Amendment-1 primary, imported unchanged — item unit (n = 60 per length), item score = mean
over all reps within arm, paired `item_mean(B) − item_mean(A)`, 10,000-draw item bootstrap (`random.Random(5)`, items
sorted), percentile interval; pooled = equal weight per length. Prompt-token parity checked on every pair at both
lengths. Finished-only and unfinished counts reported beside every number (per arm × length × rep, by family), plus
the item-paired contrast restricted to cells where every rep of both arms finished (conditional, exploratory).
Descriptive metrics per arm × length × rep: reasoning chars, completion tokens, decode tok/s, TTFT, finish classes.

### 3.1 Endpoints and multiplicity

- **Primary family, m = 2, read on the Bonferroni (97.5%) percentile interval:**
  1. `headoff-best − kdaoff-best` at 128K;
  2. `prefilloff-best − kdaoff-best` at 128K.
  Expected sign if a factor carries the dip: **positive** (turning it off recovers accuracy).
- **Secondary (unadjusted 95%):** `headoff-best − anchor` at 128K; `prefilloff-best − anchor` at 128K;
  `kdaoff-best − anchor` at 128K (context, already known); pooled, 4K and 128K−4K cells of every contrast;
  `prefilloff-best − headoff-best` (exploratory); ledger-only 128K (exploratory).
- **Descriptive:** unfinished counts by family per arm and rep.

Wording rule: any interval including 0 is written "not detected; rules out outside [lo, hi]", never "no effect".

### 3.2 Pre-stated attribution read (implemented verbatim in `attribution()`)

Let H = `headoff − kdaoff` at 128K and Pf = `prefilloff − kdaoff` at 128K, both on the m = 2 interval; Ha, Pa = each arm −
anchor at 128K, unadjusted.

| pattern | read |
|---|---|
| either H or Pf has a bound within **0.005** of 0 | **borderline — no attribution**; reported as borderline |
| H above 0, Pf includes 0 | **attributed to the FP8 head**; "full" if Ha includes 0, "partial" if Ha still below 0 |
| Pf above 0, H includes 0 | **attributed to FP8 MLA/FFN prefill**; full / partial by Pa likewise |
| H above 0 and Pf above 0 | **both** contribute |
| H and Pf both include 0, Ha and Pa both below 0 | **neither**: both arms remain below anchor; the difference is not head-only or prefill-only (remaining candidates: `FP8_SCALES=best`, the combination, or the kdaoff-best deficit being noise) |
| H and Pf both include 0, Ha or Pa includes 0 | **neither detected**: no primary contrast separates from 0 at this power; no attribution |
| anything else (e.g. a primary below 0) | **unanticipated**; reported as such, no attribution |

The study does not rank arms, does not call any arm a winner, and does not propose further GPU work on its own; any
follow-up is for the maintainer.

### 3.3 Limits stated in advance

`FP8_SCALES=best` is not ablated: both new arms carry it, `anchor` carries pow2. Static-KL evidence says best and pow2
are bit-identical on the MLA/FFN population when the head is BF16 and prefill is W8A16 (anchor-best = anchor-amax;
anchor-amax − anchor not detected), so a "neither" outcome would point at the scale rule only through its interaction
with an FP8 path, or at noise. Four passes give 128K half-widths of ~0.03; differences inside that are neither shown nor
excluded. One item set, one model family, one engine.
