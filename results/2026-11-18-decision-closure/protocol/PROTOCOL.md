# Pre-Registered Protocol: Decision-Driven Closure (`2026-11-18-decision-closure`)

**Status:** Frozen (`FROZEN-V0.json` pre-Step-2; amended prior to `row128-best-partials` receipt inspection and prior to any Stage 2B request via `AMENDMENT-1.md`, re-frozen into `FROZEN.json` `0444`).  
**Scope & Segregation:** Self-contained study directory `<runs>/2026-11-18-decision-closure`. Reuses historical prompt sets and receipts strictly read-only. Makes **zero** edits to `<contrib>/cuteafd-eval`, `<data>/config/`, `<recipes>/`, or earlier `<runs>/2026-*` directories.

---

## 1. Study Objective & Why This Design

Following `2026-11-15-fp8-core-contrasts` and `2026-11-16-row128-code-speed`, four uncertainty gaps remained open between our static teacher-forced KL measurements, our 64-pair single-turn code benchmark (`L3`), and our earlier `2026-11-10-context-probe` long-context evaluation:

1. **Weight-Level Mechanism (`Gap M` — Closed in Step 1 CPU Audit below):** Which exact core tensors in `GLM-5.3-Flash` sit on a `pow2` FP8 grid, which sit on a `128×128`-block `amax/448` FP8 grid, which carry full 7-mantissa-bit BF16 precision, why did `anchor-best` equal `anchor-amax` bit-for-bit, what distinguishes `Row128` KDA's sub-matrices, and why did `fp8-compact` (`fp8c`) incur `+0.005` KL over `hqa` in `2026-11-10`?
2. **Multi-Turn Decode-Written History & Recurrent Drift (`Gap T` — Stage 2A):** `2026-11-10` Turn Check v1 had `<1.5%` (`~400` tokens) of history written by assistant decode and was formally withdrawn (`RESULTS.md §7`). Does multi-turn assistant-decoded history (`22K–90K` assistant tokens, `57%–97%` of total prompt length across 2–4 turns) diverge from cold prefill, and does `Row128` KDA (`row128-best-partials`) accumulate recurrent state drift with depth relative to `BF16` KDA (`kdaoff-best`, `anchor-best`)?
3. **Long-Context Graded Accuracy of Winning `BF16core` `best`-Scale Recipes (`Gap L` — Stage 2B):** While `fp8c` and `core-fp8` (`pow2`) already completed 4-pass graded long-context evaluations in `2026-11-15-fp8-core-contrasts` (`fp8c` matching `hqa` within `+0.0003` pooled), neither **`kdaoff-best`** (`163 tok/s C1`, full `1.00×` thinking length, `0.0319` P-A KL) nor **`row128-best-partials`** (`179 tok/s C1`, fastest `BF16core` recipe) has ever been tested on graded `4K` vs `127K` (`128k` item key) long-context tasks (`join`, `ledger`, `trace`). Running both isolates the pure 1-factor `Row128` KDA format effect at `127K` (`row128-best-partials - kdaoff-best`) and the `best`-scale + `partials` upgrade over `core-fp8` (`row128-best-partials - core-fp8`) without duplicating `fp8c`.
4. **Cross-Engine + Checkpoint K4 Anchor on Graded Long Context (`Gap X` — Stage 2B):** Every `2026-11-10` to `2026-11-16` graded task ran inside CuteAFD `v5.0.0`. Running `tpurtell` `vLLM` fork `v0.9.2` (`glm53-flash-exl3-k4@tpurtell+v0.9.2`, `brandonmusic/GLM-5.3-Flash-tr3-4bpw`) across **two independent container launches** (`r0` rep 0, `r1` rep 1) tests whether the `4K -> 127K` accuracy drop (`0.983 -> 0.918` 4-pass on `anchor`) is shared across engines/checkpoints or CuteAFD-specific, while establishing `vLLM K4`'s run-to-run flip floor. Because `tr3-4bpw` and `K4-Core-K6-BF16core` share official source BF16 core bytes (`d4b7d452...`) but **do not share routed `4bpw` EXL3 expert bytes** (`88a0b6a5...` vs `b700c0b3...`) and differ in runtime core precision (BF16 vs FP8/K6), every `vllm-k4` contrast is explicitly labeled **`engine + checkpoint`**.

---

## 2. Step 1 Completed Host & Source Audit Findings (`0` GPU-h, Updated per Amendment 1)

Full machine-readable receipts live in `host-checks/scale_audit.json` and `host-checks/draft_confidence_source_audit.json`.

### 2.1 Finding S1-A: Three Distinct Weight Populations in `GLM-5.3-Flash` (`fp8-scale-report.py`)

Running upstream `<stacks>/cuteafd-v5/scripts/qualify/fp8-scale-report.py` across all `418` 2D BF16 core matrices of `BF16core` (`049c0180`, layers `0..44`) and all `58` BF16 matrices of `HQA` (`e0ecc3d5`, layers `0..45`, where Layer `45` is MTP and unused under `DFlash2`) establishes three sharply separated tensor populations:

| Population | Tensors (`GLM-5.3-Flash`, layers `0..44`) | Single-Copy BF16 Footprint | `exact amax` | `exact pow2` | `relRMS amax` | `relRMS pow2` | `relRMS best` | Observed Grid & `best` Choice |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **1. `pow2` FP8-grid KDA data** | `34` KDA layers × `{q, k, v, o}_proj` (`136` matrices) | `4,563,402,752` (`8,704.0 MiB`) | `0.13–0.26` | **`0.82–0.86`** | `2.33e-2 – 2.77e-2` | **`3.86e-4 – 6.24e-4`** | **`3.86e-4 – 6.24e-4`** | Sit on a `pow2` E4M3 FP8 grid; `best` picks **`pow2` (`100%`, `~52×` lower error)** |
| **2. `block128` `amax` FP8-grid MLA & FFN** | `11` MLA × `{q_a, q_b, kv_a, o}_proj` + `3` dense MLP × `3` + `42` shared_experts × `3` (`179` matrices) | `2,617,245,696` (`4,992.0 MiB`) | `0.13–0.26` | `0.14–0.26` | **`1.55e-3 – 1.76e-3`** | `2.28e-2 – 2.50e-2` | **`1.55e-3 – 1.76e-3`** | Sit on a `128×128`-block `amax/448` FP8 grid dequantized to BF16 (`0.16%` = BF16 mantissa floor); `best` picks **`amax` (`100%`, `~15×` lower error)** |
| **3. Full-BF16 KDA gates & `lm_head`** | `34` KDA layers × `{f_a, g_a, b}_proj` (`102` matrices) + `lm_head` (`1` matrix) | Gates: `44,564,480` (**`85.0 MiB`** single-copy / **`153.0 MiB`** 2-GPU resident)<br>Head: `634,388,480` (`1,210.0 MiB`) | `0.020–0.022` | `0.063` | `2.57e-2` | `2.66e-2` | **`2.49e-2 – 2.50e-2`** | Full 7-mantissa-bit BF16 (`~2.5%` E4M3 quantization floor, **`55×` higher error than `q/k/v/o`**) |

**Direct mechanistic consequences & hypotheses:**
1. **Why `anchor-best` == `anchor-amax` (`0.0000` KL):** Every single one of the `179` MLA + dense/shared FFN matrices (including all `11` MLA `o_proj` matrices at layers `3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43`) sits on a `128×128` `amax/448` FP8 grid where `best == amax`.
2. **Why `core-fp8` (`pow2`) -> `row128-best` (`best`) erased `82%–90%` of the static KL penalty:** Default `pow2` forced power-of-two scales onto Population 2 (`179` `block128`-`amax` MLA/FFN matrices), inflating their prefill weight error `15×` (`0.16% -> 2.4%`). `FP8_SCALES=best` keeps `pow2` on Population 1 (`0.045%` error) and `amax` on Population 2 (`0.16%` error).
3. **`w_aux = [f_a; g_a; b]` thinking-length hypothesis (untested directly without an engine split):** KDA's `q/k/v/o` (`99.03%` of KDA weights) sit on a `pow2` E4M3 grid (`relRMS ~ 4.5e-4`), whereas KDA's `102` recurrent gate/write-rate matrices (`f_a_proj`, `g_a_proj`, `b_proj`) carry full 7-mantissa-bit BF16 precision (`relRMS = 2.50%` under E4M3, `55×` higher), while saving only **`41.2 MiB` single-copy / `74.1 MiB` (`37.1 MiB/GPU`) 2-GPU resident VRAM** (per `weights.rs:829–840`, `f_a` and `g_a` replicate on both ranks `68 MiB/GPU` while `b` head-shards `8.5 MiB/GPU` → `153.0 MiB` total 2-GPU resident BF16). **Important counter-check:** `lm_head` carries the exact same `~2.50%` E4M3 `relRMS` error (`2.496e-2` under `best`), yet switching `lm_head` between FP8 and BF16 produced no detected thinking-length effect (`1.037x [0.998, 1.083]` combined with `W8A16` prefill). Thus `~2.5%` E4M3 error alone is not sufficient to shorten reasoning; whether recurrent gate propagation inside `[f_a; g_a; b]` drives the `1.35×` length shift remains a **hypothesis** until tested directly.

### 2.2 Finding S1-B: Fixed `Fp8Scales::Amax` Rule in `ATTENTION_MODE=fp8-compact`

In `<stacks>/cuteafd-v5/rust/crates/cuteafd-daemon/src/shared/native_attention.rs:74`:
```rust
let rule = if mode == AttentionMode::Fp8Compact { crate::shared::fp8_linear::Fp8Scales::Amax } else { rule };
```
`AttentionMode::Fp8Compact` unconditionally overrides `--fp8-scales` with `Fp8Scales::Amax`. Because `HQA` (`e0ecc3d5`) stores BF16 copies of all `34` `pow2`-grid KDA `o_proj` matrices alongside the `12` MLA/MTP `o_proj` matrices, `fp8c` quantizes all `34` KDA `o_proj` matrices with `Amax` (`relRMS = 2.65e-2`, `14%` exact) instead of `Best`/`Pow2` (`relRMS = 5.0e-4`, `84%` exact — about `50×` the error on `1.14B` KDA `o_proj` weights; `45`-layer `o_proj` `relRMS` `2.00e-2` vs `1.12e-3`). The protocol put this forward as a possible explanation of `fp8c`'s `+0.005` Layer-1 KL gap over `hqa` in `2026-11-10`; it was not tested as a cause. Stock `v5.0.0` `fp8c` is tested as-shipped in Stage 2A; any upstream patch requires explicit maintainer approval.

### 2.3 Finding S1-C: `calibrate-draft-confidence.py` Emitter Absent in Stock `v5.0.0`

`<stacks>/cuteafd-v5/scripts/bench/calibrate-draft-confidence.py:48` filters JSONL trace records on `row.get("type") == "draft_confidence"` with 4-element `features`, `proposed == 7`, and `accepted`. Grepping all of `<stacks>/cuteafd-v5/rust/` confirms zero emitters of `"draft_confidence"` exist in `v5.0.0` (`glm5_flash/serve.rs:1670–1683` logs `round, spec, request_ids, lengths, accepted, neural_tokens` without `d.features`). Accordingly, the `0.5 h` draft-confidence calibration step is omitted, and all CuteAFD arms share the identical built-in generic GLM-5.3 selector fit.

---

## 3. Experimental Design & Corrected GPU Budget (`~5.8–6.2 h` Total Wall Time Under Amendment 1)

### 3.1 Stage 2A — `Turn Check v2` (`~1.45 h` across 4 CuteAFD `v5.0.0` arms)

**Fixtures (`turncheck_v2/conversations/conv-00..05.json`):** Six deterministic multi-turn conversations tokenized once with `tokenizer.json` (`19e77364...`) using CuteAFD's exact `clear_thinking=false` template (`[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>...`), built exclusively from complete, natural `finish_reason == "stop"` replies of `anchor-best` (`2026-11-16`) and `anchor` (`2026-11-10`):

- **`conv-00..02` (`code-2turn`):** 2 full Python-package coding turns + Turn-2 cross-package audit prompt (`mid`: `32.3K–42.9K` tok, `92.3%–93.7%` assistant; `final`: `67.4K–92.9K` tok, **`96.3%–97.0%` assistant-written**).
- **`conv-03..04` (`trace-4turn`, `ledger-4turn`):** 4 `4k` exact-match reasoning+answer turns + Turn-4 cross-turn audit prompt (`final`: `38.8K–49.5K` tok, **`57.4%–66.6%` assistant-written across 4 turn boundaries**).
- **`conv-05` (`hybrid-4turn`):** 3 `4k` `join`/`ledger`/`trace` turns + 1 `37.4K`-token `code` turn + Turn-4 synthesis prompt (`final`: `68.8K` tok, **`80.3%` assistant-written across 4 turn boundaries**).

**Arms (`turn` launch form: `ENABLE_BENCH=on`, `API_KEY_FILE`, `PROBE_DUMP_ROOT`):**
1. `anchor-best` (`BF16core`, `KDA_FP8=off`, `FP8_HEAD=off`, `FP8_PREFILL=off`, `FP8_SCALES=best`)
2. `kdaoff-best` (`BF16core`, `KDA_FP8=off`, `FP8_SCALES=best`)
3. `row128-best-partials` (`BF16core`, `KDA_SPLIT=partials`, `FP8_SCALES=best`)
4. `fp8c` (`HQA`, `ATTENTION_MODE=fp8-compact`)

**Probes per arm (`992` full-vocab F32 safetensors log-prob rows per arm, `~615 MB`):**
- **Part A (12 turn frontiers = `mid` + `final` × 6 conversations, `record_rows = 16`; `record_state` is a no-op in `glm5_flash` `v5.0.0`):** `cold`, `cold_b` (floor on `conv-00.final` and `conv-03.final`), `cuts`, and `decode64` (`cold_steps` running prior assistant spans as `64`-row decode steps and user spans as `<=4096` prefill).
- **Part B (continuous multi-turn `score_path="decode"`, `verify_rows=64`):** `64` evenly spread positions inside assistant spans per conversation (`384` positions per arm across `0–90K` cumulative assistant tokens; intermediate user turns `U1..U3` also pass through `64`-row decode steps identically across all 4 arms because `probe.rs:190` forbids combining `cold_steps` + `score_from`).

### 3.2 Stage 2B — Graded `4K` + `127K` Long-Context & Cross-Engine Gate (`~4.3–4.7 h` under Amendment 1)

**Items & Pairing:** `<runs>/2026-11-10-context-probe/items/measured` (`60` items: `20` `ledger`, `20` `join`, `20` `trace`) at lengths `4k` and `128k` (`127K` rendered tokens) = `120` requests per pass. Uses identical `SALT = "CONTEXT-PROBE-2026-11-10"`, `seed_for("single", rep, ...)`, `nonce_for`, `temperature = 1.0`, `top_p = 0.95`, `top_k = -1`, `max_tokens = 32768`, `concurrency = 8`, pairing against saved `2026-11-10` receipts (`anchor`, `hqa`, `compact`, `exlr8-k4`, `k325-fp8`) and saved `2026-11-15` receipts (`fp8c`, `core-fp8`, `k325-fp8c`).

**Wall-time calibration from `2026-11-15` & `2026-11-10` receipts:** Full 4-length passes (`240` reqs across `4k, 16k, 64k, 128k`) took `1.19 h` (`core-fp8`), `1.27–1.30 h` (`fp8c`), and `1.20–1.29 h` (`anchor`), of which `4k + 128k` (`120` reqs) was `50%–53%` (`0.60–0.69 h` per `120`-req pass by `sum(dur_s)/8`). With `~10%` tail-drain + launch overhead:
1. `kdaoff-best` (CuteAFD `v5.0.0`, `serve` form, `m0`, **`rep = 0` + `rep = 1`**, `240` reqs, **`~1.40–1.50 h`**)
2. `row128-best-partials` (CuteAFD `v5.0.0`, `serve` form, `m0`, **`rep = 0` + `rep = 1`**, `240` reqs, **`~1.25–1.35 h`**)
3. `vllm-k4` (`tpurtell` `vLLM` fork `v0.9.2`, recipe `glm53-flash-exl3-k4@tpurtell+v0.9.2`, **two separate container launches**: `r0` with `rep = 0` and `r1` with `rep = 1`, `240` reqs total, **`~1.65–1.85 h`**).

---

## 4. Pre-Registered Endpoints, Multiplicity & Reporting Rules (Amendment 1)

### 4.1 Stage 2A Endpoints (`analyze_turncheck_v2.py`)
- **Floor gate:** `cold` vs `cold_b` must equal `0.0` exact KL (`16/16` hash-equal rows) on every arm.
- **Within-arm multi-turn geometry:** Exact row-0 KL (`12` frontiers, `0` token divergence) and 16-row greedy prefix agreement for `cold vs cuts` and `cuts vs decode64`, reporting unclipped mean, median, and 5%-trimmed mean KL with 10,000-draw conversation-cluster bootstrap 95% CIs.
- **Between-arm recurrent KDA drift (Primary Stage 2A question):** On Part B (`384` matched decode-scored multi-turn positions) and Part A (`decode64` row 0), measure `KL(kdaoff-best || row128-best-partials)` across `<25K`, `25K–50K`, and `>50K` cumulative assistant tokens using **median KL, 5%-trimmed mean KL, deep/shallow relative ratios (`>50K / <25K`), sure-row (`p_ref >= 0.90`) KL, unclipped mean KL, and `>1.0 nat` collapse-row counts**, reporting both **pure `code-2turn` (`conv-00..02`, `n = 3`)** and **pooled `n = 4` (`conv-00, 01, 02, 05`)** depth slopes (`>50K - <25K`).

### 4.2 Stage 2B Primary Family (`m = 4` Bonferroni + Unadjusted 95% CIs, `analyze_tasks_dc.py`)
Unit of analysis is the **item** (`n = 60`), 10,000-draw item bootstrap. Unfinished replies (`cap`, `repetition`) score `0` and are tabulated beside every score. Per **Amendment 1 (`U1`)**, primary `paired_diffs` averages **all available reps per item within each arm** (`r0..r3` for 4-pass historical arms, `r0..r1` for 2-pass Stage 2B arms) before taking `item_mean(B) - item_mean(A)`; strict matched-rep pairing (`rep in {0, 1}`) is retained alongside as a secondary sensitivity table. Every contrast includes an automated `prompt_tokens_parity` check at **both `4k` and `128k` (`127K`)**.

Primary contrasts (`m = 4`, reporting both `95%` unadjusted and `98.75%` Bonferroni intervals):
1. `kdaoff-best - anchor` *(same engine & expert checkpoint)*: Does `kdaoff-best` preserve `anchor`'s `4K` and `127K` accuracy?
2. `row128-best-partials - kdaoff-best` *(same engine & expert checkpoint)*: Pure 1-factor `Row128` KDA format step (`best` scales and `partials` split held fixed) on `4K` and `127K` graded tasks (`rep 0 + rep 1` on both arms).
3. `row128-best-partials - core-fp8` *(same engine & expert checkpoint)*: Does `FP8_SCALES=best` + `partials` improve `4K`/`127K` graded accuracy over `core-fp8` (`pow2` + `output-shard`, 4-pass `2026-11-15` receipts)?
4. `kdaoff-best - vllm-k4` **`[engine + checkpoint]`**: Cross-engine + checkpoint test on `4K` and `127K` (`128k - 4k` interaction tests whether long-context degradation differs between CuteAFD `v5.0.0` + `wrldsuksgo2mars` `K4` experts and `tpurtell` `vLLM v0.9.2` + `brandonmusic` `tr3-4bpw` experts + BF16 core).

Secondary contrasts (unadjusted 95% CIs, labeled exploratory/contextual): `fp8c - vllm-k4`, `anchor - vllm-k4`, `hqa - vllm-k4`, `row128-best-partials - vllm-k4`, `compact - vllm-k4`, `exlr8-k4 - vllm-k4`, `k325-fp8 - vllm-k4` (all labeled **`[engine + checkpoint]`**), `fp8c - kdaoff-best`, `fp8c - row128-best-partials`, and `ledger`-only `128k` sensitivity.

**Non-null reporting rule:** Any interval spanning `0` MUST be reported as `"not detected; rules out [lo, hi]"` (with both unadjusted and `m = 4` Bonferroni bounds for primary contrasts), never as `"no effect"`.

---

## 5. Pre-Registered Decision Gate for Optional Step 3 (Amendment 1)

**Mandatory approval gate:** **Any Step 3 engine patch or follow-up GPU run requires explicit maintainer approval even if a gate trips.** Step 2 always finishes by restoring the machine's usual serving setup on `:8001` and reporting the full evaluation.

1. **Close & Adopt Existing Production Tiering (Skip Step 3):**
   If (a) `kdaoff-best - anchor` (all-rep item-paired) rules out a pooled loss worse than `-0.030` (unadjusted) with no detected `128k - 4k` degradation, AND (b) `row128-best-partials` vs `kdaoff-best` in Stage 2A shows bounded, non-growing multi-turn KL **relative to its own shallow bin (`<25K`)** (`trimmed5_KL(>50K) <= 2.0 × trimmed5_KL(<25K)`, `median_KL(>50K) <= 2.0 × median_KL(<25K)`, and trimmed drift slope `trimmed5_KL(>50K) - trimmed5_KL(<25K) < +0.005` nats on both pooled `n = 4` and pure `code-2turn` `n = 3`, with unclipped mean KL and `>1.0 nat` collapse-row counts reported alongside), then stock `v5.0.0` recipes already span the Pareto frontier cleanly and no custom fork is recommended.
2. **Propose Step 3A (`native_attention.rs:74` 1-line `Best` Scale Fix for `fp8-compact`, subject to maintainer approval):**
   If `fp8c` vs `anchor-best` shows growing Stage 2A multi-turn drift relative to its own shallow bin (`trimmed5_KL(>50K) > 2.0 × trimmed5_KL(<25K)` or `trimmed5_drift_slope >= +0.005` nats), propose patching `shared/native_attention.rs:74` to honor `Fp8Scales::Best`.
3. **Propose Step 3B (Testing the `w_aux = [f_a; g_a; b]` Hypothesis, subject to maintainer approval):**
   If `row128-best-partials` exhibits growing multi-turn recurrent drift (`trimmed5_KL(>50K) > 2.0 × trimmed5_KL(<25K)` or `trimmed5_drift_slope >= +0.005` nats) OR detected `127K` accuracy degradation vs `kdaoff-best`, propose testing `--kda-fp8 channel --fp8-scales best` (`0.5 h` screen) and/or a surgical `BF16 w_aux` (`85.0 MiB` checkpoint / `153.0 MiB` 2-GPU resident) + `Row128 best` `q/k/v/o` split.
