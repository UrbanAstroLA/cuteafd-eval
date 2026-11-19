# Decision-Driven Closure Report (`2026-11-18-decision-closure`)

- **Status:** **Closed (no Step 3 gate tripped; Step 3 not run).**
- **Protocol & Freeze Chain:** Pre-registered in `PROTOCOL.md` (`FROZEN-V0.json` pre-Step-2), amended before inspecting any `row128-best-partials` Stage 2A probe receipts and before any Stage 2B GPU request (`AMENDMENT-1.md`, re-frozen `0444` in `FROZEN.json` at `2026-11-18T15:29:18-0800`, recording `row128-best-partials/r0/run_report.json` metadata `mtime = 2026-11-18T15:16:01-0800`).
- **Execution Health:** `7.07 h`² active GPU wall time across `8`² server launches (`4` Stage 2A `turn` + `4` Stage 2B `serve`), **`0` failed requests**, **`0` CUDA/NCCL/OOM errors**.

---

## 1. Executive Summary & Pre-Registered Step 3 Gate Verdict

| Question / Gap | Verdict | Headline Measured Evidence |
|---|---|---|
| **Gap M** — Weight-grid mechanism (Step 1 CPU Audit) | **Closed** | `GLM-5.3-Flash` core splits cleanly into three populations: (1) `136` KDA `q/k/v/o` matrices sit on a `pow2` E4M3 FP8 grid (`relRMS 4.5e-4`); (2) `179` MLA + dense/shared FFN matrices (`4,992.0 MiB` BF16) sit on a `128×128`-block `amax/448` FP8 grid (`relRMS 1.6e-3`); (3) `102` KDA `[f_a; g_a; b]` gates (`85.0 MiB` checkpoint / `153.0 MiB` 2-GPU resident) + `lm_head` carry full 7-mantissa-bit BF16 (`relRMS ~2.50%`). Also: fp8-compact converts with a fixed amax rule (`shared/native_attention.rs:74`); on the `34` `HQA` KDA `o_proj` matrices that gives relRMS about `2.6%` under amax against about `0.05%` under pow2. The source check also confirmed `"draft_confidence"` trace emission is absent in stock `v5.0.0`. |
| **Gap T** — Multi-turn decode-written history & recurrent KDA drift (Stage 2A, `Turn Check v2`) | **Closed — No Growing Drift Detected** | Exact `0.0` determinism floor (`16/16` hash-equal) on all 4 arms. Across `6` conversations (`38.8K–92.9K` tok, `57%–97%` assistant-decoded, `2–4` turns), `cold vs decode64` row-0 KL is `<0.0017` nats mean (`<0.0004` median; `12/12` top-1 equal on all 4 arms). Across `384` continuous decode-scored positions (`0–90K` assistant tokens), **zero `>1.0 nat` collapse rows occur on any arm**, and no growth with depth was detected: deep (`>50K`) vs shallow (`<25K`) `trimmed5` KL is lower on every contrast, and 1 of 4 trimmed slopes excludes 0, negative (`row128-best-partials vs kdaoff-best`: ratio `0.720×` pooled `n=4` / `0.670×` pure code `n=3`, `trimmed5_slope = -0.00316`; `fp8c vs anchor-best`: ratio `0.887×` / `0.863×`, `slope = -0.00225`). |
| **Gap L** — Graded `4K` & `127K` accuracy of `BF16core` `best`-scale arms (Stage 2B) | **Closed — No Detected `128K` Loss on `row128-best-partials`; `kdaoff-best` Dip Not Separated from Noise** | **`row128-best-partials`** (`240` reqs, `rep 0+1`) scored `0.9156` at `128K` (`2/120 = 1.7%` caps), with no detected difference vs `core-fp8` (`0.9156`, diff `+0.0000`, `m=4 [-0.042, +0.039]`) or `anchor` (`0.9177`, diff `-0.0021`, unadj `[-0.037, +0.030]`), and `+0.0344` vs `kdaoff-best` (not detected; `m=4 [-0.014, +0.086]`). **`kdaoff-best`** scored `0.8812` at `128K` (`rep 0 = 0.8833`, `rep 1 = 0.8792`; `5/120` unf), concentrated in `128K` `ledger` (`0.7469` ITT / `0.8074` fin-only), **not separated from noise** (`n = 2`, `m = 4` CI spans `0`; cf. the `2026-11-10` 2-pass `ledger` lean that vanished at 4 passes). |

### Pre-Registered Step 3 Gate Evaluation (`PROTOCOL.md §5`, Amendment 1)

| Gate | Criterion | Measured Value | Outcome |
|---|---|---|---|
| **Gate 1(a)** (`kdaoff-best` closure) | `kdaoff-best - anchor` all-rep item-paired rules out pooled loss worse than `-0.030` (unadj) with no detected `128k - 4k` degradation | Pooled: `-0.0193`, unadj **`[-0.0396, -0.0005]`** (`m=4 [-0.0451, +0.0042]`); `128k - 4k`: `-0.0344`, unadj `[-0.0755, +0.0036]` (`m=4 [-0.0870, +0.0120]`) | **NOT MET** (`-0.0396 < -0.030`; `n = 2` `ledger`-concentrated dip, not separated from noise at `m = 4`) |
| **Gate 1(b)** (`Row128` Stage 2A drift) | `row128-best-partials vs kdaoff-best`: `trimmed5(>50K)/(<25K) <= 2.0×`, `median(>50K)/(<25K) <= 2.0×`, `trimmed5_slope < +0.005` on both `n=4` and pure `n=3` | `n=4`: `trim5` ratio **`0.720×`**, `med` ratio **`0.151×`**, `slope = -0.00316`; `n=3`: `trim5` ratio **`0.670×`**, `med` ratio **`0.105×`**, `slope = -0.00287`; `0` rows `>1.0 nat` | **PASS** (no growth detected; 1 of 4 trimmed slopes excludes 0, negative) |
| **Gate 3A** (`fp8c` scale-rule follow-up) | Trigger if `fp8c vs anchor-best` shows `trimmed5` ratio `> 2.0×` OR `trimmed5_slope >= +0.005` | `n=4`: `trim5` ratio **`0.887×`**, `slope = -0.00225`; `n=3`: `trim5` ratio **`0.863×`**, `slope = -0.00207`; `0` rows `>1.0 nat` | **DOES NOT TRIP** |
| **Gate 3B** (`w_aux` BF16/channel patch) | Trigger if `row128-best-partials` shows growing Stage 2A drift OR detected `127K` accuracy loss vs `kdaoff-best` | Stage 2A: negative slope (`-0.00316`, `0.720×`); Stage 2B `128K`: `+0.0344` (`unadj [-0.0031, +0.0740]`, `m=4 [-0.0135, +0.0865]`, not detected) | **DOES NOT TRIP** |

**Decision:** Neither engine-patch gate (`3A` or `3B`) tripped; **Step 3 is skipped and the study is closed.**

---

## 2. Wall-Time & Launch Audit

| Stage & Arm | Launch Form / Recipe | KV Pool (tok) | Requests / Probes | Wall Time | Runtime Errors |
|---|---|---:|---:|---:|---:|
| Stage 2A — `anchor-best` | CuteAFD `v5.0.0` `turn`, `BF16core`, `KDA=off, HEAD=off, PREFILL=off, SCALES=best` | `1,985,536` | `38` probes (`992` rows) | `22.5 min` (`0.38 h`) | `0` |
| Stage 2A — `kdaoff-best` | CuteAFD `v5.0.0` `turn`, `BF16core`, `KDA=off, SCALES=best` | `1,985,536` | `38` probes (`992` rows) | `22.8 min` (`0.38 h`) | `0` |
| Stage 2A — `row128-best-partials` | CuteAFD `v5.0.0` `turn`, `BF16core`, `KDA_SPLIT=partials, SCALES=best` | `2,097,152` | `38` probes (`992` rows) | `23.1 min` (`0.38 h`) | `0` |
| *(Amendment 1 pre-Stage-2B freeze)* | *Zero GPU; `FROZEN.json` written `15:29:18` prior to reading any `row128-best-partials` receipts* | — | — | *`14.2 min` pause* | — |
| Stage 2A — `fp8c` | CuteAFD `v5.0.0` `turn`, `HQA`, `ATTENTION_MODE=fp8-compact` | `2,097,152` | `38` probes (`992` rows) | `23.7 min` (`0.40 h`) | `0` |
| Stage 2B — `kdaoff-best` (`rep 0+1`) | CuteAFD `v5.0.0` `serve`, `BF16core`, `KDA=off, SCALES=best` | `1,977,856` | `240` (`4K`+`127K` × 2) | `87.6 min` (`1.46 h`) | `0` |
| Stage 2B — `row128-best-partials` (`rep 0+1`) | CuteAFD `v5.0.0` `serve`, `BF16core`, `KDA_SPLIT=partials, SCALES=best` | `2,097,152` | `240` (`4K`+`127K` × 2) | `85.9 min` (`1.43 h`) | `0` |
| Restore of the machine's usual serving setup | — | — | Health + `reply='ready'` | `5.9 min` (`0.10 h`) | `0` |
| **Total Active GPU Time**² | | | **`152` probes + `720` tasks** | **`7.07 h`** | **`0`** |

² Includes the run's two cross-engine launches (240 tasks; 1.30 h + 1.24 h = 2.54 h), whose rows are removed from this copy (data under `uploaded-not-analysed/`). CuteAFD only: 6 launches (4 Stage 2A `turn`, 2 Stage 2B `serve`), 152 probes + 480 tasks, 4.53 h (the sum of the rows shown, including the restore).

---

## 3. Stage 2A Results — `Turn Check v2` (Multi-Turn History & Recurrent Drift)

Source receipt: `analysis/TURNCHECK_V2_SUMMARY.json` (`schema = turncheck-v2-summary-amend1`).

### 3.1 Within-Arm Multi-Turn Geometry (`12` Frontiers Across `6` Conversations, `22.3K–90.1K` Assistant Tokens)

| Arm | `cold vs cold_b` (Floor, `n=2`) | `cold vs cuts` Row-0 KL (mean / med / max) | `cuts vs decode64` Row-0 KL (mean / med / max) | `cold vs decode64` Row-0 KL (mean / med / max) | `cold vs decode64` Top-1 & Greedy Prefix Med |
|---|---|---|---|---|---|
| **`anchor-best`** | **`0.0` (`2/2` hash-eq, `16/16` tok)** | `0.000934` / `0.000122` / `0.00582` | `0.000462` / `0.000053` / `0.00220` | `0.000915` / `0.000082` / `0.00373` | `12/12` top-1, `16.0/16` tok |
| **`kdaoff-best`** | **`0.0` (`2/2` hash-eq, `16/16` tok)** | `0.000963` / `0.000299` / `0.00366` | `0.001280` / `0.000452` / `0.00575` | `0.001103` / `0.000306` / `0.00454` | `12/12` top-1, `12.5/16` tok |
| **`row128-best-partials`** | **`0.0` (`2/2` hash-eq, `16/16` tok)** | `0.001979` / `0.000782` / `0.00758` | `0.001789` / `0.000364` / `0.01016` | `0.001230` / `0.000385` / `0.00696` | `12/12` top-1, `16.0/16` tok |
| **`fp8c`** | **`0.0` (`2/2` hash-eq, `16/16` tok)** | `0.001141` / `0.000605` / `0.00583` | `0.002595` / `0.000908` / `0.01136` | `0.001657` / `0.000112` / `0.00987` | `12/12` top-1, `16.0/16` tok |

### 3.2 Between-Arm Recurrent KDA Drift (Part A `decode64` & Part B `384` Continuous Decode Positions)

| Pair (`candidate` vs `reference`) | Part A `decode64` (`12` front.)<br>top-1 / tok med / mean KL | Part B All (`n=384`)<br>top-1 / mean / med / `trim5` / `>1.0` | Part B Sure (`p>=0.90`)<br>mean / med / `trim5` | Depth Trend `n=4` (`>50K / <25K`)<br>`trim5` ratio / `med` ratio / `trim5` slope | Depth Trend Pure `code` `n=3`<br>`trim5` ratio / `med` ratio / `trim5` slope | Part B Excess NLL Cluster `[95% CI]` |
|---|---|---|---|---|---|---|
| **`row128-best-partials` vs `kdaoff-best`** *(1-factor `Row128`)* | `12/12` / `16.0` / `0.000733` | `0.9870` / `0.00705` / `1.1e-5` / `0.00343` / **`0`** | `0.00094` / `2e-6` / `0.00024` | **`0.720×`** / **`0.151×`** / **`-0.00316`** `[-0.00555, -0.00032]` | **`0.670×`** / **`0.105×`** / **`-0.00287`** `[-0.00633, +0.00093]` | `+0.00606` `[-0.00112, +0.01371]` *(not detected)* |
| **`kdaoff-best` vs `anchor-best`** *(FP8 best head+prefill)* | `12/12` / `16.0` / `0.001358` | `0.9844` / `0.00626` / `7.6e-6` / `0.00264` / **`0`** | `0.00085` / `1e-6` / `0.00018` | **`0.885×`** / **`0.270×`** / `-0.00091` `[-0.00753, +0.00621]` | **`0.872×`** / **`0.259×`** / `+0.00014` `[-0.01047, +0.00964]` | `+0.00176` `[-0.00354, +0.00634]` *(not detected)* |
| **`row128-best-partials` vs `anchor-best`** | `12/12` / `16.0` / `0.001423` | `0.9922` / `0.00663` / `1.2e-5` / `0.00331` / **`0`** | `0.00120` / `2e-6` / `0.00037` | **`0.890×`** / **`0.061×`** / `-0.00135` `[-0.00472, +0.00291]` | **`0.868×`** / **`0.026×`** / `-0.00063` `[-0.00592, +0.00506]` | `+0.00781` `[+0.00234, +0.01452]` *(indicated)* |
| **`fp8c` vs `anchor-best`** *(HQA `fp8-compact`)* | `12/12` / `16.0` / `0.003167` | `0.9792` / `0.00746` / `9.0e-6` / `0.00324` / **`0`** | `0.00127` / `1e-6` / `0.00034` | **`0.887×`** / **`0.501×`** / `-0.00225` `[-0.00586, +0.00280]` | **`0.863×`** / **`0.063×`** / `-0.00207` `[-0.00641, +0.00550]` | `-0.00268` `[-0.00992, +0.00712]` *(not detected)* |

---

## 4. Stage 2B Results — Graded `4K` & `127K` Long-Context Evaluation

Source receipt: `analysis/STAGE2B_TASKS_SUMMARY.json` (`schema = stage2b-tasks-summary-amend1`, `n = 60` items/length).

### 4.1 Prompt-Token Parity Check (Condition 5)

Every CuteAFD contrast in Stage 2B achieved **`120/120` exact `prompt_tokens` parity (`min_delta = 0, max_delta = 0`) at both `4K` and `127K` (`128k`)**.

### 4.2 Per-Arm Graded Accuracy, Completion Behavior & Speed (All Available Reps)

| Arm (Source Study) | Reps | `4K` ITT | `128K` ITT `[unadj 95% CI]` | `128K` Per-Rep Scores (`unf`) | `128K` `fin`-Only | `128K` Unfinished (`cap` / `rep`) | `128K` By Family ITT (`join` / `ledger` / `trace`) | `128K` C8 Med `tok/s` / `TTFT` |
|---|---:|---:|---:|---|---:|---:|---|---:|
| **`fp8c`** (`11-15`, `HQA`) | 4 | `0.9807` | `0.9276` `[0.903, 0.950]` | `0.946(0) 0.923(1) 0.908(2) 0.933(1)` | `0.9433` | `4/240` (`1.7%`: `4/0`) | `0.967 / 0.852 / 0.964` | `35.0` / `25.0 s` |
| **`hqa`** (`11-10`, `HQA`) | 4 | `0.9839` | `0.9245` `[0.897, 0.949]` | `0.929(0) 0.896(3) 0.927(1) 0.946(1)` | `0.9441` | `5/240` (`2.1%`: `4/1`) | `0.972 / 0.836 / 0.966` | `35.0` / `25.1 s` |
| **`exlr8-k4`** (`11-10`) | 4 | `0.9828` | `0.9203` `[0.890, 0.947]` | `0.929(1) 0.940(0) 0.875(3) 0.938(0)` | `0.9359` | `4/240` (`1.7%`: `4/0`) | `0.980 / 0.828 / 0.953` | `32.8` / `34.2 s` |
| **`anchor`** (`11-10`, `BF16core`) | 4 | `0.9854` | `0.9177` `[0.889, 0.944]` | `0.875(4) 0.931(1) 0.923(1) 0.942(1)` | `0.9453` | `7/240` (`2.9%`: `5/2`) | `0.945 / 0.839 / 0.969` | `39.5` / `21.8 s` |
| **`core-fp8`** (`11-15`, `BF16core`) | 4 | `0.9792` | `0.9156` `[0.888, 0.941]` | `0.933(0) 0.917(1) 0.877(4) 0.935(1)` | `0.9391` | `6/240` (`2.5%`: `6/0`) | `0.950 / 0.831 / 0.966` | `38.6` / `21.3 s` |
| **`row128-best-partials`** (**NEW**) | 2 | `0.9740` | `0.9156` `[0.885, 0.943]`¹ | `0.929(0) 0.902(2)` | `0.9311` | `2/120` (`1.7%`: `2/0`) | `0.966 / 0.831 / 0.950` | `34.0` / `22.1 s` |
| **`compact`** (`11-10`) | 4 | `0.9812` | `0.8870` `[0.851, 0.919]` | `0.885(3) 0.894(2) 0.892(4) 0.877(5)` | `0.9419` | `14/240` (`5.8%`: `13/1`) | — | `37.2` / `25.4 s` |
| **`kdaoff-best`** (**NEW**) | 2 | `0.9833` | `0.8812` `[0.835, 0.922]`¹ | `0.883(2) 0.879(3)` | `0.9196` | `5/120` (`4.2%`: `4/1`) | `0.941 / 0.747 / 0.956` | `35.4` / `21.4 s` |
| **`k325-fp8c`** (`11-15`) | 4 | `0.9885` | `0.8703` `[0.827, 0.908]`¹ | — | `0.9325` | `16/240` (`6.7%`: `14/2`) | — | `37.7` / `24.6 s` |
| **`k325-fp8`** (`11-10`) | 4 | `0.9849` | `0.8667` `[0.829, 0.902]` | `0.840(5) 0.873(4) 0.875(4) 0.879(3)` | `0.9286` | `16/240` (`6.7%`: `16/0`) | — | `40.2` / `20.9 s` |

*[Cross-engine material removed from this copy: the vllm-k4 arm's per-request rows are uploaded under `uploaded-not-analysed/` and are not analysed here.]*

¹ Corrected in the published copy: the report as written gave [0.879, 0.948], [0.838, 0.921] and [0.832, 0.905], which do not match the run's own `analysis/STAGE2B_TASKS_SUMMARY.json`; the summary values are shown (recomputed in `results/2026-11-19-phase3-replication/recompute/RECONCILE-DC.md`, note 1). Point estimates are unchanged.

### 4.3 Primary Pre-Registered Contrasts (`m = 4` Family, All-Rep Item Paired)

| Primary Contrast (Scope) | Pooled (`4K` + `128K`) | `4K` Only | `128K` Only | `128K - 4K` Interaction | Verdict (`m = 4` Bonferroni / Unadjusted) |
|---|---|---|---|---|---|
| **1. `kdaoff-best - anchor`** *(same engine & expert checkpoint)* | `-0.0193`<br>unadj `[-0.040, -0.001]`<br>`m=4 [-0.045, +0.004]` | `-0.0021`<br>unadj `[-0.012, +0.007]`<br>`m=4 [-0.015, +0.010]` | `-0.0365`<br>unadj `[-0.077, +0.000]`<br>`m=4 [-0.087, +0.008]` | `-0.0344`<br>unadj `[-0.076, +0.004]`<br>`m=4 [-0.087, +0.012]` | Not detected at `m=4` (`[-0.045, +0.004]`), indicated unadjusted (`[-0.040, -0.001]`); fails Gate 1(a) (`-0.040 < -0.030`) |
| **2. `row128-best-partials - kdaoff-best`** *(1-factor `Row128`, same engine & checkpoint)* | `+0.0125`<br>unadj `[-0.009, +0.035]`<br>`m=4 [-0.015, +0.041]` | `-0.0094`<br>unadj `[-0.031, +0.007]`<br>`m=4 [-0.040, +0.010]` | `+0.0344`<br>unadj `[-0.003, +0.074]`<br>`m=4 [-0.014, +0.086]` | `+0.0437`<br>unadj `[+0.001, +0.087]`<br>`m=4 [-0.009, +0.102]` | Not detected at `m=4`; rules out `128K` loss worse than `-0.003` unadj / `-0.014` `m=4` |
| **3. `row128-best-partials - core-fp8`** *(`best` + `partials` vs `pow2` + `output-shard`)* | `-0.0026`<br>unadj `[-0.022, +0.015]`<br>`m=4 [-0.027, +0.020]` | `-0.0052`<br>unadj `[-0.027, +0.010]`<br>`m=4 [-0.035, +0.014]` | `+0.0000`<br>unadj `[-0.032, +0.030]`<br>`m=4 [-0.042, +0.039]` | `+0.0052`<br>unadj `[-0.031, +0.041]`<br>`m=4 [-0.041, +0.052]` | Not detected; rules out pooled diff outside `[-0.022, +0.015]` unadj / `[-0.027, +0.020]` `m=4` |

### 4.4 Secondary & Forensic Contrasts (Unadjusted 95% CIs, Exploratory/Contextual)

| Secondary Contrast (Scope) | Pooled (`4K` + `128K`) | `4K` | `128K` | `128K - 4K` |
|---|---|---|---|---|
| `fp8c - kdaoff-best` *(same engine & expert ckpt)* | `+0.0219` `[+0.003, +0.043]` | `-0.0026` `[-0.013, +0.007]` | `+0.0464` `[+0.009, +0.087]` | `+0.0490` `[+0.011, +0.090]` |
| `fp8c - row128-best-partials` *(same engine & ckpt)* | `+0.0094` `[-0.009, +0.028]` | `+0.0068` `[-0.009, +0.029]` | `+0.0120` `[-0.018, +0.043]` | `+0.0052` `[-0.031, +0.040]` |
| `row128-best-partials - anchor` *(forensic 10k boot)* | — | `-0.0115` `[-0.031, +0.003]` | `-0.0021` `[-0.037, +0.030]` | — |
| `fp8c - anchor` *(forensic 10k boot)* | — | — | `+0.0099` `[-0.015, +0.035]` | — |

---

## 5. Stage 2B Forensic Notes

*[Cross-engine material removed from this copy: the vllm-k4 arm's per-request rows are uploaded under `uploaded-not-analysed/` and are not analysed here.]*

### 5.2 `kdaoff-best` `128K` Dip — Not Separated from Noise

*Superseded: this is the two-pass reading. The four-pass reading is in `results/2026-11-19-phase3-replication` (REPORT.md, SUMMARY.json).*

`kdaoff-best` scored `0.8812` at `128K` (`rep 0 = 0.8833 (2 unf)`, `rep 1 = 0.8792 (3 unf)`; `ledger = 0.7469` ITT / `0.8074` fin-only), causing `kdaoff-best - anchor` (`-0.0193` pooled, unadj `[-0.040, -0.001]`, `m=4 [-0.045, +0.004]`) to miss Gate 1(a)'s `-0.030` unadjusted bound. Because `anchor` shares the BF16 KDA path and `row128-best-partials` carries the same FP8 head, FP8 prefill, and `FP8_SCALES=best` factors with no dip (`0.9156` at `128K`), **this dip is not separated from noise**: it comes from `n = 2` passes concentrated in the `20`-item `ledger` family, its `m = 4` Bonferroni interval spans `0` (`[-0.045, +0.004]` pooled; `[-0.087, +0.008]` at `128K`), and the `2026-11-10` context-probe study previously saw a similar 2-pass `ledger` lean (`~6 pp` at `64K`/`127K`) that did not repeat once extended to 4 passes (`2026-11-10-context-probe/RESULTS.md` §5 & §13, L524).

