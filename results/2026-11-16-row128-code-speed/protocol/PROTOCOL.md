# Pre-Registered Protocol: `Row128` KDA Attribution, Functional Code Correctness & Core Speed (`2026-11-16-row128-code-speed`)


> **Amended Pre-Stage-2 (`AMENDMENT-1.md`, `2026-11-16T15:19-08:00`, before any Stage 2 data):** Replaces `row128-partials` in Stage 2 with `kdaoff-best` (`GLM5_FLASH_KDA_FP8=off + FP8_SCALES=best`, keeping `row128-partials` in Stage 1B `Block T`), scores `kdaoff-best` on Stage 1A (`P-A`/`P-B`, exploratory), promotes `kdaoff-best - row128-best` (combined KDA setting: `Row128 -> BF16` KDA format + `output-shard -> partials`) into the primary Stage 2 family (`m = 4` Bonferroni), locks the not-detected `[lo, hi]` ruling-out bounds rule, and makes same-day `v5` speed comparisons primary (`2026-10-30` comparisons contextual). Original V0 manifest archived at `FROZEN-V0.json`. **Amended Pre-Follow-Up (`AMENDMENT-2.md`, `2026-11-17T23:55-08:00`, before any `row128-best-partials` request):** Adds `row128-best-partials` (`GLM5_FLASH_KDA_SPLIT=partials + FP8_SCALES=best`) with a 1-reply same-day `row128-best` byte-identity gate and static `P-A`/`P-B` scoring to split Step 2 into output sharding (`row128-best-partials` vs `row128-best`) and pure `Row128` format (`kdaoff-best` vs `row128-best-partials`) under the same `m`-rule (`m = 6` full primary family; Amend 1 manifest archived at `FROZEN-AMEND1-FINAL.json`).

**Status:** FROZEN prior to first GPU benchmark request (`FROZEN.json` SHA-256 manifest).
**Segregation Guarantee:** Zero pre-existing host files outside `<runs>/2026-11-16-row128-code-speed/` are modified. The machine's usual serving setup is restored and verified on completion and on every error/interrupt exit path.

---

## 1. Research Questions (Closing Gaps 2 & 4)

1. **RQ1 — `Row128` Mechanistic Attribution (2-GPU Output Sharding vs. Scale Rule vs. 8-Bit KDA Format):**
   - On CuteAFD `v4.0.0`/`v5.0.0`, `GLM5_FLASH_KDA_FP8=auto` (`core-fp8`) bundles three changes relative to BF16 KDA: (a) `Row128` E4M3 quantization of `[q; k; v; f_a; g_a; b]` + `o_proj` across 34 KDA layers, (b) 2-GPU token-row output ownership (`--kda-output-shard --kda-prefill-expanded`, disabled by `--set GLM5_FLASH_KDA_SPLIT=partials`), and (c) `FP8_SCALES=pow2` (exact on 3-mantissa-bit `q/k/v/o` blocks, coarse by up to ~1 bit on 7-mantissa-bit `f_a/g_a/b`, MLA, FFN, and `lm_head` blocks; `--set FP8_SCALES=best` selects `min(MSE(pow2), MSE(amax/448))` per 128-element block).
   - How much do `GLM5_FLASH_KDA_SPLIT=partials` (`row128-partials`) and `FP8_SCALES=best` (`row128-best`) move static `P-A`/`P-B` KL from BF16, `Block T` serving speed, and long-reasoning code length?
2. **RQ2 — Gap 4 Core Speed Matrix (`Block T`, `1K–128K`, `1` & `4` Streams) Without `Row128` Loss:**
   - Across the frozen `2026-10-30` `Block T` grid (`272` requests/arm + `32`-request drift subset), how do CuteAFD `v5.0.0`'s non-`Row128` recipes — `fp8c` (`K4-Core-K6-HQA` + `ATTENTION_MODE=fp8-compact`), `bf16kda-best` (`BF16` KDA + `W8A16` `best`-FP8 MLA/FFN + `best`-FP8 head), and `anchor-best` (`+ BF16` head) — compare in decode throughput, aggregate throughput, and TTFT against `core-fp8`, `row128-partials`, and `vLLM v0.9.2` (`K4`)?
3. **RQ3 — `Row128` Code Reasoning-Length Attribution on CuteAFD `v5.0.0` (`S-think-code-kda`):**
   - On the frozen 16 Python package projects (`p0–p15` × `4` seeds = `64` replies/arm; primary `p4–p15`, secondary `p0–p15`), does `row128-partials / core-fp8` or `row128-best / core-fp8` close the ~`1.26–1.31×` code reasoning-length gap to `fp8c` and `bf16kda_winner`, or does virtually the entire shortening come from 8-bit `Row128` quantization of KDA projections regardless of split mode and scale rule?
4. **RQ4 — Pre-Registered Functional Code Pass-Rate Test (`S-think-correctness`):**
   - In `2026-11-06-cuteafd-fp8-ablation`, `F-pre` passed all hidden pytest tests `+17.5` points more often than `C-K6x` (`59/63` vs `49/64`, post hoc, across days). Pre-registering hidden-pytest `all_tests_pass` on the same 16 projects and seeds within one CuteAFD `v5.0.0` run: do `bf16kda_winner` and/or `fp8c` outperform `core-fp8`, how do `bf16kda_winner` and `fp8c` compare head-to-head, and do `row128-best` or `row128-partials` recover any loss?

---

## 2. Arms & Exact Launch Settings (`CuteAFD v5.0.0`, `sha256:6194637e…`)

All arms share `4.01 bpw` `K4-Core-K6` routed experts, `DFlash2` drafter (`bf582e4e`), `2× RTX PRO 6000 Blackwell Max-Q` (`300 W`), `MAX_CONTEXT_TOKENS=262144`, `POOL_TOKENS=auto`.

| Arm | Base Config | `--set` Overrides | KDA Weights & Split | MLA / FFN Core | `lm_head` | Prefill | Stages |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `core-fp8` | `bf16core-2rtx` | *(none)* | `Row128` (`pow2`), `output-shard` | `128×128` `pow2` FP8 | `FP8` (`pow2`) | `W8A8` (`Mla,Ffn`) | 1B (`T`), 2 (`Code`) *(1A from `2026-11-15`)* |
| `row128-partials` | `bf16core-2rtx` | `GLM5_FLASH_KDA_SPLIT=partials` | `Row128` (`pow2`), **`partials`** | `128×128` `pow2` FP8 | `FP8` (`pow2`) | `W8A8` (`Mla,Ffn`) | 1A (`KL`), 1B (`T`), 2 (`Code`) |
| `row128-best` | `bf16core-2rtx` | `FP8_SCALES=best` | `Row128` (**`best`**), `output-shard` | `128×128` **`best`** FP8 | `FP8` (**`best`**) | `W8A8` (`Mla,Ffn`) | 1A (`KL`), 2 (`Code`) |
| `fp8c` | `hqa-2rtx` | `ATTENTION_MODE=fp8-compact` | `Off` (`K6` `qkv`, `BF16` gates), `partials` | `amax` FP8 `q_b`/`o`, `K6` rest | `K6` | `W8A8` (`q_b`/`o` only) | 1B (`T`), 2 (`Code`) *(1A from `2026-11-15`)* |
| `bf16kda-best` | `bf16core-2rtx` | `GLM5_FLASH_KDA_FP8=off`, `GLM5_FLASH_FP8_PREFILL=off`, `FP8_SCALES=best` | **`Off` (`BF16`)**, `partials` | `128×128` **`best`** FP8 | `FP8` (**`best`**) | **`W8A16`** (`None`) | 1A (`KL`), 1B (`T`), Gate → 2 |
| `anchor-best` | `bf16core-2rtx` | `GLM5_FLASH_KDA_FP8=off`, `GLM5_FLASH_FP8_HEAD=off`, `GLM5_FLASH_FP8_PREFILL=off`, `FP8_SCALES=best` | **`Off` (`BF16`)**, `partials` | `128×128` **`best`** FP8 | **`BF16`** | **`W8A16`** (`None`) | 1A (`KL`), 1B (`T`), Gate → 2 |

### Pre-Request Launch Gate (`drivers/check_launch_v5.py`)
Before any benchmark request in Stage 1A, Stage 1B, or Stage 2, `check_launch_v5.py` inspects both `docker inspect cuteafd-coordinator-local-v5` argv and the daemon's `server.log` and aborts on any mismatch in:
- `kda_fp8` (`Row128` vs `Off`),
- `--kda-output-shard` presence in daemon argv (`True` for `core-fp8` and `row128-best`, `False` for all others) and `peer exchange` / `planned_lead_bytes` reconciliation,
- `--fp8-scales` (`best` vs default `pow2`),
- `head` (`FP8`, `BF16`, or `K6`),
- `fp8_prefill` (`[Mla, Ffn]` vs `[None]`),
- `attention_mode` (`fp8-compact` for `fp8c`, `hqa` default bundle for legacy `bf16core`),
- `pool_tokens >= 1,200,000` (`score`) and `== 2,097,152` (`serve`).

---

## 3. Execution Stages & Mechanical Stage 1 → Stage 2 Gate

### Stage 1A — Static KL Divergence vs. BF16 (`P-A` & `P-B`, Prefill to `14.4K`)
- Arms scored (`r0`): `row128-partials`, `row128-best`, `bf16kda-best`, `anchor-best`.
- Instruments: `P-A` full-vocabulary KL (`51,175` positions, 25 windows × 2,048 tokens via `glmf-teacher-kl.py` + `score_pa.py`) and `P-B` fidelity CLI (`15,104` generated positions to `14.4K` via `cuteafd bench fidelity run` + `score_pb.py` + `validate_pb.py` `same-dump` agreement check).
- Sanity ceiling: every arm has `4.01 bpw` `K4` experts and must satisfy `P-A KL <= 0.045`, `0` scoring errors, and `validate_pb.py` `pass == true`. Temporary raw dumps are deleted immediately after validation and pairing against `2026-11-10` and `2026-11-15` `.rows.npz` archives.

### Stage 1B — `Block T` Serving Throughput & Drift Grid (`Gap 4`)
- Arms run: `core-fp8`, `row128-partials`, `fp8c`, `bf16kda-best`, `anchor-best`.
- Workload: Frozen `2026-10-30` `GRID.json` (`272` `full` requests = `4` warmup + `264` measured across `1K, 8K, 32K` at `C=1, 4` and `128K` at `C=1`, `3` replicates, `max_tokens=1024`, plus `4` cached requests; followed immediately on the same launch by `32` `drift` requests at `1K` & `32K`, `C=1, 4`, `code` & `prose`, `seed + 30,000,000`).
- Reading rule (`analysis/analyze_speed.py`, matching `t_compare.py`): per-cell noise band is `max(0.08, max_drift_dev)` across the compared arms; ratios inside `[1 - band, 1 + band]` read `"level"`, outside read `"faster"` / `"slower"`. Paired against `2026-10-30-cuteafd-v4/t/k4/V-r1.json` (`vLLM v0.9.2` `K4`), `v4` `C-r1.json`, `v4` `k6/C-r1.json`, and pairwise among `v5` arms.

### Mechanical Gate (`analysis/gate_stage1.py`) — Selecting `bf16kda_winner` for Stage 2
Stage 2 runs **5 code arms** (`core-fp8`, `row128-partials`, `row128-best`, `fp8c`, and `bf16kda_winner`). Before Stage 2 begins, `gate_stage1.py` selects `bf16kda_winner` deterministically:
- Promote **`bf16kda-best`** iff:
  1. `KL_PA(bf16kda-best) - KL_PA(anchor-best) <= +0.0010` nats, **and**
  2. `KL_PB(bf16kda-best) - KL_PB(anchor-best) <= +0.0010` nats, **and**
  3. `Block T` `(1024, "code", 1)` `decode_med(bf16kda-best) / decode_med(anchor-best) >= 1.03`.
- Otherwise promote **`anchor-best`** (exact `v5.0.0` `best`-scale counterpart of `F-pre` / `anchor`, preserving `BF16` `lm_head` and `W8A16` prefill).

### Stage 2 — 5-Arm Pre-Registered Code-Thinking & Hidden-Test Correctness Suite (`Gap 2`)
- Order: `core-fp8` (`--control` `p3 r3` deterministic check first, then full `64` requests) → `row128-partials` → `row128-best` → `fp8c` → `bf16kda_winner`.
- Workload (`drivers/run_code_v5.py`): Frozen `2026-11-05-code-thinking` prompt index (`p0–p15`: `4` Block L projects + `12` authored Python 3.12 package specs with hidden pytest suites), `4` seed-paired replies per prompt (`64` per arm), `seed = 2,026,110,500 + 100 * prompt + rep`, `cap = 130,048`, `concurrency = 2`, `temperature = 1.0`, `top_p = 0.95`, `top_k = -1`, thinking on.
- Grading: `2026-11-05-code-thinking/stage0/drivers/analyze_l.py` + `code_check.py` unchanged (isolated `--network none` pytest containers, `300 s` timeout, K3.25 tokenizer re-tokenization for exact `reasoning_tokens` and `R50` loop detection).

---

## 4. Pre-Registered Estimators & Decision Rules (`analysis/analyze_code.py`)

- **Bootstrap seed & replicates:** `NB = 4,000` prompt-cluster resamples (`random.Random(20261116)`) for 95% percentile intervals (`indices 100 and 3899`); `NB_ADJ = 20,000` resamples (`random.Random(20261116)`) for multiplicity-adjusted intervals.
- **RQ3 (Code Reasoning Length):**
  - Unit: prompt (`primary_p4_p15`: `12` prompts; `secondary_all_p0_p15`: `16` prompts), over seed pairs `(prompt, rep)` where both replies finished (`finish_reason == "stop"` and not `hit_cap`).
  - Quantity: `ratio(A / B) = exp(mean log(reasoning_tokens_A / reasoning_tokens_B))`. Detected when 95% prompt-bootstrap CI excludes `1.0`.
  - Primary step contrasts (`4`):
    1. `row128-partials / core-fp8` (effect of disabling 2-GPU `kda-output-shard` alone)
    2. `row128-best / core-fp8` (effect of `best` vs `pow2` scales under `Row128` + `output-shard`)
    3. `bf16kda_winner / core-fp8` (total effect of BF16 KDA + `best` scales on `v5.0.0`)
    4. `fp8c / core-fp8` (native `K6` KDA + `fp8-compact` attention vs `core-fp8`)
  - Gap shares relative to `bf16kda_winner / core-fp8` and `fp8c / core-fp8`: `log(X / core-fp8) / log(ref / core-fp8)`.
- **RQ4 (Functional Code Correctness — Settling `S-think-correctness`):**
  - Unit: prompt (`all_p0_p15`, `16` prompts, `64` seed pairs per contrast).
  - **Primary correctness estimator (`intent_to_treat_all64`):** All `64` `(prompt, rep)` pairs included; any reply that hits the cap, aborts on repetition, or extracts no valid package files scores `all_pass = 0` and `share_passed = 0.0` (consistent with `cuteafd-eval`'s task rule that unfinished replies score `0`).
  - **Co-primary sensitivity estimator (`finished_pairs_only`):** Exact `pass_pairs.py` estimator restricted to pairs where both replies finished with `stop`, enabling direct 1-to-1 comparison with `2026-11-06-cuteafd-fp8-ablation` (`FA-pass-*`) and `2026-11-06-vllm-code-thinking` (`V-BF16`, `V-K6`).
  - **Primary correctness family (`m = 3` confirmatory contrasts, reported with both unadjusted 95% CIs and `m = 3` Bonferroni-adjusted 95% CIs):**
    1. `bf16kda_winner - core-fp8` (tests whether turning `Row128` off on `BF16core` raises `all_tests_pass`)
    2. `fp8c - core-fp8` (tests whether `fp8c` raises `all_tests_pass` over `core-fp8`)
    3. `bf16kda_winner - fp8c` (tests whether `BF16` KDA + `best`-FP8 MLA/FFN differs from `fp8c` on code)
  - **Secondary mechanistic correctness contrasts:** `row128-partials - core-fp8`, `row128-best - core-fp8`, and cross-study comparisons against frozen `V-BF16`, `V-K6`, `C-K6`, `C-K6x`, `F-kda`, and `F-pre` receipts on the identical `(prompt, rep)` seeds.
