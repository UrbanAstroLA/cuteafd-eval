# Amendment 1 — Pre-Stage-2B Statistical, Gate, Taxonomy & Attribution Updates (`2026-11-18-decision-closure`)

- **Declared & Frozen:** `2026-11-18`, prior to inspecting **any** `row128-best-partials` Stage 2A receipts (`FROZEN.json` records `frozen_at` alongside `row128-best-partials/r0/run_report.json`'s metadata `mtime`, with zero `row128-best-partials` probe receipts read prior to freeze), prior to launching `fp8c` Stage 2A, and strictly prior to **any** Stage 2B GPU request. `anchor-best`, `kdaoff-best`, and `row128-best-partials` Stage 2A probes ran under archived `FROZEN-V0.json` without modifying any fixture or probe driver.
- **Trigger:** An independent review plus six review conditions (`2026-11-18T15:08-08:00`).
- **Frozen archive:** Original pre-Step-2 `FROZEN.json` is preserved unchanged as `FROZEN-V0.json`; this amendment is frozen into `FROZEN.json` (`0444`) before resuming `fp8c` Stage 2A and opening Stage 2B.

---

## 1. Stage 2B Power, Pairing & Corrected Wall-Time Estimate (`U1`, Conditions 2 & 5)

1. **Two passes (`rep 0` and `rep 1`) on `kdaoff-best` and `row128-best-partials` (`240` requests/arm at `4k` + `128k`):**
   - `run_step2.sh` `run_stage2b()` runs both `--rep 0` and `--rep 1` (`60` items × `2` lengths `4k, 128k` × `2` distinct seed blocks `900M, 901M`, distinct nonces) inside one verified CuteAFD `v5.0.0` `serve` launch per arm (CuteAFD is batch-invariant and launch-reproducible), matching `vllm-k4`'s 2-pass count (`r0` + `r1` across two separate container launches).
   - **Corrected Stage 2B wall-time estimate from `2026-11-15` & `2026-11-10` receipts:**
     - In `2026-11-15` (`core-fp8`: `1.19 h`/pass; `fp8c`: `1.27–1.30 h`/pass) and `2026-11-10` (`anchor`: `1.20–1.29 h`/pass), each full pass ran **`240` requests across all 4 lengths (`4k, 16k, 64k, 128k`)** at concurrency `8`.
     - Breaking out per-length concurrency-8 wall share (`sum(dur_s)/8`), `4k` (`10–12 min`) + `128k` (`24–30 min`) account for `50%–53%` of a 4-length pass: **`0.60 h`** (`core-fp8`), **`0.63–0.66 h`** (`fp8c`), and **`0.62–0.69 h`** (`anchor`) per `120`-request (`4k + 128k`) pass.
     - Adding `~10%` tail-straggler/drain + launch overhead gives:
       - **`kdaoff-best` (`240` reqs = `rep 0 + rep 1`):** `~1.40–1.50 h` (note: if full 4-length pacing applied per 120-req pass, upper bound would be `~2.4–2.7 h`; actual 2-length `4k + 128k` `sum(dur)/8` measured on `anchor`/`core-fp8` is `~1.25–1.45 h` for `240` reqs).
       - **`row128-best-partials` (`240` reqs = `rep 0 + rep 1`):** `~1.25–1.35 h`.
       - **`vllm-k4` (`240` reqs = `r0 rep 0` + `r1 rep 1`, 2 container launches):** `~1.65–1.85 h`.
     - **Corrected totals:** Stage 2B (`720` reqs across 3 arms) **`~4.3–4.7 h`**; remaining GPU wall time (including `~0.35 h` `fp8c` Stage 2A + `~0.08 h` the machine's usual serving setup restore) **`~4.7–5.1 h`**; full Step 2 total (including `~1.1 h` completed Stage 2A) **`~5.8–6.2 h`**.
2. **Primary item-level all-rep pairing in `drivers/analyze_tasks_dc.py`:**
   - Historical `anchor` `128k` field scores are `r0 = 0.875 (4 unfinished)`, `r1 = 0.931 (1)`, `r2 = 0.923 (1)`, `r3 = 0.942 (1)` (4-rep mean `0.918`). Intersecting `shared_reps` on `rep 0` discarded `reps 1–3` of `anchor` and `core-fp8`, injecting a `+4.3 pp` bias against `anchor` and doubling `128k` CI width (`0.133` vs `0.066`) for zero variance reduction at `T = 1.0`.
   - Primary `paired_diffs` averages **all available reps per item within each arm** before taking `item_mean(B) - item_mean(A)` (`10,000`-draw item bootstrap, unadjusted 95% and `m = 4` Bonferroni CIs). Matched-rep pairing is retained as a secondary sensitivity table. `arm_descriptive()` summarizes all available reps per arm.
3. **`vllm-k4` Checkpoint Attribution (`engine + checkpoint`) & `127K` `prompt_tokens` Parity Check (Condition 5):**
   - Byte-level inspection of `brandonmusic/GLM-5.3-Flash-tr3-4bpw` (`a5fee929`) vs `derived/GLM-5.3-Flash-EXL3-K4-Core-K6-BF16core` (`049c0180`):
     - **Non-routed core weights:** Share identical official source BF16 bytes (`tr3-4bpw` `non_routed_dtype_policy = "official_source_native"`, `head_bits = 16`; `layers.0.self_attn.q_proj.weight` `head_sha256 = d4b7d452beaaaca7` on both), though runtime core precision differs (`vLLM` runs BF16 core, whereas `kdaoff-best` / `row128-best-partials` quantize MLA/FFN prefill + head / KDA to FP8).
     - **Routed `4bpw` EXL3 experts:** **Do NOT share bytes** (`layers.3.mlp.experts.0.down_proj.suh` `head_sha256 = 88a0b6a5b99cecd1` on `brandonmusic` `tr3-4bpw` vs `b700c0b36cf3ed28` on `wrldsuksgo2mars` `K4`).
   - Therefore, every contrast involving `vllm-k4` is explicitly labeled **`engine + checkpoint`**.
   - `analyze_tasks_dc.py` now records an explicit `prompt_tokens_parity` check (`pairs_checked`, `exact_match_count`, `min_delta`, `max_delta`) at **both `4k` and `128k` (`127K`)** for every contrast.

## 2. Stage 2A Analysis & Relative Step 3 Gate (`U3`, `S3`, Conditions 3 & 6)

- **Tail-robust metrics added to `drivers/analyze_turncheck_v2.py`:** Alongside unclipped mean KL, Part B (`384` positions) and Part A (`12` frontiers) compute **median KL**, **5%-trimmed mean KL**, **sure-row (`p_ref >= 0.90`) KL**, **`>1.0 nat` collapse-row counts**, **per-conversation trajectories**, **relative deep/shallow ratios (`>50K / <25K`)**, and **pure `code-2turn` (`conv-00..02`, `n = 3`)** depth slopes alongside pooled `n = 4` (`conv-00, 01, 02, 05`).
- **Gate (b) made relative to each comparison's own shallow bin (`<25K`) (Condition 3):**
  - Instead of absolute KL cutoffs (which can be tripped by baseline level or single `>1 nat` DSA collapse rows), Gate (b) checks each comparison's deep bin (`>50K` cumulative assistant tokens) **relative to its own shallow bin (`<25K`)**: `trimmed5_KL(>50K) <= 2.0 × trimmed5_KL(<25K)` and `median_KL(>50K) <= 2.0 × median_KL(<25K)`, keeping the trimmed drift slope (`trimmed5_KL(>50K) - trimmed5_KL(<25K) < +0.005` nats) as the additive drift test, while reporting unclipped mean KL and `>1.0 nat` collapse-row counts transparently.
- **Maintainer approval gate on Step 3 (Condition 6):** **Any Step 3 engine patch or follow-up GPU run requires explicit maintainer approval even if a gate trips.** Step 2 always concludes by restoring the machine's usual serving setup on `:8001` and reporting full results.

## 3. Step 1 Weight-Grid Wording, `w_aux` Hypothesis & Table Corrections (`S1`, `S2`, Condition 4)

- **Grid wording (Condition 4):** Population 1 (`136` KDA `q/k/v/o` matrices) **sit on a `pow2`-scaled E4M3 FP8 grid** (`82%–86%` bit-exact, `relRMS ~ 4.5e-4`); Population 2 (`179` MLA + dense/shared FFN matrices, `2,617,245,696` weights = `4,992.0 MiB` BF16) **sit on a `128×128`-block `amax/448` FP8 grid dequantized to BF16** (`relRMS = 0.16%`, `15×` below E4M3's `~2.5%` floor for full 7-mantissa-bit BF16 weights); Population 3 (`102` KDA `[f_a; g_a; b]` + `lm_head`) **carry full 7-mantissa-bit BF16 precision** (`relRMS ~ 2.50%` under E4M3). We avoid claiming how Z.ai's private training pipeline produced those grids.
- **`w_aux` mechanism explicitly labeled a hypothesis (Condition 4):** Attributing `Row128`'s `1.35×` thinking-length compression to `[f_a; g_a; b]` quantization (`85.0 MiB` single-copy checkpoint / `153.0 MiB` 2-GPU resident BF16 per `weights.rs:829–840`) is explicitly labeled an untested **hypothesis**. Crucially, **`lm_head` carries the exact same `~2.50%` E4M3 `relRMS` error (`2.496e-2` under `best`), yet switching `lm_head` between FP8 and BF16 produced no detected thinking-length effect** (`1.037x [0.998, 1.083]` combined with `W8A16` prefill), demonstrating that `~2.5%` E4M3 weight error alone does not shorten reasoning unless recurrent state propagation amplifies it.
- **Table fixes in `PROTOCOL.md`:** `418` audited 2D BF16 core matrices (`136 + 179 + 102 + 1`), Population 2 weight sum `2,617,245,696` (`4,992.0 MiB`), `anchor` 4-pass `127K` baseline `0.918`, `HQA` Layer `45` (MTP) note, and `record_state` no-op note in `glm5_flash`.

## 4. Operational Resume Cleanliness in `run_step2.sh`

- `run_stage2a()` checks `turncheck_v2/receipts/$arm/r0/run_report.json` (`complete == true`) before launching an arm container so resuming skips already-completed `anchor-best`, `kdaoff-best`, and `row128-best-partials` immediately and proceeds directly to `fp8c` Stage 2A → Stage 2B.
- Added two desktop clients to the `gpu_clear` desktop-client filter regex (`<desktop-apps>`).
