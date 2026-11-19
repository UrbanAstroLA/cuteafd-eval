# Pre-Stage-2 Protocol Amendment 1 (`2026-11-16-row128-code-speed`)

- **Amendment Timestamp:** Declared `2026-11-16T15:19-08:00` after Stage 1A static `P-A`/`P-B` KL results were read and **strictly before any Stage 2 code-thinking data exists** (`l/` directory empty; Stage 1B `core-fp8` `Block T` run in flight).
- **Manifest Lineage:** The initial pre-Stage-1 manifest is preserved verbatim at `FROZEN-V0.json` and hashed into the amended `FROZEN.json` (`amendment: 1`) prior to launching any Stage 2 arm.
- **Confirmatory vs. Exploratory Status:**
  - **Stage 2 (`RQ3` reasoning-length ratios and `RQ4` hidden-pytest functional pass rates): Confirmatory.** Decided before a single Stage 2 request was issued.
  - **Stage 1A `kdaoff-best` static `P-A` & `P-B` KL / excess-NLL (`dNLL`): Exploratory.** Added after inspecting the initial Stage 1A scores to determine which step accounts for the `P-B` `dNLL` difference between `row128-best` and `bf16kda-best`.

---

## 1. Stage 1A Evidence Motivating Amendment 1 (and What Does / Does Not Follow)

1. **2-GPU `Row128` output sharding (`row128-partials` vs `core-fp8`) has no detected static KL effect:**
   - `P-B` `dKL = +0.00011 [-0.00198, +0.00209]`; `P-A` `dKL = -0.00038 [-0.00420, +0.00411]`.
2. **Score mode has zero launch-to-launch noise across days, and `best == amax` on MLA/FFN weights:**
   - `anchor-best` (`2026-11-16`) vs `anchor-amax` (`2026-11-15`) measured `0.0 [0.0, 0.0]` (`boot_se = 0.0`) on both `P-A` (`51,175` positions) and `P-B` (`15,104` positions).
   - That establishes (a) `row128-partials`'s `-0.00038` `P-A` shift is a real deterministic floating-point reduction-order difference whose interval spans `0` (not launch noise), and (b) `FP8_SCALES=best` selects `amax/448` across MLA and dense/shared FFN weights when KDA and `lm_head` are `BF16`.
   - *Scope note:* Which scale rule `best` selects inside KDA's projections (`pow2` vs `amax/448`) is not directly observed by these black-box runs and is recorded strictly as a source-level hypothesis (`fp8.rs`).
3. **Most of `core-fp8`'s static KL cost comes from `FP8_SCALES=pow2`, not `Row128` format:**
   - `row128-best - core-fp8` reduces `P-B` KL by `-0.00266 [-0.00451, -0.00087]` (detected) and raises `P-A` top-1 agreement by `+0.00281 [+0.00078, +0.00485]` (`P-A` `dKL = -0.00121 [-0.00278, +0.00006]`).
   - Between `row128-best` and `bf16kda-best`, `P-B` KL moves `-0.00044 [-0.00215, +0.00158]` and `P-A` KL moves `-0.00005 [-0.00231, +0.00341]` (neither detected).
   - *Single-instrument note on excess NLL:* On `P-B`, `bf16kda-best - row128-best` showed `-0.01673 [-0.02186, -0.01144]` in excess NLL (`dNLL`), whereas on `P-A` the same contrast showed `+0.00249 [-0.00109, +0.00631]` (opposite sign, not detected). Because that `dNLL` shift appeared on one instrument only and was noticed post-inspection, it is treated strictly as *indicated / exploratory* and does not drive any headline claim unless explained.
4. **Design gap fixed before Stage 2:**
   - Comparing `bf16kda-best` (`GLM5_FLASH_KDA_FP8=off`, `GLM5_FLASH_FP8_PREFILL=off`, `FP8_SCALES=best`) with `row128-best` (`FP8_SCALES=best`) mixed the KDA transition with `FP8` prefill (`[Mla, Ffn] -> [None]`).
   - Because `run-family.sh:2173-2176` permits `GLM5_FLASH_KDA_FP8=off` while keeping `GLM5_FLASH_FP8_PREFILL` at its default `[Mla, Ffn]`, replacing `row128-partials` in Stage 2 with **`kdaoff-best`** (`bf16core-2rtx` + `--set GLM5_FLASH_KDA_FP8=off --set FP8_SCALES=best`) separates `FP8` prefill (`bf16kda_winner` vs `kdaoff-best`) from the KDA knob (`kdaoff-best` vs `row128-best`) at zero added Stage 2 wall-clock cost (`row128-partials` remains in Stage 1B `Block T` so its throughput effect is still measured).
   - *Combined KDA setting note (format + output sharding):* Per `run-family.sh:2092` and `mod.rs:1638-1640` (and verified by `check_launch_v5.py`: `kda_fp8="Off"`, `output_shard=False`), setting `GLM5_FLASH_KDA_FP8=off` changes **both** KDA weight format (`Row128 -> BF16`) and 2-GPU KDA reduction/sharding (`output-shard -> partials`, since token-row output sharding only exists for `Row128` KDA). Accordingly, **`kdaoff-best - row128-best` (`kdaoff-best / row128-best`) is the combined KDA setting**, not the `Row128` format step alone. Stage 1A (`row128-partials` KL) and Stage 1B (`row128-partials` `Block T`) test output sharding on static KL and throughput; isolating output sharding on the 64-reply code-thinking suite requires a follow-up comparing `row128-partials` vs `core-fp8`.

---

## 2. Amended Arms, Contrasts & Reporting Rules

### Amended Arm Added: `kdaoff-best`
- **Launch:** `local/glm53-flash-exl3-k4-core-k6-bf16core-2rtx{,-score}.config --set GLM5_FLASH_KDA_FP8=off --set FP8_SCALES=best`
- **Verified Launch Gate (`check_launch_v5.py`):** `kda_fp8="Off"`, `output_shard=False`, `fp8_scales="best"`, `head="FP8"`, `fp8_prefill="[Mla, Ffn]"`, `attention_mode="hqa"`, `pool_tokens=2097152` (`serve`).
- **Stages Run:** Stage 1A (`P-A` + `P-B` exploratory static score, `+13 min`) and Stage 2 (`64`-reply confirmatory code-thinking suite, replacing `row128-partials`).
- **Amended Stage 2 Ladder (`5` arms):** `core-fp8` (+ `core-fp8-ctrl`) → `row128-best` *(scale rule)* → `kdaoff-best` *(combined KDA setting: `Row128 -> BF16` format + `output-shard -> partials`)* → `fp8c` *(Route 1 `K6` KDA + `fp8-compact`)* → `bf16kda_winner` *(`W8A8 -> W8A16` prefill, plus `FP8 -> BF16` head if `anchor-best` wins Stage 1 gate)*.

### Condition 2 — Primary Contrasts & `m = 4` Multiplicity Control
- **RQ3 (Code Reasoning Length — Primary Step & Endpoint Contrasts):**
  1. `row128-best / core-fp8` — Step 1: scale rule (`FP8_SCALES: pow2 -> best`)
  2. **`kdaoff-best / row128-best`** — **Step 2 (Primary combined KDA setting — `Row128 -> BF16` format + `output-shard -> partials`): `GLM5_FLASH_KDA_FP8: row128 -> off` at matched `best` scales, `FP8` head, and `[Mla, Ffn]` prefill**
  3. `bf16kda_winner / kdaoff-best` — Step 3: `GLM5_FLASH_FP8_PREFILL: mla,ffn -> off` (plus head if `anchor-best` wins)
  4. `bf16kda_winner / core-fp8` — Total `BF16`-KDA winner vs default `core-fp8`
  5. `fp8c / core-fp8` and `bf16kda_winner / fp8c` — Route 1 `K6` KDA + `fp8-compact` contrasts.
- **RQ4 (Functional Code Correctness — Primary Confirmatory Family Expanded to `m = 4`):**
  1. **`kdaoff-best - row128-best`** *(Primary 1/4: combined KDA setting — `Row128 -> BF16` KDA format + `output-shard -> partials`)*
  2. `bf16kda_winner - core-fp8` *(Primary 2/4: total non-`Row128` `BF16core` recipe vs default `core-fp8`)*
  3. `fp8c - core-fp8` *(Primary 3/4: `fp8c` vs default `core-fp8`)*
  4. `bf16kda_winner - fp8c` *(Primary 4/4: non-`Row128` `BF16core` winner vs `fp8c`)*
  - **Multiplicity Rule:** Two-sided Bonferroni over **`m = 4`** primary contrasts (`98.75%` prompt-cluster bootstrap intervals, tail `alpha = 0.05 / 4 / 2 = 0.00625` over `20,000` draws with `SEED = 20261116`), reported alongside unadjusted `95%` intervals and full-family Bonferroni across all contrasts examined (`row128-best - core-fp8`, `bf16kda_winner - kdaoff-best`, `kdaoff-best - core-fp8`, `kdaoff-best - fp8c`, and cross-run references).

### Condition 3 — Explicit Not-Detected / Ruling-Out Bounds Rule
- On `16` prompts × `4` seeds (`64` pairs), unadjusted 95% pass-rate intervals have half-widths around `±8–10` percentage points and `m = 4` Bonferroni intervals around `±12–16` percentage points.
- **Mandatory Reporting Rule:** Any contrast whose confidence interval spans the null (`0` for pass-rate difference, `1.0` for reasoning-length ratio) **must** be reported strictly as `"not detected; rules out effects outside [lo, hi]"` — quoting **both** the unadjusted 95% ruling-out bounds and (for RQ4) the `m = 4` Bonferroni-adjusted ruling-out bounds — and **never** as `"no effect"` or `"equivalent"`.

### Speed Comparison Hierarchy (`Block T`, RQ2)
- **Primary Speed Contrasts:** Same-day within-run CuteAFD `v5.0.0` ratios (`row128-partials / core-fp8`, `fp8c / core-fp8`, `bf16kda-best / core-fp8`, `anchor-best / core-fp8`, `bf16kda-best / anchor-best`, `bf16kda-best / fp8c`, `anchor-best / fp8c`).
- **Contextual Cross-Day Reference Contrasts:** Comparisons to `2026-10-30` receipts (`vLLM-K4`, `v4-K4`, `v4-K6`) are reported strictly as contextual references because GPU 1 carried `~3.0 GiB` of desktop graphics clients (`gnome-shell`, `Xwayland`, `firefox`, `desktop-app`) before every launch on `2026-11-16` and cross-day ratios inherit each day's desktop state.
