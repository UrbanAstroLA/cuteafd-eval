# Protocol Amendment 2: `row128-best-partials` Sharding vs. Format Decomposition (`2026-11-16-row128-code-speed`)

- **Amendment Timestamp:** Declared `2026-11-17T23:55-08:00` after Stage 2 (`core-fp8`, `row128-best`, `kdaoff-best`, `fp8c`, `anchor-best`) was read and **strictly before any `row128-best-ctrl` or `row128-best-partials` request exists** (`l/row128-best-ctrl*`, `l/row128-best-partials*`, and `bf16ref/*row128-best-partials*` verified absent on disk).
- **Manifest Lineage:** The completed Amendment 1 (`revision 1d`) manifest is preserved verbatim at `FROZEN-AMEND1-FINAL.json` (`0444`) and hashed into the active `FROZEN.json` (`amendment: 2`) prior to launching any GPU container.
- **Segregation & Hold:** Zero files outside `<runs>/2026-11-16-row128-code-speed/` are modified. The machine's usual serving setup is restored and verified at completion and on every error/interrupt exit path.

---

## 1. Motivation & Exact Decomposition

In Stage 2 (Amendment 1), switching `GLM5_FLASH_KDA_FP8: row128 -> off` at matched `FP8_SCALES=best` and `[Mla, Ffn]` prefill (`kdaoff-best / row128-best`) lengthened `p4–p15` code reasoning by **`1.319x [1.255, 1.377]`** (`all16`: `1.408x [1.309, 1.543]`, `12/12` prompts `> 1.0`), accounting for `84.2% [70.1%, 99.5%]` of the log-length gap to `anchor-best` while `row128-best / core-fp8` (`pow2 -> best`) moved slightly shorter (`0.928x [0.884, 0.976]`).

Because `GLM5_FLASH_KDA_FP8=off` disables both `Row128` KDA quantization and 2-GPU token-row output sharding (`output_shard: true -> false`), `kdaoff-best` vs `row128-best` measured the **combined KDA setting**. Amendment 2 adds **`row128-best-partials`** (`GLM5_FLASH_KDA_SPLIT=partials + FP8_SCALES=best`) on the identical 64-reply `L3` code suite (plus static `P-A`/`P-B` scoring and a mandatory 1-reply same-day byte-identity gate on `row128-best`) to split Step 2 cleanly into two orthogonal single-mechanism steps:

1. **Step 2a — 2-GPU KDA Output Sharding Step (`row128-best-partials` vs `row128-best`):**
   - Changes **only** `output_shard: True -> False` (`output-shard -> partials`, `peer_exchange_bytes: 201,326,848 -> 134,217,984`) under `kda_fp8="Row128"`, `fp8_scales="best"`, `head="FP8"`, `fp8_prefill="[Mla, Ffn]"`.
2. **Step 2b — Pure `Row128` KDA Format Step (`kdaoff-best` vs `row128-best-partials`):**
   - Changes **only** `kda_fp8: Row128 -> Off` (`Row128 -> BF16` KDA weights) at matched `output_shard=False` (`partials`), `fp8_scales="best"`, `head="FP8"`, `fp8_prefill="[Mla, Ffn]"`.

---

## 2. Launch Specification, Same-Day Control Gate & Scoring

### New Arm: `row128-best-partials`
- **Launch:** `local/glm53-flash-exl3-k4-core-k6-bf16core-2rtx{,-score}.config --set GLM5_FLASH_KDA_SPLIT=partials --set FP8_SCALES=best`
- **Pre-Request Launch Gate (`check_launch_v5.py`):**
  - `kda_fp8 == "Row128"`
  - `output_shard == False` (`--kda-output-shard` and `--kda-prefill-expanded` absent from container `argv`; `peer_exchange_bytes == 134217984`)
  - `fp8_scales == "best"`, `head == "FP8"`, `fp8_prefill == "[Mla, Ffn]"`, `attention_mode == "hqa"`
  - `pool_tokens` in `[1,600,000, 2,097,152]` (`serve`) and `>= 1,200,000` (`score`).

### Execution Sequence (`run_stage.sh amend2`)
1. **Static `P-A` & `P-B` Score Pass on `row128-best-partials` (`score` mode):**
   - Captures `P-A` (`51,175` positions) and `P-B` (`32,768` total / `15,104` gen positions), validates via `validate_pb.py` (`pass: true`), computes paired bootstrap intervals against all `2026-11-10`, `2026-11-15`, and local Stage 1A arms (specifically `row128-best-vs-row128-best-partials` and `row128-best-partials-vs-kdaoff-best`), deletes all raw full-vocab dumps, and shreds the temporary API key.
2. **Mandatory Same-Day 1-Reply Byte-Identity Gate (`row128-best-ctrl` on `row128-best` `serve`):**
   - Launches `row128-best (serve)`, verifies via `check_launch_v5.py`, and runs `--control` (`p3 r3`, seed `2026110803`, `concurrency=1`) into `l/row128-best-ctrl-L3.json`.
   - **Hard Gate:** `row128-best-ctrl` must match Stage 2 `row128-best`'s `(p3, r3)` reply (`18,496` completion tokens, `62,576` reasoning chars, `13,407` content chars) **byte-for-byte** on both `reasoning` and `content`. Any mismatch aborts the run before `row128-best-partials` is started.
3. **Confirmatory 64-Reply Code Suite on `row128-best-partials` (`serve` mode):**
   - Runs the frozen 16 Python package projects × 4 seeds (`64` requests, `concurrency=2`, `cap=130,048`, `SEED0 = 2,026,110,500`), scores hidden pytest suites via `analyze_l.py`, runs final compilation (`analyze_code.py --require-all` + `compile_summary.py --final`), and restores standing `vLLM`.

---

## 3. Multiplicity (`m`-Rule) & Reporting Rules

- **RQ3 Reasoning Length (`primary_p4_p15` & `all_p0_p15`, `4,000` prompt-cluster draws, `SEED = 20261116`):**
  - Both `row128-best-partials / row128-best` (Step 2a: sharding step) and `kdaoff-best / row128-best-partials` (Step 2b: pure `Row128` format step) are **primary** alongside Step 1 (`row128-best / core-fp8`), Combined Step 2 (`kdaoff-best / row128-best`), Step 3 (`anchor-best / kdaoff-best`), and the endpoint contrasts.
- **RQ4 Functional Code Pass Rate (`S-think-correctness`, `20,000` prompt-cluster draws for Bonferroni, `SEED = 20261116`):**
  - Follows the exact Amendment 1 `m`-rule (`m = |active primary correctness family|` under two-sided Bonferroni): adding Primary 1a (`row128-best-partials vs row128-best`, sharding step) and Primary 1b (`kdaoff-best vs row128-best-partials`, pure `Row128` format step) to the 4 Stage 2 primary contrasts yields **`m = 6`** (`99.167%` CIs, tail `alpha = 0.05 / 6 / 2 = 0.004167`) across the full primary family, with `m = 2` (`97.5%`, Amendment 2's 2-step split alone), `m = 5` (`99.0%`, decomposed 5-contrast primary set replacing the combined contrast), `m = 4` (archived Amendment 1 family), and `m_all` (all contrasts examined) also recorded in `CODE_RESULT.json`.
- **Mandatory Not-Detected Rule (Condition 3):** Any interval spanning `0` (pass rate) or `1.0` (length ratio) is reported strictly as `"not detected; rules out effects outside [lo, hi]"` quoting both unadjusted `95%` and Bonferroni-adjusted bounds (never `"no effect"`); exact `64/64` byte-identical pairs are reported as `"exact match: 64/64 byte-identical replies"`.
