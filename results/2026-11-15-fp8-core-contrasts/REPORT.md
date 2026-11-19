# FP8 & Core/Expert Quantization Contrasts Report (`2026-11-15-fp8-core-contrasts`)

- **Stage 1 -> Stage 2 mechanical gate selected:** `k325-fp8c`
- **Gate Criteria (`fp8c` vs `hqa`, p1234):**
  - Pooled point diff `>= -0.005`: `+0.0003` -> **PASS**
  - Paired 95% lower bound `>= -0.010`: `-0.0092` -> **PASS**
  - `128k` unfinished `<= hqa + 4`: `4` vs `5` (limit `9`) -> **PASS**

## 1. Static Divergence Matrix vs BF16 (`P-B` Fidelity CLI & `P-A` Full-Vocab Teacher Panel)

| Arm | Source | P-B KL (nats) | P-B 95% CI | P-B Top-1 | P-A KL (nats) | P-A 95% CI | P-A Top-1 | P-B r0==r1? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hqa` | 2026-11-10 | 0.0302 | [0.0255, 0.0344] | 0.9517 | 0.0316 | [0.0238, 0.0410] | 0.9461 | 0.0 / 1.0000 |
| `compact` | 2026-11-10 | 0.0314 | [0.0263, 0.0359] | 0.9499 | 0.0297 | [0.0236, 0.0364] | 0.9467 | 0.0 / 1.0000 |
| `anchor` | 2026-11-10 | 0.0328 | [0.0275, 0.0377] | 0.9472 | 0.0320 | [0.0241, 0.0419] | 0.9464 | 0.0 / 1.0000 |
| `exlr8-k4` | 2026-11-10 | 0.0360 | [0.0300, 0.0416] | 0.9452 | 0.0305 | [0.0244, 0.0374] | 0.9444 | 0.0 / 1.0000 |
| `k325-fp8` | 2026-11-10 | 0.0485 | [0.0411, 0.0547] | 0.9332 | 0.0476 | [0.0364, 0.0605] | 0.9315 | 0.0 / 1.0000 |
| `anchor-amax` | local | 0.0319 | [0.0265, 0.0366] | 0.9505 | 0.0316 | [0.0238, 0.0409] | 0.9457 | r0 only |
| `fp8c` | local | 0.0327 | [0.0274, 0.0373] | 0.9465 | 0.0326 | [0.0249, 0.0419] | 0.9448 | dKL=0, agr=1.00000 |
| `core-fp8` | local | 0.0351 | [0.0294, 0.0402] | 0.9468 | 0.0331 | [0.0251, 0.0428] | 0.9425 | dKL=0, agr=1.00000 |
| `k325-hqa` | local | 0.0462 | [0.0392, 0.0524] | 0.9361 | 0.0472 | [0.0360, 0.0602] | 0.9318 | r0 only |
| `k325-fp8c` | local | 0.0495 | [0.0415, 0.0564] | 0.9335 | 0.0486 | [0.0370, 0.0622] | 0.9316 | r0 only |

## 2. Key Paired Static KL Contrasts (`b - a`, Negative = `b` Closer to BF16)

| Pair (`b - a`) | P-B dKL [95% CI] | P-A dKL [95% CI] |
| :--- | :---: | :---: |
| `anchor-amax-vs-core-fp8` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-core-fp8-r0.rows.npz - <runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-anchor-amax-r0.rows.npz`) | +0.00323 [+0.00072, +0.00573] | +0.00147 [-0.00199, +0.00442] |
| `anchor-amax-vs-fp8c` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-fp8c-r0.rows.npz - <runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-anchor-amax-r0.rows.npz`) | +0.00083 [-0.00051, +0.00209] | +0.00097 [-0.00248, +0.00399] |
| `anchor-amax-vs-k325-fp8c` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-fp8c-r0.rows.npz - <runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-anchor-amax-r0.rows.npz`) | +0.01762 [+0.01405, +0.02128] | +0.01698 [+0.01028, +0.02365] |
| `anchor-amax-vs-k325-hqa` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-hqa-r0.rows.npz - <runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-anchor-amax-r0.rows.npz`) | +0.01437 [+0.01156, +0.01729] | +0.01560 [+0.00961, +0.02142] |
| `anchor-vs-anchor-amax` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-anchor-amax-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-anchor-r0.rows.npz`) | -0.00096 [-0.00281, +0.00099] | -0.00043 [-0.00343, +0.00345] |
| `anchor-vs-core-fp8` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-core-fp8-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-anchor-r0.rows.npz`) | +0.00227 [+0.00072, +0.00380] | +0.00104 [+0.00021, +0.00194] |
| `anchor-vs-fp8c` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-fp8c-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-anchor-r0.rows.npz`) | -0.00013 [-0.00189, +0.00141] | +0.00054 [-0.00110, +0.00238] |
| `anchor-vs-k325-fp8c` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-fp8c-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-anchor-r0.rows.npz`) | +0.01666 [+0.01289, +0.02044] | +0.01656 [+0.01211, +0.02125] |
| `anchor-vs-k325-hqa` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-hqa-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-anchor-r0.rows.npz`) | +0.01340 [+0.01049, +0.01643] | +0.01517 [+0.01122, +0.01929] |
| `compact-vs-anchor-amax` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-anchor-amax-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-compact-r0.rows.npz`) | +0.00045 [-0.00103, +0.00196] | +0.00192 [-0.00116, +0.00620] |
| `compact-vs-core-fp8` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-core-fp8-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-compact-r0.rows.npz`) | +0.00368 [+0.00169, +0.00567] | +0.00339 [+0.00050, +0.00753] |
| `compact-vs-fp8c` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-fp8c-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-compact-r0.rows.npz`) | +0.00129 [-0.00028, +0.00282] | +0.00289 [-0.00048, +0.00704] |
| `compact-vs-k325-fp8c` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-fp8c-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-compact-r0.rows.npz`) | +0.01808 [+0.01445, +0.02174] | +0.01890 [+0.01249, +0.02662] |
| `compact-vs-k325-hqa` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-hqa-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-compact-r0.rows.npz`) | +0.01482 [+0.01195, +0.01775] | +0.01752 [+0.01177, +0.02437] |
| `core-fp8-vs-k325-fp8c` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-fp8c-r0.rows.npz - <runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-core-fp8-r0.rows.npz`) | +0.01440 [+0.01070, +0.01801] | +0.01551 [+0.01089, +0.02045] |
| `core-fp8-vs-k325-hqa` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-hqa-r0.rows.npz - <runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-core-fp8-r0.rows.npz`) | +0.01114 [+0.00824, +0.01426] | +0.01413 [+0.01007, +0.01844] |
| `exlr8-k4-vs-anchor-amax` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-anchor-amax-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-exlr8-k4-r0.rows.npz`) | -0.00418 [-0.00627, -0.00211] | +0.00111 [-0.00270, +0.00605] |
| `exlr8-k4-vs-core-fp8` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-core-fp8-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-exlr8-k4-r0.rows.npz`) | -0.00095 [-0.00353, +0.00169] | +0.00258 [-0.00095, +0.00676] |
| `exlr8-k4-vs-fp8c` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-fp8c-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-exlr8-k4-r0.rows.npz`) | -0.00335 [-0.00490, -0.00177] | +0.00208 [-0.00172, +0.00629] |
| `exlr8-k4-vs-k325-fp8c` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-fp8c-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-exlr8-k4-r0.rows.npz`) | +0.01344 [+0.01061, +0.01635] | +0.01810 [+0.01142, +0.02585] |
| `exlr8-k4-vs-k325-hqa` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-hqa-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-exlr8-k4-r0.rows.npz`) | +0.01019 [+0.00801, +0.01254] | +0.01672 [+0.01060, +0.02365] |
| `fp8c-vs-core-fp8` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-core-fp8-r0.rows.npz - <runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-fp8c-r0.rows.npz`) | +0.00240 [+0.00047, +0.00445] | +0.00050 [-0.00121, +0.00210] |
| `fp8c-vs-k325-fp8c` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-fp8c-r0.rows.npz - <runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-fp8c-r0.rows.npz`) | +0.01679 [+0.01343, +0.02019] | +0.01601 [+0.01102, +0.02135] |
| `fp8c-vs-k325-hqa` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-hqa-r0.rows.npz - <runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-fp8c-r0.rows.npz`) | +0.01353 [+0.01106, +0.01608] | +0.01463 [+0.01010, +0.01942] |
| `hqa-vs-anchor-amax` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-anchor-amax-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-hqa-r0.rows.npz`) | +0.00163 [-0.00005, +0.00346] | -0.00000 [-0.00285, +0.00371] |
| `hqa-vs-core-fp8` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-core-fp8-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-hqa-r0.rows.npz`) | +0.00486 [+0.00299, +0.00677] | +0.00147 [+0.00021, +0.00269] |
| `hqa-vs-fp8c` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-fp8c-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-hqa-r0.rows.npz`) | +0.00246 [+0.00110, +0.00385] | +0.00097 [-0.00050, +0.00258] |
| `hqa-vs-k325-fp8c` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-fp8c-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-hqa-r0.rows.npz`) | +0.01925 [+0.01563, +0.02281] | +0.01698 [+0.01234, +0.02199] |
| `hqa-vs-k325-hqa` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-hqa-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-hqa-r0.rows.npz`) | +0.01599 [+0.01325, +0.01876] | +0.01560 [+0.01142, +0.01992] |
| `k325-fp8-vs-anchor-amax` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-anchor-amax-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-k325-fp8-r0.rows.npz`) | -0.01663 [-0.02036, -0.01324] | -0.01594 [-0.02162, -0.01012] |
| `k325-fp8-vs-core-fp8` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-core-fp8-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-k325-fp8-r0.rows.npz`) | -0.01340 [-0.01673, -0.01023] | -0.01447 [-0.01891, -0.01035] |
| `k325-fp8-vs-fp8c` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-fp8c-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-k325-fp8-r0.rows.npz`) | -0.01579 [-0.01892, -0.01288] | -0.01496 [-0.01988, -0.01038] |
| `k325-fp8-vs-k325-fp8c` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-fp8c-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-k325-fp8-r0.rows.npz`) | +0.00100 [-0.00083, +0.00301] | +0.00105 [-0.00048, +0.00283] |
| `k325-fp8-vs-k325-hqa` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-hqa-r0.rows.npz - <runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-k325-fp8-r0.rows.npz`) | -0.00226 [-0.00404, -0.00042] | -0.00033 [-0.00134, +0.00081] |
| `k325-hqa-vs-k325-fp8c` (`<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-fp8c-r0.rows.npz - <runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-k325-hqa-r0.rows.npz`) | +0.00326 [+0.00158, +0.00500] | +0.00138 [+0.00007, +0.00271] |

## 3. 4-Pass Behavioral Performance (`p1234`, 960 Requests/Arm = 240 × 4 Passes)

| Arm | All [95% CI] | 4k | 16k | 64k | 128k | 128k Unfinished | 128k Decode tok/s | 128k TTFT (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `anchor` | 0.9555 [0.9440, 0.9663] | 0.9854 | 0.9724 | 0.9464 | 0.9177 | 7 | 39.5 | 21.8 |
| `hqa` | 0.9586 [0.9454, 0.9702] | 0.9839 | 0.9812 | 0.9448 | 0.9245 | 5 | 35.0 | 25.1 |
| `compact` | 0.9456 [0.9323, 0.9578] | 0.9812 | 0.9719 | 0.9422 | 0.8870 | 14 | 37.2 | 25.4 |
| `exlr8-k4` | 0.9546 [0.9400, 0.9672] | 0.9828 | 0.9776 | 0.9375 | 0.9203 | 4 | 32.8 | 34.2 |
| `k325-fp8` | 0.9426 [0.9284, 0.9556] | 0.9849 | 0.9828 | 0.9359 | 0.8667 | 16 | 40.2 | 20.9 |
| `fp8c` | 0.9589 [0.9478, 0.9691] | 0.9807 | 0.9807 | 0.9464 | 0.9276 | 4 | 35.0 | 25.0 |
| `core-fp8` | 0.9576 [0.9461, 0.9682] | 0.9792 | 0.9807 | 0.9547 | 0.9156 | 6 | 38.6 | 21.3 |
| `k325-fp8c` | 0.9484 [0.9354, 0.9605] | 0.9885 | 0.9818 | 0.9531 | 0.8703 | 16 | 37.7 | 24.6 |

## 4. Key Paired 4-Pass Contrasts (`b - a`, Paired Item Bootstrap `N=60`, `10,000` Resamples, Seed 5)

| Contrast (`b - a`) | All Lengths (`p1234`) | `64k+128k` | `128k` | Strict All |
| :--- | :---: | :---: | :---: | :---: |
| `fp8c - hqa` | +0.0003 [-0.0092, +0.0099] | +0.0023 [-0.0148, +0.0201] | +0.0031 [-0.0203, +0.0271] | -0.0177 [-0.0469, +0.0104] |
| `fp8c - compact` | +0.0133 [+0.0026, +0.0240] | +0.0224 [+0.0013, +0.0445] | +0.0406 [+0.0073, +0.0771] | +0.0125 [-0.0177, +0.0437] |
| `fp8c - anchor` | +0.0034 [-0.0061, +0.0129] | +0.0049 [-0.0125, +0.0224] | +0.0099 [-0.0146, +0.0359] | -0.0094 [-0.0396, +0.0208] |
| `core-fp8 - anchor` | +0.0021 [-0.0072, +0.0113] | +0.0031 [-0.0133, +0.0198] | -0.0021 [-0.0266, +0.0240] | -0.0063 [-0.0406, +0.0260] |
| `core-fp8 - hqa` | -0.0010 [-0.0092, +0.0078] | +0.0005 [-0.0156, +0.0180] | -0.0089 [-0.0365, +0.0182] | -0.0146 [-0.0437, +0.0135] |
| `core-fp8 - fp8c` | -0.0013 [-0.0089, +0.0064] | -0.0018 [-0.0161, +0.0120] | -0.0120 [-0.0333, +0.0089] | +0.0031 [-0.0281, +0.0333] |
| `k325-fp8c - k325-fp8` | +0.0059 [-0.0059, +0.0177] | +0.0104 [-0.0122, +0.0328] | +0.0036 [-0.0365, +0.0448] | +0.0125 [-0.0187, +0.0427] |
| `k325-fp8c - hqa` | -0.0102 [-0.0225, +0.0022] | -0.0229 [-0.0464, +0.0000] | -0.0542 [-0.0964, -0.0156] | -0.0094 [-0.0417, +0.0240] |
| `k325-fp8c - compact` | +0.0029 [-0.0082, +0.0141] | -0.0029 [-0.0245, +0.0195] | -0.0167 [-0.0599, +0.0271] | +0.0208 [-0.0083, +0.0500] |
| `k325-fp8c - fp8c` | -0.0104 [-0.0210, -0.0001] | -0.0253 [-0.0469, -0.0047] | -0.0573 [-0.0979, -0.0198] | +0.0083 [-0.0208, +0.0375] |
| `k325-fp8c - exlr8-k4` | -0.0061 [-0.0165, +0.0046] | -0.0172 [-0.0375, +0.0031] | -0.0500 [-0.0891, -0.0141] | +0.0219 [-0.0083, +0.0531] |
| `k325-fp8c - anchor` | -0.0070 [-0.0189, +0.0046] | -0.0203 [-0.0427, +0.0016] | -0.0474 [-0.0891, -0.0089] | -0.0010 [-0.0312, +0.0292] |
| `k325-fp8c - core-fp8` | -0.0091 [-0.0190, +0.0005] | -0.0234 [-0.0430, -0.0044] | -0.0453 [-0.0823, -0.0099] | +0.0052 [-0.0229, +0.0354] |

## 5. CPU `--dry-run --total-capacity` & Observed Launch VRAM

| Config Variant | Exit | Summary |
| :--- | :---: | :--- |
| `anchor-amax-serve` | 0 | `pool_tokens=2097152, expert_arena_mib=[74338.4, 74338.4], weight_arena_mib=[7570.0, 7570.0]` |
| `anchor-amax-score` | 0 | `pool_tokens=2097152, expert_arena_mib=[74338.4, 74338.4], weight_arena_mib=[7570.0, 7570.0]` |
| `fp8c-serve` | 0 | `pool_tokens=2097152, expert_arena_mib=[74338.4, 74338.4], weight_arena_mib=[4032.0, 4786.0]` |
| `fp8c-score` | 0 | `pool_tokens=2097152, expert_arena_mib=[74338.4, 74338.4], weight_arena_mib=[4032.0, 4786.0]` |
| `core-fp8-serve` | 0 | `pool_tokens=2097152, expert_arena_mib=[74338.4, 74338.4], weight_arena_mib=[5400.0, 5986.0]` |
| `core-fp8-score` | 0 | `pool_tokens=2097152, expert_arena_mib=[74338.4, 74338.4], weight_arena_mib=[5400.0, 5986.0]` |
| `k325-hqa-serve` | 0 | `pool_tokens=2097152, expert_arena_mib=[60730.4, 60730.4], weight_arena_mib=[5058.0, 5814.0]` |
| `k325-hqa-score` | 0 | `pool_tokens=2097152, expert_arena_mib=[60730.4, 60730.4], weight_arena_mib=[5058.0, 5814.0]` |
| `k325-fp8c-serve` | 0 | `pool_tokens=2097152, expert_arena_mib=[60730.4, 60730.4], weight_arena_mib=[4032.0, 4786.0]` |
| `k325-fp8c-score` | 0 | `pool_tokens=2097152, expert_arena_mib=[60730.4, 60730.4], weight_arena_mib=[4032.0, 4786.0]` |
| `k325-compact-serve` | 0 | `pool_tokens=2097152, expert_arena_mib=[60730.4, 60730.4], weight_arena_mib=[3774.0, 4530.0]` |

| Launch Tag | Total Used VRAM (MiB) | GPUs |
| :--- | :---: | :--- |
| `anchor-amax-score-003154` | 188141 | GPU0: 94636/97887, GPU1: 93505/97887 |
| `core-fp8-score-005730` | 188805 | GPU0: 94646/97887, GPU1: 94159/97887 |
| `core-fp8-score-011643` | 188805 | GPU0: 94646/97887, GPU1: 94159/97887 |
| `core-fp8-serve-084534` | 187098 | GPU0: 93790/97887, GPU1: 93308/97887 |
| `core-fp8-serve-111826` | 187152 | GPU0: 93790/97887, GPU1: 93362/97887 |
| `core-fp8-serve-135235` | 187135 | GPU0: 93790/97887, GPU1: 93345/97887 |
| `core-fp8-serve-163304` | 187139 | GPU0: 93790/97887, GPU1: 93349/97887 |
| `fp8c-score-004445` | 185463 | GPU0: 93196/97887, GPU1: 92267/97887 |
| `fp8c-score-011001` | 185463 | GPU0: 93196/97887, GPU1: 92267/97887 |
| `fp8c-serve-072736` | 185877 | GPU0: 93404/97887, GPU1: 92473/97887 |
| `fp8c-serve-095849` | 185974 | GPU0: 93404/97887, GPU1: 92570/97887 |
| `fp8c-serve-123153` | 185959 | GPU0: 93404/97887, GPU1: 92555/97887 |
| `fp8c-serve-150908` | 185963 | GPU0: 93404/97887, GPU1: 92559/97887 |
| `k325-fp8c-score-180726` | 158454 | GPU0: 79588/97887, GPU1: 78866/97887 |
| `k325-fp8c-serve-025902` | 159880 | GPU0: 79798/97887, GPU1: 80082/97887 |
| `k325-fp8c-serve-030048` | 159880 | GPU0: 79798/97887, GPU1: 80082/97887 |
| `k325-fp8c-serve-040450` | 159878 | GPU0: 79798/97887, GPU1: 80080/97887 |
| `k325-fp8c-serve-052624` | 159870 | GPU0: 79798/97887, GPU1: 80072/97887 |
| `k325-fp8c-serve-205929` | 159242 | GPU0: 79796/97887, GPU1: 79446/97887 |
| `k325-fp8c-serve-222054` | 159833 | GPU0: 79798/97887, GPU1: 80035/97887 |
| `k325-hqa-score-175459` | 160681 | GPU0: 80614/97887, GPU1: 80067/97887 |

