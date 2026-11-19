# `Row128` KDA Attribution, Functional Code Correctness & Core Speed (`2026-11-16-row128-code-speed`)

- **Phase Status:** `COMPLETE (Stage 1A + Stage 1B + Stage 2 + Amendment 2)`
- **Protocol & Amendments:** `PROTOCOL.md` (`FROZEN-V0.json`) + `AMENDMENT-1.md` (`FROZEN-AMEND1-FINAL.json`, pre-Stage-2) + `AMENDMENT-2.md` (`FROZEN.json`, `amendment: 2`, frozen before any `row128-best-partials` request).
- **Engine:** CuteAFD `v5.0.0` (`sha256:6194637e531906b3b037d1fb6b55d2d566604c26fbb05fe26045fa4c744e3d83`)
- **Stage 1 -> Stage 2 mechanical gate selected:** `anchor-best`
  - `P-A` KL diff (`bf16kda-best - anchor-best <= +0.0010`): `+0.00022` -> **PASS**
  - `P-B` KL diff (`bf16kda-best - anchor-best <= +0.0010`): `+0.00013` -> **PASS**
  - `Block T` `1024:code:c1` decode ratio (`>= 1.03`): `0.9797` (`161.4` vs `164.8` tok/s) -> **FAIL**

## 1. Static Divergence vs. BF16 (`P-B` Fidelity CLI & `P-A` Teacher Panel — RQ1)

> **Scope & Status Note:** `kdaoff-best` static `P-A`/`P-B` scores were added in Amendment 1 after Stage 1A was read and are **exploratory**. `anchor-best` (`11-16`) matches `anchor-amax` (`11-15`) to `0.0 [0.0, 0.0]`, establishing zero launch-to-launch noise in `score` mode and `best == amax` on MLA/FFN weights when KDA and head are BF16 (which rule `best` selects inside KDA remains a source-level hypothesis). Single-instrument `P-B` `dNLL` shifts that do not replicate on `P-A` are treated strictly as exploratory/indicated.

| Arm | Source / Status | KDA / Split / Scale / Prefill | P-B KL | P-B dNLL | P-A KL | P-A dNLL | P-A Top-1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `hqa` | 2026-11-10 | Off (K6) / partials / n/a / none | 0.0302 | +0.0178 | 0.0316 | +0.0036 | 0.9461 |
| `compact` | 2026-11-10 | Off (K6) / partials / n/a / none | 0.0314 | +0.0179 | 0.0297 | +0.0055 | 0.9467 |
| `anchor` | 2026-11-10 | Off (BF16) / partials / pow2 / none | 0.0328 | +0.0226 | 0.0320 | +0.0035 | 0.9464 |
| `anchor-amax` | 2026-11-15 | Off (BF16) / partials / amax / none | 0.0319 | +0.0154 | 0.0316 | +0.0058 | 0.9457 |
| `fp8c` | 2026-11-15 | Off (K6) / partials / amax448 / q_b,o | 0.0327 | +0.0224 | 0.0326 | +0.0019 | 0.9448 |
| `core-fp8` | 2026-11-15 | Row128 / output-shard / pow2 / mla,ffn | 0.0351 | +0.0375 | 0.0331 | +0.0025 | 0.9425 |
| `row128-partials` | local (Stage 1A) | Row128 / partials / pow2 / mla,ffn | 0.0352 | +0.0364 | 0.0327 | +0.0043 | 0.9434 |
| `row128-best` | local (Stage 1A) | Row128 / output-shard / best / mla,ffn | 0.0324 | +0.0324 | 0.0319 | +0.0036 | 0.9453 |
| `row128-best-partials` | local (Amendment 2) | Row128 / partials / best / mla,ffn | 0.0342 | +0.0326 | 0.0314 | +0.0041 | 0.9463 |
| `kdaoff-best` | local (exploratory, Amend 1) | Off (BF16) / partials / best / mla,ffn | 0.0328 | +0.0175 | 0.0313 | +0.0069 | 0.9445 |
| `bf16kda-best` | local (Stage 1A) | Off (BF16) / partials / best / none (FP8 head) | 0.0320 | +0.0157 | 0.0318 | +0.0061 | 0.9449 |
| `anchor-best` | local (Stage 1A) | Off (BF16) / partials / best / none (BF16 head) | 0.0319 | +0.0154 | 0.0316 | +0.0058 | 0.9457 |

### Key Paired Static KL & Excess-NLL Contrasts (`B - A`, Negative = `B` Closer to BF16)

| Pair | Status | P-B dKL [95% CI] | P-A dKL [95% CI] | P-B ddNLL [95% CI] | P-A ddNLL [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `anchor-amax-vs-anchor-best` | pre-reg | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] |
| `anchor-amax-vs-bf16kda-best` | pre-reg | +0.00013 [+0.00004, +0.00022] | +0.00022 [+0.00015, +0.00028] | +0.00033 [+0.00014, +0.00055] | +0.00030 [+0.00006, +0.00055] |
| `anchor-amax-vs-kdaoff-best` | exploratory | +0.00096 [-0.00053, +0.00228] | -0.00035 [-0.00372, +0.00208] | +0.00218 [-0.00001, +0.00459] | +0.00111 [-0.00409, +0.00508] |
| `anchor-amax-vs-row128-best` | pre-reg | +0.00057 [-0.00139, +0.00226] | +0.00026 [-0.00320, +0.00255] | +0.01706 [+0.01179, +0.02217] | -0.00219 [-0.00608, +0.00147] |
| `anchor-amax-vs-row128-best-partials` | amend-2 | +0.00236 [+0.00058, +0.00410] | -0.00021 [-0.00387, +0.00221] | +0.01722 [+0.01207, +0.02203] | -0.00175 [-0.00697, +0.00273] |
| `anchor-amax-vs-row128-partials` | pre-reg | +0.00334 [+0.00173, +0.00488] | +0.00109 [-0.00363, +0.00599] | +0.02105 [+0.01512, +0.02656] | -0.00147 [-0.00794, +0.00414] |
| `anchor-best-vs-kdaoff-best` | exploratory | +0.00096 [-0.00053, +0.00228] | -0.00035 [-0.00372, +0.00208] | +0.00218 [-0.00001, +0.00459] | +0.00111 [-0.00409, +0.00508] |
| `anchor-best-vs-row128-best-partials` | amend-2 | +0.00236 [+0.00058, +0.00410] | -0.00021 [-0.00387, +0.00221] | +0.01722 [+0.01207, +0.02203] | -0.00175 [-0.00697, +0.00273] |
| `anchor-vs-anchor-best` | pre-reg | -0.00096 [-0.00281, +0.00099] | -0.00043 [-0.00343, +0.00345] | -0.00720 [-0.00973, -0.00466] | +0.00232 [-0.00254, +0.00816] |
| `anchor-vs-bf16kda-best` | pre-reg | -0.00083 [-0.00268, +0.00114] | -0.00021 [-0.00319, +0.00366] | -0.00687 [-0.00943, -0.00431] | +0.00262 [-0.00219, +0.00843] |
| `anchor-vs-kdaoff-best` | exploratory | +0.00000 [-0.00156, +0.00122] | -0.00078 [-0.00351, +0.00102] | -0.00501 [-0.00732, -0.00230] | +0.00343 [-0.00131, +0.00916] |
| `anchor-vs-row128-best` | pre-reg | -0.00039 [-0.00195, +0.00117] | -0.00017 [-0.00145, +0.00103] | +0.00986 [+0.00566, +0.01395] | +0.00013 [-0.00273, +0.00349] |
| `anchor-vs-row128-best-partials` | amend-2 | +0.00140 [-0.00040, +0.00327] | -0.00064 [-0.00234, +0.00079] | +0.01003 [+0.00568, +0.01431] | +0.00057 [-0.00333, +0.00442] |
| `anchor-vs-row128-partials` | pre-reg | +0.00237 [+0.00052, +0.00411] | +0.00066 [-0.00282, +0.00496] | +0.01385 [+0.00913, +0.01849] | +0.00085 [-0.00557, +0.00794] |
| `bf16kda-best-vs-anchor-best` | pre-reg | -0.00013 [-0.00022, -0.00004] | -0.00022 [-0.00028, -0.00015] | -0.00033 [-0.00055, -0.00014] | -0.00030 [-0.00055, -0.00006] |
| `bf16kda-best-vs-kdaoff-best` | exploratory | +0.00083 [-0.00070, +0.00217] | -0.00057 [-0.00394, +0.00184] | +0.00186 [-0.00041, +0.00427] | +0.00081 [-0.00439, +0.00481] |
| `bf16kda-best-vs-row128-best-partials` | amend-2 | +0.00223 [+0.00043, +0.00397] | -0.00043 [-0.00409, +0.00198] | +0.01690 [+0.01171, +0.02171] | -0.00205 [-0.00721, +0.00234] |
| `compact-vs-anchor-best` | pre-reg | +0.00045 [-0.00103, +0.00196] | +0.00192 [-0.00116, +0.00620] | -0.00253 [-0.00489, -0.00012] | +0.00036 [-0.00479, +0.00687] |
| `compact-vs-bf16kda-best` | pre-reg | +0.00059 [-0.00087, +0.00208] | +0.00214 [-0.00097, +0.00646] | -0.00220 [-0.00459, +0.00026] | +0.00066 [-0.00452, +0.00725] |
| `compact-vs-kdaoff-best` | exploratory | +0.00142 [-0.00025, +0.00307] | +0.00157 [-0.00119, +0.00580] | -0.00035 [-0.00265, +0.00194] | +0.00147 [-0.00338, +0.00770] |
| `compact-vs-row128-best` | pre-reg | +0.00103 [-0.00059, +0.00262] | +0.00218 [-0.00014, +0.00582] | +0.01453 [+0.00993, +0.01908] | -0.00183 [-0.00687, +0.00535] |
| `compact-vs-row128-best-partials` | amend-2 | +0.00282 [+0.00112, +0.00472] | +0.00171 [-0.00080, +0.00543] | +0.01470 [+0.01005, +0.01914] | -0.00139 [-0.00665, +0.00587] |
| `compact-vs-row128-partials` | pre-reg | +0.00379 [+0.00195, +0.00562] | +0.00301 [-0.00090, +0.00811] | +0.01852 [+0.01314, +0.02373] | -0.00112 [-0.00750, +0.00631] |
| `core-fp8-vs-anchor-best` | pre-reg | -0.00323 [-0.00573, -0.00072] | -0.00147 [-0.00442, +0.00199] | -0.02214 [-0.02840, -0.01550] | +0.00328 [-0.00082, +0.00862] |
| `core-fp8-vs-bf16kda-best` | pre-reg | -0.00310 [-0.00558, -0.00061] | -0.00125 [-0.00418, +0.00219] | -0.02181 [-0.02812, -0.01511] | +0.00358 [-0.00049, +0.00886] |
| `core-fp8-vs-kdaoff-best` | exploratory | -0.00226 [-0.00432, -0.00034] | -0.00182 [-0.00485, +0.00014] | -0.01996 [-0.02574, -0.01400] | +0.00439 [+0.00023, +0.00996] |
| `core-fp8-vs-row128-best` | pre-reg | -0.00266 [-0.00451, -0.00087] | -0.00121 [-0.00278, +0.00006] | -0.00508 [-0.00887, -0.00143] | +0.00109 [-0.00260, +0.00519] |
| `core-fp8-vs-row128-best-partials` | amend-2 | -0.00087 [-0.00303, +0.00135] | -0.00168 [-0.00371, -0.00007] | -0.00491 [-0.00900, -0.00087] | +0.00153 [-0.00229, +0.00546] |
| `core-fp8-vs-row128-partials` | pre-reg | +0.00011 [-0.00198, +0.00209] | -0.00038 [-0.00420, +0.00411] | -0.00109 [-0.00445, +0.00217] | +0.00180 [-0.00449, +0.00905] |
| `exlr8-k4-vs-anchor-best` | pre-reg | -0.00418 [-0.00627, -0.00211] | +0.00111 [-0.00270, +0.00605] | -0.01098 [-0.01554, -0.00608] | -0.00161 [-0.00719, +0.00466] |
| `exlr8-k4-vs-bf16kda-best` | pre-reg | -0.00405 [-0.00613, -0.00199] | +0.00133 [-0.00251, +0.00628] | -0.01065 [-0.01529, -0.00574] | -0.00131 [-0.00697, +0.00504] |
| `exlr8-k4-vs-kdaoff-best` | exploratory | -0.00322 [-0.00508, -0.00136] | +0.00076 [-0.00226, +0.00465] | -0.00880 [-0.01352, -0.00389] | -0.00050 [-0.00418, +0.00338] |
| `exlr8-k4-vs-row128-best` | pre-reg | -0.00361 [-0.00582, -0.00151] | +0.00137 [-0.00150, +0.00490] | +0.00608 [+0.00207, +0.01008] | -0.00380 [-0.00874, +0.00133] |
| `exlr8-k4-vs-row128-best-partials` | amend-2 | -0.00182 [-0.00418, +0.00072] | +0.00090 [-0.00167, +0.00426] | +0.00624 [+0.00119, +0.01109] | -0.00336 [-0.00855, +0.00195] |
| `exlr8-k4-vs-row128-partials` | pre-reg | -0.00084 [-0.00300, +0.00127] | +0.00220 [-0.00195, +0.00728] | +0.01007 [+0.00576, +0.01443] | -0.00308 [-0.00896, +0.00210] |
| `fp8c-vs-anchor-best` | pre-reg | -0.00083 [-0.00209, +0.00051] | -0.00097 [-0.00399, +0.00248] | -0.00708 [-0.01020, -0.00421] | +0.00390 [-0.00118, +0.00986] |
| `fp8c-vs-bf16kda-best` | pre-reg | -0.00070 [-0.00195, +0.00063] | -0.00076 [-0.00374, +0.00268] | -0.00675 [-0.00988, -0.00386] | +0.00420 [-0.00093, +0.01021] |
| `fp8c-vs-kdaoff-best` | exploratory | +0.00013 [-0.00103, +0.00134] | -0.00132 [-0.00424, +0.00105] | -0.00489 [-0.00757, -0.00231] | +0.00501 [+0.00030, +0.01061] |
| `fp8c-vs-row128-best` | pre-reg | -0.00026 [-0.00171, +0.00113] | -0.00071 [-0.00281, +0.00148] | +0.00998 [+0.00490, +0.01508] | +0.00171 [-0.00337, +0.00769] |
| `fp8c-vs-row128-best-partials` | amend-2 | +0.00153 [-0.00011, +0.00329] | -0.00118 [-0.00324, +0.00079] | +0.01015 [+0.00536, +0.01493] | +0.00215 [-0.00185, +0.00757] |
| `fp8c-vs-row128-partials` | pre-reg | +0.00251 [+0.00119, +0.00391] | +0.00011 [-0.00295, +0.00332] | +0.01397 [+0.00907, +0.01893] | +0.00242 [-0.00345, +0.00933] |
| `hqa-vs-anchor-best` | pre-reg | +0.00163 [-0.00005, +0.00346] | -0.00000 [-0.00285, +0.00371] | -0.00243 [-0.00487, +0.00001] | +0.00223 [-0.00205, +0.00708] |
| `hqa-vs-bf16kda-best` | pre-reg | +0.00176 [+0.00011, +0.00359] | +0.00022 [-0.00262, +0.00391] | -0.00211 [-0.00453, +0.00034] | +0.00253 [-0.00165, +0.00732] |
| `hqa-vs-kdaoff-best` | exploratory | +0.00259 [+0.00119, +0.00407] | -0.00035 [-0.00290, +0.00163] | -0.00025 [-0.00323, +0.00265] | +0.00334 [-0.00103, +0.00890] |
| `hqa-vs-row128-best` | pre-reg | +0.00220 [+0.00098, +0.00347] | +0.00026 [-0.00113, +0.00170] | +0.01463 [+0.00949, +0.02003] | +0.00005 [-0.00303, +0.00344] |
| `hqa-vs-row128-best-partials` | amend-2 | +0.00399 [+0.00222, +0.00596] | -0.00021 [-0.00177, +0.00126] | +0.01479 [+0.00994, +0.01966] | +0.00048 [-0.00215, +0.00323] |
| `hqa-vs-row128-partials` | pre-reg | +0.00496 [+0.00358, +0.00639] | +0.00109 [-0.00224, +0.00527] | +0.01861 [+0.01303, +0.02420] | +0.00076 [-0.00583, +0.00782] |
| `kdaoff-best-vs-row128-best-partials` | amend-2 | +0.00140 [-0.00046, +0.00322] | +0.00014 [-0.00139, +0.00187] | +0.01504 [+0.01046, +0.01946] | -0.00286 [-0.00682, +0.00067] |
| `row128-best-vs-anchor-best` | pre-reg | -0.00057 [-0.00226, +0.00139] | -0.00026 [-0.00255, +0.00320] | -0.01706 [-0.02217, -0.01179] | +0.00219 [-0.00147, +0.00608] |
| `row128-best-vs-bf16kda-best` | pre-reg | -0.00044 [-0.00215, +0.00158] | -0.00005 [-0.00231, +0.00341] | -0.01673 [-0.02186, -0.01144] | +0.00249 [-0.00109, +0.00631] |
| `row128-best-vs-kdaoff-best` | exploratory | +0.00039 [-0.00101, +0.00174] | -0.00061 [-0.00252, +0.00094] | -0.01488 [-0.01979, -0.01004] | +0.00330 [-0.00052, +0.00729] |
| `row128-best-vs-row128-best-partials` | amend-2 | +0.00179 [+0.00023, +0.00354] | -0.00047 [-0.00176, +0.00065] | +0.00017 [-0.00309, +0.00414] | +0.00044 [-0.00273, +0.00362] |
| `row128-partials-vs-anchor-best` | pre-reg | -0.00334 [-0.00488, -0.00173] | -0.00109 [-0.00599, +0.00363] | -0.02105 [-0.02656, -0.01512] | +0.00147 [-0.00414, +0.00794] |
| `row128-partials-vs-bf16kda-best` | pre-reg | -0.00321 [-0.00477, -0.00158] | -0.00087 [-0.00576, +0.00385] | -0.02072 [-0.02631, -0.01480] | +0.00177 [-0.00390, +0.00830] |
| `row128-partials-vs-kdaoff-best` | exploratory | -0.00237 [-0.00365, -0.00112] | -0.00144 [-0.00537, +0.00110] | -0.01886 [-0.02408, -0.01336] | +0.00258 [-0.00088, +0.00725] |
| `row128-partials-vs-row128-best` | pre-reg | -0.00277 [-0.00414, -0.00133] | -0.00082 [-0.00490, +0.00211] | -0.00399 [-0.00725, -0.00089] | -0.00072 [-0.00567, +0.00453] |
| `row128-partials-vs-row128-best-partials` | amend-2 | -0.00098 [-0.00255, +0.00059] | -0.00130 [-0.00535, +0.00156] | -0.00382 [-0.00707, -0.00065] | -0.00028 [-0.00571, +0.00518] |

## 2. `Block T` Serving Speed Matrix (`1K-128K`, `1` & `4` Streams — RQ2 / Gap 4)

| Arm | Noise Band | `1K` Code `c1` (tok/s) | `1K-8K` `c1` Mean | `32K` `c1` Mean | `128K` `c1` Mean | `1K-8K` `c4` Agg | `32K` `c4` Agg | `128K` TTFT (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `core-fp8` | 8.0% | 181.8 | 167.2 | 147.8 | 137.8 | 270.6 | 121.2 | 20.1 |
| `row128-partials` | 11.1% | 208.0 | 178.0 | 155.9 | 148.7 | 275.0 | 121.4 | 20.8 |
| `fp8c` | 8.0% | 162.2 | 153.0 | 145.7 | 136.2 | 261.5 | 109.2 | 23.7 |
| `bf16kda-best` | 12.7% | 161.4 | 154.1 | 143.7 | 136.4 | 263.4 | 117.8 | 20.9 |
| `anchor-best` | 8.0% | 164.8 | 151.8 | 128.7 | 134.2 | 254.2 | 116.2 | 21.4 |
| `vLLM-K4` | 8.0% | 137.5 | 134.2 | 129.6 | 128.5 | 221.7 | 83.4 | 36.3 |
| `v4-K4` | 8.0% | 180.5 | 171.7 | 149.1 | 147.9 | 270.3 | 122.0 | 20.0 |
| `v4-K6` | 8.0% | 174.1 | 159.8 | 140.0 | 136.9 | 256.1 | 106.3 | 24.5 |

### 2A. Primary Same-Day CuteAFD `v5.0.0` Speed Contrasts

| Comparison (`num / den`) | Band | `c1` Decode Geomean | `c4` Agg Geomean | Decode (`faster / level / slower`) | Agg (`faster / level / slower`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `row128-partials / core-fp8` | 11.1% | 1.068x | 1.015x | `2 / 20 / 0` | `1 / 21 / 0` |
| `fp8c / core-fp8` | 8.0% | 0.943x | 0.949x | `0 / 19 / 3` | `0 / 15 / 7` |
| `bf16kda-best / core-fp8` | 12.7% | 0.944x | 0.976x | `0 / 21 / 1` | `0 / 21 / 1` |
| `anchor-best / core-fp8` | 8.0% | 0.914x | 0.947x | `0 / 11 / 11` | `0 / 13 / 9` |
| `bf16kda-best / anchor-best` | 12.7% | 1.033x | 1.031x | `2 / 20 / 0` | `0 / 22 / 0` |
| `bf16kda-best / fp8c` | 12.7% | 1.001x | 1.028x | `0 / 22 / 0` | `0 / 22 / 0` |
| `anchor-best / fp8c` | 8.0% | 0.969x | 0.997x | `0 / 21 / 1` | `2 / 19 / 1` |
| `row128-partials / fp8c` | 11.1% | 1.133x | 1.069x | `7 / 15 / 0` | `11 / 11 / 0` |

### 2B. Contextual Cross-Day Speed Contrasts (`vs 2026-10-30`, Subject to GPU 1 Desktop Footprint)

> Same-day CuteAFD v5.0.0 comparisons (`primary_same_day_v5`) are primary. Cross-day comparisons to 2026-10-30 (`vLLM-K4`, `v4-K4`, `v4-K6`) are contextual only: GPU 1 carried ~3.0 GiB of desktop graphics clients (`gnome-shell`, `Xwayland`, `firefox`, `desktop-app`) before every launch on 2026-11-16, and cross-day ratios inherit each day's desktop state.

| Comparison (`num / den`) | Band | `c1` Decode Geomean | `c4` Agg Geomean | Decode (`faster / level / slower`) | Agg (`faster / level / slower`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `core-fp8 / vLLM-K4` | 8.0% | 1.178x | 1.270x | `19 / 3 / 0` | `22 / 0 / 0` |
| `row128-partials / vLLM-K4` | 11.1% | 1.258x | 1.290x | `22 / 0 / 0` | `22 / 0 / 0` |
| `fp8c / vLLM-K4` | 8.0% | 1.111x | 1.206x | `17 / 5 / 0` | `20 / 2 / 0` |
| `bf16kda-best / vLLM-K4` | 12.7% | 1.112x | 1.240x | `16 / 6 / 0` | `18 / 4 / 0` |
| `anchor-best / vLLM-K4` | 8.0% | 1.077x | 1.203x | `14 / 8 / 0` | `18 / 4 / 0` |
| `core-fp8 / v4-K6` | 8.0% | 1.039x | 1.075x | `1 / 21 / 0` | `11 / 11 / 0` |
| `fp8c / v4-K6` | 8.0% | 0.980x | 1.021x | `0 / 21 / 1` | `0 / 22 / 0` |
| `core-fp8 / v4-K4` | 8.0% | 0.966x | 0.997x | `0 / 19 / 3` | `0 / 21 / 1` |

## 3. Stage 2 Confirmatory Code-Thinking Length & Functional Pass Rate (RQ3 & RQ4 — Gap 2)

| Arm | Reqs | Finished | Capped | All-Pass (`ITT /64`) | All-Pass (`Finished`) | Mean Test Share (`ITT`) | Med Reason Tok (`p4-p15`) | Med Reason Tok (`all16`) | Med Decode (tok/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `core-fp8` | 64 | 64 | 0 | `49/64` (76.6%) | `49/64` (76.6%) | 93.6% | 54,816 | 50,411 | 118.99 |
| `row128-best` | 64 | 64 | 0 | `49/64` (76.6%) | `49/64` (76.6%) | 96.7% | 48,635 | 46,267 | 119.92 |
| `row128-best-partials` | 64 | 64 | 0 | `47/64` (73.4%) | `47/64` (73.4%) | 91.8% | 49,175 | 42,063 | 121.39 |
| `kdaoff-best` | 64 | 64 | 0 | `53/64` (82.8%) | `53/64` (82.8%) | 97.1% | 65,127 | 60,339 | 115.02 |
| `fp8c` | 64 | 64 | 0 | `53/64` (82.8%) | `53/64` (82.8%) | 98.4% | 64,126 | 61,595 | 111.75 |
| `anchor-best` | 64 | 63 | 1 | `53/64` (82.8%) | `53/63` (84.1%) | 93.3% | 69,762 | 63,727 | 108.66 |
| `V-BF16` | 64 | 63 | 1 | `58/64` (90.6%) | `58/63` (92.1%) | 95.7% | 67,335 | 61,129 | 103.74 |
| `V-K6` | 64 | 64 | 0 | `53/64` (82.8%) | `53/64` (82.8%) | 95.5% | 66,133 | 62,853 | 103.87 |
| `C-K6` | 64 | 64 | 0 | `50/64` (78.1%) | `50/64` (78.1%) | 94.5% | 67,676 | 63,731 | 115.12 |
| `C-K6x` | 64 | 64 | 0 | `49/64` (76.6%) | `49/64` (76.6%) | 93.6% | 54,816 | 50,411 | 121.8 |
| `F-kda` | 64 | 64 | 0 | `55/64` (85.9%) | `55/64` (85.9%) | 96.3% | 71,656 | 64,089 | 116.46 |
| `F-head` | 64 | 64 | 0 | `54/64` (84.4%) | `54/64` (84.4%) | 95.0% | 71,561 | 67,890 | 113.57 |
| `F-pre` | 64 | 63 | 1 | `59/64` (92.2%) | `59/63` (93.7%) | 95.0% | 71,727 | 68,145 | 111.62 |

### Single-Stream & Cross-Version Reproducibility Audit (`v5.0.0` vs `v4.0.0`, Zero-GPU Check)

- **Stage 2 single-stream control (`core-fp8-ctrl`, `c=1`, `p3 r3`, seed `2026110803`):** `18334` completion tokens (`60,617` reasoning chars, `13,912` content chars) — byte-identical (`reasoning_identical=True`, `content_identical=True`) to Stage 2 `core-fp8` (`c=2`), `2026-11-05` `v4.0.0` `C-K6x` (`c=2`), and `2026-11-06` `v4.0.0` `F-ctrl` (`c=1`).
- **Amendment 2 pre-flight control (`row128-best-ctrl`, `c=1`, `p3 r3`, seed `2026110803`):** `18496` completion tokens (`62,576` reasoning chars, `13,407` content chars) — vs. Stage 2 `row128-best` (`c=2`): `reasoning_byte_identical=True`, `content_byte_identical=True` (`pass=True`).
- **Default `Row128 + pow2` path (`core-fp8` vs `v4.0.0` `C-K6x`):** **`64/64` byte-identical replies** (`reasoning` and `content`) and **`64/64` identical SSE verify-chunk counts**, confirming zero cross-version drift on the matched default path despite `v5`'s TP2-split `DFlash2` (`#1436`), trace-derived graph cache (`#1645`), and `1.93M -> 2.10M` pool increase (and `v5`'s renamed `mixed (Dsa=context, Kda=heads)` placement label for the same `42`-layer TP2 expert + `32/32` head-split KDA layout).
- **Why `v5` non-`Row128` arms (`anchor-best`, `kdaoff-best`, `fp8c`) diverge from `v4` (`F-pre`, `F-kda`, `C-K6`) within `~42–48` chars (`0/64` identical) and why `BF16`-KDA pools grew (`1.22–1.41M` -> `1.94–1.95M`):**
  1. *Startup placement plans (`server-F-*.log` vs `*-serve-*.server.log`):* Onboard experts (`42` TP2 layers `3..45`, `74,338.4 MiB`/GPU) and target weights (`6.210 GiB` split/GPU, `kda_bf16_mib=4,428.5`) are unchanged. Pool growth (`1,414,656 -> 1,937,920` on `F-kda -> kdaoff-best`; `1,215,488 -> 1,946,112` on `F-pre -> anchor-best`) comes from `v5` replacing `v4`'s `2,374 / 2,294 MiB` graph budgets with `244 / 228 MiB` trace-derived reserves (`#1633/#1645`), dropping `v4`'s duplicate `1,210 MiB` GPU 1 embedding charge (`#1496`), and TP2-splitting `DFlash2` across both GPUs (`#1436`).
  2. *Unmatched scale/attention settings (primary divergence cause):* `v4` `F-kda`/`F-pre` ran `FP8_SCALES=pow2`, whereas `v5` `kdaoff-best`/`anchor-best` set `FP8_SCALES=best` (`amax/448` on MLA/FFN). Within `v5.0.0` alone (`row128-best` vs `core-fp8`), `pow2 -> best` diverges `0/64` at min/med/max char `0 / 39 / 449` (matching `anchor-best` vs `F-pre` `0 / 42 / 587` and `kdaoff-best` vs `F-kda` `0 / 42 / 719`) and shortens `p4-p15` reasoning to `0.928x [0.884, 0.976]` — quantitatively accounting for `kdaoff-best / F-kda` (`0.935x`) and `anchor-best / F-pre` (`0.955x`). Similarly, `fp8c` vs `C-K6` switches `ATTENTION_MODE=hqa -> fp8-compact` (`0 / 48 / 407` chars, `0.944x`).
  3. *`v5` changelog & `BF16` runtime path caveat:* `docs/models/glm5_flash.md` records no 2-GPU `BF16`-KDA kernel change (`bf16_gemv/_skinny.py` keeps Flash tile/accumulation order), while `linear.cu` (`#1556`) binds a `4 MiB` shared cuBLAS workspace on `anchor-best`'s `BF16` `lm_head` (`8` BLAS log lines vs `0` on `core-fp8`/`kdaoff-best`). Because no `v5` code arm ran `BF16` KDA at `pow2` scales, pure `v5`-vs-`v4` byte-invariance on the `BF16`-KDA path is unverified; `kdaoff-best / F-kda`, `anchor-best / F-pre`, and `fp8c / C-K6` are **confounded cross-version + quantization-setting contrasts**.

### RQ3: Reasoning-Length Ratios (`primary_p4_p15` & `all_p0_p15`, 4,000 Prompt Resamples, Seed `20261116`)

> **Step 2 Decomposition Note (Amendment 2):** In `kdaoff-best` (`GLM5_FLASH_KDA_FP8=off + FP8_SCALES=best`), both `kda_fp8=Off` (`Row128 -> BF16`) and `output_shard=False` (`output-shard -> partials`) change together. Amendment 2 adds `row128-best-partials` (`GLM5_FLASH_KDA_SPLIT=partials + FP8_SCALES=best`) to separate **Step 2a (`row128-best-partials / row128-best`: 2-GPU output sharding step)** from **Step 2b (`kdaoff-best / row128-best-partials`: pure `Row128` KDA format step)** at matched `best` scales and `[Mla, Ffn]` prefill.

| Tier | Contrast (`A / B`) | What Changes | `p4-p15` Reading | `all16` Reading |
| :--- | :--- | :--- | :--- | :--- |
| primary | `row128-best / core-fp8` | Step 1 (scale rule): `FP8_SCALES=best` vs `pow2` under `Row128` (`output-shard`) | detected (0.928x, 95% CI [0.884, 0.976]) | detected (0.927x, 95% CI [0.881, 0.974]) |
| primary | `row128-best-partials / row128-best` | Step 2a (PRIMARY KDA sharding step, Amend 2): `output-shard -> partials` (`GLM5_FLASH_KDA_SPLIT=partials`) under `Row128` at matched `best` scales & `[Mla, Ffn]` prefill | not detected; rules out ratios outside [0.922, 1.033] | not detected; rules out ratios outside [0.944, 1.039] |
| primary | `kdaoff-best / row128-best-partials` | Step 2b (PRIMARY pure `Row128` KDA format step, Amend 2): `Row128 -> BF16` (`GLM5_FLASH_KDA_FP8=off`) at matched `partials` split, `best` scales & `[Mla, Ffn]` prefill | detected (1.348x, 95% CI [1.282, 1.413]) | detected (1.420x, 95% CI [1.336, 1.518]) |
| primary | `kdaoff-best / row128-best` | Step 2 combined (Amend 1 combined KDA setting: `Row128->BF16` KDA format + `output-shard->partials`) at matched `best` scales & `[Mla, Ffn]` prefill | detected (1.319x, 95% CI [1.255, 1.377]) | detected (1.408x, 95% CI [1.309, 1.543]) |
| primary | `anchor-best / kdaoff-best` | Step 3 (FP8 prefill step): `anchor-best` vs `kdaoff-best` (`W8A8 -> W8A16` prefill, plus BF16 head) | not detected; rules out ratios outside [0.998, 1.083] | not detected; rules out ratios outside [0.976, 1.061] |
| primary | `anchor-best / core-fp8` | Gate-selected BF16-KDA arm vs default: `anchor-best` / `core-fp8` | detected (1.271x, 95% CI [1.217, 1.334]) | detected (1.332x, 95% CI [1.263, 1.406]) |
| primary | `fp8c / core-fp8` | Route 1 K6-KDA + fp8-compact vs default: `fp8c` / `core-fp8` | detected (1.192x, 95% CI [1.142, 1.247]) | detected (1.234x, 95% CI [1.178, 1.295]) |
| primary | `anchor-best / fp8c` | Non-Row128 configurations: `anchor-best` / `fp8c` | detected (1.063x, 95% CI [1.020, 1.109]) | detected (1.077x, 95% CI [1.033, 1.127]) |
| secondary | `row128-best-partials / core-fp8` | Combined `best` scales + `partials` split (keeping `Row128` format & `[Mla, Ffn]` prefill) vs `core-fp8` | detected (0.908x, 95% CI [0.873, 0.943]) | detected (0.919x, 95% CI [0.889, 0.948]) |
| secondary | `kdaoff-best / core-fp8` | Combined `best` scales + KDA setting (`Row128->BF16` format + `output-shard->partials`, keeping `[Mla, Ffn]` prefill) vs `core-fp8` | detected (1.224x, 95% CI [1.184, 1.269]) | detected (1.305x, 95% CI [1.229, 1.394]) |
| secondary | `kdaoff-best / fp8c` | `kdaoff-best` (BF16 KDA + W8A8 best-FP8 MLA/FFN) vs `fp8c` | not detected; rules out ratios outside [0.996, 1.056] | detected (1.058x, 95% CI [1.013, 1.111]) |
| contextual_cross_run | `core-fp8 / C-K6x` | Matched cross-version check (`Row128` + `pow2` scales): v5.0.0 `core-fp8` vs v4.0.0 `C-K6x` | exact match: 48/48 byte-identical replies (1.000x) | exact match: 64/64 byte-identical replies (1.000x) |
| contextual_cross_run | `fp8c / C-K6` | Confounded cross-version + attention mode (`fp8-compact` vs `hqa`): v5.0.0 `fp8c` vs v4.0.0 `C-K6` | detected (0.944x, 95% CI [0.907, 0.985]) | detected (0.927x, 95% CI [0.895, 0.963]) |
| contextual_cross_run | `kdaoff-best / F-kda` | Confounded cross-version + scale rule (`best` vs `pow2`; `1.94M` vs `1.41M` pool): v5.0.0 `kdaoff-best` vs v4.0.0 `F-kda` | detected (0.935x, 95% CI [0.904, 0.971]) | detected (0.947x, 95% CI [0.903, 0.989]) |
| contextual_cross_run | `anchor-best / F-pre` | Confounded cross-version + scale rule (`best` vs `pow2` + `4 MiB` cuBLAS workspace; `1.95M` vs `1.22M` pool): v5.0.0 `anchor-best` vs v4.0.0 `F-pre` | detected (0.955x, 95% CI [0.920, 0.993]) | not detected; rules out ratios outside [0.932, 1.026] |
| contextual_cross_run | `anchor-best / V-BF16` | CuteAFD v5.0.0 `anchor-best` vs vLLM v0.9.2 `V-BF16` | detected (1.054x, 95% CI [1.018, 1.090]) | detected (1.049x, 95% CI [1.007, 1.089]) |
| contextual_cross_run | `fp8c / V-K6` | CuteAFD v5.0.0 `fp8c` vs vLLM v0.9.2 `V-K6` | not detected; rules out ratios outside [0.935, 1.033] | not detected; rules out ratios outside [0.916, 1.015] |

### RQ4: Pre-Registered Hidden-Pytest Pass-Rate Contrasts (`S-think-correctness`, `m=6` Primary Family)

> **Reporting Rule (Condition 3 & Same `m`-Rule):** Intervals spanning `0` are reported strictly as *not detected; rules out effects outside `[lo, hi]`* (never as *no effect*). Under the pre-registered `m`-rule (`m = |active primary family|`), primary Bonferroni intervals use `m=6` (`99.167%` confidence; `m=2` Amend-2 pair, `m=4` Amend-1, and `m=5` decomposed bounds are also stored in `CODE_RESULT.json`).

| Tier | Contrast (`A vs B`) | What Changes | Mode | Pass Counts | Discordant (`A-only / B-only`) | Unadjusted 95% Reading | `m=6` Bonferroni (`99.17%`) Reading |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| primary | `row128-best-partials vs row128-best` | PRIMARY (Amend 2 sharding step): `row128-best-partials` vs `row128-best` (`output-shard -> partials` under `Row128` at matched `best` scales & `[Mla, Ffn]` prefill) | ITT-64 | `47` vs `49` / `64` | `9 / 11` | not detected; rules out effects outside [-0.125, +0.062] | not detected; rules out effects outside [-0.156, +0.094] |
| primary | `kdaoff-best vs row128-best-partials` | PRIMARY (Amend 2 pure `Row128` format step): `kdaoff-best` vs `row128-best-partials` (`Row128 -> BF16` KDA format alone at matched `partials` split, `best` scales & `[Mla, Ffn]` prefill) | ITT-64 | `53` vs `47` / `64` | `13 / 7` | not detected; rules out effects outside [-0.016, +0.203] | not detected; rules out effects outside [-0.047, +0.234] |
| primary | `kdaoff-best vs row128-best` | PRIMARY (Amend 1 combined KDA setting): `kdaoff-best` vs `row128-best` (`Row128->BF16` KDA format + `output-shard->partials` at matched `best` scales & `[Mla, Ffn]` prefill) | ITT-64 | `53` vs `49` / `64` | `11 / 7` | not detected; rules out effects outside [-0.031, +0.156] | not detected; rules out effects outside [-0.078, +0.203] |
| primary | `anchor-best vs core-fp8` | PRIMARY: `anchor-best` vs `core-fp8` (gate-selected non-Row128 BF16core arm vs default core-fp8) | ITT-64 | `53` vs `49` / `64` | `8 / 4` | not detected; rules out effects outside [-0.016, +0.141] | not detected; rules out effects outside [-0.047, +0.172] |
| primary | `fp8c vs core-fp8` | PRIMARY: `fp8c` vs `core-fp8` (native K6 KDA + fp8-compact vs default core-fp8) | ITT-64 | `53` vs `49` / `64` | `11 / 7` | not detected; rules out effects outside [-0.078, +0.219] | not detected; rules out effects outside [-0.125, +0.266] |
| primary | `anchor-best vs fp8c` | PRIMARY: `anchor-best` vs `fp8c` (gate-selected non-Row128 BF16core arm vs fp8c) | ITT-64 | `53` vs `53` / `64` | `7 / 7` | not detected; rules out effects outside [-0.141, +0.141] | not detected; rules out effects outside [-0.188, +0.203] |
| primary | `row128-best-partials vs row128-best` | PRIMARY (Amend 2 sharding step): `row128-best-partials` vs `row128-best` (`output-shard -> partials` under `Row128` at matched `best` scales & `[Mla, Ffn]` prefill) | Finished | `47` vs `49` / `64` | `9 / 11` | not detected; rules out effects outside [-0.125, +0.062] | not detected; rules out effects outside [-0.156, +0.094] |
| primary | `kdaoff-best vs row128-best-partials` | PRIMARY (Amend 2 pure `Row128` format step): `kdaoff-best` vs `row128-best-partials` (`Row128 -> BF16` KDA format alone at matched `partials` split, `best` scales & `[Mla, Ffn]` prefill) | Finished | `53` vs `47` / `64` | `13 / 7` | not detected; rules out effects outside [-0.016, +0.203] | not detected; rules out effects outside [-0.047, +0.234] |
| primary | `kdaoff-best vs row128-best` | PRIMARY (Amend 1 combined KDA setting): `kdaoff-best` vs `row128-best` (`Row128->BF16` KDA format + `output-shard->partials` at matched `best` scales & `[Mla, Ffn]` prefill) | Finished | `53` vs `49` / `64` | `11 / 7` | not detected; rules out effects outside [-0.031, +0.156] | not detected; rules out effects outside [-0.078, +0.203] |
| primary | `anchor-best vs core-fp8` | PRIMARY: `anchor-best` vs `core-fp8` (gate-selected non-Row128 BF16core arm vs default core-fp8) | Finished | `53` vs `49` / `63` | `8 / 4` | not detected; rules out effects outside [-0.016, +0.141] | not detected; rules out effects outside [-0.048, +0.172] |
| primary | `fp8c vs core-fp8` | PRIMARY: `fp8c` vs `core-fp8` (native K6 KDA + fp8-compact vs default core-fp8) | Finished | `53` vs `49` / `64` | `11 / 7` | not detected; rules out effects outside [-0.078, +0.219] | not detected; rules out effects outside [-0.125, +0.266] |
| primary | `anchor-best vs fp8c` | PRIMARY: `anchor-best` vs `fp8c` (gate-selected non-Row128 BF16core arm vs fp8c) | Finished | `53` vs `52` / `63` | `7 / 6` | not detected; rules out effects outside [-0.113, +0.143] | not detected; rules out effects outside [-0.148, +0.203] |
| secondary | `row128-best vs core-fp8` | Step 1 (scale rule): `row128-best` vs `core-fp8` (`best` vs `pow2` under Row128) | ITT-64 | `49` vs `49` / `64` | `7 / 7` | not detected; rules out effects outside [-0.109, +0.109] | not detected; rules out effects outside [-0.141, +0.156] |
| secondary | `anchor-best vs kdaoff-best` | Step 3 (FP8 prefill step): `anchor-best` vs `kdaoff-best` (`W8A8 -> W8A16` prefill) | ITT-64 | `53` vs `53` / `64` | `7 / 7` | not detected; rules out effects outside [-0.141, +0.141] | not detected; rules out effects outside [-0.203, +0.188] |
| secondary | `row128-best-partials vs core-fp8` | Combined `best` scales + `partials` split (keeping `Row128`) vs `core-fp8` | ITT-64 | `47` vs `49` / `64` | `10 / 12` | not detected; rules out effects outside [-0.109, +0.047] | not detected; rules out effects outside [-0.141, +0.078] |
| secondary | `kdaoff-best vs core-fp8` | Combined `best` scales + KDA setting (`Row128->BF16` format + `output-shard->partials`) vs `core-fp8` | ITT-64 | `53` vs `49` / `64` | `12 / 8` | not detected; rules out effects outside [-0.062, +0.188] | not detected; rules out effects outside [-0.094, +0.234] |
| secondary | `kdaoff-best vs fp8c` | `kdaoff-best` vs `fp8c` | ITT-64 | `53` vs `53` / `64` | `7 / 7` | not detected; rules out effects outside [-0.141, +0.141] | not detected; rules out effects outside [-0.188, +0.203] |
| secondary | `anchor-best vs V-BF16` | cross-engine reference: `anchor-best` vs vLLM `V-BF16` | ITT-64 | `53` vs `58` / `64` | `4 / 9` | not detected; rules out effects outside [-0.203, +0.031] | not detected; rules out effects outside [-0.250, +0.062] |
| secondary | `fp8c vs V-K6` | cross-engine reference: `fp8c` vs vLLM `V-K6` | ITT-64 | `53` vs `53` / `64` | `8 / 8` | not detected; rules out effects outside [-0.125, +0.156] | not detected; rules out effects outside [-0.172, +0.219] |
| secondary | `core-fp8 vs C-K6x` | matched cross-version check (`Row128` + `pow2`): v5 `core-fp8` vs v4 `C-K6x` | ITT-64 | `49` vs `49` / `64` | `0 / 0` | exact match: 64/64 byte-identical replies (0.000) | exact match: 64/64 byte-identical replies (0.000) |
| secondary | `fp8c vs C-K6` | confounded cross-version + attention mode (`fp8-compact` vs `hqa`): v5 `fp8c` vs v4 `C-K6` | ITT-64 | `53` vs `50` / `64` | `9 / 6` | not detected; rules out effects outside [-0.047, +0.141] | not detected; rules out effects outside [-0.078, +0.188] |
| secondary | `kdaoff-best vs F-kda` | confounded cross-version + scale rule (`best` vs `pow2`): v5 `kdaoff-best` vs v4 `F-kda` | ITT-64 | `53` vs `55` / `64` | `8 / 10` | not detected; rules out effects outside [-0.125, +0.062] | not detected; rules out effects outside [-0.172, +0.094] |
| secondary | `anchor-best vs F-pre` | confounded cross-version + scale rule (`best` vs `pow2` + cuBLAS workspace): v5 `anchor-best` vs v4 `F-pre` | ITT-64 | `53` vs `59` / `64` | `3 / 9` | not detected; rules out effects outside [-0.234, +0.031] | not detected; rules out effects outside [-0.297, +0.062] |
| secondary | `row128-best vs core-fp8` | Step 1 (scale rule): `row128-best` vs `core-fp8` (`best` vs `pow2` under Row128) | Finished | `49` vs `49` / `64` | `7 / 7` | not detected; rules out effects outside [-0.109, +0.109] | not detected; rules out effects outside [-0.141, +0.156] |
| secondary | `anchor-best vs kdaoff-best` | Step 3 (FP8 prefill step): `anchor-best` vs `kdaoff-best` (`W8A8 -> W8A16` prefill) | Finished | `53` vs `52` / `63` | `7 / 6` | not detected; rules out effects outside [-0.127, +0.156] | not detected; rules out effects outside [-0.190, +0.203] |
| secondary | `row128-best-partials vs core-fp8` | Combined `best` scales + `partials` split (keeping `Row128`) vs `core-fp8` | Finished | `47` vs `49` / `64` | `10 / 12` | not detected; rules out effects outside [-0.109, +0.047] | not detected; rules out effects outside [-0.141, +0.078] |
| secondary | `kdaoff-best vs core-fp8` | Combined `best` scales + KDA setting (`Row128->BF16` format + `output-shard->partials`) vs `core-fp8` | Finished | `53` vs `49` / `64` | `12 / 8` | not detected; rules out effects outside [-0.062, +0.188] | not detected; rules out effects outside [-0.094, +0.234] |
| secondary | `kdaoff-best vs fp8c` | `kdaoff-best` vs `fp8c` | Finished | `53` vs `53` / `64` | `7 / 7` | not detected; rules out effects outside [-0.141, +0.141] | not detected; rules out effects outside [-0.188, +0.203] |
| secondary | `anchor-best vs V-BF16` | cross-engine reference: `anchor-best` vs vLLM `V-BF16` | Finished | `53` vs `57` / `62` | `4 / 8` | not detected; rules out effects outside [-0.190, +0.033] | not detected; rules out effects outside [-0.242, +0.065] |
| secondary | `fp8c vs V-K6` | cross-engine reference: `fp8c` vs vLLM `V-K6` | Finished | `53` vs `53` / `64` | `8 / 8` | not detected; rules out effects outside [-0.125, +0.156] | not detected; rules out effects outside [-0.172, +0.219] |
| secondary | `core-fp8 vs C-K6x` | matched cross-version check (`Row128` + `pow2`): v5 `core-fp8` vs v4 `C-K6x` | Finished | `49` vs `49` / `64` | `0 / 0` | exact match: 64/64 byte-identical replies (0.000) | exact match: 64/64 byte-identical replies (0.000) |
| secondary | `fp8c vs C-K6` | confounded cross-version + attention mode (`fp8-compact` vs `hqa`): v5 `fp8c` vs v4 `C-K6` | Finished | `53` vs `50` / `64` | `9 / 6` | not detected; rules out effects outside [-0.047, +0.141] | not detected; rules out effects outside [-0.078, +0.188] |
| secondary | `kdaoff-best vs F-kda` | confounded cross-version + scale rule (`best` vs `pow2`): v5 `kdaoff-best` vs v4 `F-kda` | Finished | `53` vs `55` / `64` | `8 / 10` | not detected; rules out effects outside [-0.125, +0.062] | not detected; rules out effects outside [-0.172, +0.094] |
| secondary | `anchor-best vs F-pre` | confounded cross-version + scale rule (`best` vs `pow2` + cuBLAS workspace): v5 `anchor-best` vs v4 `F-pre` | Finished | `52` vs `58` / `62` | `2 / 8` | not detected; rules out effects outside [-0.226, +0.000] | not detected; rules out effects outside [-0.274, +0.032] |

## 4. Verified Pre-Request Launch Gate Receipts (`check_launch_v5.py`)

| Launch Tag | Arm | Form | Pass | `kda_fp8` | `output_shard` | `fp8_scales` | `head` | `fp8_prefill` | `pool_tokens` | Total VRAM (MiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `anchor-best-score-145920` | `anchor-best` | `score` | True | `Off` | `False` | `best` | `BF16` | `[None]` | `1318400` | `189547` |
| `anchor-best-serve-151655` | `anchor-best` | `serve` | True | `Off` | `False` | `best` | `BF16` | `[None]` | `1946112` | `191347` |
| `anchor-best-serve-193627` | `anchor-best` | `serve` | True | `Off` | `False` | `best` | `BF16` | `[None]` | `1969664` | `191419` |
| `bf16kda-best-score-144632` | `bf16kda-best` | `score` | True | `Off` | `False` | `best` | `FP8` | `[None]` | `1540608` | `190217` |
| `bf16kda-best-serve-184611` | `bf16kda-best` | `serve` | True | `Off` | `False` | `best` | `FP8` | `[None]` | `1961984` | `190725` |
| `core-fp8-serve-151209` | `core-fp8` | `serve` | True | `Row128` | `True` | `pow2` | `FP8` | `[Mla, Ffn]` | `2097152` | `188460` |
| `core-fp8-serve-202818` | `core-fp8` | `serve` | True | `Row128` | `True` | `pow2` | `FP8` | `[Mla, Ffn]` | `2097152` | `188426` |
| `fp8c-serve-095850` | `fp8c` | `serve` | True | `Off` | `False` | `pow2` | `K6` | `[Mla, Ffn]` | `2097152` | `187353` |
| `fp8c-serve-173835` | `fp8c` | `serve` | True | `Off` | `False` | `pow2` | `K6` | `[Mla, Ffn]` | `2097152` | `187307` |
| `kdaoff-best-score-162608` | `kdaoff-best` | `score` | True | `Off` | `False` | `best` | `FP8` | `[Mla, Ffn]` | `1540608` | `190229` |
| `kdaoff-best-serve-043709` | `kdaoff-best` | `serve` | True | `Off` | `False` | `best` | `FP8` | `[Mla, Ffn]` | `1937920` | `190679` |
| `row128-best-partials-score-000021` | `row128-best-partials` | `score` | True | `Row128` | `False` | `best` | `FP8` | `[Mla, Ffn]` | `2097152` | `189113` |
| `row128-best-partials-serve-001910` | `row128-best-partials` | `serve` | True | `Row128` | `False` | `best` | `FP8` | `[Mla, Ffn]` | `2097152` | `187145` |
| `row128-best-score-143311` | `row128-best` | `score` | True | `Row128` | `True` | `best` | `FP8` | `[Mla, Ffn]` | `2057216` | `190225` |
| `row128-best-serve-001433` | `row128-best` | `serve` | True | `Row128` | `True` | `best` | `FP8` | `[Mla, Ffn]` | `2097152` | `188403` |
| `row128-best-serve-003859` | `row128-best` | `serve` | True | `Row128` | `True` | `best` | `FP8` | `[Mla, Ffn]` | `2097152` | `188569` |
| `row128-partials-score-142009` | `row128-partials` | `score` | True | `Row128` | `False` | `pow2` | `FP8` | `[Mla, Ffn]` | `2097152` | `189188` |
| `row128-partials-serve-155953` | `row128-partials` | `serve` | True | `Row128` | `False` | `pow2` | `FP8` | `[Mla, Ffn]` | `2097152` | `187248` |
| `row128-partials-serve-163900` | `row128-partials` | `serve` | True | `Row128` | `False` | `pow2` | `FP8` | `[Mla, Ffn]` | `2097152` | `187223` |

