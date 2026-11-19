# Pre-Registered Quantization Contrasts Protocol (`2026-11-15-fp8-core-contrasts`)

## 1. Purpose and Segregation Rules
- **Study ID:** `2026-11-15-fp8-core-contrasts`
- **Run root:** `<runs>/2026-11-15-fp8-core-contrasts`
- **Read-only baseline source:** `<runs>/2026-11-10-context-probe`
- **Derived checkpoint:** `<hf-hub>/models--derived--GLM-5.3-Flash-EXL3-K3.25-Core-K6-HQA`
- **Segregation invariants:**
  1. No writes, edits, or deletions under `<runs>/2026-11-10-context-probe/`, earlier `<runs>/2026-*`, `<contrib>/cuteafd-eval/`, `<stacks>/*`, or existing `<hf-hub>/models--*`.
  2. No pre-existing host file is modified; the transient benchmark API key is created with umask 077 and shredded on exit.
  3. The machine's usual serving setup must be restored and verified healthy on completion or any non-zero abort.

## 2. Environment & Pairing Controls
- **Hardware:** the test machine, `2x RTX PRO 6000` (`RTX_GPUS=2`, `COORDINATOR_GPUS=0,1`, `EXPERT_BACKEND=local`, `SPARK_COUNT=0`).
- **Engine:** CuteAFD `v5.0.0` (`ghcr.io/tpurtell/cuteafd-coordinator:v5.0.0@sha256:6194637e531906b3b037d1fb6b55d2d566604c26fbb05fe26045fa4c744e3d83`), `SPECULATOR=dflash2` (`incoai/GLM-5.3-Flash-DFlash2` @ `bf582e4eacc1810f76656d1811693ff6c6737d2a`), `MAX_CONTEXT_TOKENS=262144`, `POOL_TOKENS=auto`, `VISION=off`, `AUDIO=off`.
- **Behavioral item set & seeds:** Identical frozen 240 measured items in `<runs>/2026-11-10-context-probe/items` (`join`, `ledger`, `trace` across `4k`, `16k`, `64k`, `128k`) using identical `SALT`, `SEED_BASE`, `TEMPERATURE`, `TOP_P`, `TOP_K`, `TEMPLATE_KWARGS`, and `single` 4-pass (`rep 0..3`, `max-tokens=32768`, `concurrency=8`) schedule (`960` requests/arm).
- **Read-only baseline arms imported for pairing:** `hqa`, `compact`, `anchor`, `exlr8-k4`, `k325-fp8`.

## 3. Research Questions
1. **RQ1 (`anchor-amax` vs `anchor`):** Did `FP8_SCALES=po2` (vs `amax`) cause `anchor`'s `-0.0026` P-B KL gap relative to `hqa`, or is that gap independent of `FP8_SCALES` on the legacy BF16-core path?
2. **RQ2 (`core-fp8` and `fp8c` on `K4` + `K6`):** What are the static KL (`P-A` full-vocab and `P-B` CLI), P-B repeat floor (`r0` vs `r1`), VRAM/KV pool capacity, decode/prefill throughput, and 4-pass behavioral effects of runtime FP8 core kernels (`core-fp8`: `kda_fp8=row128`, `fp8_head`, `fp8_prefill`) and load-time E4M3 compact attention (`fp8c`: `ATTENTION_MODE=fp8-compact`)?
3. **RQ3 (`K3.25-Core-K6-HQA` surgical graft):** Does grafting `K6-HQA` core + the mechanically gated attention mode onto `K3.25` routed experts close `k325-fp8`'s static KL and `128k` behavioral gap relative to `K4` (`hqa`, `fp8c`) and `exlr8-k4` while preserving expert VRAM savings?

## 4. Study Arms & Overrides
| Arm | Config | Launcher `--set` Overrides | Stage |
| :--- | :--- | :--- | :--- |
| `anchor-amax` | `glm53-flash-exl3-k4-core-k6-bf16core-2rtx` | `--set GLM5_FLASH_KDA_FP8=off --set GLM5_FLASH_FP8_HEAD=off --set GLM5_FLASH_FP8_PREFILL=off --set FP8_SCALES=amax` | Stage 1A (`r0` P-A + P-B) |
| `fp8c` | `glm53-flash-exl3-k4-core-k6-hqa-2rtx` | `--set ATTENTION_MODE=fp8-compact` | Stage 1A (`r0` P-A + P-B, `r1` P-B) + Stage 1B (4 passes) |
| `core-fp8` | `glm53-flash-exl3-k4-core-k6-bf16core-2rtx` | *(none; runtime FP8 core defaults)* | Stage 1A (`r0` P-A + P-B, `r1` P-B) + Stage 1B (4 passes) |
| `k325-hqa` | `configs/glm53-flash-exl3-k3.25-core-k6-hqa-2rtx` | *(none; `hqa` attention default)* | Stage 2A (`r0` P-A + P-B) + Stage 2B if gated |
| `k325-fp8c` | `configs/glm53-flash-exl3-k3.25-core-k6-hqa-2rtx` | `--set ATTENTION_MODE=fp8-compact` | Stage 2A (`r0` P-A + P-B) + Stage 2B if gated |

*(Capacity-only CPU `--dry-run --total-capacity` also checks `k325-compact` = `--set ATTENTION_MODE=compact`.)*

## 5. Pre-Registered Stage 1 -> Stage 2 Mechanical Gate
Evaluated by `analysis/gate_stage2.py` on `4` passes (`p1234`, `960` requests/arm, paired item bootstrap `BOOT=10000`, `random.Random(5)`):

Select **`k325-fp8c`** if and only if **all three** hold for `fp8c` relative to baseline `hqa`:
1. Pooled accuracy difference point estimate: `diff("hqa", "fp8c", ALLP, None)[0] >= -0.005`
2. 95% paired bootstrap lower bound: `diff("hqa", "fp8c", ALLP, None)[1] >= -0.010`
3. Unfinished count at `128k`: `unfinished("fp8c", ALLP, "128k") <= unfinished("hqa", ALLP, "128k") + 4`

Otherwise select **`k325-hqa`**.

## 6. Operational & Safety Controls
- **Immediate validation & dump cleanup:** After each `bf16ref` arm stops, score P-A (`score_pa.py`) and P-B (`score_pb.py`), validate P-B records (`validate_pb.py --mode same-dump`), run pairwise KL diffs, verify `"pass": true` and `"errors": []`, and delete raw full-vocab safetensor dumps before launching the next arm.
- **Abortion thresholds:** Abort and hand back for review if `run.sh --dry-run` fails, an engine launch fails to become ready or drops `> 2` requests in a pass, P-B validation fails, or `fp8c`/`k325-fp8c` static P-A KL exceeds `0.045`.
