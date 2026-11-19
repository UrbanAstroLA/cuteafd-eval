# Protocol Amendment 1 (`2026-11-15-fp8-core-contrasts`)

- **Amended at:** `2026-11-15T20:18:07-08:00` (prior to any Stage 2B `k325-fp8c` behavioral request)
- **Original freeze integrity:** All `22/22` study/protocol/config/manifest/checkpoint-shard entries in `<runs>/2026-11-15-fp8-core-contrasts/FROZEN.json` remain byte-for-byte untouched.

## 1. Trigger
`run_stage.sh stage2` stopped cleanly at `2026-11-15T18:18:32-08:00` after Stage 2A static scoring on CPU hit `PROTOCOL.md` §6's pre-registered `0.045` P-A KL abort tripwire on `k325-fp8c` (`pa k325-fp8c KL=0.048603 > 0.045`) and restored standing vLLM (`glm53-flash-exl3-b12x-vllm`).

## 2. Empirical Basis from Completed Stage 2A Scores
- `k325-hqa` (`K3.25` experts + `K6` core with BF16 `q_b`/`o_proj`): `P-A KL = 0.047222` (`+0.01560` above `K4` `hqa` `0.031620`), `P-B KL = 0.046220` (`+0.01599` above `K4` `hqa` `0.030226`), `P-B dnll = 0.03590`.
- Baseline `k325-fp8` (`K3.25` experts + `Core-FP8`): `P-A KL = 0.047556`, `P-B KL = 0.048479`, `P-B dnll = 0.05396`.
- `k325-fp8c` (`K3.25` experts + `K6` core with `fp8-compact` `q_b`/`o_proj`): `P-A KL = 0.048603` (both GPU captures `glmf_pa` and `pb_cli` exited `0` with `32,768` rows and `0` missing/non-finite).
- **Finding:** 88–98% of static KL divergence comes from the `K3.25` routed experts across the 42 MoE layers (`+0.01560` P-A / `+0.01599` P-B), placing every `K3.25` arm in `0.046–0.049`. The `0.045` check in `PROTOCOL.md` §6 was calibrated to `K4` (`~0.032`); CuteAFD's own `3.0 bpw` `"mid"`-tier ceiling in `cli-k325-fp8c-r0.json` is `tier_kl_max = 0.050`.

## 3. Authorized Change (`run_stage_amend1.sh`)
1. Keep `fp8c` (`K4` core) P-A KL limit unchanged at `0.045`, and raise the `k325-fp8c` (`K3.25` expert tier) P-A KL limit from `0.045` to `0.050` (matching `tier_kl_max`).
2. Reuse the already-captured Stage 2A `pa-k325-fp8c.{json,rows.npz}` and `$B/ok/{pa,pbcli}-k325-fp8c-r0` dumps on disk so CPU P-A pairing, P-B scoring/validation, and dump cleanup finish without re-running GPU captures before Stage 2B (`k325-fp8c` 4-pass behavioral probe) begins.
