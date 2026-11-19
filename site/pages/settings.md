# Settings: what each CuteAFD setting buys and costs

:::answer
**ATTENTION_MODE=hqa** (v5.0.0) holds less memory than the BF16-core checkpoint with no task cost detected (*supported*);
**compact** saves more and scores below hqa at 127K (*indicated*); **fp8-compact** holds less than hqa, was not
detected to differ from it on the tasks and scores above compact at 127K, with a slower first token at 128K than
core-fp8 (*supported*); its conversion uses a fixed amax scale rule, possibly unintended for the KDA output projections; changing it to pow2 or best in a local build was not detected to change its distance from BF16, and accuracy was not tested. **W8A16 prefill** narrows CuteAFD's long-code
distance gap on K3.25 for about 4% first-token time (*supported*); on K4 no setting closes it. **BF16 KDA and head**
shrink the KV pool, and BF16 KDA did not fit a K4 serving launch on v3.0.1 (*supported*); BF16 KDA lengthens code thinking
([thinking](thinking.html#code)).
:::

| Setting | What it changes | Judgement |
|---|---|---|
| `ATTENTION_MODE` (v5) | which copies of two attention projection groups run: BF16 (hqa), K6 (compact), or BF16 converted to E4M3 at load (fp8-compact) | [S-set-attention](#s-S-set-attention), [S-set-compact](#s-S-set-compact), [S-set-fp8-compact](#s-S-set-fp8-compact) |
| `GLM5_FLASH_FP8_PREFILL=off` | W8A16 instead of FP8 prefill GEMMs | [S-fp8-settings](precision.html#s-S-fp8-settings), [S-set-costs](#s-S-set-costs) |
| `GLM5_FLASH_KDA_FP8=off` | BF16 KDA projections; on two GPUs also KDA output sharding | [S-think-code-kda](thinking.html#s-S-think-code-kda), [S-set-costs](#s-S-set-costs) |
| `GLM5_FLASH_FP8_HEAD=off` | BF16 output head | [S-fp8-settings](precision.html#s-S-fp8-settings), [S-set-costs](#s-S-set-costs) |
| `FP8_SCALES` (amax, pow2, best) | how FP8 block scales are chosen; GLM-5.3-Flash's default is pow2; not applied to the q_b / o_proj conversion under fp8-compact, which uses amax | [S-fp8-settings](precision.html#s-S-fp8-settings), [S-set-costs](#s-S-set-costs) |
| `GLM5_FLASH_KDA_SPLIT=partials` (v5) | KDA output computed as half-K partials added across the GPUs, instead of output sharding | [S-fp8-settings](precision.html#s-S-fp8-settings), [S-set-costs](#s-S-set-costs) |
| `MAX_CONTEXT_TOKENS` | the planner's context floor; needed to start K4 on two GPUs at v3.0.1 | [S-run-capacity](running.html#s-S-run-capacity) |

## Attention mode (v5.0.0) {#attention-mode}

{{synthesis S-set-attention}}

{{synthesis S-set-compact}}

{{synthesis S-set-fp8-compact}}

## What the FP8 settings cost {#costs}

{{synthesis S-set-costs}}

## Not measured {#limits}

- What these settings do on the decode path's precision: only prefill was scored.
- Settings on engine versions other than those named in each judgement.

## Changes {#changes}

- **2026-11-19** fp8-compact's fixed amax scale rule, with its conversion error and a local-build test of the other rules, added to its judgement ([source check](studies.html#2026-11-19-fp8-compact-scale-rule), [validation](studies.html#2026-11-19-fp8c-scale-rule-validation)). Corrected: the anchor runs its MLA and FFN weights as FP8 copies ([corrections](audit.html#c45)).
- **2026-11-19** Added fp8-compact (its own judgement), the partials split and the pow2 and best scale rules,
  from [results/2026-11-15-fp8-core-contrasts](studies.html#2026-11-15-fp8-core-contrasts) and
  [results/2026-11-16-row128-code-speed](studies.html#2026-11-16-row128-code-speed); the cost judgement now covers v5.0.0.
- **2026-11-13** Rebuilt on findings: one row per setting, each linked to the judgement that covers it. Corrected:
  the BF16 head's effect was given as "no change"; it is a resolved, very small change ([corrections](audit.html#c07)).
