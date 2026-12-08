# CuteAFD v8.0.0: GLM-5.3-Flash K4 bridge, GLM K4-MC-MUL1 vs ERNIE-5.5-Flash K4-MC (2026-12-07)

Three arms on CuteAFD v8.0.0: tool-eval-bench hard on all three, and two passes of SQ (198 graduate-level science
multiple-choice questions) on the GLM K4-MC-MUL1 and ERNIE K4-MC arms, which share the expert quantization and core view.
SQ terms: question and reply text stay local.

## Engine
CuteAFD v8.0.0 (tag 1f907a1a9), image `ghcr.io/tpurtell/cuteafd-coordinator:v8.0.0@sha256:5d79d762…` (index digest).
Stack `<stacks>/cuteafd-v8` (branch local-v8): the /dev/infiniband guard (as v3-v6) and `local/*.config`.
2x RTX PRO 6000, local experts, no Sparks, 127.0.0.1:8001, USAGE=off, MAX_OUTPUT_TOKENS=0, MAX_CONTEXT_TOKENS=524288,
VISION=off. KV records, loop abort, decode graphs and draft policy at v8 family defaults.

## Arms
| arm | checkpoint | core view | drafter | MLA KV | measures |
|---|---|---|---|---|---|
| `k6` | wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-Core-K6 @5d3fffe1 | native K6 (plain checkpoint) | DFlash2 incoai @bf582e4e | fp8 (default) | Block T, tool-eval |
| `mul1` | wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1 @1bca67fe | k8-compact | DFlash2 incoai @bf582e4e | fp8 (default) | Block T, tool-eval, SQ x2 |
| `ernie` | wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC @09ff8d43 | k8-compact | bundled dSpark | i8 (default) | tool-eval, SQ x2 |

`k6` is the version bridge: the same checkpoint ran Block T on v4.0.0 (2026-10-30-cuteafd-v4), v5/v6 (2026-11-20-v6-speed, not in this repository; HQA
view) and tool-eval hard on v4.0.0 (results/2026-11-02-tool-calling: 160/160/160). `mul1` and `ernie` share the K4 MUL1 expert codebook
and the k8-compact core view; they differ in family, MLA KV record (family defaults: GLM fp8, ERNIE i8) and drafter.

**Stated before the first request.** GLM vs ERNIE differ in model family: accuracy and tool scores compare as task results;
nothing tokenizer-bound (Block T cell lengths, NLL) is compared across families, so ERNIE runs no Block T. Per-request decode
rates on the shared SQ prompts are reported for both, descriptive. All arms share one machine and one image; launches are
sequential, one arm at a time.

## Gates per launch (before any measured request)
1. Launcher rc 0 and `/v1/models` within 1,800 s. 2. Smoke: "What is 7 times 6?" reply contains 42.
3. GLM arms: gate R2 (tool conversations with clear_thinking=false render; prompt tokens recorded), as 2026-11-02.
4. `mul1`: tokenizer.json sha256 equals the K4 family tokenizer (19e77364…), else Block T is skipped for it.

## Block T (GLM arms)
The frozen 2026-10-30 driver and grid (`block_t3.py`, `k4common.py`, `GRID.json`) through `drivers/run_block_t_v8.py` (no Block T file is in this repository)
(copy of the v6 wrapper; engine label only): full grid reps 0 and 1, then the drift subset. Reading rule as 2026-11-20.

## tool-eval-bench hard (all arms)
Protocol v1 (`protocols/tool-eval-bench/v1.md` in the local-inference-evals repository): harness `<tool-eval-bench>` @cf54b4bf,
`--hardmode --temperature 0 --max-turns 8 --timeout 900 --parallel 8 --reference-date 2026-09-04`, seeds 1001/1002/1003 on one
launch. GLM arms add `--backend-kwargs '{"chat_template_kwargs":{"clear_thinking":false}}'` exactly as 2026-11-02; ERNIE sends
no template kwargs (no such switch in its template). Scored as points of 176 plus the harness score; per-scenario statuses.

## SQ x2 (`mul1`, `ernie`)
Protocol v1 prompts byte-identical (lm-eval sq_thinking, hash 87e807b3b27c8661, answer order of --seed 1235), via
`drivers/sq_probe.py`: temperature 1.0, top_p 0.95 (nothing else sent; ERNIE's generation_config has the same values),
max_tokens 327,680, request seed 1233 + pass (1234, 1235), concurrency 8. Thinking on: GLM sends
`{"enable_thinking": true}` as the v6 SQ run; ERNIE uses its template default (thinking, high effort).
Scores: audited stated final answer (`correct_stated`, protocol v1 secondary; every disagreement with flexible-extract read
by hand) and flexible-extract beside it. Question as the unit; paired bootstrap 10,000, seed 20261204. Failure classes,
reply/reasoning tokens, loop-abort finishes and per-request decode rates are descriptive.

## Order and restore
`k6` now (checkpoint local), then `mul1`, then `ernie`, each starting when its pinned download has finished. The machine's usual serving setup was
stopped first. Nothing is restored at exit.
