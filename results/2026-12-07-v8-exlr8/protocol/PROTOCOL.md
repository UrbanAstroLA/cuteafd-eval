# EXLR8 K4 on CuteAFD v8.0.0 (2026-12-08)

Tool use (stage 1) and two passes of SQ (stage 3) on the EXLR8 K4 checkpoint, each on its own launch after the 2026-12-07
v8 study, with that study's commands. Stage 2, the agentic and long-context panel, is a separate run (results/2026-12-08-v8-panel).

## Arm
`exlr8-k4`: kindlingai/glm-5.3-flash-exlr8-k2-k3-k4 @867580ab (manifest k4; the revision upstream's tests pin and the v5
publication used; a later v0.2 weights revision exists, not used), DFlash2 incoai @bf582e4e, CuteAFD v8.0.0 image
sha256:5d79d762…, config <stacks>/cuteafd-v8/local/glm53-flash-exlr8-k4-2rtx.config, loaded from the one-host SparkNest
store (CUTEAFD_NAMESPACE_ROOT=<stacks>/sparknest/mnt). 2x RTX PRO 6000, local experts, 127.0.0.1:8001.
Smoke 2026-12-07: run.sh rc 0 at 154 s, "7 times 6" -> 42 (local log, not published; its API-ready line is in logs/start-ready.txt).

## Stage 1: tool-eval-bench hard (protocol v1), identical to the 2026-12-07 v8 arms
Harness @cf54b4bf, `--hardmode --temperature 0 --max-turns 8 --timeout 900 --parallel 8 --reference-date 2026-09-04`,
seeds 1001/1002/1003 on one launch, `--backend-kwargs '{"chat_template_kwargs":{"clear_thinking":false}}'` (GLM).
Compared with k6 161, mul1 157 (same engine) as task scores. EXLR8 is a whole-checkpoint difference
(expert trellis K4 + E4M3 rounding, K4 attention-output/q_b/dense MLP, MXFP8 attention inputs, FP8 embedding/head).

## Stage 1 result (2026-12-07 18:49-18:58)
tool-eval hard: 158/176 (harness 90) on all three seeds; safety gate fails TC-43 (empty web_search query), as every GLM arm.
Same engine: k6 161, mul1 157.
CuteAFD stopped at exit; :8001 down.


## Stage 3: SQ x2 on exlr8-k4 (queued after the panel)
Protocol v1 exactly as the v8 study's mul1 arm (byte-identical driver, the v8 study's code/drivers/sq_probe.py; T1.0 top_p 0.95; max_tokens
327,680; seeds 1234/1235; c8; enable_thinking true). Own launch after the panel chain (code/sq-launch.sh; its step lines are in logs/sq-launch.log).
Scored by stated final answer (audited adjudicator + hand reads of every disagreement) beside flexible-extract; paired with
mul1 by question (bootstrap 10,000, seed 20261204). Endings reported as own stop / reply cap / engine loop abort (server log).
