# Agentic / multi-turn / long-context panel on CuteAFD v8.0.0 (frozen before the first request)

A short panel of agentic, multi-turn and long-context tests (MRCR 8-needle, BFCL v4 multi-turn, LOCA-bench) to compare
quantizations and models on one engine build.
Setup notes with file:line evidence are local and not published; the drivers in code/ carry their own notes.

## Arms (one launch each, sequential, nothing else on the GPUs)
| arm | checkpoint | config (stacks/cuteafd-v8/local) | template kwargs on tool turns |
|---|---|---|---|
| `mul1` | wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1 @1bca67fe, k8-compact | glm53-flash-exl3-k4-mc-mul1-k8-2rtx | {"clear_thinking": false} |
| `exlr8-k4` | kindlingai/glm-5.3-flash-exlr8-k2-k3-k4 @867580ab, manifest k4 (SparkNest store) | glm53-flash-exlr8-k4-2rtx | {"clear_thinking": false} |
| `ernie` | wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC @09ff8d43, k8-compact, HOST_CACHE_BYTES=0 | ernie55-flash-exl3-k4-mc-k8-2rtx-hc0 | {} (no such switch) |
Engine image v8.0.0 sha256:5d79d762…; DFlash2 @bf582e4e (GLM), bundled dSpark (ERNIE). GLM and ERNIE compare as task scores
only; nothing tokenizer-bound is compared across families (MRCR/LOCA lengths are counted in GLM or cl100k tokens: ERNIE's own
token counts for the same items differ and are reported, not equalised).

## Benchmarks, per arm, in this order
1. **MRCR 8-needle** (openai/mrcr @f4c69fae): 90 frozen items (60 at 64K-128K, 30 at 128K-256K GLM tokens; panel/items/mrcr.json),
   2 passes, seed 1233+pass, T1.0 top_p 0.95, max_tokens 262,144, no template kwargs (template default thinking), c8.
   Score: reference grader (hash prefix, SequenceMatcher ratio) on `content` only. Unit: item; arms pair by (item, pass).
2. **BFCL v4 multi-turn** (gorilla @6ea57973): multi_turn_long_context 200 + multi_turn_miss_param 100 (stratified every-other,
   panel/bfcl/test_case_ids_to_generate.json), 1 pass, OpenAI function-calling handler, T 0.001 (upstream), max_tokens 32,768
   per request, distinct recorded seed per request, earlier reasoning kept in history (upstream behaviour). Score: upstream
   `bfcl evaluate` (state + required-call checks). Unit: entry.
3. **LOCA-bench** (hkust-nlp @8b6fac49): 15 tasks x env seeds 42/123/456 at 32K, then the same at 128K
   (panel/loca/configs/final_{32k,128k}_3seed.json), react strategy, T1.0 top_p 1.0 (upstream), max_tokens 32,768,
   --max-context-size 128000 (upstream, cl100k), --max-retries 3, per-attempt recorded seeds, 3600 s request timeout. Score:
   each task's eval.json (0/1). Unit: (task, env seed).

## Reading rules (stated before the first request)
- Paired bootstrap, 10,000 resamples, seed 20261204, unit as above; report every pair (mul1-exlr8, ernie-mul1, ernie-exlr8)
  with intervals; "not detected" is not "no difference". Power is coarse (~10 points for pass/fail at these sizes).
- Behaviour beside every score: finish classes (normal stop, reply cap, engine loop abort from the server log), reasoning
  closed or not, empty answers, tool-call parse/validation failures (own class), LOCA retries and context trims, BFCL
  turns that exceed the step limit, reply and reasoning tokens. MRCR: score `content`; a reply with no closed reasoning is its
  own non-completion class.
- Prefix-cache use (cached prompt tokens per request) is recorded per arm. Upstream lists EXLR8 prefix-continuation
  exactness as unqualified: any arm difference in cache use is reported as an observation.
- Speed is recorded but is not the subject of this panel.
