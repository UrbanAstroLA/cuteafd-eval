# CuteAFD v8.0.0: agentic and long-context panel on GLM K4-MC-MUL1 and EXLR8 K4 (2026-12-07 to 2026-12-08)

Measured on CuteAFD v8.0.0 (tag commit `1f907a1a9`, coordinator image
`sha256:5d79d76218a09b9d6df4534c369e43543a68905e1e0e1ffcc2151bdcec2b5b12`), two RTX PRO 6000 Max-Q, GPU only, experts
local; one launch per arm, one at a time. The same two checkpoints' tool use and science questions are in
[`results/2026-12-07-v8-study`](../2026-12-07-v8-study/) (MUL1) and [`results/2026-12-07-v8-exlr8`](../2026-12-07-v8-exlr8/) (EXLR8).

Arms:
- `mul1`: GLM-5.3-Flash K4-MC-MUL1 @ `1bca67fe`, `CORE_VIEW=k8-compact` (the 8-bit core of a multi-core checkpoint).
- `exlr8-k4`: kindlingai's EXLR8 K4 of GLM-5.3-Flash @ `867580ab`, manifest `k4` (a different 4-bit quantization method;
  whole-checkpoint difference), loaded through a one-host SparkNest store.
- Both: drafter DFlash2 @ `bf582e4e`; thinking on (template default); earlier reasoning kept in the history on tool turns
  (`clear_thinking: false`).
- The frozen protocol names a third arm, ERNIE-5.5-Flash-Preview K4-MC, and three pairs. That arm did not complete, and it
  is not part of this record; only the MUL1 and EXLR8 pair is reported.

Tests (protocol/PROTOCOL.md, frozen before the first request):
- **MRCR 8-needle** (openai/mrcr @ `f4c69fae`): 90 items, 60 at 64K-128K and 30 at 128K-256K GLM tokens, 2 passes
  (seeds 1234/1235), temperature 1.0, top_p 0.95, reply cap 262,144. Score: the reference grader (hash prefix, then
  SequenceMatcher ratio) on the reply's content. Finds the 8 near-identical requests' answer that was asked for.
- **BFCL v4 multi-turn** (gorilla @ `6ea57973`): all 200 `multi_turn_long_context` entries and 100 of 200
  `multi_turn_miss_param` (every other entry after a stratified sort), 1 pass, temperature 0.001 (upstream), 32,768-token
  reply cap per request, a recorded seed per request. Score: upstream `bfcl evaluate` (end state and required calls).
- **LOCA-bench** (hkust-nlp @ `8b6fac49`): 15 tasks x environment seeds 42/123/456, with 32K and with 128K tokens of
  environment data. Upstream defaults: react loop, temperature 1.0, top_p 1.0, 32,768-token reply cap, a 128,000-token
  conversation window (cl100k) of which the oldest turns are dropped when full, at most 500 tool uses per task. Score: each
  task's own checker against ground truth (0/1).

Files:
- `SUMMARY.json`: every number the findings cite (from `code/summarize_panel.py`, which reads the frozen MRCR scorer and
  the per-item results; its outputs are written to the local `analysis/panel/`).
- `analysis/mrcr-rows.csv` (one row per arm, pass and item: score, ending, reply tokens, cached tokens),
  `analysis/bfcl-rows.csv` (per arm and entry: pass, failure class, requests), `analysis/loca-rows.csv` (per arm, size, task
  and environment seed: pass, steps, requests, HTTP outcomes, tool calls, trims, largest prompt), and
  `analysis/loop-abort-lines.txt` (the engine's loop-abort lines, token ids dropped). No prompts, replies or transcripts.
- `protocol/`: the frozen protocol and its hash list (hashes of local files, including the unpublished prompt file).
- `code/`: the chain, the MRCR driver and scorer, the BFCL and LOCA drivers (upstream unmodified; seeds, reply caps and
  template switches added in-process), the per-item exporter and the summary script. `configs/`: the two launch configs.
- `inputs/`: the BFCL entry list, the two LOCA task lists, and the MRCR item list (dataset row, bin, token counts, the
  sha256 of each prompt) without answers.
- `logs/chain.log`: the chain's step lines up to the third arm's launch.

Reading notes:
- Pairs are EXLR8 minus MUL1, paired bootstrap, 10,000 resamples, seed 20261204 (the MRCR scorer's own bootstrap), unit:
  MRCR item (mean of its two passes), BFCL entry, LOCA task and environment seed. At these sizes the resolution on pass/fail
  rates is about 10 points, and seven comparisons are reported; an interval that excludes 0 is a lead, not a settled
  difference.
- MRCR pairing: the protocol text says arms pair by (item, pass); the frozen scorer (`code/score_longctx.py`, hashed in
  `protocol/FROZEN.sha256` before the first request) averages each item's two passes and then pairs by item. The published
  numbers are the scorer's. Paired by (item, pass) instead, the estimate is the same and the interval is slightly wider
  (about [-0.07, +0.07]).
- `logs/chain.log` opens with a failed hash check ("frozen inputs changed", exit 2) 32 s before the verified start: the
  chain checked relative paths from the wrong directory. The chain script was fixed (it changes directory first) and the hash
  list re-written at 19:49, before any request; no other input changed.
- MRCR endings: `stop`, `reply_cap` (262,144 tokens), `loop_abort` (the engine ended the reply as repeating: a loop-abort
  line whose time matches the request's end). The engine reports a loop abort as finish reason `length`; the driver's own
  class (`driver_finish_class`) does not separate the two.
- LOCA's environments are generated from the seed, but several generators also read the clock (dates relative to the run
  time) or draw unseeded identifiers, so the two arms' environments are the same tasks with time-shifted data, not
  byte-identical inputs. The task structure and the checker's ground truth come from the seed.
- LOCA's window: 128,000 cl100k tokens minus the 32,768 reply reserve, of which tool schemas take up to about 19K. At 128K
  the environment holds more than the window, so earlier turns are dropped (`trims`) and the agent must keep notes. Earlier
  reasoning stays in the history and counts toward the window.
- LOCA behaviour columns: `unknown_tool_refusals` = the engine refused a call to a tool not in the request (HTTP 500; LOCA
  retries with a new seed, so a server that returns such calls would behave differently); `tool_budget_exhausted` = the
  task reached LOCA's 500-tool-use limit, after which LOCA runs no tool and sends the turn without results; the engine
  rejects that history (HTTP 400, as the OpenAI API does) and the task ends unscored (0).
- Prefix-cache hits are not in the per-request logs of BFCL and LOCA; `SUMMARY.json` counts the engine's hit lines per test
  from the server log. MRCR's requests report none.
- Speed was recorded but is not part of this record.

Not published: prompts, replies and transcripts (model output; dataset content), the MRCR answers, server logs, the
setup notes.

Public files are sanitised copies: local paths, machine and tool names and housekeeping lines are replaced, and the listed edits are applied, so their sha256 differ from the hashes in `protocol/FROZEN.sha256`; the export keeps a log of every edit and its reason.
