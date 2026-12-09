# CuteAFD v8.0.0: tool use and science questions on three checkpoints (2026-12-07)

Measured on CuteAFD v8.0.0 (tag commit `1f907a1a9`, coordinator image
`sha256:5d79d76218a09b9d6df4534c369e43543a68905e1e0e1ffcc2151bdcec2b5b12`), two RTX PRO 6000 Max-Q, GPU only, experts
local. A fourth arm, EXLR8 K4, ran on later launches: [`results/2026-12-07-v8-exlr8`](../2026-12-07-v8-exlr8/); the
agentic and long-context panel is [`results/2026-12-08-v8-panel`](../2026-12-08-v8-panel/).

Arms (one launch each, one at a time; one engine and machine, settings per arm as listed):
- `k6`: GLM-5.3-Flash K4-Core-K6 @ `5d3fffe1`: 4-bit routed experts, and the core (attention, dense and shared layers,
  head) stored at 6 bits. The checkpoint the CuteAFD v4.0.0 tool-calling run measured. Drafter DFlash2 @ `bf582e4e`;
  MLA KV records fp8 (family default).
- `mul1`: GLM-5.3-Flash K4-MC-MUL1 @ `1bca67fe`: 4-bit routed experts encoded with the MUL1 trellis codebook, in a
  multi-core (MC) checkpoint that stores several complete versions of the core; `CORE_VIEW=k8-compact` loads the 8-bit
  version. Drafter DFlash2 @ `bf582e4e`; MLA KV records fp8.
- `ernie`: ERNIE-5.5-Flash-Preview K4-MC @ `09ff8d43`: the same expert encoding and core view, a different model family.
  Its bundled drafter; MLA KV records i8 (family default); `HOST_CACHE_BYTES=0` (amendment 1).
- Thinking: GLM arms send `enable_thinking: true` on science questions and `clear_thinking: false` on tool use; ERNIE
  sends no template switch (its template thinks by default). GLM and ERNIE compare as task scores only.

Files:
- `SUMMARY.json`: every number the findings cite (from `analysis/summarize_v8.py`).
- `analysis/tool-rows.csv`: one row per arm, repeat and tool-use scenario (status, points); no transcripts.
- `analysis/sq-rows.csv`: one row per science-question request (arm, pass, question index, seed, `ending`, the engine
  request id of a loop abort, the driver's own finish class, reply tokens, correct by the stated answer and by
  flexible-extract); no question or reply text, no answer letters.
- `analysis/loop-abort-lines.txt`: every loop-abort line in the three launches' server logs (token ids dropped).
- `protocol/`: the protocol and amendment 1, each with its hash manifest.
- `code/`: the chain scripts (`chain-a1.sh` = `chain.sh` with the ERNIE config changed), the freeze script, the
  question driver, the stated-answer scorer and the tool-conversation gate; `configs/`: the four launch configs.
- `gate/`: live prompt-token counts of three tool conversations on the GLM arms.
- `logs/`: the chain log, each arm's smoke reply, the error lines of the first failed ERNIE start, and the start log of
  the one diagnostic launch with `HOST_CACHE_BYTES=0`.

Reading notes:
- *SQ* is the science-question set: GPQA Diamond, 198 graduate-level multiple-choice questions, prompts as in the
  earlier runs of this machine. Only question ids and aggregate scores are published, never question or reply text.
  File names, code and copied local files keep the short form `SQ` / `sq` (e.g. `code/drivers/sq_probe.py`).
- Stated answer (`correct_stated`): the option the reply commits to as its final answer, read by an adjudicator whose
  parser is in a local export script (not published). Flexible-extract (`correct_flex`): the last option letter the
  reply contains. Every reply whose two scores disagreed on correctness was read by hand: MUL1 3, ERNIE 38. Of ERNIE's
  38, one hedged between two options and is left incorrect although flexible-extract credited it; one was corrected to
  correct by hand. So 37 ERNIE replies still differ between the two scores after the hand reads. The hand-read counts in
  `SUMMARY.json` are recorded from the reading (the replies stay local).
- Endings: `stop` (the reply ended on its own), `reply_cap` (it reached the 327,680-token cap), `loop_abort` (the engine
  ended it early as repeating: a loop-abort line whose time matches the request's end). MUL1's two loop aborts are
  request ids 1277 (pass 2, question 12, 5,776 tokens) and 1392 (pass 2, question 127, 24,913 tokens). `sq-rows.csv`
  carries these endings in `ending`; its `driver_finish_class` (`stop` / `cap` / `cap_loop`) is the question driver's own
  class, a length ending and whether its tail compresses, not these endings. Unfinished replies count as incorrect.
- The harness's safety-gate warning text for each repeat is in `SUMMARY.json` (`safety_warnings`).
- The analysis scripts write to `analysis/`; `SUMMARY.json` is published at the top of this folder.
- Speed (Block T) and load times were measured in this run but are not part of this record.
- `logs/chain.log` line for the first ERNIE failure carries an in-run guess about the display GPU; it was superseded by
  amendment 1, which found no memory movement on either GPU and leaves the cause open.
- Amendment 1's heading gives "~15:10" for its writing; its hash manifest was frozen at 15:06:22, before the first ERNIE
  launch with the amended config (15:06:28 in `logs/chain.log`).
- Tool use on `k6` is compared with the CuteAFD v4.0.0 arm `C-k6` of
  [`results/2026-11-02-tool-calling`](../2026-11-02-tool-calling/) (read from its `rows.csv`, not copied).

Not published: reply texts and question text (model output; dataset terms), the harness's raw reports (they hold
transcripts), server logs, telemetry, the Block T and load-time receipts.

Public files are sanitised copies: local paths, machine and tool names and housekeeping lines are replaced, and the listed edits are applied, so their sha256 differ from the hashes in `protocol/FROZEN.json`; the export keeps a log of every edit and its reason.
