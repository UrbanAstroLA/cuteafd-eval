# CuteAFD v8.0.0: tool use and science questions on EXLR8 K4 (2026-12-07 and 2026-12-08)

An addendum to [`results/2026-12-07-v8-study`](../2026-12-07-v8-study/): the same engine build (CuteAFD v8.0.0, tag
commit `1f907a1a9`, image `sha256:5d79d76218a09b9d6df4534c369e43543a68905e1e0e1ffcc2151bdcec2b5b12`), machine and
tool-use and science-question commands, each on its own launch: tool use on the evening of 2026-12-07 (18:49 to 18:58,
`logs/stage1.out`), science questions on 2026-12-08 (10:21 to 13:59, `logs/sq-launch.log`). It was not in that run's
frozen protocol. The agentic and long-context panel on this checkpoint is a separate run:
[`results/2026-12-08-v8-panel`](../2026-12-08-v8-panel/).

Arm `exlr8`: kindlingai's EXLR8 K4 of GLM-5.3-Flash (`kindlingai/glm-5.3-flash-exlr8-k2-k3-k4` @ `867580ab`, manifest
`k4`), a different 4-bit quantization method and a whole-checkpoint difference from the other GLM arms (trellis K4
experts with E4M3 rounding; K4 attention output, `q_b_proj` and dense MLP; MXFP8 attention inputs; FP8 embedding and
head). Drafter DFlash2 @ `bf582e4e`. CuteAFD loads native EXLR8 experts only through a one-host SparkNest store (the
engine's pushed-store route), as in the v5.0.0 and v6.0.0 EXLR8 arms.

Files:
- `SUMMARY.json`: every number the findings cite (from `analysis/summarize_exlr8.py`, which also reads the v8 study's
  published `SUMMARY.json`, `analysis/tool-rows.csv` and `analysis/sq-rows.csv` for the comparisons).
- `analysis/tool-rows.csv`: one row per repeat and scenario (status, points); no transcripts.
- `analysis/sq-rows.csv`: one row per science-question request, the v8 study's columns (pass, question index, seed,
  `ending`, the engine request id of a loop abort, the driver's finish class, reply tokens, correct by the stated answer and
  by flexible-extract); no question or reply text, no answer letters.
- `protocol/PROTOCOL.md`: the arm's note, written for the run. `code/stage1.sh`: the tool-use command, three seeds on one
  launch. `code/sq-launch.sh`: the science-question launch (the study's driver, byte-identical; checked at start).
  `configs/`: the launch config (both launches).
- `analysis/loop-abort-lines.txt` and `analysis/sq-loop-abort-lines.txt`: the loop-abort lines of each launch's server log.
- `logs/`: each launch's step lines and the tool-use launch's API-ready line.

Reading notes:
- The note's heading is dated 2026-12-08 (the local folder's date); the tool-use requests ran on 2026-12-07.
- *SQ* is the science-question set: GPQA Diamond, as in the v8 study (198 questions, 2 passes, seeds 1234/1235,
  temperature 1.0, top_p 0.95, reply cap 327,680 tokens, thinking on). Scored as there: stated final answer (adjudicator,
  local) beside flexible-extract. All 6 replies whose two scores disagreed were read by hand; the adjudicator's answer is
  the committed one in all 6 (one reply states option D's content without the letter). No hand corrections.
- Endings as in the v8 study: `own` stop, `reply cap` (327,680 tokens), `loop abort` (a loop-abort line whose time matches
  the request's end). Unfinished replies count as incorrect.
- Comparisons with MUL1 and ERNIE pair by question (mean of its two passes) against the v8 study's published rows; those
  arms ran on 2026-12-07 on their own launches, this one a day later on the same build and machine.
- `sq-rows.csv`'s `driver_finish_class` (`stop` / `cap` / `cap_loop`) is the question driver's own class (a length ending
  and whether its tail compresses), not the endings above: the driver counts 3 `cap` and 3 `cap_loop`, the server log 2
  reply caps and 4 loop aborts.
- The v8 study's tool-conversation gate (live prompt-token counts of three tool conversations, its `gate/`) was not run on
  this arm.
- `analysis/summarize_exlr8.py` writes to `analysis/`; `SUMMARY.json` is published at the top of this folder. The
  harness's safety-gate warning text per repeat is in it (`safety_warnings`).

Not published: the harness's raw reports (transcripts), reply and question text, server logs, the launch logs beyond
their step and ready lines.

Public files are sanitised copies: local paths, machine and tool names and housekeeping lines are replaced, and the listed edits are applied, the export keeps a log of every edit and its reason.
