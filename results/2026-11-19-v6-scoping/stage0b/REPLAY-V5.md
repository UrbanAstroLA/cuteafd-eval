# CuteAFD's loop abort replayed offline on CuteAFD v5.0.0 task replies (2026-11-19)

**Kind:** check (no protocol frozen; CPU only, offline). Written 2026-11-20 for publication from `out/v5-summary.json`
and `out/v5-replay.csv` (both produced by `drivers/v5_receipt.py` from the replay's joined output).

## Detector
CuteAFD aborts a reply when its repeat guard fires (`finish_detail: "repetition"`). The guard is
`rust/crates/cuteafd-daemon/src/shared/repeat_guard.rs`, git blob `d65d07d9`, the same file at v5.0.0 and v6.0.0
(`../stage0/source-lines.txt`). It was compiled unmodified, except visibility (`pub(crate)` to `pub`) and one
serde-dependent test removed (`harness/UPSTREAM-DIFF.txt`), into a dependency-free harness (`harness/src/main.rs`,
`harness/Cargo.toml`, `harness/run.sh`), built offline in the CuteAFD dev image. The 24 remaining upstream unit tests
pass. Knobs at the shipped defaults: rule R, a block longer than 256 tokens on its eighth verbatim copy, 512 consecutive
positions; rule F, a period of 1 to 256 tokens repeated over 1,024 tokens, eight copies. The upstream file itself is not
copied here; its sha256 is in `harness/UPSTREAM-SHA256.txt`.

## Stream
Each reply was re-tokenized with the GLM-5.3-Flash tokenizer and fed as reasoning tokens, the `</think>` token
(154842), then content tokens: the order in which the engine feeds generated tokens to the guard.

## Corpus
17,070 task replies from five CuteAFD v5.0.0 runs (14,681 distinct texts; a repeated text was replayed once):
2026-11-10-context-probe, 2026-11-15-fp8-core-contrasts, 2026-11-18-decision-closure,
2026-11-19-head-prefill-ablation and 2026-11-19-phase3-replication. Reply caps were 32,768 tokens (4,096 on the context probe's
eight-turn pass); the longest stream was 32,770 tokens.

## Results
- **The replay reproduces the engine.** All 16 replies the engine aborted fire in the replay at exactly the engine's
  `completion_tokens` (11 by rule F, 5 by rule R). None of the 17,054 replies the engine let finish or run to the cap
  fires in the replay.
- **Loops that are not verbatim are not caught.** Of the 172 replies that ran to the cap, the guard fires on none,
  and on none with 4 copies instead of 8. Three of them end in a repeating region by an n-gram rule applied after the
  fact (50-grams in a 4,096-token window, final repeated share ≥ 0.5), with no exact period: k325-fp8 join-104 at
  127K, k325-fp8 join-116 at 64K, fp8c ledger-113 at 64K (repeated share 1.0, 1.0 and 0.9736; best lag match 0.0924,
  0.2239 and 0.4716). Rule F needs an exact short period and rule R verbatim copies; neither held within the cap.
  Whether the guard would fire later on these replies is not known.

## Rule R's map bound (source reading)
Rule R remembers at most 65,536 distinct 32-token shingles (`MAX_ENTRIES`, `repeat_guard.rs:42-44`). Beyond that it
inserts no new shingle (`repeat_guard.rs:128-138`), and the source comment states that it then never fires on a new
shingle. A block that first appears after the map is full therefore cannot reach eight copies under rule R; rule F
is unaffected. The bound can bind only on replies longer than 65,536 generated tokens, so it cannot have affected
any reply in the corpus above (cap 32,768). Replies on the engine's own setting `MAX_OUTPUT_TOKENS=0` are bounded only
by context.

## Not included
Replies from other engines and from unpublished runs, which the same replay also covered, are not part of this copy.
