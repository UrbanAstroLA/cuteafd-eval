# CuteAFD v6.0.0: checks before any v6 measurement (2026-11-19)

CPU only. What v6.0.0 does with the checkpoints the earlier studies measured, before any v6 request was sent, and
how its loop abort behaves on the replies of the CuteAFD v5.0.0 studies.

- `stage0/CHECKS.md`: the release image; v6.0.0 refuses the published HQA checkpoint (two manifest keys), and the
  local overlay that serves the same weights; the K4-MC and HQA compact-view index identities with K4-Core-K6; the
  planner's precision for a BF16 core; KV pools at v6.0.0 defaults. Receipts: `stage0/logs/` (one dry launch and
  seven planner outputs), `stage0/index_check.json` (from `stage0/drivers/index_check.py`), `stage0/source-lines.txt`
  (from `stage0/drivers/source_lines.py`), `stage0/hqa-noview.manifest.txt`, `stage0/IMAGE.txt`.
- `stage0b/REPLAY-V5.md`: CuteAFD's repeat guard (the same file at v5.0.0 and v6.0.0), compiled offline and replayed
  over 17,070 CuteAFD v5.0.0 task replies. Receipts: `stage0b/out/v5-summary.json`, `stage0b/out/v5-replay.csv` (one
  row per reply, no text), `stage0b/drivers/v5_receipt.py`; the harness in `stage0b/harness/` (the upstream detector
  file is not copied; its sha256 is in `UPSTREAM-SHA256.txt`).

`index_check.py`, `source_lines.py` and `v5_receipt.py` were run on 2026-11-20 at publication, against the same files.

Not published: the scoping notes; dry-run logs that stop at the free-memory gate (they carry device identifiers);
the replay's streams and its rows for replies from other engines and from unpublished runs; the corpus-building
scripts that read those; the overlay's full `quantize_config.json` (35 MB; the two removed keys are listed in
`index_check.json`); K4-MC's metadata files (fetched from the hub; their sha256 are in `index_check.json`).

Public files are sanitised copies: local paths, machine and tool names and housekeeping lines are replaced, and the listed edits are applied, the export keeps a log of every edit and its reason.

Measured on nothing: CuteAFD v6.0.0 source, planner and release image only; the replay reads v5.0.0 replies.
