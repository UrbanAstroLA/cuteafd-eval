#!/usr/bin/env python3
"""Write FROZEN.json (0444) for 2026-11-19-v6-bridge before any request. Adapted from head-prefill-ablation freeze.py."""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN / "drivers"))
os.environ["DC_RUN_ROOT"] = str(RUN)
import probelib_dc as P  # noqa: E402

RUN_FILES = [
    "PROTOCOL.md",
    "run_bridge.sh",
    "freeze.py",
    "drivers/probelib_dc.py",
    "drivers/tasklib_dc.py",
    "drivers/run_tasks_dc.py",
    "drivers/analyze_tasks_dc.py",
    "drivers/check_launch_v6.py",
    "drivers/arms.json",
    "drivers/rows_equal.py",
    "drivers/analyze_bridge.py",
    "drivers/SOURCE-SHA256.txt",
]
CP = "<runs>/2026-11-10-context-probe"
EXTERNAL_INPUTS = [
    str(P.ITEMS / "measured" / "index.json"),
    str(P.DRIVERS0 / "client.py"),
    str(P.TOKENIZER),
    *[f"{CP}/tasks/{arm}/m0/single-rep{r}/requests.jsonl" for arm in ("hqa", "anchor") for r in range(4)],
    *[f"{CP}/bf16ref/scores/pb/pb-{arm}-r0.rows.npz" for arm in ("hqa", "anchor")],
    *[f"{CP}/bf16ref/scores/pa/pa-{arm}.rows.npz" for arm in ("hqa", "anchor")],
    "<run>/stage0/scorers/score_pa.py",
    "<run>/stage0/scorers/score_pb.py",
    "<run>/stage0/scorers/validate_pb.py",
    "<run>/stage0/scorers/plans/pa.cuteafd-plan.json",
    "<stacks>/cuteafd-v6/scripts/bench/glmf-teacher-kl.py",
    "<stacks>/cuteafd-v6/local/glm53-flash-exl3-k4-core-k6-hqa-2rtx.config",
    "<stacks>/cuteafd-v6/local/glm53-flash-exl3-k4-core-k6-hqa-2rtx-score.config",
    "<stacks>/cuteafd-v6/local/glm53-flash-exl3-k4-core-k6-bf16core-2rtx.config",
    "<stacks>/cuteafd-v6/local/glm53-flash-exl3-k4-core-k6-bf16core-2rtx-score.config",
    "<stacks>/cuteafd-v6/scripts/launch/run-family.sh",
    "<hf-hub>/models--derived--GLM-5.3-Flash-EXL3-K4-Core-K6-HQA-noview/snapshots/1080e0af91626a4028e61a37f206714856c9a8cf/config.json",
    "<hf-hub>/models--derived--GLM-5.3-Flash-EXL3-K4-Core-K6-HQA-noview/snapshots/1080e0af91626a4028e61a37f206714856c9a8cf/quantize_config.json",
    "<runs>/2026-11-19-v6-bridge/logs/v6-hqa-score-200250.server.log",
]


def main() -> int:
    fz = RUN / "FROZEN.json"
    if fz.exists():
        sys.exit(f"{fz} already exists; refusing to overwrite a frozen protocol")
    if (RUN / "tasks").exists() and any((RUN / "tasks").iterdir()):
        sys.exit("tasks/ is not empty; a freeze must precede every request")
    run_hashes = {}
    for rel in RUN_FILES:
        p = RUN / rel
        if not p.exists():
            sys.exit(f"cannot freeze: missing {p}")
        run_hashes[rel] = P.sha256_file(p)
    ext = {}
    for ap in EXTERNAL_INPUTS:
        p = Path(ap)
        if not p.exists():
            sys.exit(f"cannot freeze: missing external input {p}")
        ext[ap] = P.sha256_file(p)
    doc = {
        "study": "2026-11-19-v6-bridge",
        "frozen_at": P.now_iso(),
        "stage": "pre-first-request (after the request-free probe launch)",
        "primary_family_m": 2,
        "image": "ghcr.io/tpurtell/cuteafd-coordinator:v6.0.0@sha256:f2bd29c76f8810e078eff0e1aed390427908fae944932cc6ca7dfb98071fa415",
        "stack_commit": "local-v6 19f5b9096",
        "copied_drivers_from": "<runs>/2026-11-18-decision-closure/drivers (sha256 in drivers/SOURCE-SHA256.txt; byte-identical except check_launch_v6.py)",
        "run_files_sha256": run_hashes,
        "external_inputs_sha256": ext,
    }
    P.write_json_atomic(fz, doc)
    os.chmod(fz, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    P.verify_frozen(RUN)
    print(f"frozen_at {doc['frozen_at']}: {len(run_hashes)} run files + {len(ext)} external inputs -> {fz} (0444)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
