#!/usr/bin/env python3
"""Write FROZEN.json (0444) for 2026-11-19-head-prefill-ablation before any request. Standard library only."""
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
    "run_ablation.sh",
    "freeze.py",
    "drivers/probelib_dc.py",
    "drivers/tasklib_dc.py",
    "drivers/run_tasks_dc.py",
    "drivers/check_launch_dc.py",
    "drivers/check_launch_abl.py",
    "drivers/analyze_tasks_dc.py",
    "drivers/analyze_ablation.py",
    "drivers/SOURCE-SHA256.txt",
]
EXTERNAL_INPUTS = [
    str(P.ITEMS / "measured" / "index.json"),
    str(P.DRIVERS0 / "client.py"),
    str(P.TOKENIZER),
    "<runs>/2026-11-18-decision-closure/tasks/kdaoff-best/m0/single-rep0/requests.jsonl",
    "<runs>/2026-11-18-decision-closure/tasks/kdaoff-best/m0/single-rep1/requests.jsonl",
    "<runs>/2026-11-19-phase3-replication/tasks/kdaoff-best/m1/single-rep2/requests.jsonl",
    "<runs>/2026-11-19-phase3-replication/tasks/kdaoff-best/m1/single-rep3/requests.jsonl",
    "<runs>/2026-11-10-context-probe/tasks/anchor/m0/single-rep0/requests.jsonl",
    "<runs>/2026-11-10-context-probe/tasks/anchor/m0/single-rep1/requests.jsonl",
    "<runs>/2026-11-10-context-probe/tasks/anchor/m0/single-rep2/requests.jsonl",
    "<runs>/2026-11-10-context-probe/tasks/anchor/m0/single-rep3/requests.jsonl",
    "<runs>/2026-11-18-decision-closure/drivers/run_tasks_dc.py",
    "<runs>/2026-11-18-decision-closure/drivers/probelib_dc.py",
    "<runs>/2026-11-18-decision-closure/drivers/tasklib_dc.py",
    "<runs>/2026-11-18-decision-closure/drivers/check_launch_dc.py",
    "<runs>/2026-11-18-decision-closure/drivers/analyze_tasks_dc.py",
    "<runs>/2026-11-19-phase3-replication/FROZEN.json",
    "<runs>/2026-11-19-phase3-replication/analysis/REPLICATION_SUMMARY.json",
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
        "study": "2026-11-19-head-prefill-ablation",
        "frozen_at": P.now_iso(),
        "stage": "pre-first-request",
        "primary_family_m": 2,
        "copied_drivers_from": "<runs>/2026-11-18-decision-closure/drivers (sha256 in drivers/SOURCE-SHA256.txt; byte-identical)",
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
