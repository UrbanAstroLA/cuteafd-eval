#!/usr/bin/env python3
"""Generate and verify FROZEN.json for 2026-11-18-decision-closure."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probelib_dc as P  # noqa: E402

RUN_FILES = [
    "PROTOCOL.md",
    "AMENDMENT-1.md",
    "run_step2.sh",
    "host-checks/build_host_audits.py",
    "host-checks/scale_audit.json",
    "host-checks/draft_confidence_source_audit.json",
    "drivers/probelib_dc.py",
    "drivers/tasklib_dc.py",
    "drivers/build_turncheck_v2.py",
    "drivers/run_turncheck_v2.py",
    "drivers/analyze_turncheck_v2.py",
    "drivers/run_tasks_dc.py",
    "drivers/analyze_tasks_dc.py",
    "drivers/check_launch_dc.py",
    "drivers/freeze_protocol.py",
    "turncheck_v2/conversations/index.json",
    "turncheck_v2/conversations/conv-00.json",
    "turncheck_v2/conversations/conv-01.json",
    "turncheck_v2/conversations/conv-02.json",
    "turncheck_v2/conversations/conv-03.json",
    "turncheck_v2/conversations/conv-04.json",
    "turncheck_v2/conversations/conv-05.json",
]

EXTERNAL_INPUTS = [
    str(P.ITEMS / "measured" / "index.json"),
    str(P.DRIVERS0 / "client.py"),
    str(P.TOKENIZER),
]


def main() -> int:
    run_hashes = {}
    for rel in RUN_FILES:
        p = P.RUN / rel
        if not p.exists():
            sys.exit(f"cannot freeze: missing {p}")
        run_hashes[rel] = P.sha256_file(p)

    ext_hashes = {}
    for ap in EXTERNAL_INPUTS:
        p = Path(ap)
        if not p.exists():
            sys.exit(f"cannot freeze: missing external input {p}")
        ext_hashes[ap] = P.sha256_file(p)

    row128_rr = P.RUN / "turncheck_v2" / "receipts" / "row128-best-partials" / "r0" / "run_report.json"
    row128_timing = {"path": str(row128_rr), "exists_at_freeze": row128_rr.exists()}
    if row128_rr.exists():
        st = os.stat(row128_rr)
        row128_timing["mtime_iso"] = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(st.st_mtime))
        row128_timing["note"] = "Metadata stat only; zero row128-best-partials probe receipts opened prior to freeze."

    doc = {
        "study": "2026-11-18-decision-closure",
        "frozen_at": P.now_iso(),
        "stage": "amendment-1-pre-stage2b",
        "row128_best_partials_stage2a_run_report_timing": row128_timing,
        "run_files_sha256": run_hashes,
        "external_inputs_sha256": ext_hashes,
    }
    P.write_json_atomic(P.RUN / "FROZEN.json", doc)
    verified = P.verify_frozen(P.RUN)
    print(
        f"Frozen and verified {len(verified['run_files_sha256'])} study files + "
        f"{len(verified['external_inputs_sha256'])} external inputs -> {P.RUN / 'FROZEN.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
