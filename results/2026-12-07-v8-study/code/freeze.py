#!/usr/bin/env python3
"""FROZEN.json (0444) for 2026-12-07-cuteafd-v8, written before the first request; `--verify` checks it (chain.sh start).
run_files_sha256 is also what drivers/run_block_t_v8.py checks. Standard library only."""
import hashlib, json, os, stat, subprocess, sys, time
from pathlib import Path
RUN = Path(__file__).resolve().parent
RUN_FILES = ["PROTOCOL.md", "chain.sh", "freeze.py", "download.sh", "drivers/sq_probe.py", "drivers/run_block_t_v8.py",
             "drivers/gate_r2.py", "drivers/gate-r-conversations.json"]
EXTERNAL = ["<runs>/2026-10-30-cuteafd-v4/drivers/block_t3.py", "<runs>/2026-10-30-cuteafd-v4/drivers/k4common.py",
            "<runs>/2026-10-30-cuteafd-v4/GRID.json", "<runs>/2026-10-30-cuteafd-v4/FROZEN.json",
            "<stacks>/cuteafd-v8/scripts/launch/run-family.sh", "<stacks>/cuteafd-v8/cuteafd.config",
            "<stacks>/cuteafd-v8/local/glm53-flash-exl3-k4-core-k6-2rtx.config",
            "<stacks>/cuteafd-v8/local/glm53-flash-exl3-k4-mc-mul1-k8-2rtx.config",
            "<stacks>/cuteafd-v8/local/ernie55-flash-exl3-k4-mc-k8-2rtx.config"]
TEB_COMMIT = "cf54b4bfe705f12f71e8866f10730572497c8105"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def teb_commit():
    return subprocess.run(["git", "-C", "<tool-eval-bench>", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def verify():
    fz = json.loads((RUN / "FROZEN.json").read_text())
    bad = [k for k, v in fz["run_files_sha256"].items() if sha(RUN / k) != v]
    bad += [k for k, v in fz["external_inputs_sha256"].items() if sha(k) != v]
    if teb_commit() != fz["tool_eval_bench_commit"]:
        bad.append("tool-eval-bench commit")
    if bad:
        sys.exit(f"FROZEN.json mismatch: {bad}")
    print("frozen ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify"]:
        verify(); sys.exit(0)
    fz = RUN / "FROZEN.json"
    if fz.exists():
        sys.exit("FROZEN.json exists; refusing to overwrite a frozen protocol")
    if teb_commit() != TEB_COMMIT:
        sys.exit("tool-eval-bench is not at the protocol commit")
    doc = {"study": "2026-12-07-cuteafd-v8", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "stage": "before the first request",
           "image": "ghcr.io/tpurtell/cuteafd-coordinator:v8.0.0@sha256:5d79d76218a09b9d6df4534c369e43543a68905e1e0e1ffcc2151bdcec2b5b12",
           "stack_commit": subprocess.run(["git", "-C", "<stacks>/cuteafd-v8", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "tool_eval_bench_commit": TEB_COMMIT,
           "run_files_sha256": {k: sha(RUN / k) for k in RUN_FILES},
           "external_inputs_sha256": {k: sha(k) for k in EXTERNAL}}
    fz.write_text(json.dumps(doc, indent=1) + "\n"); os.chmod(fz, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    verify()
