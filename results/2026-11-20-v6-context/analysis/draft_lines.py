#!/usr/bin/env python3
"""The draft-policy line of each serve launch's log (written 2026-11-20 at publication): the v6.0.0 serve launches of the
bridge and context runs, and the v5.0.0 serve launches of the runs whose per-request rates SPEED.json reads.
Also the DRAFT_LENGTH and DRAFT_POLICY rows of docs/options.md at each tag (first 200 characters).
Usage: draft_lines.py <runs root> <out.txt> <cuteafd-v5 checkout> <cuteafd-v6 checkout>"""
import re, subprocess, sys
from pathlib import Path

R = Path(sys.argv[1])
RUNS = ["2026-11-19-v6-bridge", "2026-11-20-v6-context", "2026-11-10-context-probe", "2026-11-18-decision-closure",
        "2026-11-19-phase3-replication", "2026-11-19-head-prefill-ablation"]
PAT = re.compile(r"draft policy policy=\S+.*|draft length policy selected mode=\S+")
out = []
for run in RUNS:
    for log in sorted((R / run / "logs").glob("*serve*.server.log")):
        hits = sorted({m.group(0).strip() for l in log.read_text(errors="replace").splitlines() for m in [PAT.search(l)] if m})
        out.append(f"{run}/logs/{log.name}: " + (" | ".join(hits) if hits else "(no draft-policy line)"))
for tag, repo in (("v5.0.0", sys.argv[3]), ("v6.0.0", sys.argv[4])):
    doc = subprocess.run(["git", "-C", repo, "show", f"{tag}:docs/options.md"], capture_output=True, text=True, check=True).stdout
    for n, l in enumerate(doc.splitlines(), 1):
        if l.startswith(("| `DRAFT_LENGTH` |", "| `DRAFT_POLICY` |")) and "✓" not in l:
            out.append(f"docs/options.md:{n} at {tag}: {l[:200]}")
Path(sys.argv[2]).write_text("\n".join(out) + "\n")
print("\n".join(out))
