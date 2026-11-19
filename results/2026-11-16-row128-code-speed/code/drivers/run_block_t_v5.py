#!/usr/bin/env python3
"""CuteAFD v5.0.0 wrapper for the frozen Block T speed driver (`block_t3.py`).
Imports `<runs>/2026-10-30-cuteafd-v4/drivers/block_t3.py` read-only (`sys.dont_write_bytecode = True`),
updates engine metadata to CuteAFD v5.0.0 (`cuteafd-coordinator-local-v5`, `sha256:6194637e`), and checks
this study's own `FROZEN.json` before sending any request. Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

STUDY_ROOT = Path("<runs>/2026-11-16-row128-code-speed")
V4_DRIVERS = Path("<runs>/2026-10-30-cuteafd-v4/drivers")
sys.path.insert(0, str(V4_DRIVERS))

import k4common as K  # noqa: E402
import block_t3 as BT  # noqa: E402

K.ENGINES["C"] = {
    "name": "CuteAFD v5.0.0 (tpurtell, image 6194637e)",
    "container": "cuteafd-coordinator-local-v5",
    "ready_regex": r"API ready at",
    "top20_route": "probe",
    "key": True,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_study_frozen() -> None:
    fz_path = STUDY_ROOT / "FROZEN.json"
    if not fz_path.exists():
        sys.exit(f"missing {fz_path}: freeze required before GPU requests")
    fz = json.loads(fz_path.read_text())
    bad = [p for p, want in fz["sha256"].items() if not Path(p).exists() or sha256_file(Path(p)) != want]
    if bad:
        sys.exit(f"FROZEN.json mismatch on {len(bad)} files, e.g. {bad[:3]}")


def main() -> int:
    if "--dry-run" not in sys.argv:
        verify_study_frozen()
        # Resume skip if output already completed cleanly with 0 errors
        if "--out" in sys.argv:
            idx = sys.argv.index("--out")
            if idx + 1 < len(sys.argv):
                out_p = Path(sys.argv[idx + 1])
                if out_p.exists():
                    try:
                        prev = json.loads(out_p.read_text())
                        if prev.get("finished") and prev.get("errors_total") == 0:
                            print(f"skip {out_p}: already finished with 0 errors", flush=True)
                            return 0
                    except Exception:
                        pass
    return BT.main()


if __name__ == "__main__":
    sys.exit(main())
