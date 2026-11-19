#!/usr/bin/env python3
"""Launch gate for the two ablation arms. Thin wrapper: imports the unchanged decision-closure
`check_launch_dc.py` (sha256 in SOURCE-SHA256.txt) and registers the two expected configurations
before delegating to its main(). Everything else (image digest, argv, server-log parsing, pool range) is the
original checker's logic."""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_launch_dc as C  # noqa: E402

# kdaoff-best = KDA off, FP8 head, FP8 MLA/FFN prefill, best scales (decision-closure).
# headoff-best    = kdaoff-best + GLM5_FLASH_FP8_HEAD=off     -> head BF16, prefill [Mla, Ffn]
# prefilloff-best = kdaoff-best + GLM5_FLASH_FP8_PREFILL=off  -> head FP8,  prefill [None]
C.EXPECTED_CUTE["headoff-best"] = {
    "kda_fp8": "Off",
    "output_shard": False,
    "fp8_scales": "best",
    "head": "BF16",
    "fp8_prefill": "[Mla, Ffn]",
    "attention_mode": "hqa",
}
C.EXPECTED_CUTE["prefilloff-best"] = {
    "kda_fp8": "Off",
    "output_shard": False,
    "fp8_scales": "best",
    "head": "FP8",
    "fp8_prefill": "[None]",
    "attention_mode": "hqa",
}

if __name__ == "__main__":
    raise SystemExit(C.main())
