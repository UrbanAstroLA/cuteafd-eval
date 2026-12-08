#!/usr/bin/env python3
"""Source lines the v6 scoping checks cite, read from the upstream git tags (written 2026-11-20 at publication).
Usage: source_lines.py <cuteafd-v6 checkout> <cuteafd-v5 checkout> <out.txt>"""
import subprocess, sys
V6, V5, OUT = sys.argv[1:4]
SPANS = [  # (checkout, tag, path, first, last, why)
    (V6, "v6.0.0", "rust/crates/cuteafd-loader/src/formats/exl3_contract.rs", 219, 227,
     "EXL3 manifest keys outside this list are refused"),
    (V6, "v6.0.0", "rust/crates/cuteafd-loader/src/families/glm5/core.rs", 866, 897,
     "test: BF16 q_b_proj/o_proj on a native core, attention_view removed, validate_native_attention"),
    (V6, "v6.0.0", "rust/crates/cuteafd-daemon/src/shared/repeat_guard.rs", 42, 44, "rule R's map bound"),
    (V6, "v6.0.0", "rust/crates/cuteafd-daemon/src/shared/repeat_guard.rs", 128, 138, "a new shingle is inserted only below the bound"),
]
out = []
for repo, tag, path, a, b, why in SPANS:
    commit = subprocess.run(["git", "-C", repo, "rev-list", "-n1", tag], capture_output=True, text=True, check=True).stdout.strip()
    blob = subprocess.run(["git", "-C", repo, "rev-parse", f"{tag}:{path}"], capture_output=True, text=True, check=True).stdout.strip()
    text = subprocess.run(["git", "-C", repo, "show", f"{tag}:{path}"], capture_output=True, text=True, check=True).stdout.splitlines()
    out.append(f"== {tag} ({commit[:9]}) {path}:{a}-{b} (blob {blob[:8]}): {why}")
    out += [f"{n:5d}  {text[n - 1]}" for n in range(a, b + 1)]
    out.append("")
for tag, repo in (("v5.0.0", V5), ("v6.0.0", V6)):
    blob = subprocess.run(["git", "-C", repo, "rev-parse", f"{tag}:rust/crates/cuteafd-daemon/src/shared/repeat_guard.rs"],
                          capture_output=True, text=True, check=True).stdout.strip()
    out.append(f"repeat_guard.rs blob at {tag}: {blob}")
open(OUT, "w").write("\n".join(out) + "\n")
print("\n".join(out))
