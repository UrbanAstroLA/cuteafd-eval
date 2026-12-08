#!/usr/bin/env python3
"""Launch-line parser and gate for CuteAFD v6.0.0 (ported from 2026-11-18-decision-closure check_launch_dc.py).

v6 changes against the v5 parser, each from v6 source:
- `selected immutable attention bundle attention_mode=...` is gone; v6 logs `selected immutable dense-core view`
  with core_view, bundle and fp8_recipe (daemon cli.rs:373). A plain checkpoint logs no view name.
- `coordinator weights validated ... kda_fp8= fp8_prefill= ... head= head_mib=` keeps its fields (glm5_flash/mod.rs:2899).
- `DSA index cache index_cache= pool_tokens=` unchanged (glm5_flash/mod.rs:2932).
- New argv: --attention-precision (run-family.sh:122), --draft-policy (:222), --core-view (:1337).
Patterns are read from source; they are unverified until the first v6 launch, so a missing field is an error,
never a pass. Arms are defined per study in a JSON file: {"arm": {"kda_fp8": "Off", "head": "BF16", ...}}.
Standard library only.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
V6_IMAGE = "f2bd29c76f8810e078eff0e1aed390427908fae944932cc6ca7dfb98071fa415"
V6_IMAGE_AMD64 = "9257353c6f5bd45456344eaa44a11fe8bff13aedd3e8122007b8be821e4854ab"


def argv_value(argv: list[str], flag: str, default: str) -> str:
    val = default
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            val = argv[i + 1]
        elif tok.startswith(flag + "="):
            val = tok.split("=", 1)[1]
    return val


def inspect_container(container: str) -> tuple[str, list[str]]:
    p = subprocess.run(["docker", "inspect", container, "--format", "{{json .Config.Image}}\n{{json .Config.Cmd}}"],
                       capture_output=True, text=True, timeout=15)
    if p.returncode != 0:
        raise RuntimeError(f"docker inspect {container} failed: {p.stderr.strip()}")
    lines = p.stdout.strip().splitlines()
    return json.loads(lines[0]), json.loads(lines[1])


def parse_cute_log(log_path: Path, wait_s: float = 45.0) -> dict:
    deadline = time.time() + wait_s
    text = ""
    while time.time() < deadline:
        if log_path.exists():
            text = ANSI_RE.sub("", log_path.read_bytes().decode("utf-8", errors="replace"))
            if "coordinator weights validated" in text and "DSA index cache" in text:
                break
        time.sleep(1.0)
    info: dict = {}
    m = re.search(r'selected immutable dense-core view(?P<rest>.*)', text)
    if m:
        line = m.group(0)
        for key in ("core_view", "bundle", "fp8_recipe"):
            k = re.search(key + r'=(?:"([^"]*)"|(\S+))', line)
            if k:
                info[key] = k.group(1) if k.group(1) is not None else k.group(2)
        info.setdefault("core_view", "None")
    m = re.search(r'coordinator weights validated.*?gib=([0-9.]+)\s+split_gib=([0-9.]+)\s+kda_fp8=(\S+)\s+'
                  r'fp8_prefill=(\[[^\]]*\]|\S+)\s+kda_bf16_mib=([0-9.]+)\s+kda_fp8_mib=([0-9.]+)\s+head="([^"]+)"\s+'
                  r'head_mib=([0-9.]+)', text)
    if m:
        info.update(coordinator_weights_gib=float(m.group(1)), split_gib=float(m.group(2)), kda_fp8=m.group(3),
                    fp8_prefill=m.group(4), kda_bf16_mib=float(m.group(5)), kda_fp8_mib=float(m.group(6)),
                    head=m.group(7), head_mib=float(m.group(8)))
    m = re.search(r"DSA index cache index_cache=(\S+) pool_tokens=(\d+)", text)
    if m:
        info["index_cache"], info["pool_tokens"] = m.group(1), int(m.group(2))
    # Added 2026-11-19 after the v6-bridge probe launch (logs/v6-hqa-score-200250.server.log):
    m = re.search(r"resolved attention precision .*?effective=(\S+)", text)
    if m:
        info["attention_precision_effective"] = m.group(1)
    m = re.search(r'target head .*?fp8_head="(\w+)" head="([^"]+)"', text)
    if m:
        info["fp8_head"], info["head_line"] = m.group(1), m.group(2)
    m = re.search(r"draft policy policy=(\S+)", text)
    if m:
        info["draft_policy_log"] = m.group(1)
    rep = re.search(r"repetition|loop.?abort", text, re.I)
    info["loop_abort_logged"] = bool(rep)
    return info


def verify(want: dict, image: str, argv: list[str], log_info: dict) -> list[str]:
    errs = []
    if V6_IMAGE not in image and V6_IMAGE_AMD64 not in image:
        errs.append(f"unexpected coordinator image: {image}")
    got = {"fp8_scales": argv_value(argv, "--fp8-scales", "pow2"),
           "attention_precision": argv_value(argv, "--attention-precision", "bf16"),
           "draft_policy": argv_value(argv, "--draft-policy", "history"),
           "kv_max_tokens": argv_value(argv, "--kv-max-tokens", "unbounded")}
    for key, val in got.items():
        if key in want and str(want[key]) != val:
            errs.append(f"{key} argv mismatch: want {want[key]!r}, got {val!r}")
    for key in ("kda_fp8", "head", "fp8_prefill", "core_view", "fp8_recipe", "attention_precision_effective",
                "fp8_head", "draft_policy_log"):
        if key in want and log_info.get(key) != want[key]:
            errs.append(f"{key} mismatch: want {want[key]!r}, got {log_info.get(key)!r}")
    if "coordinator_weights_gib_range" in want:
        wlo, whi = want["coordinator_weights_gib_range"]
        if not wlo <= log_info.get("coordinator_weights_gib", -1.0) <= whi:
            errs.append(f"coordinator_weights_gib out of range [{wlo}, {whi}]: {log_info.get('coordinator_weights_gib')}")
    lo, hi = want.get("pool_tokens_range", [1, 1 << 40])
    if not lo <= log_info.get("pool_tokens", 0) <= hi:
        errs.append(f"pool_tokens out of range [{lo}, {hi}]: {log_info.get('pool_tokens')}")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", required=True, help="JSON file of expected values per arm")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--container", default="cuteafd-coordinator-local-v6")
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    want = json.loads(Path(a.arms).read_text())[a.arm]
    image, argv = inspect_container(a.container)
    log_info = parse_cute_log(Path(a.server_log))
    errs = verify(want, image, argv, log_info)
    payload = {"arm": a.arm, "container": a.container, "image": image, "argv": argv, "server_log": log_info,
               "want": want, "errors": errs, "pass": not errs}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({"arm": a.arm, "pass": not errs, "pool_tokens": log_info.get("pool_tokens"), "errors": errs}))
    return 0 if not errs else 2


if __name__ == "__main__":
    raise SystemExit(main())
