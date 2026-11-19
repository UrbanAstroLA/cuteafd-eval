#!/usr/bin/env python3
"""Mechanical pre-request launch gate for CuteAFD v5.0.0 (2026-11-16-row128-code-speed).
Verifies both the container's resolved CLI argv (`docker inspect`) and the daemon's `server.log`
before any benchmark request is sent. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

EXPECTED = {
    "core-fp8": {
        "kda_fp8": "Row128",
        "output_shard": True,
        "fp8_scales": "pow2",
        "head": "FP8",
        "fp8_prefill": "[Mla, Ffn]",
        "attention_mode": "hqa",
    },
    "row128-partials": {
        "kda_fp8": "Row128",
        "output_shard": False,
        "fp8_scales": "pow2",
        "head": "FP8",
        "fp8_prefill": "[Mla, Ffn]",
        "attention_mode": "hqa",
    },
    "row128-best": {
        "kda_fp8": "Row128",
        "output_shard": True,
        "fp8_scales": "best",
        "head": "FP8",
        "fp8_prefill": "[Mla, Ffn]",
        "attention_mode": "hqa",
    },
    "row128-best-partials": {
        "kda_fp8": "Row128",
        "output_shard": False,
        "fp8_scales": "best",
        "head": "FP8",
        "fp8_prefill": "[Mla, Ffn]",
        "attention_mode": "hqa",
    },
    "kdaoff-best": {
        "kda_fp8": "Off",
        "output_shard": False,
        "fp8_scales": "best",
        "head": "FP8",
        "fp8_prefill": "[Mla, Ffn]",
        "attention_mode": "hqa",
    },
    "fp8c": {
        "kda_fp8": "Off",
        "output_shard": False,
        "fp8_scales": "pow2",  # native fp8-compact uses its own amax448 recipe
        "head": "K6",
        "fp8_prefill": "[Mla, Ffn]",
        "attention_mode": "fp8-compact",
        "fp8_recipe": "row-major-e4m3-f32-block128-rne-amax448-v1",
    },
    "bf16kda-best": {
        "kda_fp8": "Off",
        "output_shard": False,
        "fp8_scales": "best",
        "head": "FP8",
        "fp8_prefill": "[None]",
        "attention_mode": "hqa",
    },
    "anchor-best": {
        "kda_fp8": "Off",
        "output_shard": False,
        "fp8_scales": "best",
        "head": "BF16",
        "fp8_prefill": "[None]",
        "attention_mode": "hqa",
    },
}


def parse_argv_scales(argv: list[str]) -> str:
    val = "pow2"
    for i, tok in enumerate(argv):
        if tok == "--fp8-scales" and i + 1 < len(argv):
            val = argv[i + 1]
        elif tok.startswith("--fp8-scales="):
            val = tok.split("=", 1)[1]
    return val


def inspect_container(container: str) -> tuple[str, list[str]]:
    p = subprocess.run(
        ["docker", "inspect", container, "--format", "{{json .Config.Image}}\n{{json .Config.Cmd}}"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if p.returncode != 0:
        raise RuntimeError(f"docker inspect {container} failed: {p.stderr.strip()}")
    lines = p.stdout.strip().splitlines()
    return json.loads(lines[0]), json.loads(lines[1])


def parse_server_log(log_path: Path, wait_s: float = 45.0) -> dict:
    deadline = time.time() + wait_s
    text = ""
    while time.time() < deadline:
        if log_path.exists():
            raw = log_path.read_bytes().decode("utf-8", errors="replace")
            text = ANSI_RE.sub("", raw)
            if "coordinator weights validated" in text and "DSA index cache" in text:
                break
        time.sleep(1.0)

    info: dict = {}
    m_bundle = re.search(
        r'selected immutable attention bundle attention_mode="([^"]+)" bundle="([^"]+)" fp8_recipe="([^"]+)" active_dense_source_bytes=(\d+)',
        text,
    )
    if m_bundle:
        info["attention_mode"] = m_bundle.group(1)
        info["bundle"] = m_bundle.group(2)
        info["fp8_recipe"] = m_bundle.group(3)
        info["active_dense_source_bytes"] = int(m_bundle.group(4))

    m_val = re.search(
        r'coordinator weights validated.*?gib=([0-9.]+)\s+split_gib=([0-9.]+)\s+kda_fp8=(\S+)\s+fp8_prefill=(\[[^\]]*\])\s+kda_bf16_mib=([0-9.]+)\s+kda_fp8_mib=([0-9.]+)\s+head="([^"]+)"\s+head_mib=([0-9.]+)',
        text,
    )
    if m_val:
        info["coordinator_weights_gib"] = float(m_val.group(1))
        info["split_gib"] = float(m_val.group(2))
        info["kda_fp8"] = m_val.group(3)
        info["fp8_prefill"] = m_val.group(4)
        info["kda_bf16_mib"] = float(m_val.group(5))
        info["kda_fp8_mib"] = float(m_val.group(6))
        info["head"] = m_val.group(7)
        info["head_mib"] = float(m_val.group(8))

    m_res = re.search(
        r"shared resident inventory versus uploaded operands planned_lead_bytes=(\d+) resident_lead_bytes=(\d+) planned_peer_bytes=(\d+) resident_peer_bytes=(\d+)",
        text,
    )
    if m_res:
        info["resident_lead_bytes"] = int(m_res.group(2))
        info["resident_peer_bytes"] = int(m_res.group(4))

    m_pool = re.search(r"DSA index cache index_cache=(\S+) pool_tokens=(\d+)", text)
    if m_pool:
        info["index_cache"] = m_pool.group(1)
        info["pool_tokens"] = int(m_pool.group(2))

    m_peer = re.search(r'"group":"peer exchange","format":"","bytes":(\d+)', text)
    if m_peer:
        info["peer_exchange_bytes"] = int(m_peer.group(1))

    for gpu in (0, 1):
        mg = re.search(
            rf"rtx{gpu}: cap (\d+)MiB; weights (\d+)MiB; workspaces (\d+)MiB; reserve (\d+)MiB.*?pool (\d+) tokens / (\d+)MiB",
            text,
        )
        if mg:
            info.setdefault("gpus", {})[f"rtx{gpu}"] = {
                "cap_mib": int(mg.group(1)),
                "weights_mib": int(mg.group(2)),
                "workspaces_mib": int(mg.group(3)),
                "reserve_mib": int(mg.group(4)),
                "pool_tokens": int(mg.group(5)),
                "kv_pool_mib": int(mg.group(6)),
            }
    return info


def verify_arm(arm: str, form: str, image: str, argv: list[str], log_info: dict) -> list[str]:
    want = EXPECTED[arm]
    errs = []
    if "6194637e531906b3b037d1fb6b55d2d566604c26fbb05fe26045fa4c744e3d83" not in image:
        errs.append(f"unexpected coordinator image: {image}")

    got_output_shard = "--kda-output-shard" in argv
    got_prefill_exp = "--kda-prefill-expanded" in argv
    # On native-K6 checkpoints (head == "K6", e.g. hqa-2rtx / fp8c), run-family.sh still passes
    # launcher-default --kda-output-shard / --kda-prefill-expanded, which the Rust daemon ignores
    # because KDA is native K6 (kda_fp8=Off, peer_exchange_bytes=134217984). Check argv on BF16core
    # arms (head != "K6") AND check daemon-resolved peer_exchange_bytes on every arm.
    if want["head"] != "K6":
        if got_output_shard != want["output_shard"] or got_prefill_exp != want["output_shard"]:
            errs.append(
                f"output_shard argv mismatch: want {want['output_shard']}, got shard={got_output_shard} expanded={got_prefill_exp}"
            )
    want_peer_bytes = 201326848 if want["output_shard"] else 134217984
    if "peer_exchange_bytes" in log_info and log_info["peer_exchange_bytes"] != want_peer_bytes:
        errs.append(
            f"peer_exchange_bytes mismatch: want {want_peer_bytes}, got {log_info['peer_exchange_bytes']}"
        )

    got_scales = parse_argv_scales(argv)
    if got_scales != want["fp8_scales"]:
        errs.append(f"fp8_scales mismatch: want {want['fp8_scales']}, got {got_scales}")

    for key in ("kda_fp8", "head", "fp8_prefill", "attention_mode"):
        if log_info.get(key) != want[key]:
            errs.append(f"{key} mismatch: want {want[key]!r}, got {log_info.get(key)!r}")

    if "fp8_recipe" in want and log_info.get("fp8_recipe") != want["fp8_recipe"]:
        errs.append(f"fp8_recipe mismatch: want {want['fp8_recipe']!r}, got {log_info.get('fp8_recipe')!r}")

    pool = log_info.get("pool_tokens", 0)
    # On empty cards (--dry-run --total-capacity), all 7 arms admit pool_tokens=2097152.
    # With ~3.0 GiB of live desktop graphics clients on GPU 1 (reserve_mib ~4103 MiB),
    # BF16-KDA recipes (rtx1 weights 82,897 MiB) admit ~1.95M-1.97M pool_tokens (~7.5x 262K).
    if form == "serve" and not (1600000 <= pool <= 2097152):
        errs.append(f"serve pool_tokens out of admitted range [1600000, 2097152]: got {pool}")
    elif form == "score" and pool < 1200000:
        errs.append(f"score pool_tokens too low: {pool}")

    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=sorted(EXPECTED))
    ap.add_argument("--form", required=True, choices=["score", "serve"])
    ap.add_argument("--container", default="cuteafd-coordinator-local-v5")
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    image, argv = inspect_container(a.container)
    log_info = parse_server_log(Path(a.server_log))
    errs = verify_arm(a.arm, a.form, image, argv, log_info)
    payload = {
        "arm": a.arm,
        "form": a.form,
        "container": a.container,
        "image": image,
        "argv": argv,
        "resolved_fp8_scales": parse_argv_scales(argv),
        "argv_kda_output_shard": "--kda-output-shard" in argv,
        "resolved_kda_output_shard": ("--kda-output-shard" in argv) and (log_info.get("kda_fp8") == "Row128"),
        "resolved_kda_prefill_expanded": ("--kda-prefill-expanded" in argv) and (log_info.get("kda_fp8") == "Row128"),
        "server_log": log_info,
        "errors": errs,
        "pass": len(errs) == 0,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({"arm": a.arm, "form": a.form, "pass": payload["pass"], "kda_fp8": log_info.get("kda_fp8"),
                      "output_shard": payload["resolved_kda_output_shard"], "fp8_scales": payload["resolved_fp8_scales"],
                      "head": log_info.get("head"), "fp8_prefill": log_info.get("fp8_prefill"),
                      "pool_tokens": log_info.get("pool_tokens"), "errors": errs}))
    return 0 if not errs else 2


if __name__ == "__main__":
    sys.exit(main())
