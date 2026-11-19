#!/usr/bin/env python3
"""Mechanical pre-request launch gate for CuteAFD v5.0.0 and tpurtell vLLM v0.9.2
in `2026-11-18-decision-closure`.

Verifies container image digest, CLI argv (`docker inspect`), and daemon/engine `server.log`
before any Stage 2A or Stage 2B request is sent. Standard library only.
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

EXPECTED_CUTE = {
    "anchor-best": {
        "kda_fp8": "Off",
        "output_shard": False,
        "fp8_scales": "best",
        "head": "BF16",
        "fp8_prefill": "[None]",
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
    "row128-best-partials": {
        "kda_fp8": "Row128",
        "output_shard": False,
        "fp8_scales": "best",
        "head": "FP8",
        "fp8_prefill": "[Mla, Ffn]",
        "attention_mode": "hqa",
    },
    "fp8c": {
        "kda_fp8": "Off",
        "output_shard": False,
        "fp8_scales": "pow2",
        "head": "K6",
        "fp8_prefill": "[Mla, Ffn]",
        "attention_mode": "fp8-compact",
        "fp8_recipe": "row-major-e4m3-f32-block128-rne-amax448-v1",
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


def parse_cute_log(log_path: Path, wait_s: float = 45.0) -> dict:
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

    m_pool = re.search(r"DSA index cache index_cache=(\S+) pool_tokens=(\d+)", text)
    if m_pool:
        info["index_cache"] = m_pool.group(1)
        info["pool_tokens"] = int(m_pool.group(2))

    m_peer = re.search(r'"group":"peer exchange","format":"","bytes":(\d+)', text)
    if m_peer:
        info["peer_exchange_bytes"] = int(m_peer.group(1))
    return info


def parse_vllm_log(log_path: Path, wait_s: float = 30.0) -> dict:
    deadline = time.time() + wait_s
    text = ""
    while time.time() < deadline:
        if log_path.exists():
            raw = log_path.read_bytes().decode("utf-8", errors="replace")
            text = ANSI_RE.sub("", raw)
            if "container is ready" in text or "Application startup complete" in text:
                break
        time.sleep(1.0)
    info: dict = {}
    m_kv = re.search(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", text)
    if m_kv:
        info["pool_tokens"] = int(m_kv.group(1).replace(",", ""))
    info["container_ready"] = "container is ready" in text
    return info


def verify_vllm_k4(image: str, argv: list[str], log_info: dict) -> list[str]:
    errs = []
    if "ea0430aa772e8cedfef1cdf80c30f4962ba43bb0991ac329950067ba1375f3e2" not in image:
        errs.append(f"unexpected vLLM image: {image}")
    joined = " ".join(argv)
    if "a5fee929cf4888b1824323e33e8a19b60129e025" not in joined:
        errs.append("vLLM argv missing K4 revision a5fee929cf4888b1824323e33e8a19b60129e025")
    if "brandonmusic/GLM-5.3-Flash-tr3-4bpw" not in joined:
        errs.append("vLLM argv missing served model name brandonmusic/GLM-5.3-Flash-tr3-4bpw")
    if "glm53-zai-a5b45eb.jinja" not in joined:
        errs.append("vLLM argv missing standard thinking-on zai chat template")
    if "nothink" in joined:
        errs.append("vLLM argv unexpectedly references nothink template")
    pool = log_info.get("pool_tokens", 0)
    # 8 x (127K + 32K) rounded to 4352-token blocks = 1,288,192 tokens; under ~2.5-3 GiB desktop GUI load,
    # vLLM K4 at 0.95 GPU_MEMORY_UTILIZATION typically admits ~1.30M-1.38M tokens. Require >= 1,100,000.
    if pool < 1_100_000:
        errs.append(f"vLLM KV cache pool too small: {pool}")
    return errs


def verify_cute(arm: str, form: str, image: str, argv: list[str], log_info: dict) -> list[str]:
    want = EXPECTED_CUTE[arm]
    errs = []
    if "6194637e531906b3b037d1fb6b55d2d566604c26fbb05fe26045fa4c744e3d83" not in image:
        errs.append(f"unexpected coordinator image: {image}")
    got_output_shard = "--kda-output-shard" in argv
    got_prefill_exp = "--kda-prefill-expanded" in argv
    if want["head"] != "K6":
        if got_output_shard != want["output_shard"] or got_prefill_exp != want["output_shard"]:
            errs.append(f"output_shard argv mismatch: want {want['output_shard']}, got {got_output_shard}/{got_prefill_exp}")
    want_peer_bytes = 201326848 if want["output_shard"] else 134217984
    if "peer_exchange_bytes" in log_info and log_info["peer_exchange_bytes"] != want_peer_bytes:
        errs.append(f"peer_exchange_bytes mismatch: want {want_peer_bytes}, got {log_info['peer_exchange_bytes']}")
    got_scales = parse_argv_scales(argv)
    if got_scales != want["fp8_scales"]:
        errs.append(f"fp8_scales mismatch: want {want['fp8_scales']}, got {got_scales}")
    for key in ("kda_fp8", "head", "fp8_prefill", "attention_mode"):
        if log_info.get(key) != want[key]:
            errs.append(f"{key} mismatch: want {want[key]!r}, got {log_info.get(key)!r}")
    if "fp8_recipe" in want and log_info.get("fp8_recipe") != want["fp8_recipe"]:
        errs.append(f"fp8_recipe mismatch: want {want['fp8_recipe']!r}, got {log_info.get('fp8_recipe')!r}")
    pool = log_info.get("pool_tokens", 0)
    if form in ("serve", "turn") and not (1_500_000 <= pool <= 2_097_152):
        errs.append(f"{form} pool_tokens out of range [1500000, 2097152]: {pool}")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=sorted([*EXPECTED_CUTE, "vllm-k4"]))
    ap.add_argument("--form", required=True, choices=["turn", "serve", "score"])
    ap.add_argument("--container", default="")
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    container = a.container or (
        "<serving-container>" if a.arm == "vllm-k4" else "cuteafd-coordinator-local-v5"
    )
    image, argv = inspect_container(container)
    if a.arm == "vllm-k4":
        log_info = parse_vllm_log(Path(a.server_log))
        errs = verify_vllm_k4(image, argv, log_info)
    else:
        log_info = parse_cute_log(Path(a.server_log))
        errs = verify_cute(a.arm, a.form, image, argv, log_info)

    payload = {
        "arm": a.arm,
        "form": a.form,
        "container": container,
        "image": image,
        "argv": argv,
        "server_log": log_info,
        "errors": errs,
        "pass": len(errs) == 0,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({"arm": a.arm, "form": a.form, "pass": payload["pass"], "pool_tokens": log_info.get("pool_tokens"), "errors": errs}))
    return 0 if not errs else 2


if __name__ == "__main__":
    raise SystemExit(main())
