# Amendment 1 (2026-12-07 ~15:10, before the first measured ERNIE request): ERNIE host prefix tier off

**What happened.** The `ernie` arm, launched by chain.sh with the frozen config (family defaults, `HOST_CACHE_BYTES=auto`),
failed at initialization twice (15:01:27, 15:02:20), about 4 s in, before any weights loaded:
`ERNIE initialization failed: device free increased during prefix pin` (`rust/crates/cuteafd-daemon/src/shared/prefix/cuda_copy/staged.rs:77`;
local logs, not published; the error lines are in `logs/ernie-start-failure.txt`).

**What the check does.** ERNIE's admitting fit (`families/ernie55_flash/executor/startup.rs`, `admitting_fit`) stages the
host prefix slabs before weights. Each pinned host chunk's device cost is measured as the drop in device-wide free memory
(`cuda_physical_memory_info`) around the pin; an increase aborts the launch.

**What it is not.** Both GLM arms on the same image, machine and desktop session pinned 125 chunks through the same
`StagedChunks` path after weights loaded, with no failure (k6 and mul1 server logs, local and not published: "pinned host mapping device cost ...
chunks=125"). A 15 s, 50 ms sample of both GPUs' memory use at 15:04 showed no movement at all (GPU1 drives the display,
2,508 MiB of desktop clients). Upstream main = v8.0.0 (1f907a1a9) on 12-07; no later fix. Our config differs from
upstream's 2-RTX max card (`examples/configs/ernie55-flash-exl3-k4-mc-max.config`) only in ADDR, INSTANCE, image pin,
USAGE=off, MAX_CONTEXT_TOKENS=524288, MAX_OUTPUT_TOKENS=0. Cause open; not diagnosed further.

**Diagnostic.** One launch with `HOST_CACHE_BYTES=0` (`logs/ernie-hc0-diagnostic.start.log`): ready in 53.8 s, smoke "42", stopped.

**Amendment.** The `ernie` arm runs with `local/ernie55-flash-exl3-k4-mc-k8-2rtx-hc0.config` = the frozen config plus
`HOST_CACHE_BYTES=0`, through `chain-a1.sh` = chain.sh with that one config name changed. Everything else as PROTOCOL.md.

**Effect on readings.** The host tier is a spill level of an exact prefix cache; the device prefix cache stays on. Accuracy
(SQ, tool-eval) is not expected to move. Speed: GLM arms had a host tier and ERNIE does not, so any reuse of prefixes
that had been evicted from the device is slower on ERNIE. SQ requests share no prefix beyond the chat header except the
pass-2 repeat of each prompt (prompts ~150-1,000 tokens). Tool-eval multi-turn reuse is the place it could show. Every
ERNIE speed number carries "host prefix tier off (amendment 1)".
