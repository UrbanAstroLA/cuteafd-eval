import hashlib, json, os, time
R = "<runs>/2026-11-19-fp8c-scale-rule-validation"
files = ["PROTOCOL.md", "run_validation.sh", "analysis/analyze.py", "freeze.py"]
ext = ["<stacks>/cuteafd-v5-scale-rule/rust/crates/cuteafd-daemon/src/shared/native_attention.rs",
       "<stacks>/cuteafd-v5-scale-rule/local/glm53-flash-exl3-k4-core-k6-hqa-2rtx-score.config",
       "<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pb/pb-fp8c-r0.rows.npz",
       "<runs>/2026-11-15-fp8-core-contrasts/bf16ref/scores/pa/pa-fp8c.rows.npz",
       "<runs>/2026-11-10-context-probe/bf16ref/scores/pb/pb-hqa-r0.rows.npz",
       "<run>/stage0/scorers/score_pb.py",
       "<run>/stage0/scorers/common.py"]
h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
out = {"study": "2026-11-19-fp8c-scale-rule-validation", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
       "stage": "pre-first-request", "primary_family_m": 2, "patched_source_commit": "d314131fe",
       "run_files_sha256": {f: h(f"{R}/{f}") for f in files}, "external_inputs_sha256": {p: h(p) for p in ext}}
p = f"{R}/FROZEN.json"
assert not os.path.exists(p), "already frozen"
json.dump(out, open(p, "w"), indent=1); os.chmod(p, 0o444); print(out["frozen_at"])
