"""Per-item outcomes for paired analysis, one CSV row per (harness, subset, item, arm).

  python3 -I per_item.py bfcl <BFCL_PROJECT_ROOT> <arm> [<arm> ...]
  python3 -I per_item.py loca <output_dir> <arm-label> [<output_dir> <arm-label> ...]

BFCL: upstream's score file lists only failing entries (eval_runner.py:572-581 appends invalid
entries; save_eval_results, eval_runner_helper.py:164-191, prepends a header), so an item passes
when its id is in the result file and not in the score file. LOCA: tasks/<Task>/state<k>/eval.json
(accuracy is 0/1 in all 15 environments); env seed from trajectory.json.
"""
import csv
import glob
import json
import os
import sys

w = csv.writer(sys.stdout)
w.writerow(["harness", "subset", "item", "arm", "pass", "status", "steps", "detail"])
mode = sys.argv[1]
if mode == "bfcl":
    root, arms = sys.argv[2], sys.argv[3:]
    for arm in arms:
        for res in sorted(glob.glob(os.path.join(root, "result", arm, "multi_turn", "BFCL_v4_*_result.json"))):
            cat = os.path.basename(res)[len("BFCL_v4_"):-len("_result.json")]
            score = os.path.join(root, "score", arm, "multi_turn", f"BFCL_v4_{cat}_score.json")
            failed = {}
            if os.path.exists(score):
                for line in open(score):
                    e = json.loads(line)
                    if "id" in e:
                        failed[e["id"]] = (e.get("error") or {}).get("error_type", "")
            for line in open(res):
                e = json.loads(line)
                tid = e["id"]
                steps = sum(len(t) for t in e["result"]) if isinstance(e["result"], list) else ""
                ok = os.path.exists(score) and tid not in failed
                w.writerow(["bfcl", cat, tid, arm, int(ok), "scored" if os.path.exists(score) else "unscored",
                            steps, failed.get(tid, "")])
elif mode == "loca":
    pairs = sys.argv[2:]
    for out_dir, arm in zip(pairs[::2], pairs[1::2]):
        for ev in sorted(glob.glob(os.path.join(out_dir, "tasks", "*", "state*", "eval.json"))):
            d = json.load(open(ev))
            state_dir = os.path.dirname(ev)
            task, state = os.path.basename(os.path.dirname(state_dir)), os.path.basename(state_dir)
            seed = ""
            try:
                traj = json.load(open(os.path.join(state_dir, "trajectory.json")))
                seed = (traj.get("task") or {}).get("env_params", {}).get("seed", "")
            except Exception:
                pass
            w.writerow(["loca", os.path.basename(os.path.normpath(out_dir)), f"{task}/seed{seed or state}", arm,
                        int(float(d.get("accuracy") or 0) >= 1.0), d.get("status"), d.get("steps"),
                        str(d.get("feedback", ""))[:120].replace("\n", " ")])
else:
    sys.exit(__doc__)
