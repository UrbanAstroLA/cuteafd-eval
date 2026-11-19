#!/usr/bin/env python3
"""Build the 6 frozen multi-turn conversations for Turn Check v2 (Stage 2A).

Resolves every design limitation documented in 2026-11-10-context-probe/PROTOCOL.md §12 & RESULTS.md §7:
  1. High assistant-written history fraction (60%-97% of tokens written by assistant decode,
     24K-90K assistant tokens per conversation, vs <1.5% / ~400 tokens in Turn Check v1).
  2. 100% genuine, untruncated `finish_reason == "stop"` assistant reasoning + visible replies
     from saved `anchor-best` (2026-11-16) and `anchor` (2026-11-10) receipts — zero synthetic ACK stubs,
     zero mid-reply truncations.
  3. Tokenized once with the pinned GLM-5.3-Flash tokenizer (`19e77364...`) using CuteAFD's exact
     `clear_thinking=false` chat template (`[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>...`).
  4. Validates every `cold_steps` schedule against CuteAFD v5.0.0's exact `ProbeSpec::validate_cold_steps`
     invariants (`probe.rs:188-203`: positive chunks <= capacity, ending with `decode=False` at `len`).
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probelib_dc as P  # noqa: E402
import tasklib_dc as T  # noqa: E402

OUT_DIR = P.RUN / "turncheck_v2" / "conversations"
CODE_PROMPTS_DIR = Path("<ct-run>/stage0/prompts")
ANCHOR_BEST_L3 = Path("<runs>/2026-11-16-row128-code-speed/l/anchor-best-L3.json")
ANCHOR_BEST_TEXTS = Path("<runs>/2026-11-16-row128-code-speed/l/anchor-best-L3-texts")
ANCHOR_TASKS_DIR = Path("<runs>/2026-11-10-context-probe/tasks/anchor/m0/single-rep0")
MEASURED_ITEMS_DIR = Path("<runs>/2026-11-10-context-probe/items/measured")

USER_ID, ASSISTANT_ID, THINK_ID = 154827, 154828, 154841
PREFILL_ROWS = 4096
DECODE_ROWS = 64


def validate_cold_steps_py(steps: list[dict], length: int, prefill_rows: int = PREFILL_ROWS, decode_rows: int = DECODE_ROWS) -> None:
    """Exact mirror of `ProbeSpec::validate_cold_steps` in `cuteafd-api/src/openai/probe.rs:188-203`."""
    if not steps:
        return
    assert len(steps) <= length, f"too many cold_steps: {len(steps)} > {length}"
    prev = 0
    for st in steps:
        cap = decode_rows if st["decode"] else prefill_rows
        end = st["end"]
        assert prev < end <= length, f"non-monotonic step {prev} -> {end} (len {length})"
        assert end - prev <= cap, f"step {end - prev} exceeds capacity {cap} (decode={st['decode']})"
        prev = end
    assert prev == length, f"final step {prev} != {length}"
    assert not steps[-1]["decode"], "cold_steps must end with a prefill (decode=False) at prompt length"


def make_cold_steps(length: int, spans: list[list[int]], width: int | None, prefill_rows: int = PREFILL_ROWS) -> list[dict]:
    out, pos = [], 0

    def run_to(end: int, rows: int, decode: bool) -> None:
        nonlocal pos
        while pos < end:
            pos = min(pos + rows, end)
            out.append({"end": pos, "decode": decode})

    for s, e in spans:
        run_to(s, prefill_rows, False)
        run_to(e, width or prefill_rows, bool(width))
    run_to(length, prefill_rows, False)
    validate_cold_steps_py(out, length, prefill_rows, width or DECODE_ROWS)
    return out


def reply_spans(ids: list[int]) -> list[list[int]]:
    marks = [j for j, tok_id in enumerate(ids) if tok_id == ASSISTANT_ID][:-1]
    spans = []
    for j in marks:
        start = j + 2 if ids[j + 1] == THINK_ID else j + 1
        end = next(k for k in range(start, len(ids)) if ids[k] == USER_ID)
        assert end > start, f"empty assistant span at {j}"
        spans.append([start, end])
    return spans


def render_conversation_text(turns: list[tuple[str, dict | None]], final_user: str) -> str:
    """Exact rendering matching CuteAFD v5 GLM-5.3-Flash chat_template.jinja with clear_thinking=false."""
    parts = ["[gMASK]<sop><|system|>Reasoning Effort: Max"]
    for user_text, asst in turns:
        parts.append(f"<|user|>{user_text}")
        assert asst is not None
        reasoning = asst["reasoning"]
        content = asst["content"].strip()
        parts.append(f"<|assistant|><think>{reasoning}</think>{content}")
    parts.append(f"<|user|>{final_user}<|assistant|><think>")
    return "".join(parts)


def load_code_turn(prompt_idx: int, rep: int, prompts_index: dict, l3_index: dict) -> tuple[str, dict, dict]:
    p_meta = prompts_index[prompt_idx]
    p_file = CODE_PROMPTS_DIR / p_meta["file"]
    assert P.sha256_file(p_file) == p_meta["sha256"]
    p_doc = json.loads(p_file.read_text())
    rec = l3_index[(prompt_idx, rep)]
    assert rec["finish_reason"] == "stop" and not rec.get("error")
    tf = ANCHOR_BEST_TEXTS / rec["text_file"]
    assert P.sha256_file(tf) == rec["text_file_sha256"]
    with gzip.open(tf, "rt") as f:
        payload = json.load(f)
    client = P.stage0_client()
    user_msg = client.with_nonce(p_doc["messages"], rec["nonce"])[0]["content"]
    meta = {
        "source": "2026-11-16-anchor-best-L3",
        "request_id": rec["request_id"],
        "prompt_index": prompt_idx,
        "rep": rep,
        "completion_tokens": rec["completion_tokens"],
        "text_sha256": rec["text_file_sha256"],
    }
    return user_msg, {"reasoning": payload["reasoning"], "content": payload["content"]}, meta


def load_task_turn(unit_id: str, tasks_index: dict, items_index: dict) -> tuple[str, dict, dict]:
    rec = tasks_index[unit_id]
    assert rec["finish_class"] == "stop" and rec["status"] == "ok"
    it_meta = items_index[unit_id]
    it_path = MEASURED_ITEMS_DIR / it_meta["file"]
    assert P.sha256_file(it_path) == it_meta["file_sha256"]
    item = json.loads(it_path.read_text())
    tf_matches = sorted((ANCHOR_TASKS_DIR / "texts").glob(f"{unit_id}.*.json.gz"))
    assert len(tf_matches) == 1, f"expected 1 text archive for {unit_id}, got {tf_matches}"
    with gzip.open(tf_matches[0], "rt") as f:
        t_doc = json.load(f)
    turn0 = t_doc["turns"][0]
    client = P.stage0_client()
    user_msg = client.with_nonce(T.single_messages(item), rec["nonce"])[0]["content"]
    meta = {
        "source": "2026-11-10-anchor-single-rep0",
        "unit": unit_id,
        "completion_tokens": rec["completion_tokens"],
        "text_file": tf_matches[0].name,
        "text_sha256": P.sha256_file(tf_matches[0]),
    }
    return user_msg, {"reasoning": turn0["reasoning"], "content": turn0["content"]}, meta


def spread_positions_in_spans(spans: list[list[int]], total_positions: int = 64) -> list[int]:
    """Deterministically pick `total_positions` predicted token indices spread evenly across assistant spans."""
    all_pos = []
    for s, e in spans:
        # Avoid the first 4 tokens and last 2 tokens of a span so every position sits solidly inside assistant output
        lo, hi = min(s + 4, e - 1), max(s + 4, e - 2)
        all_pos.extend(range(lo, hi))
    assert len(all_pos) >= total_positions, f"not enough span tokens: {len(all_pos)}"
    n = len(all_pos)
    idxs = [int(round(k * (n - 1) / (total_positions - 1))) for k in range(total_positions)]
    chosen = sorted(set(all_pos[i] for i in idxs))
    assert len(chosen) == total_positions
    return chosen


def main() -> int:
    from tokenizers import Tokenizer

    if P.sha256_file(P.TOKENIZER) != P.TOKENIZER_SHA256:
        sys.exit("tokenizer.json SHA-256 mismatch")
    tok = Tokenizer.from_file(str(P.TOKENIZER))

    p_idx_raw = json.loads((CODE_PROMPTS_DIR / "L" / "index.json").read_text())["prompts"]
    prompts_index = {c["prompt_index"]: c for c in p_idx_raw if c["content"] == "code"}

    l3_raw = json.loads(ANCHOR_BEST_L3.read_text())["stages"][0]["requests"]
    l3_index = {(int(r["prompt_index"]), int(r["rep"])): r for r in l3_raw if not r.get("error")}

    tasks_reqs = [json.loads(line) for line in (ANCHOR_TASKS_DIR / "requests.jsonl").read_text().splitlines() if line.strip()]
    tasks_index = {r["unit"]: r for r in tasks_reqs if r.get("status") == "ok" and r.get("finish_class") == "stop"}

    items_raw = json.loads((MEASURED_ITEMS_DIR / "index.json").read_text())["items"]
    items_index = {f"{it['id']}-{it['length']}": it for it in items_raw}

    # Pick top 4 stop-finished 4k units per family by completion_tokens so assistant history dominates
    def top_units(family: str, k: int) -> list[str]:
        cand = [
            r for r in tasks_index.values()
            if r["family"] == family and r["length"] == "4k" and (r.get("score") or {}).get("correct") == (r.get("score") or {}).get("fields")
        ]
        cand.sort(key=lambda r: r["completion_tokens"] or 0, reverse=True)
        return [r["unit"] for r in cand[:k]]

    trace_top = top_units("trace", 4)
    ledger_top = top_units("ledger", 4)
    join_top = top_units("join", 2)

    CODE_FOLLOWUP = (
        "Audit all Python packages you implemented in the earlier turns of this session: "
        "list each package's public entry points, identify any subtle edge-case or type-contract "
        "inconsistency across turns, and give a concise verification checklist."
    )
    TASK_FOLLOWUP = (
        "Cross-check every ANSWER JSON object you produced across the earlier turns of this session. "
        "List the turn-by-turn ANSWER objects in chronological order and confirm whether every field "
        "satisfies its formatting and integer/string type rules."
    )

    specs = [
        {
            "id": "conv-00",
            "kind": "code-2turn",
            "turns": [("code", 1, 2), ("code", 3, 1)],
            "mid_turn": 1,
            "followup": CODE_FOLLOWUP,
        },
        {
            "id": "conv-01",
            "kind": "code-2turn",
            "turns": [("code", 1, 3), ("code", 2, 1)],
            "mid_turn": 1,
            "followup": CODE_FOLLOWUP,
        },
        {
            "id": "conv-02",
            "kind": "code-2turn",
            "turns": [("code", 3, 2), ("code", 6, 0)],
            "mid_turn": 1,
            "followup": CODE_FOLLOWUP,
        },
        {
            "id": "conv-03",
            "kind": "trace-4turn",
            "turns": [("task", u) for u in trace_top],
            "mid_turn": 2,
            "followup": TASK_FOLLOWUP,
        },
        {
            "id": "conv-04",
            "kind": "ledger-4turn",
            "turns": [("task", u) for u in ledger_top],
            "mid_turn": 2,
            "followup": TASK_FOLLOWUP,
        },
        {
            "id": "conv-05",
            "kind": "hybrid-4turn",
            "turns": [("task", join_top[0]), ("task", ledger_top[0]), ("task", trace_top[0]), ("code", 1, 1)],
            "mid_turn": 2,
            "followup": (
                "Synthesize this session: first restate the exact ANSWER JSON objects from Turns 1-3, "
                "then summarize the architecture and public API of the Python package from Turn 4."
            ),
        },
    ]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_entries = []

    for idx, sp in enumerate(specs):
        built_turns = []
        turn_metas = []
        for t_spec in sp["turns"]:
            if t_spec[0] == "code":
                u_txt, a_dict, meta = load_code_turn(t_spec[1], t_spec[2], prompts_index, l3_index)
            else:
                u_txt, a_dict, meta = load_task_turn(t_spec[1], tasks_index, items_index)
            built_turns.append((u_txt, a_dict))
            turn_metas.append(meta)

        # Build mid frontier (after `mid_turn` assistant replies + next user turn prompt)
        mid_k = sp["mid_turn"]
        mid_next_user = built_turns[mid_k][0]
        mid_rendered = render_conversation_text(built_turns[:mid_k], mid_next_user)
        mid_ids = tok.encode(mid_rendered, add_special_tokens=False).ids
        mid_spans = reply_spans(mid_ids)
        assert len(mid_spans) == mid_k

        # Build final frontier (after all assistant replies + final followup user prompt)
        full_rendered = render_conversation_text(built_turns, sp["followup"])
        full_ids = tok.encode(full_rendered, add_special_tokens=False).ids
        full_spans = reply_spans(full_ids)
        assert len(full_spans) == len(built_turns)

        # Verify prefix consistency: mid_ids must match full_ids up to the end of mid_next_user's `<|assistant|><think>`!
        assert full_ids[: len(mid_ids)] == mid_ids, f"{sp['id']}: mid_ids is not an exact prefix of full_ids!"

        # Validate cold_steps for both frontiers right now
        for tag, f_ids, f_spans in [("mid", mid_ids, mid_spans), ("final", full_ids, full_spans)]:
            _ = make_cold_steps(len(f_ids), f_spans, None, PREFILL_ROWS)
            steps64 = make_cold_steps(len(f_ids), f_spans, DECODE_ROWS, PREFILL_ROWS)
            assert any(s["decode"] for s in steps64) and not steps64[-1]["decode"]

        # Part B continuous decode-scoring trajectory across the entire multi-turn conversation
        score_from = full_spans[0][0]  # Start of Turn 0 assistant output
        score_positions = spread_positions_in_spans(full_spans, 64)
        assert all(score_from < p < len(full_ids) - 1 for p in score_positions)

        asst_tokens_mid = sum(e - s for s, e in mid_spans)
        asst_tokens_full = sum(e - s for s, e in full_spans)

        conv_doc = {
            "id": sp["id"],
            "index": idx,
            "kind": sp["kind"],
            "seed": P.SEED_BASE["turncheck_v2"] + idx * 100,
            "tokenizer_sha256": P.TOKENIZER_SHA256,
            "n_history_turns": len(built_turns),
            "turn_sources": turn_metas,
            "frontiers": {
                "mid": {
                    "after_turns": mid_k,
                    "n_tokens": len(mid_ids),
                    "assistant_tokens": asst_tokens_mid,
                    "assistant_fraction": round(asst_tokens_mid / len(mid_ids), 6),
                    "reply_spans": mid_spans,
                    "ids_sha256": P.sha256_text(json.dumps(mid_ids)),
                },
                "final": {
                    "after_turns": len(built_turns),
                    "n_tokens": len(full_ids),
                    "assistant_tokens": asst_tokens_full,
                    "assistant_fraction": round(asst_tokens_full / len(full_ids), 6),
                    "reply_spans": full_spans,
                    "ids_sha256": P.sha256_text(json.dumps(full_ids)),
                },
            },
            "part_b_decode_score": {
                "score_from": score_from,
                "verify_rows": DECODE_ROWS,
                "n_positions": len(score_positions),
                "score_positions": score_positions,
            },
            "full_ids": full_ids,
        }

        conv_file = OUT_DIR / f"{sp['id']}.json"
        P.write_json_atomic(conv_file, conv_doc)
        f_sha = P.sha256_file(conv_file)
        manifest_entries.append(
            {
                "id": sp["id"],
                "kind": sp["kind"],
                "file": conv_file.name,
                "file_sha256": f_sha,
                "n_history_turns": len(built_turns),
                "mid_tokens": len(mid_ids),
                "mid_assistant_tokens": asst_tokens_mid,
                "mid_assistant_fraction": round(asst_tokens_mid / len(mid_ids), 4),
                "final_tokens": len(full_ids),
                "final_assistant_tokens": asst_tokens_full,
                "final_assistant_fraction": round(asst_tokens_full / len(full_ids), 4),
                "part_b_positions": len(score_positions),
            }
        )
        print(
            f"{sp['id']} ({sp['kind']}): mid={len(mid_ids):,} tok ({asst_tokens_mid:,} asst, "
            f"{100*asst_tokens_mid/len(mid_ids):.1f}%), final={len(full_ids):,} tok ({asst_tokens_full:,} asst, "
            f"{100*asst_tokens_full/len(full_ids):.1f}%)"
        )

    index_doc = {
        "schema": "turncheck-v2-conversations-v1",
        "tokenizer_sha256": P.TOKENIZER_SHA256,
        "generator_sha256": P.sha256_file(__file__),
        "n_conversations": len(manifest_entries),
        "total_part_a_frontiers": len(manifest_entries) * 2,
        "total_part_b_positions": sum(e["part_b_positions"] for e in manifest_entries),
        "conversations": manifest_entries,
    }
    P.write_json_atomic(OUT_DIR / "index.json", index_doc)
    print(f"Wrote {OUT_DIR / 'index.json'} ({len(manifest_entries)} conversations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
