"""Offline replay (Step 5): Would server-side argument validation have caught recorded C9/C10/C11 errors?

Runs every stored `exact_aggregate` tool call from both committed `*_estimate_ok.json`
files through `adaptive_lab.exact_ops.validate_exact_aggregate_args` against the real
NAB stream timestamps (no LLM calls, read-only).

Run:
    .venv/bin/python adaptive_lab/benchmarks/replay_arg_errors.py --nab-dir /tmp/NAB
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from adaptive_lab.benchmarks import bench_nab  # noqa: E402
from adaptive_lab.exact_ops import validate_exact_aggregate_args  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_RESULT_FILES: tuple[Path, ...] = (
    BENCH_DIR / "qa_results_deepseek-v4p1-flash_estimate_ok.json",
    BENCH_DIR / "qa_results_minimax-m3p1-flash_estimate_ok.json",
)
EXACT_AGG_CONDITIONS: tuple[tuple[str, str], ...] = (
    ("bucketed_exact_aggregate", "C9 (Bucketed + exact_aggregate)"),
    ("packet_exact_aggregate", "C10 (Packet + exact_aggregate)"),
    ("metadata_exact_aggregate", "C11 (Metadata + exact_aggregate)"),
)

_RANGE_CODES = {"INVERTED_RANGE", "RANGE_OUTSIDE_STREAM", "EMPTY_RANGE", "INVALID_TIMESTAMP"}
_OP_CODES = {"INVALID_OP"}
_THRESH_CODES = {"MISSING_THRESHOLD", "INVALID_THRESHOLD"}


def _resolve_stream_timestamps(
    stream_arg: str | None,
    question_streams: list[str],
    streams_by_rel: dict[str, Any],
) -> list[Any] | None:
    cand = (stream_arg or "").strip()
    if cand:
        if cand in streams_by_rel:
            return streams_by_rel[cand].timestamps
        matches = [st for rel, st in streams_by_rel.items() if rel.endswith(cand) or Path(rel).name == cand]
        if len(matches) == 1:
            return matches[0].timestamps
    if len(question_streams) == 1 and question_streams[0] in streams_by_rel:
        return streams_by_rel[question_streams[0]].timestamps
    return None


def analyze_file(path: Path, streams_by_rel: dict[str, Any]) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    model = str(data.get("model") or path.stem)
    records_by_cond = data.get("records") or {}
    rows: list[dict[str, Any]] = []

    for ck, clbl in EXACT_AGG_CONDITIONS:
        recs = records_by_cond.get(ck) or []
        if not recs:
            continue
        total_calls = 0
        rejected_calls = 0
        by_cat = {"range": 0, "op": 0, "threshold": 0, "other": 0}
        wrong_qs_total = 0
        wrong_qs_with_rejected = 0
        rejected_examples: list[dict[str, Any]] = []

        for rec in recs:
            if rec.get("not_runnable") or (rec.get("api_error") or (rec.get("error") and not rec.get("not_runnable"))):
                continue
            is_correct = bool(rec.get("correct")) and (not bool(rec.get("truncated"))) and (not bool(rec.get("declined")))
            if not is_correct:
                wrong_qs_total += 1

            q_had_rejected = False
            q_streams = list(rec.get("streams") or [])
            for tc in rec.get("tool_calls") or []:
                if str(tc.get("tool") or "") != "exact_aggregate":
                    continue
                total_calls += 1
                args = tc.get("args") or {}
                ts_list = _resolve_stream_timestamps(args.get("stream"), q_streams, streams_by_rel)
                if ts_list is None:
                    # Unknown stream argument
                    rejected_calls += 1
                    by_cat["other"] += 1
                    q_had_rejected = True
                    rejected_examples.append(
                        {"id": rec["id"], "template": rec["template"], "correct": is_correct, "code": "UNKNOWN_STREAM", "args": args}
                    )
                    continue

                err = validate_exact_aggregate_args(
                    ts_list,
                    op=str(args.get("op") or ""),
                    t_start=args.get("t_start"),
                    t_end=args.get("t_end"),
                    threshold=args.get("threshold"),
                )
                if err is not None:
                    rejected_calls += 1
                    q_had_rejected = True
                    code = str(err.get("error") or "")
                    if code in _RANGE_CODES:
                        by_cat["range"] += 1
                    elif code in _OP_CODES:
                        by_cat["op"] += 1
                    elif code in _THRESH_CODES:
                        by_cat["threshold"] += 1
                    else:
                        by_cat["other"] += 1
                    rejected_examples.append(
                        {
                            "id": rec["id"],
                            "template": rec["template"],
                            "correct": is_correct,
                            "code": code,
                            "args": args,
                            "message": err.get("message"),
                        }
                    )

            if (not is_correct) and q_had_rejected:
                wrong_qs_with_rejected += 1

        rows.append(
            {
                "condition_key": ck,
                "condition_label": clbl,
                "total_calls": total_calls,
                "rejected_calls": rejected_calls,
                "by_category": by_cat,
                "wrong_questions_total": wrong_qs_total,
                "wrong_questions_with_rejected_call": wrong_qs_with_rejected,
                "rejected_examples": rejected_examples,
            }
        )

    return {"file": path.name, "model": model, "rows": rows}


def run_replay(
    nab_dir: Path | None = None,
    paths: tuple[Path, ...] = DEFAULT_RESULT_FILES,
) -> str:
    resolved_nab_dir = bench_nab.resolve_nab_dir(nab_dir)
    all_streams = bench_nab.load_nab_corpus(resolved_nab_dir)[0]
    streams_by_rel = {st.rel_path: st for st in all_streams}

    lines: list[str] = [
        "### Offline Replay (Step 5): Server Argument Validation Against Recorded C9 / C10 / C11 Tool Calls",
        "",
        "| Model | Condition | Total Calls | Rejected Calls | Range | Op | Threshold | Wrong Qs w/ >=1 Rejected Call |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    all_examples: list[str] = []
    for p in paths:
        if not p.exists():
            lines.append(f"| `{p.name}` | MISSING | — | — | — | — | — | — |")
            continue
        res = analyze_file(p, streams_by_rel)
        short_m = res["model"].split("/")[-1]
        for r in res["rows"]:
            bc = r["by_category"]
            wq = f"{r['wrong_questions_with_rejected_call']}/{r['wrong_questions_total']}"
            lines.append(
                f"| `{short_m}` | {r['condition_label']} | {r['total_calls']} | {r['rejected_calls']} | "
                f"{bc['range']} | {bc['op']} | {bc['threshold']} | {wq} |"
            )
            for ex in r["rejected_examples"]:
                all_examples.append(
                    f"`{short_m}` {r['condition_label'].split()[0]} {ex['id']} ({ex['template']}, correct={ex['correct']}): "
                    f"`{ex['code']}` — {ex.get('message') or ex['args']}"
                )

    lines.append("")
    if all_examples:
        lines.append("Rejected calls detail:")
        for ex_line in all_examples:
            lines.append(f"- {ex_line}")
        lines.append("")
    lines.append(
        'CAVEAT: "caught" means the server would have returned a corrective error; '
        "it does not show the answer would have become correct."
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline replay of C9/C10/C11 calls through exact_ops validators.")
    parser.add_argument(
        "--nab-dir",
        type=Path,
        default=bench_nab.resolve_nab_dir(),
        help="Path to local numenta/NAB clone (default: $NAB_DIR or /tmp/NAB).",
    )
    args = parser.parse_args()
    print(run_replay(nab_dir=args.nab_dir))


if __name__ == "__main__":
    main()
