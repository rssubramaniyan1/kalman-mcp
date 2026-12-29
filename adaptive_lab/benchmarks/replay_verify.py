"""Offline replay (Step 3): Does plain value tracing separate right from wrong on committed C9/C10/C11 runs?

Rebuilds a per-question `CallLedger` from stored tool calls and results in both
committed `*_estimate_ok.json` files (no LLM calls, read-only), and checks the
weaker value-tracing signal on numeric-answer questions (T2, T4, T5):
  Is the graded final answer's number present among that question's returned
  `exact_aggregate` values under the same decimal-rounding rule?

Run:
    .venv/bin/python adaptive_lab/benchmarks/replay_verify.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from adaptive_lab.provenance import (  # noqa: E402
    CallLedger,
    extract_numeric_value_from_returned,
    matches_at_claim_precision,
)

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
NUMERIC_TEMPLATES: tuple[str, ...] = ("T2", "T4", "T5")

_RAW_ANSWER_NUM_RE = re.compile(
    r'"answer"\s*:\s*"?([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"?'
)


def _extract_written_number_str(rec: dict[str, Any]) -> str | int | float | None:
    """Extract the numeric final answer preserving its written decimal precision when present."""
    if rec.get("truncated") or rec.get("declined"):
        return None
    reply = str(rec.get("reply") or "")
    matches = _RAW_ANSWER_NUM_RE.findall(reply)
    if matches:
        return matches[-1]
    parsed = rec.get("parsed")
    if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
        return parsed
    return None


def _rebuild_question_ledger(rec: dict[str, Any], session_id: str) -> CallLedger:
    ledger = CallLedger()
    for tc in rec.get("tool_calls") or []:
        if str(tc.get("tool") or "") != "exact_aggregate":
            continue
        args = tc.get("args") or {}
        prev = str(tc.get("result_preview") or "").strip()
        try:
            returned = json.loads(prev)
            if not isinstance(returned, dict):
                returned = {"error": prev}
        except json.JSONDecodeError:
            returned = {"error": prev}
        ledger.record_call(
            session_id=session_id,
            op=str(args.get("op") or ""),
            stream=args.get("stream"),
            t_start=args.get("t_start"),
            t_end=args.get("t_end"),
            threshold=args.get("threshold"),
            returned=returned,
        )
    return ledger


def analyze_file(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    model = str(data.get("model") or path.stem)
    records_by_cond = data.get("records") or {}
    rows: list[dict[str, Any]] = []

    for ck, clbl in EXACT_AGG_CONDITIONS:
        recs = records_by_cond.get(ck) or []
        if not recs:
            continue
        numeric_recs = [r for r in recs if r.get("template") in NUMERIC_TEMPLATES]
        non_numeric_n = len(recs) - len(numeric_recs)

        c_traced = 0
        c_untraced = 0
        w_traced = 0
        w_untraced = 0
        c_untraced_by_tpl: dict[str, int] = {}
        w_untraced_by_tpl: dict[str, int] = {}

        for rec in numeric_recs:
            if rec.get("not_runnable") or (rec.get("api_error") or (rec.get("error") and not rec.get("not_runnable"))):
                continue
            sid = f"{ck}:{rec['id']}"
            ledger = _rebuild_question_ledger(rec, sid)
            returned_nums = [
                ent["numeric_value"]
                for ent in ledger.list_calls(sid)
                if ent.get("numeric_value") is not None
            ]
            ans_val = _extract_written_number_str(rec)
            is_correct = bool(rec.get("correct")) and (not bool(rec.get("truncated"))) and (not bool(rec.get("declined")))
            traced = (
                ans_val is not None
                and any(matches_at_claim_precision(ans_val, rv) for rv in returned_nums)
            )
            tpl = str(rec.get("template") or "")
            if is_correct:
                if traced:
                    c_traced += 1
                else:
                    c_untraced += 1
                    c_untraced_by_tpl[tpl] = c_untraced_by_tpl.get(tpl, 0) + 1
            else:
                if traced:
                    w_traced += 1
                else:
                    w_untraced += 1
                    w_untraced_by_tpl[tpl] = w_untraced_by_tpl.get(tpl, 0) + 1

        n_eval = c_traced + c_untraced + w_traced + w_untraced
        tot_wrong = w_traced + w_untraced
        tot_correct = c_traced + c_untraced
        wrong_flagged_pct = (100.0 * w_untraced / tot_wrong) if tot_wrong > 0 else None
        correct_false_flag_pct = (100.0 * c_untraced / tot_correct) if tot_correct > 0 else None

        rows.append(
            {
                "condition_key": ck,
                "condition_label": clbl,
                "n": n_eval,
                "non_numeric_excluded": non_numeric_n,
                "correct_traced": c_traced,
                "correct_untraced": c_untraced,
                "wrong_traced": w_traced,
                "wrong_untraced": w_untraced,
                "wrong_flagged_untraced_pct": round(wrong_flagged_pct, 1) if wrong_flagged_pct is not None else None,
                "correct_falsely_flagged_untraced_pct": (
                    round(correct_false_flag_pct, 1) if correct_false_flag_pct is not None else None
                ),
                "correct_untraced_by_tpl": c_untraced_by_tpl,
                "wrong_untraced_by_tpl": w_untraced_by_tpl,
            }
        )

    return {"file": path.name, "model": model, "rows": rows}


def run_replay(paths: tuple[Path, ...] = DEFAULT_RESULT_FILES) -> str:
    lines: list[str] = [
        "### Offline Replay (Step 3): Value Tracing on Committed C9 / C10 / C11 Transcripts",
        "",
        "Scope: numeric-answer templates (`T2`, `T4`, `T5`, n=108 per condition; 131 non-numeric categorical/date/stream-choice questions `T1, T3, T6, T7, T8` excluded because they have no numeric graded answer).",
        "",
        "| Model | Condition | n | Correct & Traced | Correct & Untraced | Wrong & Traced | Wrong & Untraced | Wrong Flagged Untraced | Correct Falsely Flagged Untraced |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    notes: list[str] = []
    for p in paths:
        if not p.exists():
            lines.append(f"| `{p.name}` | MISSING | — | — | — | — | — | — | — |")
            continue
        res = analyze_file(p)
        short_m = res["model"].split("/")[-1]
        for r in res["rows"]:
            wf = (
                f"{r['wrong_flagged_untraced_pct']:.1f}% ({r['wrong_untraced']}/{r['wrong_traced'] + r['wrong_untraced']})"
                if r["wrong_flagged_untraced_pct"] is not None
                else "n/a (0 wrong)"
            )
            cf = (
                f"{r['correct_falsely_flagged_untraced_pct']:.1f}% ({r['correct_untraced']}/{r['correct_traced'] + r['correct_untraced']})"
                if r["correct_falsely_flagged_untraced_pct"] is not None
                else "n/a"
            )
            lines.append(
                f"| `{short_m}` | {r['condition_label']} | {r['n']} | {r['correct_traced']} | "
                f"{r['correct_untraced']} | {r['wrong_traced']} | {r['wrong_untraced']} | {wf} | {cf} |"
            )
            if r["correct_untraced_by_tpl"]:
                notes.append(
                    f"`{short_m}` {r['condition_label'].split()[0]}: correct-and-untraced breakdown={r['correct_untraced_by_tpl']}, "
                    f"wrong-and-untraced breakdown={r['wrong_untraced_by_tpl']}"
                )

    lines.append("")
    if notes:
        lines.append("Template breakdown of untraced cases:")
        for nt in notes:
            lines.append(f"- {nt}")
        lines.append("")
    lines.append(
        "CAVEAT: This replay tests value tracing only (whether the graded answer's key number appears directly "
        "among that question's returned tool values under the decimal-rounding rule), NOT the structured-claim "
        "path (`verify_answer` with explicit `source_calls` and `how='returned'|'diff'|'ratio'|'pct_change'|'sum'`). "
        "Because `T4` asks for a derived difference (`median(last 10%) - median(first 20%)`), almost all correct `T4` "
        "answers are falsely flagged under direct value tracing alone."
    )
    lines.append("")
    lines.append(run_t4_derived_replay(paths))
    return "\n".join(lines)


T4_WRONG_CAUSES: tuple[str, ...] = (
    "wrong range used",
    "wrong op used",
    "never called median",
    "truncated or no answer",
    "arithmetic slip",
    "other",
)


def _classify_wrong_t4_cause(rec: dict[str, Any], ans_val: str | int | float | None, ledger: CallLedger, sid: str) -> str:
    """Assign exactly one root cause to a wrong T4 answer."""
    if rec.get("truncated") or rec.get("declined") or ans_val is None:
        return "truncated or no answer"

    calls = ledger.list_calls(sid)
    attempted_ops = [str(c.get("op") or "").strip().lower() for c in calls]
    succeeded_medians = [
        float(c["numeric_value"])
        for c in calls
        if c.get("op") == "median" and c.get("numeric_value") is not None
    ]
    # Non-median/non-count ops called within the 6-call budget (e.g. count_above, mean, argmax)
    wrong_ops = [o for o in attempted_ops[:6] if o not in ("median", "count")]

    meta = rec.get("meta") or {}
    m_first = meta.get("median_first_20pct")
    m_last = meta.get("median_last_10pct")

    def _matches_val(v: float, target: Any) -> bool:
        if target is None:
            return False
        tf = float(target)
        return abs(v - tf) <= max(1e-5, 1e-4 * abs(tf))

    if len(succeeded_medians) == 0:
        if wrong_ops:
            return "wrong op used"
        return "never called median"

    if len(succeeded_medians) >= 2:
        has_first = any(_matches_val(v, m_first) for v in succeeded_medians)
        has_last = any(_matches_val(v, m_last) for v in succeeded_medians)
        if has_first and has_last:
            return "arithmetic slip"
        return "wrong range used"

    # Exactly 1 succeeded median (e.g., budget exhausted before 2nd median executed)
    only_v = succeeded_medians[0]
    if not (_matches_val(only_v, m_first) or _matches_val(only_v, m_last)):
        return "wrong range used"
    return "other"


def analyze_t4_file(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    model = str(data.get("model") or path.stem)
    records_by_cond = data.get("records") or {}
    rows: list[dict[str, Any]] = []

    for ck, clbl in EXACT_AGG_CONDITIONS:
        recs = [r for r in (records_by_cond.get(ck) or []) if r.get("template") == "T4"]
        if not recs:
            continue
        c_derived = 0
        c_untraced = 0
        w_derived = 0
        w_untraced = 0
        cause_counts: dict[str, int] = {k: 0 for k in T4_WRONG_CAUSES}
        derived_wrong_details: list[str] = []
        other_wrong_details: list[str] = []

        for rec in recs:
            if rec.get("not_runnable") or (rec.get("api_error") or (rec.get("error") and not rec.get("not_runnable"))):
                continue
            sid = f"t4:{ck}:{rec['id']}"
            ledger = _rebuild_question_ledger(rec, sid)
            median_vals = [
                float(ent["numeric_value"])
                for ent in ledger.list_calls(sid)
                if ent.get("op") == "median" and ent.get("numeric_value") is not None
            ]
            ans_val = _extract_written_number_str(rec)
            is_correct = bool(rec.get("correct")) and (not bool(rec.get("truncated"))) and (not bool(rec.get("declined")))

            derived_traced = False
            matched_pair: tuple[float, float] | None = None
            if ans_val is not None and len(median_vals) >= 2:
                for j in range(len(median_vals)):
                    for k in range(len(median_vals)):
                        if j == k:
                            continue
                        if matches_at_claim_precision(ans_val, median_vals[j] - median_vals[k]):
                            derived_traced = True
                            matched_pair = (median_vals[j], median_vals[k])
                            break
                    if derived_traced:
                        break

            if is_correct:
                if derived_traced:
                    c_derived += 1
                else:
                    c_untraced += 1
            else:
                cause = _classify_wrong_t4_cause(rec, ans_val, ledger, sid)
                cause_counts[cause] += 1
                if derived_traced:
                    w_derived += 1
                    derived_wrong_details.append(
                        f"{rec['id']}: ans={ans_val} == {matched_pair[0]} - {matched_pair[1]} "
                        f"(gt={rec.get('ground_truth')}, cause={cause})"
                    )
                else:
                    w_untraced += 1
                    if cause != "truncated or no answer":
                        other_wrong_details.append(
                            f"{rec['id']}: ans={ans_val}, gt={rec.get('ground_truth')}, cause={cause}, medians={median_vals}"
                        )

        rows.append(
            {
                "condition_key": ck,
                "condition_label": clbl,
                "n": c_derived + c_untraced + w_derived + w_untraced,
                "correct_derived_traced": c_derived,
                "correct_untraced": c_untraced,
                "wrong_derived_traced": w_derived,
                "wrong_untraced": w_untraced,
                "causes": cause_counts,
                "derived_wrong_details": derived_wrong_details,
                "other_wrong_details": other_wrong_details,
            }
        )

    return {"file": path.name, "model": model, "rows": rows}


def run_t4_derived_replay(paths: tuple[Path, ...] = DEFAULT_RESULT_FILES) -> str:
    lines: list[str] = [
        "### T4-Only Derived-Tracing Replay (`median call j - median call k`)",
        "",
        "| Model | Condition | n | Correct & Derived-Traced | Correct & Untraced | Wrong & Derived-Traced | Wrong & Untraced | Wrong Causes (wrong range / wrong op / never called median / trunc or no ans / arith slip / other) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    details: list[str] = []
    for p in paths:
        if not p.exists():
            continue
        res = analyze_t4_file(p)
        short_m = res["model"].split("/")[-1]
        for r in res["rows"]:
            cs = r["causes"]
            cause_str = (
                f"{cs['wrong range used']} / {cs['wrong op used']} / {cs['never called median']} / "
                f"{cs['truncated or no answer']} / {cs['arithmetic slip']} / {cs['other']}"
            )
            lines.append(
                f"| `{short_m}` | {r['condition_label']} | {r['n']} | "
                f"{r['correct_derived_traced']} | {r['correct_untraced']} | "
                f"{r['wrong_derived_traced']} | {r['wrong_untraced']} | {cause_str} |"
            )
            for d_item in r["derived_wrong_details"]:
                details.append(f"[DERIVED-TRACED & WRONG] `{short_m}` {r['condition_label'].split()[0]} {d_item}")
            for o_item in r["other_wrong_details"]:
                details.append(f"[NON-TRUNC WRONG] `{short_m}` {r['condition_label'].split()[0]} {o_item}")

    lines.append("")
    if details:
        lines.append("Non-truncated wrong T4 cases:")
        for d_line in details:
            lines.append(f"- {d_line}")
        lines.append("")
    lines.append("Derived-traced and wrong = answers a provenance check would certify even though they are wrong.")
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_replay())
