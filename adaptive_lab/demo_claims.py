"""Deterministic Claims Ledger demo fixtures (Cases A, B, C, D) on real NAB streams.

Builds four reproducible ledger sessions by running the real `exact_aggregate`
implementation (`exact_ops.compute_exact_aggregate`) on real NAB streams — zero
LLM calls, zero hardcoded NAB directory paths, and zero hardcoded dates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from prefab_ui.app import PrefabApp

try:
    from .benchmarks import bench_nab
    from .exact_ops import TS_FMT, compute_exact_aggregate
    from .provenance import CallLedger, verify_answer_against_ledger
    from .ui_prefab import render_claims_ledger
except ImportError:
    from benchmarks import bench_nab
    from exact_ops import TS_FMT, compute_exact_aggregate
    from provenance import CallLedger, verify_answer_against_ledger
    from ui_prefab import render_claims_ledger

DemoCase = Literal["A", "B", "C", "D"]

DEMO_D_CAPTION = (
    "Traces to its calls. The calls used the wrong range. "
    "Provenance does not check that."
)

MINIMAX_RESULTS_FILENAME = "qa_results_minimax-m3p1-flash_estimate_ok.json"
MINIMAX_CONDITION_KEY = "bucketed_exact_aggregate"
MINIMAX_Q_ID = "Q164"

# Stream for Cases A, B, C (T4-style two-median diff on the same real NAB stream as Case D)
DEFAULT_DEMO_STREAM = "realTraffic/occupancy_t4013.csv"


def _missing_nab_error(stream: str, exc: FileNotFoundError) -> dict[str, Any]:
    nab_root = bench_nab.resolve_nab_dir()
    expected_labels = nab_root / "labels" / "combined_windows.json"
    expected_csv = nab_root / "data" / stream.lstrip("/")
    expected_loc = str(expected_labels if not expected_labels.exists() else expected_csv)
    return {
        "error": "NAB_DATA_NOT_FOUND",
        "stream": stream,
        "expected_location": expected_loc,
        "env_var": bench_nab.NAB_DIR_ENV_VAR,
        "how_to_set": (
            f"Clone numenta/NAB (`git clone --depth 1 https://github.com/numenta/NAB.git {nab_root}`) "
            f"or set the {bench_nab.NAB_DIR_ENV_VAR} environment variable to an existing NAB checkout."
        ),
        "message": str(exc),
    }


def _load_minimax_q164_calls() -> tuple[str, list[dict[str, Any]], float]:
    """Read MiniMax C9 Q164 stream, executed median call ranges, and graded answer (read-only)."""
    results_path = Path(__file__).resolve().parent / "benchmarks" / MINIMAX_RESULTS_FILENAME
    if not results_path.exists():
        raise FileNotFoundError(
            f"Committed MiniMax results file not found at '{results_path}'."
        )
    data = json.loads(results_path.read_text(encoding="utf-8"))
    records = (data.get("records") or {}).get(MINIMAX_CONDITION_KEY) or []
    rec = next((r for r in records if r.get("id") == MINIMAX_Q_ID), None)
    if rec is None:
        raise RuntimeError(
            f"Record '{MINIMAX_Q_ID}' not found under '{MINIMAX_CONDITION_KEY}' in '{results_path}'."
        )

    streams = rec.get("streams") or []
    if not streams:
        raise RuntimeError(f"Record '{MINIMAX_Q_ID}' has no streams entry.")
    stream_rel = str(streams[0])

    median_calls: list[dict[str, Any]] = []
    for tc in rec.get("tool_calls") or []:
        if tc.get("tool") != "exact_aggregate":
            continue
        args = tc.get("args") or {}
        if str(args.get("op") or "").strip().lower() != "median":
            continue
        preview = str(tc.get("result_preview") or "")
        if "BUDGET EXHAUSTED" in preview.upper():
            continue
        try:
            parsed_preview = json.loads(preview)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed_preview, dict) and "error" not in parsed_preview:
            median_calls.append(
                {
                    "t_start": args.get("t_start"),
                    "t_end": args.get("t_end"),
                    "recorded_result": parsed_preview.get("result"),
                }
            )

    if len(median_calls) != 2:
        raise RuntimeError(
            f"Expected exactly 2 executed median calls in MiniMax C9 {MINIMAX_Q_ID}, "
            f"found {len(median_calls)}."
        )

    parsed_answer = rec.get("parsed")
    if not isinstance(parsed_answer, (int, float)):
        raise RuntimeError(f"Unexpected parsed answer in {MINIMAX_Q_ID}: {parsed_answer!r}")

    return stream_rel, median_calls, float(parsed_answer)


def _record_exact_median(
    ledger: CallLedger,
    *,
    session_id: str,
    nab_stream: bench_nab.NABStream,
    t_start: str,
    t_end: str,
) -> tuple[int, dict[str, Any]]:
    """Run real `compute_exact_aggregate(op='median')` and record it into `ledger`."""
    vals = [float(v) for v in nab_stream.values.tolist()]
    res = compute_exact_aggregate(
        nab_stream.timestamps,
        vals,
        stream_name=nab_stream.rel_path,
        op="median",
        t_start=t_start,
        t_end=t_end,
        threshold=None,
        structured_errors=True,
        include_extreme_timestamp=True,
    )
    cid = ledger.record_call(
        session_id=session_id,
        op="median",
        stream=nab_stream.rel_path,
        t_start=t_start,
        t_end=t_end,
        threshold=None,
        returned=res,
    )
    return cid, res


def build_demo_case(
    case: str,
    *,
    ledger: CallLedger | None = None,
) -> dict[str, Any]:
    """Populate a deterministic ledger session for demo case A, B, C, or D.

    Returns a spec dict with `stream`, `answer_text`, `claims`, `session_id`,
    `demo_caption`, `ledger`, and `verification`, OR a structured error dict if
    NAB data is missing or `case` is invalid.
    """
    norm_case = str(case or "").strip().upper()
    if norm_case not in ("A", "B", "C", "D"):
        return {
            "error": "INVALID_DEMO_CASE",
            "case": case,
            "valid_cases": ["A", "B", "C", "D"],
            "message": f"Unknown demo case '{case}'. Choose one of 'A', 'B', 'C', 'D'.",
        }

    active_ledger = ledger if ledger is not None else CallLedger()
    session_id = f"demo_claims_{norm_case}"
    active_ledger.clear(session_id)

    if norm_case in ("A", "B", "C"):
        try:
            nab_st = bench_nab.load_nab_stream(DEFAULT_DEMO_STREAM)
        except FileNotFoundError as exc:
            return _missing_nab_error(DEFAULT_DEMO_STREAM, exc)

        n_rows = len(nab_st.timestamps)
        n_first_20 = max(1, int(round(0.20 * n_rows)))
        n_last_10 = max(1, int(round(0.10 * n_rows)))

        early_t0 = nab_st.timestamps[0].strftime(TS_FMT)
        early_t1 = nab_st.timestamps[n_first_20 - 1].strftime(TS_FMT)
        late_t0 = nab_st.timestamps[n_rows - n_last_10].strftime(TS_FMT)
        late_t1 = nab_st.timestamps[-1].strftime(TS_FMT)

        cid_early, res_early = _record_exact_median(
            active_ledger,
            session_id=session_id,
            nab_stream=nab_st,
            t_start=early_t0,
            t_end=early_t1,
        )
        cid_late, res_late = _record_exact_median(
            active_ledger,
            session_id=session_id,
            nab_stream=nab_st,
            t_start=late_t0,
            t_end=late_t1,
        )

        m_early = float(res_early["result"])
        m_late = float(res_late["result"])
        diff_val = round(m_late - m_early, 2)

        if norm_case == "A":
            claims = [{"value": diff_val, "source_calls": [cid_late, cid_early], "how": "diff"}]
            answer_text = (
                f"In {nab_st.rel_path}, the difference between the late-window median "
                f"(call #{cid_late}) and the early-window median (call #{cid_early}) is {diff_val}."
            )
            demo_caption = None
        elif norm_case == "B":
            extra_unclaimed = 14.5
            claims = [{"value": diff_val, "source_calls": [cid_late, cid_early], "how": "diff"}]
            answer_text = (
                f"In {nab_st.rel_path}, the difference between the late-window median "
                f"(call #{cid_late}) and the early-window median (call #{cid_early}) is {diff_val}, "
                f"against an estimated seasonal baseline of {extra_unclaimed}."
            )
            demo_caption = None
        else:  # Case C: Mismatch
            stated_wrong = round(diff_val + 0.75, 2)
            claims = [{"value": stated_wrong, "source_calls": [cid_late, cid_early], "how": "diff"}]
            answer_text = (
                f"In {nab_st.rel_path}, the difference between the late-window median "
                f"(call #{cid_late}) and the early-window median (call #{cid_early}) is {stated_wrong}."
            )
            demo_caption = None

        verification = verify_answer_against_ledger(
            active_ledger,
            claims,
            answer_text=answer_text,
            session_id=session_id,
        )
        return {
            "case": norm_case,
            "stream": nab_st.rel_path,
            "answer_text": answer_text,
            "claims": claims,
            "session_id": session_id,
            "demo_caption": demo_caption,
            "ledger": active_ledger,
            "verification": verification,
        }

    # Case D: Reproduce MiniMax C9 Q164 dynamically from committed results JSON (read-only)
    stream_rel, median_calls, graded_answer = _load_minimax_q164_calls()
    try:
        nab_st = bench_nab.load_nab_stream(stream_rel)
    except FileNotFoundError as exc:
        return _missing_nab_error(stream_rel, exc)

    cid_1, res_1 = _record_exact_median(
        active_ledger,
        session_id=session_id,
        nab_stream=nab_st,
        t_start=str(median_calls[0]["t_start"]),
        t_end=str(median_calls[0]["t_end"]),
    )
    cid_2, res_2 = _record_exact_median(
        active_ledger,
        session_id=session_id,
        nab_stream=nab_st,
        t_start=str(median_calls[1]["t_start"]),
        t_end=str(median_calls[1]["t_end"]),
    )

    val_1 = float(res_1["result"])
    val_2 = float(res_2["result"])
    if {val_1, val_2} != {7.0, 8.53}:
        raise AssertionError(
            f"MiniMax C9 {MINIMAX_Q_ID} replay returned ({val_1}, {val_2}), expected {{7.0, 8.53}}."
        )

    # Order source_calls so v[0] - v[1] == 7.0 - 8.53 == -1.53
    if val_2 == 7.0 and val_1 == 8.53:
        cid_late, cid_early = cid_2, cid_1
    else:
        cid_late, cid_early = cid_1, cid_2

    claims = [{"value": graded_answer, "source_calls": [cid_late, cid_early], "how": "diff"}]
    answer_text = (
        f"In {nab_st.rel_path}, the difference between the late-window median "
        f"(call #{cid_late}) and the early-window median (call #{cid_early}) is {graded_answer}."
    )
    verification = verify_answer_against_ledger(
        active_ledger,
        claims,
        answer_text=answer_text,
        session_id=session_id,
    )
    if (
        not verification.get("all_claims_verified")
        or not verification.get("claims")
        or verification["claims"][0].get("status") != "verified"
    ):
        raise AssertionError(
            f"MiniMax C9 {MINIMAX_Q_ID} claim {graded_answer} failed to verify: {verification}"
        )

    return {
        "case": "D",
        "stream": nab_st.rel_path,
        "answer_text": answer_text,
        "claims": claims,
        "session_id": session_id,
        "demo_caption": DEMO_D_CAPTION,
        "ledger": active_ledger,
        "verification": verification,
    }


def render_claims_demo(
    case: DemoCase = "A",
    *,
    ledger: CallLedger | None = None,
) -> PrefabApp | dict[str, Any]:
    """Build deterministic demo case A/B/C/D and render the Claims Ledger Prefab UI."""
    built = build_demo_case(case, ledger=ledger)
    if "error" in built:
        return built
    return render_claims_ledger(
        stream=built["stream"],
        answer_text=built["answer_text"],
        claims=built["claims"],
        session_id=built["session_id"],
        ledger=built["ledger"],
        demo_caption=built["demo_caption"],
    )


def export_demo_html(
    case: DemoCase,
    out_path: str | Path,
) -> Path:
    """Export a deterministic demo case as a self-contained bundled HTML file (no network needed)."""
    rendered = render_claims_demo(case)
    if not isinstance(rendered, PrefabApp):
        raise RuntimeError(f"Cannot export demo case {case!r}: {rendered}")
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(rendered.html(renderer_mode="bundled"), encoding="utf-8")
    return dest
