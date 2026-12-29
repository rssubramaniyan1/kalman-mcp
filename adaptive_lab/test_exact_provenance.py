"""Deterministic unit & regression tests for Phase 1: shared exact_ops, CallLedger, verify_answer, and validation."""

from __future__ import annotations

import inspect
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

try:
    from . import exact_ops, provenance, server
    from .benchmarks import bench_nab, bench_qa
except ImportError:
    import exact_ops
    import provenance
    import server
    from benchmarks import bench_nab, bench_qa


def _pre_refactor_reference_exact_aggregate(
    ts: list[datetime],
    vals: np.ndarray,
    rel_path: str,
    *,
    op: str,
    t_start: str | None = None,
    t_end: str | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Exact pre-refactor benchmark logic kept as a frozen regression oracle."""
    op_clean = str(op or "").strip().lower()
    if op_clean not in exact_ops.EXACT_AGG_OPS:
        return {"error": f"Unknown op '{op}'. Valid ops: {list(exact_ops.EXACT_AGG_OPS)}."}
    dt0 = exact_ops.parse_flexible_ts(t_start, is_end=False) if t_start else ts[0]
    dt1 = exact_ops.parse_flexible_ts(t_end, is_end=True) if t_end else ts[-1]
    idxs = [i for i, t in enumerate(ts) if dt0 <= t <= dt1]
    if not idxs:
        return {
            "error": (
                f"No samples between {dt0.strftime(exact_ops.TS_FMT)} and {dt1.strftime(exact_ops.TS_FMT)} "
                f"(stream covers {ts[0].strftime(exact_ops.TS_FMT)} to {ts[-1].strftime(exact_ops.TS_FMT)})."
            ),
            "stream": rel_path,
            "op": op_clean,
            "count": 0,
        }
    sub_vals = vals[idxs]
    out: dict[str, Any] = {
        "stream": rel_path,
        "op": op_clean,
        "t_start": ts[idxs[0]].strftime(exact_ops.TS_FMT),
        "t_end": ts[idxs[-1]].strftime(exact_ops.TS_FMT),
        "count": len(idxs),
    }
    if op_clean == "min":
        out["result"] = round(float(np.min(sub_vals)), 6)
    elif op_clean == "max":
        out["result"] = round(float(np.max(sub_vals)), 6)
    elif op_clean == "mean":
        out["result"] = round(float(np.mean(sub_vals)), 6)
    elif op_clean == "median":
        out["result"] = round(float(np.median(sub_vals)), 6)
    elif op_clean == "count":
        out["result"] = int(len(idxs))
    elif op_clean in ("count_above", "crossings_above"):
        if threshold is None:
            return {"error": f"Op '{op_clean}' requires numeric `threshold`."}
        thresh_f = float(threshold)
        out["threshold"] = thresh_f
        if op_clean == "count_above":
            out["result"] = int(np.sum(sub_vals > thresh_f))
        else:
            out["result"] = int(exact_ops.count_upward_crossings(sub_vals, thresh_f))
    elif op_clean == "argmax":
        hi_i = idxs[int(np.argmax(sub_vals))]
        out["result"] = ts[hi_i].strftime(exact_ops.TS_FMT)
        out["value"] = round(float(vals[hi_i]), 6)
    elif op_clean == "argmin":
        lo_i = idxs[int(np.argmin(sub_vals))]
        out["result"] = ts[lo_i].strftime(exact_ops.TS_FMT)
        out["value"] = round(float(vals[lo_i]), 6)
    return out


# ---------------------------------------------------------------------------
# Step 1: Shared exact_aggregate regression test (>= 30 answer-key cases)
# ---------------------------------------------------------------------------


def test_shared_exact_aggregate_matches_pre_refactor_across_30_plus_cases() -> None:
    """For >= 30 (stream, op, range) cases from qa_answer_key.json, shared exact_ops matches pre-refactor identically."""
    nab_dir = Path("/tmp/NAB")
    ak_path = Path(__file__).resolve().parent / "benchmarks" / "qa_answer_key.json"
    if not nab_dir.exists() or not ak_path.exists():
        pytest.skip("Local /tmp/NAB clone or qa_answer_key.json not present.")

    all_streams = bench_nab.load_nab_corpus(nab_dir)[0]
    streams_by_rel = {st.rel_path: st for st in all_streams}
    ak = json.loads(ak_path.read_text(encoding="utf-8"))
    questions = ak["questions"]

    cases: list[tuple[str, str, str | None, str | None, float | None]] = []
    for q in questions:
        rel = q["streams"][0]
        if rel not in streams_by_rel:
            continue
        tpl = q["template"]
        m = q.get("meta") or {}
        if tpl == "T1":
            cases.append((rel, "argmax" if m.get("extremum") == "max" else "argmin", None, None, None))
        elif tpl == "T2":
            cases.append((rel, "max" if m.get("kind") == "maximum" else "min", m["t0"], m["t1"], None))
        elif tpl == "T5":
            cases.append((rel, "mean", m["t0"], m["t1"], None))
            cases.append((rel, "count", m["t0"], m["t1"], None))
            cases.append((rel, "median", m["t0"], m["t1"], None))
        elif tpl == "T6":
            cases.append((rel, "count_above", m["t0"], m["t1"], float(m["p99_9"])))
        elif tpl == "T7":
            cases.append((rel, "crossings_above", None, None, float(m["p99"])))

    # Pick a diverse deterministic slice of 45 cases covering all 9 ops
    by_op: dict[str, list[tuple[str, str, str | None, str | None, float | None]]] = {}
    for c in cases:
        by_op.setdefault(c[1], []).append(c)
    selected: list[tuple[str, str, str | None, str | None, float | None]] = []
    for op_name in exact_ops.EXACT_AGG_OPS:
        selected.extend(by_op.get(op_name, [])[:5])
    assert len(selected) >= 35, f"Expected >=35 cases across all 9 ops, got {len(selected)}"

    for rel, op_name, t0, t1, thresh in selected:
        st = streams_by_rel[rel]
        ref = _pre_refactor_reference_exact_aggregate(
            st.timestamps, st.values, rel, op=op_name, t_start=t0, t_end=t1, threshold=thresh
        )
        shared = exact_ops.compute_exact_aggregate(
            st.timestamps,
            st.values,
            stream_name=rel,
            op=op_name,
            t_start=t0,
            t_end=t1,
            threshold=thresh,
            structured_errors=False,
            include_extreme_timestamp=False,
        )
        assert shared == ref, f"Mismatch on {(rel, op_name, t0, t1, thresh)}: shared={shared} vs ref={ref}"
        assert json.dumps(shared) == json.dumps(ref)


# ---------------------------------------------------------------------------
# Step 2: CallLedger + verify_answer unit tests
# ---------------------------------------------------------------------------


def test_ledger_bounds_and_eviction() -> None:
    """Ledger enforces max 200 calls/session and max 50 sessions, evicting oldest while call_id increments."""
    ledger = provenance.CallLedger(max_calls_per_session=200, max_sessions=50)
    for i in range(205):
        cid = ledger.record_call(
            session_id="s_main",
            op="mean",
            stream="preset:boss_fight_demo",
            t_start=0.0,
            t_end=10.0,
            threshold=None,
            returned={"op": "mean", "result": float(i)},
        )
        assert cid == i + 1
    assert len(ledger.list_calls("s_main")) == 200
    assert ledger.get_call("s_main", 1) is None  # oldest evicted
    assert ledger.get_call("s_main", 5) is None
    assert ledger.get_call("s_main", 6) is not None
    assert ledger.get_call("s_main", 205)["numeric_value"] == 204.0

    # Session eviction at max 50 sessions
    for s_idx in range(55):
        ledger.record_call(
            session_id=f"sess_{s_idx:02d}",
            op="count",
            stream="preset:boss_fight_demo",
            t_start=0.0,
            t_end=10.0,
            threshold=None,
            returned={"op": "count", "result": 10},
        )
    assert len(ledger.session_ids()) == 50
    assert ledger.get_call("s_main", 205) is None  # evicted as oldest
    assert ledger.get_call("sess_54", 1) is not None


def test_verify_answer_returned_pct_change_rounding_mismatch_unknown_and_unclaimed() -> None:
    """Covers every required verify_answer case: returned, pct_change, rounding pass/fail,
    wrong source_call -> mismatch, nonexistent call -> unknown_call, coincidental match
    without claim -> unclaimed_numbers, and dates/stream IDs excluded.
    """
    ledger = provenance.CallLedger()
    sid = "unit_verify"
    c1 = ledger.record_call(
        session_id=sid,
        op="mean",
        stream="realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv",
        t_start="2014-02-14 14:30:00",
        t_end="2014-02-20 00:00:00",
        threshold=None,
        returned={"op": "mean", "stream": "realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv", "result": 12.344},
    )
    c2 = ledger.record_call(
        session_id=sid,
        op="mean",
        stream="realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv",
        t_start="2014-02-21 00:00:00",
        t_end="2014-02-28 14:25:00",
        threshold=None,
        returned={"op": "mean", "stream": "realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv", "result": 15.43},
    )
    c3 = ledger.record_call(
        session_id=sid,
        op="max",
        stream="realTraffic/speed_7578.csv",
        t_start="2015-09-08 11:39:00",
        t_end="2015-09-17 14:05:00",
        threshold=None,
        returned={"op": "max", "stream": "realTraffic/speed_7578.csv", "result": 99.0},
    )
    assert (c1, c2, c3) == (1, 2, 3)

    # 1. Returned match + pct_change derivation + rounding pass (12.344 -> 12.34 at 2 dec; pct_change = +25.00% -> 25.0)
    res_ok = provenance.verify_answer_against_ledger(
        ledger,
        claims=[
            {"value": 12.34, "source_calls": [1], "how": "returned"},
            {"value": 25.0, "source_calls": [1, 2], "how": "pct_change"},
        ],
        answer_text=(
            "In realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv on 2014-02-26 22:05:00 "
            "(and speed_7578.csv), call #1 gave 12.34 and the change to call #2 was 25.0%."
        ),
        session_id=sid,
    )
    assert res_ok["all_claims_verified"] is True
    assert [c["status"] for c in res_ok["claims"]] == ["verified", "verified"]
    # Dates (2014-02-26, 22:05:00), stream IDs (24ae8d, 7578), and call refs (#1, #2) must NOT appear as unclaimed
    assert res_ok["unclaimed_numbers"] == []
    assert res_ok["note"] == (
        "Verified means each number traces to a tool call. "
        "It does not mean the answer addresses the question."
    )

    # 2. Rounding fail: 12.344 rounded to 2 decimals is 12.34, NOT 12.35
    res_round_fail = provenance.verify_answer_against_ledger(
        ledger,
        claims=[{"value": 12.35, "source_calls": [1], "how": "returned"}],
        session_id=sid,
    )
    assert res_round_fail["all_claims_verified"] is False
    assert res_round_fail["claims"][0]["status"] == "mismatch"
    assert res_round_fail["claims"][0]["recomputed"] == 12.344

    # 3. Wrong source_call -> mismatch (value 99.0 exists in call #3, but claim points to call #1 -> MUST mismatch!)
    res_wrong_src = provenance.verify_answer_against_ledger(
        ledger,
        claims=[{"value": 99.0, "source_calls": [1], "how": "returned"}],
        session_id=sid,
    )
    assert res_wrong_src["all_claims_verified"] is False
    assert res_wrong_src["claims"][0]["status"] == "mismatch"
    assert res_wrong_src["claims"][0]["recomputed"] == 12.344

    # 4. Nonexistent call_id -> unknown_call
    res_unk = provenance.verify_answer_against_ledger(
        ledger,
        claims=[{"value": 12.34, "source_calls": [999], "how": "returned"}],
        session_id=sid,
    )
    assert res_unk["all_claims_verified"] is False
    assert res_unk["claims"][0]["status"] == "unknown_call"
    assert res_unk["claims"][0]["missing_calls"] == [999]

    # 5. Coincidental match with NO claim stays in unclaimed_numbers (99.0 is in call #3, but unclaimed!)
    res_coinc = provenance.verify_answer_against_ledger(
        ledger,
        claims=[{"value": 12.34, "source_calls": [1], "how": "returned"}],
        answer_text="Baseline was 12.34 (call #1) and the peak was 99.0.",
        session_id=sid,
    )
    assert res_coinc["all_claims_verified"] is True
    assert res_coinc["unclaimed_numbers"] == [99.0]


def test_verify_answer_diff_ratio_and_sum() -> None:
    """Verify diff, ratio, and sum derivations against named ledger calls."""
    ledger = provenance.CallLedger()
    sid = "math_ops"
    ledger.record_call(session_id=sid, op="median", stream="s", t_start=0, t_end=10, threshold=None, returned={"op": "median", "result": 20.0})
    ledger.record_call(session_id=sid, op="max", stream="s", t_start=0, t_end=10, threshold=None, returned={"op": "max", "result": 50.0})
    res = provenance.verify_answer_against_ledger(
        ledger,
        claims=[
            {"value": 30.0, "source_calls": [2, 1], "how": "diff"},
            {"value": 2.5, "source_calls": [2, 1], "how": "ratio"},
            {"value": 70.0, "source_calls": [1, 2], "how": "sum"},
        ],
        session_id=sid,
    )
    assert res["all_claims_verified"] is True
    assert [c["status"] for c in res["claims"]] == ["verified", "verified", "verified"]


# ---------------------------------------------------------------------------
# Step 4: Server argument validation & opt-in include_extreme_timestamp
# ---------------------------------------------------------------------------


def test_server_exact_aggregate_validation_and_opt_in_extreme_timestamp() -> None:
    """Verify structured error rejections, ledger call_id, and include_extreme_timestamp in both states."""
    server._CALL_LEDGER.clear("val_test")
    bm = server.fetch_and_benchmark_stream("preset:boss_fight_demo")
    bm_id = bm["benchmark_id"]

    # Confirm no question_hint parameter exists
    assert "question_hint" not in inspect.signature(server.exact_aggregate).parameters
    assert "question_hint" not in inspect.signature(exact_ops.compute_exact_aggregate).parameters

    # 1. Range outside stream -> structured error with valid start, end, count
    err_oob = server.exact_aggregate(
        op="max", t_start=900.0, t_end=1000.0, benchmark_id=bm_id, session_id="val_test"
    )
    assert err_oob["error"] == "RANGE_OUTSIDE_STREAM"
    assert err_oob["valid"]["start"] == 0.0 and err_oob["valid"]["end"] == 249.0 and err_oob["valid"]["count"] == 250
    assert err_oob["call_id"] == 1

    # 2. Inverted range (t_start > t_end) -> structured error with valid start, end, count
    err_inv = server.exact_aggregate(
        op="mean", t_start=150.0, t_end=50.0, benchmark_id=bm_id, session_id="val_test"
    )
    assert err_inv["error"] == "INVERTED_RANGE"
    assert err_inv["valid"]["count"] == 250 and "start" in err_inv["valid"] and "end" in err_inv["valid"]
    assert err_inv["call_id"] == 2

    # 3. count_above and crossings_above without threshold -> names missing field 'threshold'
    for op_req in ("count_above", "crossings_above"):
        err_th = server.exact_aggregate(op=op_req, benchmark_id=bm_id, session_id="val_test")
        assert err_th["error"] == "MISSING_THRESHOLD"
        assert "threshold" in err_th["message"].lower()
        assert err_th["valid"]["missing_field"] == "threshold"

    # 4. Unknown op -> returns valid ops list
    err_op = server.exact_aggregate(op="stddev", benchmark_id=bm_id, session_id="val_test")
    assert err_op["error"] == "INVALID_OP"
    assert err_op["valid"]["ops"] == list(exact_ops.EXACT_AGG_OPS)

    # 5. Opt-in include_extreme_timestamp: server default ON (True) vs explicit OFF (False)
    max_on = server.exact_aggregate(op="max", benchmark_id=bm_id, session_id="val_test")
    min_on = server.exact_aggregate(op="min", benchmark_id=bm_id, session_id="val_test")
    assert "timestamp" in max_on and "timestamp" in min_on
    assert "call_id" in max_on and "call_id" in min_on

    max_off = server.exact_aggregate(
        op="max", benchmark_id=bm_id, include_extreme_timestamp=False, session_id="val_test"
    )
    min_off = server.exact_aggregate(
        op="min", benchmark_id=bm_id, include_extreme_timestamp=False, session_id="val_test"
    )
    assert "timestamp" not in max_off and "timestamp" not in min_off
    assert max_off["result"] == max_on["result"]
    assert min_off["result"] == min_on["result"]

    # 6. End-to-end server exact_aggregate -> verify_answer flow
    ver = server.verify_answer(
        claims=[
            {"value": max_on["result"], "source_calls": [max_on["call_id"]], "how": "returned"},
            {"value": round(max_on["result"] - min_on["result"], 4), "source_calls": [max_on["call_id"], min_on["call_id"]], "how": "diff"},
        ],
        answer_text=f"Peak {max_on['result']} (call #{max_on['call_id']}), range {round(max_on['result'] - min_on['result'], 4)}.",
        session_id="val_test",
    )
    assert ver["all_claims_verified"] is True
    assert ver["unclaimed_numbers"] == []
