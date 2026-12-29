"""Shared deterministic `exact_aggregate` computation and argument validation.

Imported by both the benchmark harness (`adaptive_lab/benchmarks/bench_qa.py`)
and the FastMCP server (`adaptive_lab/server.py`) so server and benchmark
execute the exact same math.

Benchmark callers pass `structured_errors=False, include_extreme_timestamp=False`
(the defaults) to preserve byte-identical output with committed C9/C10/C11 runs.
Server callers opt into `structured_errors=True, include_extreme_timestamp=True`.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Sequence

import numpy as np

TS_FMT = "%Y-%m-%d %H:%M:%S"

EXACT_AGG_OPS: tuple[str, ...] = (
    "min",
    "max",
    "mean",
    "median",
    "count",
    "count_above",
    "crossings_above",
    "argmax",
    "argmin",
)
THRESHOLD_REQUIRED_OPS: tuple[str, ...] = ("count_above", "crossings_above")


def parse_flexible_ts(s: str, *, is_end: bool = False) -> datetime:
    """Parse 'YYYY-MM-DD', 'YYYY-MM-DD HH:MM:SS', or ISO-8601 into naive datetime."""
    cleaned = str(s).strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1]
    if "T" in cleaned:
        cleaned = cleaned.replace("T", " ")
    if len(cleaned) == 10:
        cleaned = cleaned + (" 23:59:59" if is_end else " 00:00:00")
    dt = datetime.fromisoformat(cleaned)
    return dt.replace(tzinfo=None)


def count_upward_crossings(values: np.ndarray, threshold: float) -> int:
    """Count separate upward crossings strictly above `threshold` after being strictly below it."""
    crossings = 0
    was_below = False
    for v in values:
        vf = float(v)
        if vf < threshold:
            was_below = True
        elif vf > threshold and was_below:
            crossings += 1
            was_below = False
    return crossings


def _format_ts(ts_val: datetime | float | int) -> str | float:
    if isinstance(ts_val, datetime):
        return ts_val.strftime(TS_FMT)
    return float(ts_val)


def _parse_bound_for_axis(
    bound: str | float | int | datetime | None,
    *,
    is_datetime_axis: bool,
    default_val: datetime | float,
    is_end: bool,
) -> tuple[datetime | float | None, str | None]:
    if bound is None or (isinstance(bound, str) and not bound.strip()):
        return default_val, None
    if is_datetime_axis:
        if isinstance(bound, datetime):
            return bound.replace(tzinfo=None), None
        try:
            return parse_flexible_ts(str(bound), is_end=is_end), None
        except ValueError as exc:
            return None, str(exc)
    # Numeric time axis (e.g. float t or Unix epoch seconds from adaptive_lab timelines)
    if isinstance(bound, (int, float)) and not isinstance(bound, bool):
        bf = float(bound)
        if not math.isfinite(bf):
            return None, f"Non-finite numeric bound '{bound}'"
        return bf, None
    try:
        bf = float(str(bound).strip())
        if not math.isfinite(bf):
            return None, f"Non-finite numeric bound '{bound}'"
        return bf, None
    except ValueError:
        # Allow ISO timestamps if axis looks like epoch seconds
        try:
            return parse_flexible_ts(str(bound), is_end=is_end).timestamp(), None
        except ValueError as exc:
            return None, str(exc)


def validate_exact_aggregate_args(
    timestamps: Sequence[datetime | float | int],
    *,
    op: str,
    t_start: str | float | int | datetime | None = None,
    t_end: str | float | int | datetime | None = None,
    threshold: float | None = None,
) -> dict[str, Any] | None:
    """Validate arguments for `exact_aggregate`.

    Returns `None` when arguments are valid and match at least 1 sample, or a
    structured error dict `{"error": code, "message": str, "valid": {...}}`.
    """
    n = len(timestamps)
    if n == 0:
        return {
            "error": "EMPTY_STREAM",
            "message": "Target stream contains zero samples.",
            "valid": {"start": None, "end": None, "count": 0},
        }

    is_dt = isinstance(timestamps[0], datetime)
    axis_start = timestamps[0] if is_dt else float(timestamps[0])
    axis_end = timestamps[-1] if is_dt else float(timestamps[-1])
    valid_bounds = {
        "start": _format_ts(axis_start),
        "end": _format_ts(axis_end),
        "count": n,
    }

    op_clean = str(op or "").strip().lower()
    if op_clean not in EXACT_AGG_OPS:
        return {
            "error": "INVALID_OP",
            "message": f"Unknown op '{op}'. Must be one of {list(EXACT_AGG_OPS)}.",
            "valid": {"ops": list(EXACT_AGG_OPS)},
        }

    if op_clean in THRESHOLD_REQUIRED_OPS:
        if threshold is None:
            return {
                "error": "MISSING_THRESHOLD",
                "message": f"Op '{op_clean}' requires missing numeric field 'threshold'.",
                "valid": {
                    "missing_field": "threshold",
                    "required_for": list(THRESHOLD_REQUIRED_OPS),
                },
            }
        try:
            tf = float(threshold)
            if not math.isfinite(tf):
                raise ValueError("non-finite")
        except (TypeError, ValueError):
            return {
                "error": "INVALID_THRESHOLD",
                "message": f"Invalid numeric threshold '{threshold}' for op '{op_clean}'.",
                "valid": {"field": "threshold", "expected": "finite number"},
            }

    b0, err0 = _parse_bound_for_axis(
        t_start, is_datetime_axis=is_dt, default_val=axis_start, is_end=False
    )
    if err0 is not None or b0 is None:
        return {
            "error": "INVALID_TIMESTAMP",
            "message": f"Invalid t_start '{t_start}': {err0}.",
            "valid": {
                **valid_bounds,
                "formats": ["YYYY-MM-DD", "YYYY-MM-DD HH:MM:SS"] if is_dt else ["float"],
            },
        }

    b1, err1 = _parse_bound_for_axis(
        t_end, is_datetime_axis=is_dt, default_val=axis_end, is_end=True
    )
    if err1 is not None or b1 is None:
        return {
            "error": "INVALID_TIMESTAMP",
            "message": f"Invalid t_end '{t_end}': {err1}.",
            "valid": {
                **valid_bounds,
                "formats": ["YYYY-MM-DD", "YYYY-MM-DD HH:MM:SS"] if is_dt else ["float"],
            },
        }

    if b0 > b1:
        return {
            "error": "INVERTED_RANGE",
            "message": (
                f"t_start ({_format_ts(b0)}) is after t_end ({_format_ts(b1)}). "
                f"Valid stream bounds: {valid_bounds['start']} to {valid_bounds['end']} ({n} rows)."
            ),
            "valid": valid_bounds,
        }

    if b1 < axis_start or b0 > axis_end:
        return {
            "error": "RANGE_OUTSIDE_STREAM",
            "message": (
                f"Requested range [{_format_ts(b0)}, {_format_ts(b1)}] lies outside the stream "
                f"({valid_bounds['start']} to {valid_bounds['end']}, {n} rows)."
            ),
            "valid": valid_bounds,
        }

    has_any = any(b0 <= (t if is_dt else float(t)) <= b1 for t in timestamps)
    if not has_any:
        return {
            "error": "EMPTY_RANGE",
            "message": (
                f"No samples between {_format_ts(b0)} and {_format_ts(b1)} "
                f"(stream covers {valid_bounds['start']} to {valid_bounds['end']}, {n} rows)."
            ),
            "valid": valid_bounds,
        }

    return None


def compute_exact_aggregate(
    timestamps: Sequence[datetime | float | int],
    values: Sequence[float] | np.ndarray,
    *,
    stream_name: str,
    op: str,
    t_start: str | float | int | datetime | None = None,
    t_end: str | float | int | datetime | None = None,
    threshold: float | None = None,
    structured_errors: bool = False,
    include_extreme_timestamp: bool = False,
) -> dict[str, Any]:
    """Compute an exact aggregate statistic over `[t_start, t_end]` on a raw stream.

    Parameters
    ----------
    structured_errors:
        When False (benchmark default), returns the legacy `{"error": str}` shape for
        exact backward compatibility with committed C9/C10/C11 benchmark runs.
        When True (server default), returns `{"error": code, "message": str, "valid": {...}}`.
    include_extreme_timestamp:
        When False (benchmark default), `max` and `min` return only `result`.
        When True (server default), `max` and `min` also include `"timestamp"` of the extreme.
    """
    vals_arr = np.asarray(values, dtype=np.float64)
    if len(timestamps) != len(vals_arr):
        if structured_errors:
            return {
                "error": "LENGTH_MISMATCH",
                "message": f"timestamps ({len(timestamps)}) and values ({len(vals_arr)}) differ in length.",
                "valid": {"timestamps_len": len(timestamps), "values_len": len(vals_arr)},
            }
        return {"error": "timestamps and values differ in length."}

    if structured_errors:
        val_err = validate_exact_aggregate_args(
            timestamps, op=op, t_start=t_start, t_end=t_end, threshold=threshold
        )
        if val_err is not None:
            return val_err

    op_clean = str(op or "").strip().lower()
    if op_clean not in EXACT_AGG_OPS:
        return {"error": f"Unknown op '{op}'. Valid ops: {list(EXACT_AGG_OPS)}."}

    if len(timestamps) == 0:
        return {"error": f"Stream '{stream_name}' has no samples.", "stream": stream_name, "op": op_clean, "count": 0}

    is_dt = isinstance(timestamps[0], datetime)
    axis_start = timestamps[0] if is_dt else float(timestamps[0])
    axis_end = timestamps[-1] if is_dt else float(timestamps[-1])

    b0, err0 = _parse_bound_for_axis(t_start, is_datetime_axis=is_dt, default_val=axis_start, is_end=False)
    if err0 is not None or b0 is None:
        return {"error": f"Invalid timestamp bound: {err0}. Use 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS'."}
    b1, err1 = _parse_bound_for_axis(t_end, is_datetime_axis=is_dt, default_val=axis_end, is_end=True)
    if err1 is not None or b1 is None:
        return {"error": f"Invalid timestamp bound: {err1}. Use 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS'."}

    idxs = [i for i, t in enumerate(timestamps) if b0 <= (t if is_dt else float(t)) <= b1]
    if not idxs:
        return {
            "error": (
                f"No samples between {_format_ts(b0)} and {_format_ts(b1)} "
                f"(stream covers {_format_ts(axis_start)} to {_format_ts(axis_end)})."
            ),
            "stream": stream_name,
            "op": op_clean,
            "count": 0,
        }

    sub_vals = vals_arr[idxs]
    out: dict[str, Any] = {
        "stream": stream_name,
        "op": op_clean,
        "t_start": _format_ts(timestamps[idxs[0]]),
        "t_end": _format_ts(timestamps[idxs[-1]]),
        "count": len(idxs),
    }

    if op_clean == "min":
        lo_i = idxs[int(np.argmin(sub_vals))]
        out["result"] = round(float(vals_arr[lo_i]), 6)
        if include_extreme_timestamp:
            out["timestamp"] = _format_ts(timestamps[lo_i])
    elif op_clean == "max":
        hi_i = idxs[int(np.argmax(sub_vals))]
        out["result"] = round(float(vals_arr[hi_i]), 6)
        if include_extreme_timestamp:
            out["timestamp"] = _format_ts(timestamps[hi_i])
    elif op_clean == "mean":
        out["result"] = round(float(np.mean(sub_vals)), 6)
    elif op_clean == "median":
        out["result"] = round(float(np.median(sub_vals)), 6)
    elif op_clean == "count":
        out["result"] = int(len(idxs))
    elif op_clean in THRESHOLD_REQUIRED_OPS:
        if threshold is None:
            return {"error": f"Op '{op_clean}' requires numeric `threshold`."}
        try:
            thresh_f = float(threshold)
        except (TypeError, ValueError):
            return {"error": f"Invalid numeric threshold '{threshold}'."}
        out["threshold"] = thresh_f
        if op_clean == "count_above":
            out["result"] = int(np.sum(sub_vals > thresh_f))
        else:
            out["result"] = int(count_upward_crossings(sub_vals, thresh_f))
    elif op_clean == "argmax":
        hi_i = idxs[int(np.argmax(sub_vals))]
        out["result"] = _format_ts(timestamps[hi_i])
        out["value"] = round(float(vals_arr[hi_i]), 6)
    elif op_clean == "argmin":
        lo_i = idxs[int(np.argmin(sub_vals))]
        out["result"] = _format_ts(timestamps[lo_i])
        out["value"] = round(float(vals_arr[lo_i]), 6)

    return out
