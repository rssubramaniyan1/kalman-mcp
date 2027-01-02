"""FastMCP 3.2+ (`fastmcp[apps]`) server: `kalman-adaptive-lab-mcp`.

Registers 10 tools:
  1. fetch_and_benchmark_stream  — Live NOAA/USGS/JSON/CSV or preset fetch + Vanilla vs. NIS-Adaptive KF + compression
  2. manage_filter_profiles      — Local JSON CRUD with read-only permission guard, inspect_window zoom & cache hydration
  3. render_adaptive_dashboard   — Prefab UI (@mcp.tool(app=True)) proving Adaptive KF vs. Vanilla KF
  4. exact_aggregate             — Exact server-side aggregation over raw streams with validation + per-session call ledger
  5. verify_answer               — Deterministic claim verification recomputed strictly from named ledger calls
  6. render_claims_ledger        — Prefab UI (@mcp.tool(app=True)) inspecting claim provenance, certificates & ranges
  7. render_claims_demo          — Prefab UI (@mcp.tool(app=True)) deterministic demo fixtures (Cases A, B, C, D)
  8. pinned_summary              — Read-only ledger summary builder for pinned exact_aggregate call IDs
  9. render_investigation_board  — Prefab UI (@mcp.tool(app=True)) interactive read-only stream investigation board
 10. list_streams                — Read-only catalog of available NAB telemetry streams (path, rows, time span)
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import OrderedDict
from datetime import datetime
from typing import Annotated, Any, Literal

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import Middleware, MiddlewareContext
from fastmcp.tools.base import ToolResult
from prefab_ui.app import PrefabApp
from pydantic import Field

try:
    from .benchmarks import bench_nab
    from .data_loaders import load_time_series
    from .demo_claims import DemoCase, render_claims_demo as _render_claims_demo_view
    from .exact_ops import compute_exact_aggregate
    from .kalman_adaptive import FilterMode, run_adaptive_benchmark
    from .provenance import CallLedger, DEFAULT_SESSION_ID, VERIFICATION_NOTE, verify_answer_against_ledger
    from .storage import StoreCorruptError, list_profile_ids, manage_profile, read_profile_or_none
    from .ui_prefab import (
        build_adaptive_comparison_ui,
        render_claims_ledger as _render_claims_ledger_view,
        render_investigation_board as _render_investigation_board_view,
    )
except ImportError:
    from benchmarks import bench_nab
    from data_loaders import load_time_series
    from demo_claims import DemoCase, render_claims_demo as _render_claims_demo_view
    from exact_ops import compute_exact_aggregate
    from kalman_adaptive import FilterMode, run_adaptive_benchmark
    from provenance import CallLedger, DEFAULT_SESSION_ID, VERIFICATION_NOTE, verify_answer_against_ledger
    from storage import StoreCorruptError, list_profile_ids, manage_profile, read_profile_or_none
    from ui_prefab import (
        build_adaptive_comparison_ui,
        render_claims_ledger as _render_claims_ledger_view,
        render_investigation_board as _render_investigation_board_view,
    )

# Bounded LRU cache (max 32 entries) keyed strictly by explicit benchmark_id
MAX_CACHE_ENTRIES = 32
_BENCHMARK_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_BENCHMARK_COUNTER = 0
# Bounded per-session call ledger (max 200 calls/session, max 50 sessions, oldest evicted)
_CALL_LEDGER = CallLedger(max_calls_per_session=200, max_sessions=50)

# Server-side authority for profile writes: ONLY configurable via ADAPTIVE_LAB_ROLE env or --role CLI flag.
# Never exposed as an MCP tool argument. Default is strictly "reader".
ROLE_ENV_VAR = "ADAPTIVE_LAB_ROLE"
VALID_SERVER_ROLES: tuple[str, ...] = ("reader", "writer")
_SERVER_ROLE_OVERRIDE: str | None = None


def get_server_role() -> Literal["reader", "writer"]:
    """Return the active server-side permission role ('reader' or 'writer'), defaulting to 'reader'."""
    raw = _SERVER_ROLE_OVERRIDE if _SERVER_ROLE_OVERRIDE is not None else os.environ.get(ROLE_ENV_VAR, "reader")
    return "writer" if str(raw or "").strip().lower() == "writer" else "reader"

# Dynamic enum of available NAB stream paths built at server start from the NAB label index.
# Falls back to plain `str` if NAB is absent so the server still starts cleanly.
_AVAILABLE_NAB_STREAMS: tuple[str, ...] = bench_nab.list_nab_stream_names()
if _AVAILABLE_NAB_STREAMS:
    NABStreamParam = Literal[_AVAILABLE_NAB_STREAMS]  # type: ignore[valid-type]
    _DEFAULT_UI_STREAM: str = (
        bench_nab.DEFAULT_NAB_STREAM
        if bench_nab.DEFAULT_NAB_STREAM in _AVAILABLE_NAB_STREAMS
        else _AVAILABLE_NAB_STREAMS[0]
    )
else:
    NABStreamParam = str  # type: ignore[misc]
    _DEFAULT_UI_STREAM = bench_nab.DEFAULT_NAB_STREAM

_STREAM_PARAM_DESC = (
    "NAB telemetry stream path to inspect (call list_streams to browse all available streams with spans and row counts)."
)

mcp = FastMCP(
    "kalman-adaptive-lab-mcp",
    instructions=(
        "Kalman Adaptive Lab MCP server. Benchmark live oceanographic/seismic streams "
        "(NOAA ERDDAP CSV, NOAA NDBC Realtime2 .txt, USGS Earthquake GeoJSON, generic JSON/CSV) "
        "or built-in presets ('preset:boss_fight_demo', 'preset:regime_shift_demo', "
        "'preset:heteroscedastic_storm', 'preset:event_storm') via fetch_and_benchmark_stream, "
        "persist calibrated profiles or zoom into raw windows via manage_filter_profiles, "
        "and visualize results with render_adaptive_dashboard."
    ),
)

_ERROR_PREFIX_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,}:")


def _is_structured_error_result(result: ToolResult) -> bool:
    """Return True when a FastMCP ToolResult carries a structured error dict or coded error string."""
    if result.is_error:
        return True
    sc = result.structured_content
    unwrapped = sc["result"] if isinstance(sc, dict) and set(sc.keys()) == {"result"} else sc
    if isinstance(unwrapped, dict) and bool(unwrapped.get("error")):
        return True
    if isinstance(unwrapped, str) and bool(_ERROR_PREFIX_RE.match(unwrapped.strip())):
        return True
    if sc is None and result.content:
        for block in result.content:
            txt = getattr(block, "text", None)
            if not isinstance(txt, str):
                continue
            stripped = txt.strip()
            if _ERROR_PREFIX_RE.match(stripped):
                return True
            try:
                parsed = json.loads(stripped)
            except Exception:
                continue
            if isinstance(parsed, dict) and bool(parsed.get("error")):
                return True
    return False


class StructuredErrorFlagMiddleware(Middleware):
    """Flag every structured-error tool response with MCP `isError=True` while preserving its body."""

    async def on_call_tool(
        self,
        context: MiddlewareContext[Any],
        call_next: Any,
    ) -> ToolResult:
        result = await call_next(context)
        if isinstance(result, ToolResult) and not result.is_error and _is_structured_error_result(result):
            return ToolResult(
                content=result.content,
                structured_content=result.structured_content,
                meta=result.meta,
                is_error=True,
            )
        return result


mcp.add_middleware(StructuredErrorFlagMiddleware())


def _cache_full_benchmark(full_result: dict[str, Any]) -> str:
    global _BENCHMARK_COUNTER
    _BENCHMARK_COUNTER += 1
    bm_id = f"bm_{_BENCHMARK_COUNTER:03d}"
    _BENCHMARK_CACHE[bm_id] = full_result
    _BENCHMARK_CACHE.move_to_end(bm_id)
    while len(_BENCHMARK_CACHE) > MAX_CACHE_ENTRIES:
        _BENCHMARK_CACHE.popitem(last=False)
    return bm_id


def _hydrate_payload_with_cached_timeline(
    payload: dict[str, Any] | None,
    benchmark_id: str | None = None,
) -> dict[str, Any] | None:
    """Hydrate a profile payload from `_BENCHMARK_CACHE` ONLY on an explicit `benchmark_id` match.

    Merges the full cached benchmark (metrics, `token_compression`, `stream_summary`,
    `surprise_events`, `overflow_bucket`, `compact_packet`, `source_meta`, `timeline`,
    `total_samples`, `truncated`) as the base and overlays any explicit caller `payload`
    fields on top, so callers can save by `benchmark_id` reference without re-sending
    the benchmark dict or accidentally dropping `token_compression`.
    """
    bm_id = (
        str(benchmark_id).strip()
        if benchmark_id
        else (str(payload.get("benchmark_id")).strip() if isinstance(payload, dict) and payload.get("benchmark_id") else "")
    )
    if not bm_id:
        return payload
    cached = _BENCHMARK_CACHE.get(bm_id)
    if cached is not None and isinstance(cached.get("timeline"), list):
        _BENCHMARK_CACHE.move_to_end(bm_id)
        if isinstance(payload, dict):
            return {**cached, **payload, "benchmark_id": bm_id}
        return {**cached, "benchmark_id": bm_id}
    return payload


def _build_profile_receipt(
    *,
    action: str,
    profile_id: str,
    record: dict[str, Any],
    warning: str | None = None,
) -> dict[str, Any]:
    """Build a compact (<600 byte) receipt for profile create/update responses."""
    points = record.get("points")
    total_samples = record.get("total_samples", points)
    receipt: dict[str, Any] = {
        "ok": True,
        "action": action,
        "profile_id": profile_id,
    }
    for key in (
        "benchmark_id",
        "filter_mode",
        "vanilla_rmse",
        "adaptive_rmse",
        "rmse_improvement_pct",
    ):
        if record.get(key) is not None:
            receipt[key] = record[key]
    if points is not None:
        receipt["points"] = points
        if total_samples is not None and total_samples != points:
            receipt["total_samples"] = total_samples
            receipt["truncated"] = True
    receipt["timeline_attached"] = isinstance(record.get("timeline"), list) and len(record["timeline"]) > 0
    if warning:
        receipt["warning"] = warning
    return receipt


@mcp.tool()
def fetch_and_benchmark_stream(
    source_url: str,
    base_q: float = 0.05,
    r: float = 1.0,
    max_events: int = 8,
    nis_threshold: float = 3.84,
    value_col: str | None = None,
    max_points: int = 300,
    token_budget: int | None = None,
    include_compact_packet: bool = True,
    include_series: bool = False,
    filter_mode: FilterMode = "classifier",
) -> dict[str, Any] | str:
    """Fetch a live public telemetry stream or built-in preset, compare Vanilla KF vs. Adaptive KF,
    and return a compact LLM-ready summary + surprise windows + overflow_bucket + compact_packet.

    `filter_mode`:
      - `"classifier"` (default): causal surprise classifier (`glitch`, `shift`, `storm`, `ramp`,
        `storm+drift`) reporting both causal (0-tick lag) and confirmed (`lag1`) RMSEs.
      - `"two_tick"`: 2-tick NIS persistence Q-scaling filter.

    Full timelines are cached server-side for `render_adaptive_dashboard` and `inspect_window`
    so default LLM responses stay smaller than the verbose-JSON raw stream (not always smaller than
    compact CSV). Pass `include_series=True` only when the caller explicitly needs every raw
    timeline point inline.
    """
    try:
        series, source_meta = load_time_series(
            source_url=source_url,
            value_col=value_col,
            max_points=max_points,
        )
    except ValueError as exc:
        return str(exc)

    try:
        full_result = run_adaptive_benchmark(
            series,
            base_q=base_q,
            r=r,
            max_events=max_events,
            nis_threshold=nis_threshold,
            filter_mode=filter_mode,
            token_budget=token_budget,
            include_compact_packet=include_compact_packet,
            source_url=source_url.strip(),
        )
    except ValueError as exc:
        return (
            f"BENCHMARK_ERROR: {exc} "
            f"Next step: Ensure base_q > 0, r > 0, nis_threshold > 0, max_events >= 1, "
            f"filter_mode in ('classifier', 'two_tick'), and retry."
        )

    full_result["source_meta"] = source_meta
    total_samples = int(source_meta.get("total_rows", len(series)))
    is_truncated = bool(source_meta.get("truncated", total_samples > len(series)))
    full_result["total_samples"] = total_samples
    full_result["truncated"] = is_truncated
    if is_truncated:
        full_result["sample_window_note"] = (
            f"Showing last {len(series):,} of {total_samples:,} samples (capped by max_points={max_points})."
        )
    bm_id = _cache_full_benchmark(full_result)
    full_result["benchmark_id"] = bm_id

    if include_series:
        return full_result

    # Default compact response: omit full raw timeline & duplicate compressed_packet to protect LLM context
    compact_response = {
        k: v
        for k, v in full_result.items()
        if k not in ("timeline", "compressed_packet")
    }
    return compact_response


@mcp.tool()
def manage_filter_profiles(
    action: str,
    profile_id: str,
    payload: dict[str, Any] | None = None,
    benchmark_id: str | None = None,
    t_start: float | None = None,
    t_end: float | None = None,
    include_series: bool = False,
) -> dict[str, Any] | str:
    """Local JSON CRUD store (`adaptive_lab/profiles.json`) for calibrated filter profiles.

    Actions: 'create', 'read', 'update', 'delete', 'list', 'inspect_window' (read-only zoom
    into raw timeline points between `t_start` and `t_end` for any surprise or overflow range).

    Save by reference: for 'create' or 'update', pass `benchmark_id` from
    `fetch_and_benchmark_stream` instead of copying the benchmark dict into `payload` —
    the server attaches all cached metrics, token figures, and the timeline automatically
    and returns a short receipt (<600 bytes). For 'read', returns a compact summary by
    default; pass `include_series=True` only if the raw timeline array is needed.

    Write permissions are enforced strictly by server-side role (`ADAPTIVE_LAB_ROLE` / `--role`,
    default `reader`) and cannot be overridden via tool arguments.
    """
    act_norm = (action or "").strip().lower()
    server_role = get_server_role()
    is_writer = server_role == "writer"

    # If creating/updating strictly by benchmark_id reference (no payload), verify the ref exists
    # after permission check (let reader guard fire first if unauthorized).
    hydrated = payload
    if act_norm in ("create", "update"):
        hydrated = _hydrate_payload_with_cached_timeline(payload, benchmark_id=benchmark_id)
        if (
            is_writer
            and benchmark_id
            and (hydrated is None or not isinstance(hydrated, dict))
        ):
            return (
                f"BENCHMARK_NOT_FOUND: benchmark_id '{benchmark_id}' is not in the server cache "
                f"(cached: {list(_BENCHMARK_CACHE.keys())}). "
                f"Next step: Re-run fetch_and_benchmark_stream to obtain a fresh benchmark_id, then retry."
            )

    result = manage_profile(
        action=action,
        profile_id=profile_id,
        payload=hydrated,
        caller_role="editor" if is_writer else "readonly",
        approved=is_writer,
        t_start=t_start,
        t_end=t_end,
    )

    if not isinstance(result, dict) or not result.get("ok"):
        return result

    # Compact summary on read by default; attach series only when include_series=True
    if result.get("action") == "read":
        stored_prof = result.get("profile") or {}
        has_tl = isinstance(stored_prof.get("timeline"), list) and len(stored_prof["timeline"]) > 0
        if include_series:
            return {**result, "timeline_attached": has_tl}
        summary_prof = {
            k: v for k, v in stored_prof.items() if k not in ("timeline", "compressed_packet")
        }
        return {
            "ok": True,
            "action": "read",
            "profile_id": result["profile_id"],
            "timeline_attached": has_tl,
            "profile": summary_prof,
        }

    # Short receipt (<600 bytes) for create and update, with warning if timeline is absent
    if result.get("action") in ("create", "update"):
        saved_rec = result.get("profile") or {}
        warning: str | None = None
        if not isinstance(saved_rec.get("timeline"), list):
            bm_ref = benchmark_id or (payload.get("benchmark_id") if isinstance(payload, dict) else None)
            cause = (
                f"benchmark_id '{bm_ref}' evicted/missing from cache"
                if bm_ref
                else "no benchmark_id provided"
            )
            warning = (
                f"No timeline attached ({cause}). Next step: Re-run fetch_and_benchmark_stream "
                f"and update '{profile_id}' with its benchmark_id."
            )
        return _build_profile_receipt(
            action=str(result["action"]),
            profile_id=str(result["profile_id"]),
            record=saved_rec,
            warning=warning,
        )

    return result


@mcp.tool(app=True)
def render_adaptive_dashboard(profile_id: str) -> PrefabApp:
    """Render an interactive Prefab UI dashboard proving NIS-Adaptive KF vs. Vanilla KF."""
    try:
        profile = read_profile_or_none(profile_id)
    except StoreCorruptError as exc:
        raise ToolError(str(exc)) from exc

    if profile is None:
        existing = list_profile_ids()
        raise ToolError(
            f"NOT_FOUND: Profile '{profile_id}' was not found in profiles.json (existing IDs: {existing}). "
            f"Next step: Run fetch_and_benchmark_stream first, save it via manage_filter_profiles "
            f"(with editor approval), then re-run render_adaptive_dashboard."
        )
    hydrated = _hydrate_payload_with_cached_timeline(profile) or profile
    return build_adaptive_comparison_ui(hydrated)


def _resolve_server_stream(
    *,
    stream: str | None = None,
    benchmark_id: str | None = None,
    profile_id: str | None = None,
) -> tuple[str | None, list[datetime] | list[float] | None, list[float] | None, dict[str, Any] | None]:
    """Resolve raw `(timestamps, values)` from cached benchmark, saved profile, preset, or NAB stream."""
    # 1. Explicit benchmark_id in server cache
    if benchmark_id:
        cached = _BENCHMARK_CACHE.get(str(benchmark_id))
        if cached is not None and isinstance(cached.get("timeline"), list) and cached["timeline"]:
            _BENCHMARK_CACHE.move_to_end(str(benchmark_id))
            tl = cached["timeline"]
            return (
                str(cached.get("source_url") or benchmark_id),
                [float(row["t"]) for row in tl],
                [float(row["raw"]) for row in tl],
                None,
            )
        return None, None, None, {
            "error": "STREAM_NOT_FOUND",
            "message": f"benchmark_id '{benchmark_id}' not found in server cache.",
            "valid": {"cached_benchmarks": list(_BENCHMARK_CACHE.keys()), "profiles": list_profile_ids()},
        }

    # 2. Explicit profile_id in local store
    if profile_id:
        try:
            prof = read_profile_or_none(profile_id)
        except StoreCorruptError as exc:
            return None, None, None, {
                "error": "CORRUPT_STORE",
                "message": str(exc),
                "valid": {"cached_benchmarks": list(_BENCHMARK_CACHE.keys())},
            }
        if prof is not None:
            hydrated = _hydrate_payload_with_cached_timeline(prof) or prof
            tl = hydrated.get("timeline")
            if isinstance(tl, list) and tl:
                return (
                    str(hydrated.get("source_url") or profile_id),
                    [float(row["t"]) for row in tl],
                    [float(row["raw"]) for row in tl],
                    None,
                )
        return None, None, None, {
            "error": "STREAM_NOT_FOUND",
            "message": f"profile_id '{profile_id}' not found or has no timeline attached.",
            "valid": {"cached_benchmarks": list(_BENCHMARK_CACHE.keys()), "profiles": list_profile_ids()},
        }

    # 3. `stream` matching a cached benchmark_id, cached source_url, saved profile_id, or preset: name
    if stream:
        s_clean = str(stream).strip()
        if s_clean in _BENCHMARK_CACHE:
            return _resolve_server_stream(benchmark_id=s_clean)
        for bm_k in reversed(list(_BENCHMARK_CACHE.keys())):
            cached = _BENCHMARK_CACHE[bm_k]
            if str(cached.get("source_url") or "") == s_clean and isinstance(cached.get("timeline"), list) and cached["timeline"]:
                tl = cached["timeline"]
                return s_clean, [float(row["t"]) for row in tl], [float(row["raw"]) for row in tl], None
        if s_clean.startswith("preset:"):
            try:
                pts, _ = load_time_series(s_clean)
                return s_clean, [float(p["t"]) for p in pts], [float(p["value"]) for p in pts], None
            except ValueError as exc:
                return None, None, None, {
                    "error": "STREAM_NOT_FOUND",
                    "message": str(exc),
                    "valid": {"cached_benchmarks": list(_BENCHMARK_CACHE.keys()), "profiles": list_profile_ids()},
                }
        try:
            prof = read_profile_or_none(s_clean)
        except StoreCorruptError:
            prof = None
        if prof is not None:
            return _resolve_server_stream(profile_id=s_clean)
        # 3b. NAB relative CSV path (e.g. 'realTraffic/occupancy_t4013.csv')
        if s_clean.endswith(".csv") and "/" in s_clean:
            try:
                nab_st = bench_nab.load_nab_stream(s_clean)
                return nab_st.rel_path, nab_st.timestamps, [float(v) for v in nab_st.values.tolist()], None
            except FileNotFoundError as exc:
                return None, None, None, bench_nab.build_missing_nab_error(s_clean, exc)

    # 4. If exactly one benchmark is cached and no identifier was supplied, use it
    if not stream and len(_BENCHMARK_CACHE) == 1:
        only_id = next(iter(_BENCHMARK_CACHE.keys()))
        return _resolve_server_stream(benchmark_id=only_id)

    valid_nab = bench_nab.list_nab_stream_names()
    suggestions = bench_nab.suggest_similar_streams(str(stream or ""), valid_nab, limit=10) if valid_nab else []
    err_payload: dict[str, Any] = {
        "error": "STREAM_NOT_FOUND",
        "stream": stream,
        "message": (
            f"Could not resolve target stream ({stream!r}). Pass benchmark_id, profile_id, "
            f"or a valid NAB stream / 'preset:...' name."
        ),
        "valid": {"cached_benchmarks": list(_BENCHMARK_CACHE.keys()), "profiles": list_profile_ids()},
        "next_step": "Call list_streams to see all available stream paths, or pass a valid benchmark_id / profile_id.",
    }
    if suggestions:
        err_payload["suggestions"] = suggestions
    return None, None, None, err_payload


def _attach_error_next_step(err: dict[str, Any]) -> dict[str, Any]:
    """Ensure structured `exact_aggregate` error dicts include an actionable `next_step`."""
    if err.get("next_step"):
        return err
    if err.get("how_to_set"):
        return {**err, "next_step": str(err["how_to_set"])}
    code = str(err.get("error") or "")
    valid = err.get("valid") or {}
    if code == "MISSING_THRESHOLD":
        hint = "Provide a finite numeric value in 'threshold' and retry."
    elif code == "INVALID_THRESHOLD":
        hint = "Replace 'threshold' with a finite number (e.g. 10.0) and retry."
    elif code == "INVALID_OP":
        hint = f"Choose 'op' from {valid.get('ops')} and retry."
    elif code in ("INVALID_TIMESTAMP", "INVERTED_RANGE", "RANGE_OUTSIDE_STREAM", "EMPTY_RANGE"):
        hint = (
            f"Use timestamps inside [{valid.get('start')}, {valid.get('end')}] "
            f"with t_start <= t_end ({valid.get('count')} total readings)."
        )
    else:
        hint = "Check the stream name and arguments, then retry."
    return {**err, "next_step": hint}


@mcp.tool()
def exact_aggregate(
    op: str,
    t_start: str | float | None = None,
    t_end: str | float | None = None,
    threshold: float | str | None = None,
    stream: str | None = None,
    benchmark_id: str | None = None,
    profile_id: str | None = None,
    include_extreme_timestamp: bool = True,
    session_id: str | None = None,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Compute an exact server-side aggregate on a raw stream and record it in the session call ledger.

    Supported `op` values: `min`, `max`, `mean`, `median`, `count`, `count_above`
    (requires `threshold`), `crossings_above` (requires `threshold`), `argmax`, `argmin`.

    Returns a compact JSON dict including `call_id` (1, 2, 3...) for provenance tracking
    with `verify_answer`. When `include_extreme_timestamp=True` (server default), `max`
    and `min` also return `"timestamp"` of the extreme.
    """
    sid = (session_id or DEFAULT_SESSION_ID).strip() or DEFAULT_SESSION_ID

    # Normalize optional string threshold coming from UI inputs ("" -> None, "12.5" -> 12.5)
    norm_threshold: Any = threshold
    if isinstance(threshold, str):
        stripped_th = threshold.strip()
        if not stripped_th:
            norm_threshold = None
        else:
            try:
                norm_threshold = float(stripped_th)
            except ValueError:
                norm_threshold = stripped_th  # let exact_ops validator return INVALID_THRESHOLD

    resolved_name, ts_list, vals_list, res_err = _resolve_server_stream(
        stream=stream,
        benchmark_id=benchmark_id,
        profile_id=profile_id,
    )
    if res_err is not None or ts_list is None or vals_list is None or resolved_name is None:
        err_out = _attach_error_next_step(
            dict(res_err or {"error": "STREAM_NOT_FOUND", "message": "Unable to resolve stream.", "valid": {}})
        )
        call_id = _CALL_LEDGER.record_call(
            session_id=sid,
            op=op,
            stream=stream or benchmark_id or profile_id,
            t_start=t_start,
            t_end=t_end,
            threshold=norm_threshold,
            returned=err_out,
        )
        if raise_on_error:
            raise ToolError(
                f"{err_out['error']}: {err_out.get('message', '')} Next step: {err_out.get('next_step', '')}"
            )
        return {**err_out, "call_id": call_id, "session_id": sid}

    result = compute_exact_aggregate(
        ts_list,
        vals_list,
        stream_name=resolved_name,
        op=op,
        t_start=t_start,
        t_end=t_end,
        threshold=norm_threshold,
        structured_errors=True,
        include_extreme_timestamp=include_extreme_timestamp,
    )
    if "error" in result:
        result = _attach_error_next_step(result)
    else:
        total_rows = len(ts_list)
        if total_rows > 0 and isinstance(result.get("count"), int):
            result = {
                **result,
                "stream_rows": total_rows,
                "share_pct": round((100.0 * result["count"]) / float(total_rows), 1),
            }

    call_id = _CALL_LEDGER.record_call(
        session_id=sid,
        op=op,
        stream=resolved_name,
        t_start=t_start,
        t_end=t_end,
        threshold=norm_threshold,
        returned=result,
    )
    if raise_on_error and "error" in result:
        raise ToolError(
            f"{result['error']}: {result.get('message', '')} Next step: {result.get('next_step', '')}"
        )
    return {**result, "call_id": call_id, "session_id": sid}


@mcp.tool()
def verify_answer(
    claims: list[dict[str, Any]],
    answer_text: str = "",
    session_id: str | None = None,
) -> dict[str, Any]:
    """Verify numeric claims strictly by recomputing from named `exact_aggregate` ledger calls.

    Each claim must have `{"value": number, "source_calls": [call_ids], "how": op}`, where
    `how` is one of `"returned"`, `"diff"` (`a - b`), `"ratio"` (`a / b`),
    `"pct_change"` (`(new - old) / old * 100`), or `"sum"`.

    Tolerance: a claim passes if it equals the recomputed value after rounding the
    recomputed value to the number of decimal places the claim was written with.
    The server never searches the ledger for an unclaimed value that happens to match.
    """
    return verify_answer_against_ledger(
        _CALL_LEDGER,
        claims,
        answer_text=answer_text,
        session_id=session_id,
    )


@mcp.tool()
def list_streams() -> dict[str, Any]:
    """List all available NAB telemetry stream paths with row counts and time spans (read-only)."""
    nab_root = bench_nab.resolve_nab_dir()
    try:
        items = bench_nab.list_nab_streams_metadata(nab_root)
    except FileNotFoundError as exc:
        return bench_nab.build_missing_nab_error("", exc, nab_dir=nab_root)
    return {
        "nab_dir": str(nab_root),
        "count": len(items),
        "streams": items,
    }


@mcp.tool(app=True)
def render_claims_ledger(
    stream: Annotated[NABStreamParam, Field(description=_STREAM_PARAM_DESC)] = _DEFAULT_UI_STREAM,
    answer_text: Annotated[
        str,
        Field(description="Answer text containing the numeric claims to audit against the ledger."),
    ] = "",
    claims: Annotated[
        list[dict[str, Any]] | None,
        Field(description="Structured claims list: [{value, source_calls, how}]."),
    ] = None,
    session_id: Annotated[
        str | None,
        Field(
            description="Optional. The session whose recorded calls the claims refer to. Leave blank for the default session."
        ),
    ] = None,
) -> PrefabApp | dict[str, Any]:
    """Render the Prefab Claims Ledger UI verifying claims strictly against the session call ledger."""
    return _render_claims_ledger_view(
        stream=stream,
        answer_text=answer_text,
        claims=list(claims or []),
        session_id=session_id,
        ledger=_CALL_LEDGER,
    )


@mcp.tool()
def pinned_summary(
    session_id: str,
    call_ids: list[int],
) -> dict[str, Any]:
    """Read-only summary builder for pinned `exact_aggregate` findings, constructed strictly from the server ledger.

    Ignores unknown or non-integer call IDs and never accepts or echoes client-supplied values.
    Output contains only call IDs, stored call arguments, and stored returned values (no raw rows).
    """
    sid = (session_id or DEFAULT_SESSION_ID).strip() or DEFAULT_SESSION_ID
    included_ids: list[int] = []
    ignored_ids: list[Any] = []
    seen: set[int] = set()
    lines: list[str] = [f"Pinned ledger findings (session={sid}):"]

    for raw_cid in call_ids or []:
        if isinstance(raw_cid, bool):
            ignored_ids.append(raw_cid)
            continue
        try:
            cid = int(raw_cid)
        except (TypeError, ValueError):
            ignored_ids.append(raw_cid)
            continue
        if cid in seen:
            continue
        entry = _CALL_LEDGER.get_call(sid, cid)
        if entry is None:
            ignored_ids.append(cid)
            continue
        seen.add(cid)
        included_ids.append(cid)
        ret = entry.get("returned") or {}
        ret_parts: list[str] = []
        for k in ("result", "value", "timestamp", "count", "error"):
            if k in ret and ret[k] is not None:
                ret_parts.append(f"{k}={ret[k]}")
        ret_str = ", ".join(ret_parts) if ret_parts else "none"
        thresh_str = f", threshold={entry['threshold']}" if entry.get("threshold") is not None else ""
        lines.append(
            f"- call #{cid}: op={entry.get('op')}, stream={entry.get('stream')}, "
            f"t_start={entry.get('t_start')}, t_end={entry.get('t_end')}{thresh_str} -> {ret_str}"
        )

    if not included_ids:
        lines.append("- No recorded calls found in this session for the requested call IDs.")

    return {
        "session_id": sid,
        "included_call_ids": included_ids,
        "ignored_call_ids": ignored_ids,
        "summary": "\n".join(lines),
        "note": VERIFICATION_NOTE,
    }


@mcp.tool(app=True)
def render_claims_demo(
    case: DemoCase = "A",
) -> PrefabApp | dict[str, Any]:
    """Render a deterministic Claims Ledger demo fixture on real NAB streams (case 'A', 'B', 'C', or 'D')."""
    return _render_claims_demo_view(case=case, ledger=_CALL_LEDGER)


@mcp.tool(app=True)
def render_investigation_board(
    stream: Annotated[NABStreamParam, Field(description=_STREAM_PARAM_DESC)] = _DEFAULT_UI_STREAM,
    session_id: Annotated[
        str | None,
        Field(description="Optional. Label for this board's call log. Leave blank to start a new one."),
    ] = None,
) -> PrefabApp | dict[str, Any]:
    """Render the read-only Prefab Investigation Board for interactive exact querying and pinning."""
    return _render_investigation_board_view(
        stream=stream,
        session_id=session_id,
        ledger=_CALL_LEDGER,
    )


def main(argv: list[str] | None = None) -> None:
    global _SERVER_ROLE_OVERRIDE
    parser = argparse.ArgumentParser(description="Run the kalman-adaptive-lab-mcp FastMCP server.")
    parser.add_argument(
        "--role",
        choices=VALID_SERVER_ROLES,
        default=None,
        help=f"Server-side permission role (overrides {ROLE_ENV_VAR}; default: reader).",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default="stdio",
        help="MCP transport (default: stdio).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for HTTP transports (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port for HTTP transports (default: 8000).")
    args = parser.parse_args(argv)
    if args.role is not None:
        _SERVER_ROLE_OVERRIDE = args.role
        os.environ[ROLE_ENV_VAR] = args.role
    if args.transport == "stdio":
        mcp.run()
    else:
        mcp.run(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
