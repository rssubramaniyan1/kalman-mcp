"""FastMCP 3.2+ (`fastmcp[apps]`) server: `kalman-adaptive-lab-mcp`.

Registers exactly 3 tools:
  1. fetch_and_benchmark_stream  — Live NOAA/USGS/JSON/CSV or preset fetch + Vanilla vs. NIS-Adaptive KF + compression
  2. manage_filter_profiles      — Local JSON CRUD with read-only permission guard, inspect_window zoom & cache hydration
  3. render_adaptive_dashboard   — Prefab UI (@mcp.tool(app=True)) proving Adaptive KF vs. Vanilla KF
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from prefab_ui.app import PrefabApp

try:
    from .data_loaders import load_time_series
    from .kalman_adaptive import FilterMode, run_adaptive_benchmark
    from .storage import StoreCorruptError, list_profile_ids, manage_profile, read_profile_or_none
    from .ui_prefab import build_adaptive_comparison_ui
except ImportError:
    from data_loaders import load_time_series
    from kalman_adaptive import FilterMode, run_adaptive_benchmark
    from storage import StoreCorruptError, list_profile_ids, manage_profile, read_profile_or_none
    from ui_prefab import build_adaptive_comparison_ui

# Bounded LRU cache (max 32 entries) keyed strictly by explicit benchmark_id
MAX_CACHE_ENTRIES = 32
_BENCHMARK_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_BENCHMARK_COUNTER = 0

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


def _cache_full_benchmark(full_result: dict[str, Any]) -> str:
    global _BENCHMARK_COUNTER
    _BENCHMARK_COUNTER += 1
    bm_id = f"bm_{_BENCHMARK_COUNTER:03d}"
    _BENCHMARK_CACHE[bm_id] = full_result
    _BENCHMARK_CACHE.move_to_end(bm_id)
    while len(_BENCHMARK_CACHE) > MAX_CACHE_ENTRIES:
        _BENCHMARK_CACHE.popitem(last=False)
    return bm_id


def _hydrate_payload_with_cached_timeline(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Attach server-side cached timeline ONLY on an explicit benchmark_id match."""
    if not isinstance(payload, dict) or "timeline" in payload:
        return payload
    bm_id = payload.get("benchmark_id")
    if not bm_id:
        return payload
    key = str(bm_id)
    cached = _BENCHMARK_CACHE.get(key)
    if cached is not None and isinstance(cached.get("timeline"), list):
        _BENCHMARK_CACHE.move_to_end(key)
        return {**payload, "timeline": cached["timeline"]}
    return payload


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
    caller_role: str = "readonly",
    approved: bool = False,
    t_start: float | None = None,
    t_end: float | None = None,
) -> dict[str, Any] | str:
    """Local JSON CRUD store (`adaptive_lab/profiles.json`) for calibrated filter profiles.

    Actions: 'create', 'read', 'update', 'delete', 'list', 'inspect_window' (read-only zoom
    into raw timeline points between `t_start` and `t_end` for any surprise or overflow range).
    Mutating actions require an authorized editor with explicit user approval; 'readonly' callers
    are blocked without modifying disk.
    """
    hydrated = (
        _hydrate_payload_with_cached_timeline(payload)
        if (action or "").strip().lower() in ("create", "update")
        else payload
    )
    result = manage_profile(
        action=action,
        profile_id=profile_id,
        payload=hydrated,
        caller_role=caller_role,
        approved=approved,
        t_start=t_start,
        t_end=t_end,
    )

    # Tell the caller at save time when the stored profile has no timeline, instead of
    # letting render_adaptive_dashboard / inspect_window fail on it later.
    if (
        isinstance(result, dict)
        and result.get("ok")
        and result.get("action") in ("create", "update")
        and not isinstance((result.get("profile") or {}).get("timeline"), list)
    ):
        bm_id = payload.get("benchmark_id") if isinstance(payload, dict) else None
        cause = (
            f"benchmark_id '{bm_id}' is no longer in the server cache (max {MAX_CACHE_ENTRIES} runs, "
            f"cleared on restart)"
            if bm_id
            else "payload has no benchmark_id"
        )
        result["warning"] = (
            f"No timeline attached — missing or evicted benchmark_id ({cause}). The profile was saved, "
            f"but inspect_window will return INVALID_PROFILE and render_adaptive_dashboard will show "
            f"empty charts. Next step: Re-run fetch_and_benchmark_stream and update '{profile_id}' "
            f"with the new result including its benchmark_id (or pass include_series=True)."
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


if __name__ == "__main__":
    mcp.run()
