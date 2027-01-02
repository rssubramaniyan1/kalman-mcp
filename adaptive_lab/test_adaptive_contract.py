"""Deterministic pytest contract tests for `kalman-adaptive-lab-mcp` (zero LLM calls)."""

from __future__ import annotations

import asyncio
import json
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest
from fastmcp.exceptions import ToolError

try:
    from . import data_loaders, kalman_adaptive, server, storage, ui_prefab
except ImportError:
    import data_loaders
    import kalman_adaptive
    import server
    import storage
    import ui_prefab


class _FakeHTTPResponse:
    """Minimal context-manager mock for urllib.request.urlopen in offline tests."""

    def __init__(self, body: str, content_type: str = "text/plain") -> None:
        self._body = body.encode("utf-8")
        self.headers = {"Content-Type": content_type}

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_adaptive_beats_vanilla_on_regime_shift() -> None:
    """Two-tick NIS-Adaptive KF beats Vanilla KF on regime shifts, inflates q_scale > 1.5, and saves >70% tokens."""
    demo_series = kalman_adaptive.generate_regime_shift_demo(seed=42)
    result = kalman_adaptive.run_adaptive_benchmark(
        demo_series,
        base_q=0.05,
        r=1.0,
        max_events=8,
        nis_threshold=3.84,
        filter_mode="two_tick",
        source_url="preset:regime_shift_demo",
    )

    assert result["adaptive_rmse"] < result["vanilla_rmse"]
    assert result["rmse_improvement_pct"] > 20.0
    assert result["peak_q_scale"] > 1.5
    # Verify q_scale decays back down near 1.0x during the calm final plateau
    assert result["final_q_scale"] < 1.5

    # Token compression fields & >70% savings
    tc = result["token_compression"]
    assert tc["tokens_saved_pct"] > 70.0
    assert tc["compressed_tokens_est"] < tc["raw_tokens_est"]

    # Surprise windows are debounced, ranked by peak_nis descending, and within max_events
    events = result["surprise_events"]
    assert 1 <= len(events) <= 8
    assert result["stream_summary"]["returned_surprises"] == len(events)
    assert result["stream_summary"]["total_surprises"] >= len(events)
    peak_nis_vals = [ev["peak_nis"] for ev in events]
    assert peak_nis_vals == sorted(peak_nis_vals, reverse=True)
    for ev in events:
        assert ev["peak_nis"] > 3.84
        for req_key in (
            "t_start",
            "t_end",
            "t_peak",
            "raw_peak",
            "expected_at_peak",
            "peak_nis",
            "peak_q_scale",
            "duration_points",
        ):
            assert req_key in ev


def test_consecutive_spikes_debounced_into_single_window() -> None:
    """A step shift spiking for 3+ consecutive timestamps collapses into one window (duration_points >= 2)."""
    # Calm baseline at 10.0, then sustained sudden regime jump to 35.0 at t=30..59
    series: list[dict[str, float]] = []
    for t in range(60):
        val = 10.0 if t < 30 else 35.0
        series.append({"t": float(t), "value": val, "truth": val})

    result = kalman_adaptive.run_adaptive_benchmark(
        series,
        base_q=0.02,
        r=1.0,
        max_events=5,
        nis_threshold=3.84,
        source_url="test:step_shift",
    )

    # Confirm the raw timeline actually had >= 2 consecutive high-NIS points during the shift
    raw_flagged = [row["t"] for row in result["timeline"][1:] if row["nis"] > 3.84]
    assert len(raw_flagged) >= 2, f"Expected >=2 consecutive flagged steps, got {raw_flagged}"

    # Consecutive high-NIS timestamps must collapse into a SINGLE debounced window
    assert result["stream_summary"]["total_surprises"] == 1
    assert result["stream_summary"]["returned_surprises"] == 1
    assert len(result["surprise_events"]) == 1

    win = result["surprise_events"][0]
    assert win["duration_points"] >= 2
    assert win["t_start"] == 30.0
    assert win["t_end"] > win["t_start"]
    assert win["t_start"] <= win["t_peak"] <= win["t_end"]
    assert win["peak_nis"] > 3.84
    assert win["peak_q_scale"] > 1.5


def test_slow_drift_captured_in_summary_without_spikes() -> None:
    """A gentle linear ramp keeps NIS below threshold (total_surprises == 0) while net_drift captures the climb."""
    # Gentle +0.08/step climb over 150 steps -> +12.0 total drift without triggering chi2(1) > 3.84
    series = [{"t": float(t), "value": round(10.0 + 0.08 * t, 4)} for t in range(150)]
    result = kalman_adaptive.run_adaptive_benchmark(
        series,
        base_q=0.05,
        r=1.0,
        max_events=8,
        nis_threshold=3.84,
        source_url="test:slow_drift",
    )

    summary = result["stream_summary"]
    assert summary["total_surprises"] == 0
    assert summary["returned_surprises"] == 0
    assert result["surprise_events"] == []
    assert summary["start_estimate"] == pytest.approx(10.0, abs=0.2)
    assert summary["current_estimate"] > 20.5
    assert summary["net_drift"] == pytest.approx(
        summary["current_estimate"] - summary["start_estimate"], abs=1e-4
    )
    assert summary["net_drift"] > 10.5
    assert summary["regime_status"] == "gradual_drift"


def test_crud_lifecycle(tmp_path: Path) -> None:
    """Tests create -> read -> update -> delete against a temp JSON store, plus duplicate & NOT_FOUND hints."""
    temp_store = tmp_path / "profiles.json"
    demo = server.fetch_and_benchmark_stream(source_url="preset:regime_shift_demo")
    assert isinstance(demo, dict)

    # Create
    created = storage.manage_profile(
        action="create",
        profile_id="shift_demo_v1",
        payload=demo,
        caller_role="editor",
        approved=True,
        store_path=temp_store,
    )
    assert isinstance(created, dict) and created["ok"] is True
    assert temp_store.exists()

    # Duplicate create must instruct model to use update
    dup = storage.manage_profile(
        action="create",
        profile_id="shift_demo_v1",
        payload=demo,
        caller_role="editor",
        approved=True,
        store_path=temp_store,
    )
    assert isinstance(dup, str)
    assert "Next step:" in dup
    assert "update" in dup.lower()

    # Read
    loaded = storage.manage_profile(
        action="read",
        profile_id="shift_demo_v1",
        caller_role="readonly",
        store_path=temp_store,
    )
    assert isinstance(loaded, dict) and loaded["ok"] is True
    assert loaded["profile"]["profile_id"] == "shift_demo_v1"
    assert loaded["profile"]["adaptive_rmse"] == demo["adaptive_rmse"]

    # Update
    updated = storage.manage_profile(
        action="update",
        profile_id="shift_demo_v1",
        payload={"notes": "Calibrated for sudden regime shifts"},
        caller_role="editor",
        approved=True,
        store_path=temp_store,
    )
    assert isinstance(updated, dict) and updated["ok"] is True
    assert updated["profile"]["notes"] == "Calibrated for sudden regime shifts"

    # Delete
    deleted = storage.manage_profile(
        action="delete",
        profile_id="shift_demo_v1",
        caller_role="editor",
        approved=True,
        store_path=temp_store,
    )
    assert isinstance(deleted, dict) and deleted["deleted"] is True

    # Reading deleted ID returns NOT_FOUND: with actionable Next step: hint
    missing = storage.manage_profile(
        action="read",
        profile_id="shift_demo_v1",
        caller_role="readonly",
        store_path=temp_store,
    )
    assert isinstance(missing, str)
    assert missing.startswith("NOT_FOUND:")
    assert "Next step:" in missing


def test_readonly_permission_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Server-side reader role blocks create/update/delete, removes role args from MCP schema, and resists escalation."""
    temp_store = tmp_path / "profiles.json"
    initial_content = json.dumps({"existing": {"profile_id": "existing", "base_q": 0.05}}, indent=2)
    temp_store.write_text(initial_content, encoding="utf-8")
    monkeypatch.setattr(storage, "DEFAULT_PROFILES_PATH", temp_store)
    monkeypatch.setattr(server, "_SERVER_ROLE_OVERRIDE", None)
    monkeypatch.delenv(server.ROLE_ENV_VAR, raising=False)
    assert server.get_server_role() == "reader"

    # 1. Schema must NOT expose caller_role or approved over MCP
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    props = tools["manage_filter_profiles"].parameters.get("properties") or {}
    assert "caller_role" not in props
    assert "approved" not in props

    # 2. Reader refuses create, update, and delete with PERMISSION_DENIED + Next step and touches no disk
    for act, pid, payload in (
        ("create", "blocked_write", {"base_q": 0.05, "r": 1.0}),
        ("update", "existing", {"base_q": 0.2}),
        ("delete", "existing", None),
    ):
        res = server.manage_filter_profiles(action=act, profile_id=pid, payload=payload)
        assert isinstance(res, str)
        assert res.startswith("PERMISSION_DENIED:")
        assert "Next step:" in res
        assert "approval" in res.lower()
        assert "caller_role='editor'" not in res
        assert temp_store.read_text(encoding="utf-8") == initial_content

    # 3. Attempting to pass caller_role / approved via MCP call_tool is rejected or ignored; reader still cannot write
    try:
        mcp_res = asyncio.run(
            server.mcp.call_tool(
                "manage_filter_profiles",
                {
                    "action": "delete",
                    "profile_id": "existing",
                    "caller_role": "editor",
                    "approved": True,
                },
            )
        )
        # If FastMCP ignores extra args instead of raising validation error, write must STILL be refused
        text_out = " ".join(getattr(b, "text", str(b)) for b in (mcp_res.content or []))
        assert "PERMISSION_DENIED:" in text_out
    except Exception:
        # Validation rejection of unexpected arguments caller_role / approved is also expected
        pass
    assert temp_store.read_text(encoding="utf-8") == initial_content


def test_bad_url_returns_actionable_error() -> None:
    """Failed HTTP fetch returns an actionable error containing 'Next step:' and 'preset:regime_shift_demo'."""
    err_404 = urllib.error.HTTPError(
        url="https://example.invalid/missing.json",
        code=404,
        msg="Not Found",
        hdrs=None,  # type: ignore[arg-type]
        fp=None,
    )
    with patch("urllib.request.urlopen", side_effect=err_404):
        res = server.fetch_and_benchmark_stream(source_url="https://example.invalid/missing.json")

    assert isinstance(res, str)
    assert "Next step:" in res
    assert "preset:regime_shift_demo" in res

    # Also verify bad URL scheme produces the same actionable fallback hint
    bad_scheme = server.fetch_and_benchmark_stream(source_url="ftp://not-allowed.local/data.csv")
    assert isinstance(bad_scheme, str)
    assert "Next step:" in bad_scheme
    assert "preset:regime_shift_demo" in bad_scheme


def test_prefab_dashboard_serializes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """build_adaptive_comparison_ui and render_adaptive_dashboard serialize cleanly to $prefab JSON."""
    benchmark = server.fetch_and_benchmark_stream(source_url="preset:regime_shift_demo", include_series=True)
    assert isinstance(benchmark, dict)
    profile = {**benchmark, "profile_id": "regime_demo_01"}

    app = ui_prefab.build_adaptive_comparison_ui(profile)
    serialized = app.to_json()
    assert isinstance(serialized, dict)
    assert "$prefab" in serialized
    assert "view" in serialized and isinstance(serialized["view"], dict)

    # Confirm serialized JSON contains our charts, drift summary, debounced windows, active mode, and settled badge
    blob = json.dumps(serialized)
    assert "LineChart" in blob
    assert "BarChart" in blob
    assert "q_scale" in blob
    assert "NIS-Adaptive KF" in blob
    assert "mode: classifier" in blob
    assert "net_drift=" in blob
    assert "Surprise Windows" in blob
    # final_q_scale decayed to 1.0x -> badge must report Settled After Shift, not Regime Shift Active
    assert "Settled After Shift" in blob
    assert "Regime Shift Active" not in blob

    # Also verify render_adaptive_dashboard tool end-to-end (success + NOT_FOUND error)
    temp_store = tmp_path / "profiles.json"
    monkeypatch.setattr(storage, "DEFAULT_PROFILES_PATH", temp_store)

    with pytest.raises(ToolError) as exc_info:
        server.render_adaptive_dashboard(profile_id="does_not_exist")
    assert "NOT_FOUND:" in str(exc_info.value)
    assert "Next step:" in str(exc_info.value)

    # Save compact (include_series=False) fetch result and verify server-side timeline hydration works!
    monkeypatch.setenv(server.ROLE_ENV_VAR, "writer")
    compact_bench = server.fetch_and_benchmark_stream(source_url="preset:regime_shift_demo")
    assert isinstance(compact_bench, dict) and "timeline" not in compact_bench
    server.manage_filter_profiles(
        action="create",
        profile_id="regime_demo_01",
        payload=compact_bench,
    )
    rendered = server.render_adaptive_dashboard(profile_id="regime_demo_01")
    rendered_json = rendered.to_json()
    assert "$prefab" in rendered_json and "view" in rendered_json


def test_server_registers_expected_mcp_tools() -> None:
    """Verify the FastMCP server registers the 10 expected tools."""
    tools = asyncio.run(server.mcp.list_tools())
    names = {t.name for t in tools}
    assert names == {
        "fetch_and_benchmark_stream",
        "manage_filter_profiles",
        "render_adaptive_dashboard",
        "exact_aggregate",
        "verify_answer",
        "render_claims_ledger",
        "render_claims_demo",
        "pinned_summary",
        "render_investigation_board",
        "list_streams",
    }


def test_erddap_csv_skips_units_row_and_drops_nan() -> None:
    """NOAA ERDDAP 2-row CSV header (names + units) parses cleanly, skips units, and drops NaN rows."""
    erddap_csv = "\n".join(
        [
            "time,latitude,longitude,T_25",
            "UTC,degrees_north,degrees_east,degree_C",
            "2026-01-01T00:00:00Z,0.0,80.5,28.1",
            "2026-01-01T01:00:00Z,0.0,80.5,NaN",
            "2026-01-01T02:00:00Z,0.0,80.5,28.3",
            "2026-01-01T03:00:00Z,0.0,80.5,",
            "2026-01-01T04:00:00Z,0.0,80.5,28.4",
            "2026-01-01T05:00:00Z,0.0,80.5,28.2",
            "2026-01-01T06:00:00Z,0.0,80.5,28.5",
            "2026-01-01T07:00:00Z,0.0,80.5,29.9",
        ]
    )
    fake_url = "https://erddap.pmel.noaa.gov/pmel/erddap/tabledap/rama.csv?time,latitude,longitude,T_25"
    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(erddap_csv, "text/csv")):
        pts, meta = data_loaders.load_time_series(fake_url)
        bench = server.fetch_and_benchmark_stream(fake_url)

    assert meta == {"format": "erddap_csv", "value_col": "T_25", "rows_dropped": 2}
    assert len(pts) == 6
    assert [p["value"] for p in pts] == [28.1, 28.3, 28.4, 28.2, 28.5, 29.9]
    assert [p["t"] for p in pts] == sorted(p["t"] for p in pts)
    assert isinstance(bench, dict)
    assert bench["source_meta"] == meta


def test_ndbc_txt_filters_mm_and_sorts_ascending() -> None:
    """NOAA NDBC Realtime2 .txt drops MM/99.0 sentinels and sorts newest-first rows into ascending order."""
    ndbc_txt = "\n".join(
        [
            "#YY  MM DD hh mm WDIR WSPD GST  WVHT   DPD   APD MWD   PRES  ATMP  WTMP",
            "#yr  mo dy hr mn degT m/s  m/s     m   sec   sec degT   hPa  degC  degC",
            "2026 02 10 06 00 180  8.2 10.1  2.40   9.0   6.2 175 1014.0 21.1 22.0",
            "2026 02 10 05 00 182  8.0  9.8    MM    MM    MM  MM 1014.2 21.0 22.0",
            "2026 02 10 04 00 179  7.9  9.5  2.10   8.8   6.0 172 1014.5 20.9 22.0",
            "2026 02 10 03 00 175  7.5  9.0 99.00   8.5   5.9 170 1014.8 20.8 22.0",
            "2026 02 10 02 00 172  7.1  8.6  1.80   8.2   5.8 168 1015.0 20.7 22.0",
            "2026 02 10 01 00 170  6.9  8.4  1.60   8.0   5.7 166 1015.1 20.6 22.0",
            "2026 02 10 00 00 168  6.5  8.0  1.40   7.9   5.5 165 1015.3 20.5 22.0",
        ]
    )
    fake_url = "https://www.ndbc.noaa.gov/data/realtime2/41002.txt"
    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(ndbc_txt, "text/plain")):
        pts, meta = data_loaders.load_time_series(fake_url)
        bench = server.fetch_and_benchmark_stream(fake_url)

    assert meta == {"format": "ndbc_realtime2_txt", "value_col": "WVHT", "rows_dropped": 2}
    assert len(pts) == 5
    # Verify chronological ascending order (00:00 -> 06:00)
    assert [p["t"] for p in pts] == sorted(p["t"] for p in pts)
    assert [p["value"] for p in pts] == [1.4, 1.6, 1.8, 2.1, 2.4]
    assert isinstance(bench, dict)
    assert bench["source_meta"] == meta


def test_boss_fight_preset_triggers_both_drift_and_spikes() -> None:
    """preset:boss_fight_demo (two_tick mode) captures both drift & spikes, beats Vanilla, and saves >70% tokens."""
    res = server.fetch_and_benchmark_stream(
        source_url="preset:boss_fight_demo",
        base_q=0.05,
        r=1.0,
        max_events=8,
        nis_threshold=3.84,
        filter_mode="two_tick",
    )
    assert isinstance(res, dict)
    assert res["source_meta"] == {"format": "preset", "value_col": "value", "rows_dropped": 0}
    assert res["points"] == 250
    assert res["adaptive_rmse"] < res["vanilla_rmse"]
    assert res["rmse_improvement_pct"] > 30.0
    assert res["token_compression"]["tokens_saved_pct"] > 70.0

    # Must capture both the overall drift (~+22) and the major spike/step-jump windows
    summary = res["stream_summary"]
    assert summary["net_drift"] > 18.0
    assert summary["total_surprises"] >= 2
    assert res["peak_q_scale"] > 10.0
    assert res["final_q_scale"] < 1.5

    # Also verify USGS Earthquake GeoJSON parsing offline
    usgs_json = json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {"properties": {"time": 1700005000000, "mag": 4.9}},
                {"properties": {"time": 1700004000000, "mag": None}},
                {"properties": {"time": 1700003000000, "mag": 3.1}},
                {"properties": {"time": 1700002000000, "mag": 2.8}},
                {"properties": {"time": 1700001000000, "mag": 2.5}},
                {"properties": {"time": 1700000000000, "mag": 2.2}},
            ],
        }
    )
    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(usgs_json, "application/json")):
        q_pts, q_meta = data_loaders.load_time_series("https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/2.5_day.geojson")
    assert q_meta == {"format": "usgs_geojson", "value_col": "mag", "rows_dropped": 1}
    assert [p["value"] for p in q_pts] == [2.2, 2.5, 2.8, 3.1, 4.9]


def test_heteroscedastic_storm_inflates_and_decays() -> None:
    """preset:heteroscedastic_storm (two_tick mode) inflates q_scale > 2.0 during the storm and decays on calm recovery."""
    res = server.fetch_and_benchmark_stream(
        source_url="preset:heteroscedastic_storm",
        base_q=0.05,
        r=1.0,
        max_events=8,
        nis_threshold=3.84,
        include_series=True,
        filter_mode="two_tick",
    )
    assert isinstance(res, dict)
    assert res["source_meta"] == {"format": "preset", "value_col": "value", "rows_dropped": 0}
    assert res["points"] == 200

    # Verify q_scale inflates strongly during the storm window (t=70..129)
    storm_rows = [row for row in res["timeline"] if 70 <= row["t"] <= 129]
    storm_peak_q = max(row["q_scale"] for row in storm_rows)
    assert storm_peak_q > 2.0
    assert res["peak_q_scale"] > 2.0

    # Verify q_scale decays cleanly back toward baseline during calm recovery (t=130..199)
    assert res["final_q_scale"] < res["peak_q_scale"] * 0.5
    assert res["final_q_scale"] < 1.5


def test_event_storm_caps_returned_surprises_at_max_events() -> None:
    """preset:event_storm produces >8 debounced windows, caps returned_surprises at 8, and sorts by peak_nis desc."""
    res = server.fetch_and_benchmark_stream(
        source_url="preset:event_storm",
        base_q=0.05,
        r=1.0,
        max_events=8,
        nis_threshold=3.84,
    )
    assert isinstance(res, dict)
    assert res["source_meta"] == {"format": "preset", "value_col": "value", "rows_dropped": 0}
    assert res["points"] == 300

    summary = res["stream_summary"]
    assert summary["total_surprises"] > 8
    assert summary["returned_surprises"] == 8
    events = res["surprise_events"]
    assert len(events) == 8

    peak_nis_vals = [ev["peak_nis"] for ev in events]
    assert peak_nis_vals == sorted(peak_nis_vals, reverse=True)
    assert peak_nis_vals[0] > peak_nis_vals[-1]


def test_streaming_kf_matches_batch_and_emits_debounced_window(tmp_path: Path) -> None:
    """O(1) StreamingAdaptiveKF (two_tick mode) persists mid-stream, debounces high-NIS ticks, and decays cleanly."""
    # Calm baseline (0..19 at 10.0) -> 3-tick+ step jump (20..49 at 45.0) -> calm recovery
    stream_values = [10.0] * 20 + [45.0] * 30
    state_file = tmp_path / "stream_states.json"

    kf = kalman_adaptive.StreamingAdaptiveKF(
        base_q=0.02, r=1.0, nis_threshold=3.84, filter_mode="two_tick"
    )
    outputs: list[dict] = []

    # Feed through calm baseline and first 2 ticks of the step jump (mid-window!)
    for idx in range(22):
        outputs.append(kf.step(stream_values[idx], t=float(idx)))

    # On tick 20 (first spike tick), persistence guard holds q_scale=1.0; on tick 21 (confirmed), q_scale > 2.0
    assert outputs[20]["gate_open"] is True
    assert outputs[21]["gate_open"] is True
    assert outputs[20]["q_scale"] == 1.0
    assert outputs[21]["q_scale"] > 2.0
    assert kf.active_window is not None
    assert kf.active_window["duration_points"] >= 2

    # Readonly caller must be blocked from saving stream state without touching disk
    blocked = storage.save_stream_state(
        "live_buoy_01",
        kf.to_dict(),
        caller_role="readonly",
        approved=False,
        store_path=state_file,
    )
    assert isinstance(blocked, str) and blocked.startswith("PERMISSION_DENIED:")
    assert "Next step:" in blocked
    assert not state_file.exists()

    # Approved editor persists mid-stream state, then reloads into a fresh instance
    saved = storage.save_stream_state(
        "live_buoy_01",
        kf.to_dict(),
        caller_role="editor",
        approved=True,
        store_path=state_file,
    )
    assert isinstance(saved, dict) and saved["ok"] is True

    reloaded_dict = storage.load_stream_state("live_buoy_01", store_path=state_file)
    assert isinstance(reloaded_dict, dict)
    kf_reloaded = kalman_adaptive.StreamingAdaptiveKF.from_dict(reloaded_dict)

    # Continue streaming the remaining calm recovery ticks
    for idx in range(22, len(stream_values)):
        outputs.append(kf_reloaded.step(stream_values[idx], t=float(idx)))

    # Exactly one debounced closed_window should flush once recovery begins
    closed_windows = [out["closed_window"] for out in outputs if out["closed_window"] is not None]
    assert len(closed_windows) == 1
    win = closed_windows[0]
    assert win["duration_points"] >= 2
    assert win["t_start"] == 20.0
    assert win["peak_nis"] > 3.84

    # q_scale decays cleanly back toward baseline 1.0x and net_drift captures the +35 climb
    peak_q = max(out["q_scale"] for out in outputs)
    assert peak_q > 2.0
    assert outputs[-1]["q_scale"] < 1.5
    assert outputs[-1]["net_drift"] == pytest.approx(35.0, abs=0.5)

    # Cross-check against batch run_adaptive_benchmark on the exact same series
    batch_series = [{"t": float(i), "value": v} for i, v in enumerate(stream_values)]
    batch_res = kalman_adaptive.run_adaptive_benchmark(
        batch_series, base_q=0.02, r=1.0, nis_threshold=3.84, filter_mode="two_tick"
    )
    assert abs(outputs[-1]["estimate"] - batch_res["timeline"][-1]["adaptive"]) < 0.25
    assert batch_res["stream_summary"]["total_surprises"] == 1


def test_export_remotion_trace_writes_valid_schema(tmp_path: Path) -> None:
    """export_remotion_trace writes {meta, points, windows} JSON with kept flags for Remotion."""
    out_file = tmp_path / "remotion_trace.json"
    exported = kalman_adaptive.export_remotion_trace(
        source_url="preset:boss_fight_demo",
        out_path=str(out_file),
    )
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded == exported
    for meta_key in ("raw_tokens_est", "compressed_tokens_est", "tokens_saved_pct", "net_drift", "nis_threshold"):
        assert meta_key in loaded["meta"]
    assert len(loaded["points"]) == 250
    assert all(isinstance(p["kept"], bool) for p in loaded["points"])
    assert any(p["kept"] for p in loaded["points"]) and any(not p["kept"] for p in loaded["points"])
    assert len(loaded["windows"]) >= 2


def test_multivariate_gate_merges_correlated_storm() -> None:
    """3 synchronized channels spiking together merge into 1 joint Mahalanobis window instead of 3 separate alerts."""
    n = 90
    wave = [1.5] * 35 + [6.5] * 55
    wind = [8.0] * 35 + [24.0] * 55
    pres = [1015.0] * 35 + [995.0] * 55

    res = kalman_adaptive.run_multivariate_gate(
        channels={"wave_height": wave, "wind_speed": wind, "pressure": pres},
        base_q=0.05,
        r=1.0,
    )
    assert res["dimensions"] == 3
    assert res["nis_threshold"] == pytest.approx(7.81, abs=0.01)
    assert res["total_joint_surprises"] == 1
    assert res["returned_surprises"] == 1
    # Univariate monitoring across 3 correlated channels would have emitted 3 separate alerts
    assert res["naive_per_channel_alerts"] >= 3
    win = res["surprise_windows"][0]
    assert win["t_start"] == 35.0
    assert win["peak_d2"] > 7.81
    assert set(win["channel_deltas_at_peak"].keys()) == {"wave_height", "wind_speed", "pressure"}


def test_compact_codec_beats_json_token_estimate() -> None:
    """Stage-2 compact tuple codec achieves compact_tokens_est < compressed_tokens_est < raw_tokens_est."""
    res = server.fetch_and_benchmark_stream(
        source_url="preset:boss_fight_demo",
        include_compact_packet=True,
    )
    assert isinstance(res, dict)
    tc = res["token_compression"]
    assert tc["compact_tokens_est"] < tc["compressed_tokens_est"] < tc["raw_tokens_est"]
    assert tc["codec_extra_savings_pct"] > 30.0
    assert "DRIFT " in res["compact_packet"]
    assert "WIN t0,t1,tp,raw,exp,nis,q,dur" in res["compact_packet"]


def test_event_storm_emits_overflow_bucket_without_silent_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """preset:event_storm folds non-top-K windows into overflow_bucket and inspect_window zooms into raw points."""
    temp_store = tmp_path / "profiles.json"
    monkeypatch.setattr(storage, "DEFAULT_PROFILES_PATH", temp_store)

    res = server.fetch_and_benchmark_stream(source_url="preset:event_storm", max_events=8)
    assert isinstance(res, dict)
    total = res["stream_summary"]["total_surprises"]
    assert total > 8
    ov = res["overflow_bucket"]
    assert isinstance(ov, dict)
    assert ov["count"] == total - 8
    assert ov["t_start"] <= ov["t_end"]
    assert ov["max_nis"] >= ov["mean_nis"] > 3.84
    assert ov["total_duration_points"] >= ov["count"]
    assert "OVERFLOW count=" in res["compact_packet"]

    # Save profile in writer mode, then zoom into the overflow range in reader mode via inspect_window
    monkeypatch.setenv(server.ROLE_ENV_VAR, "writer")
    created = server.manage_filter_profiles(
        action="create",
        profile_id="storm_01",
        payload=res,
    )
    assert isinstance(created, dict) and created["ok"] is True

    monkeypatch.setenv(server.ROLE_ENV_VAR, "reader")
    zoom = server.manage_filter_profiles(
        action="inspect_window",
        profile_id="storm_01",
        t_start=ov["t_start"],
        t_end=ov["t_start"] + 10.0,
    )
    assert isinstance(zoom, dict) and zoom["ok"] is True
    assert zoom["count"] == 11
    assert zoom["points"][0]["t"] == ov["t_start"]
    assert zoom["points"][-1]["t"] == ov["t_start"] + 10.0

    # Confirm Prefab UI renders 3-bar Payload Mass (#38bdf8 Compact Codec) + overflow callout
    rendered_blob = json.dumps(server.render_adaptive_dashboard("storm_01").to_json())
    assert "#38bdf8" in rendered_blob
    assert "compact_mass" in rendered_blob
    assert "overflow bucket" in rendered_blob


def test_token_budget_tightens_threshold_to_fit() -> None:
    """Under token_budget, lower-ranked windows fold into overflow_bucket with zero silent loss and accurate budget_met."""
    unconstrained = server.fetch_and_benchmark_stream(source_url="preset:event_storm", max_events=8)
    assert isinstance(unconstrained, dict)
    base_compact = unconstrained["token_compression"]["compact_tokens_est"]
    base_total = unconstrained["stream_summary"]["total_surprises"]

    # Feasible tight budget: folds windows into overflow_bucket without silently dropping any
    tight_budget = max(55, base_compact - 40)
    budgeted = server.fetch_and_benchmark_stream(
        source_url="preset:event_storm",
        max_events=8,
        nis_threshold=3.84,
        token_budget=tight_budget,
    )
    assert isinstance(budgeted, dict)
    assert budgeted["budget_applied"] is True
    assert budgeted["budget_met"] is True
    assert budgeted["effective_nis_threshold"] >= 3.84
    assert budgeted["token_compression"]["compact_tokens_est"] <= tight_budget
    assert budgeted["overflow_bucket"] is not None
    # Exact zero-silent-loss invariant: kept + overflow == total_surprises
    assert budgeted["stream_summary"]["total_surprises"] == base_total
    assert (
        budgeted["returned_surprises"] + budgeted["overflow_bucket"]["count"]
        == budgeted["total_surprises"]
    )

    # Impossibly tiny budget: header + drift + overflow exceeds 5 tokens -> budget_met must be False
    impossible = server.fetch_and_benchmark_stream(
        source_url="preset:event_storm",
        max_events=8,
        nis_threshold=3.84,
        token_budget=5,
    )
    assert isinstance(impossible, dict)
    assert impossible["budget_applied"] is True
    assert impossible["budget_met"] is False
    assert impossible["returned_surprises"] == 0
    assert impossible["overflow_bucket"]["count"] == base_total


def test_epoch_timestamps_stay_distinct_in_compact_packet() -> None:
    """Live Unix epoch timestamps (e.g. 1798390000+) must remain distinct in compact_packet (no :g collapse)."""
    t0 = 1798390000.0
    series: list[dict[str, float]] = []
    for i in range(90):
        t_epoch = t0 + i * 3600.0  # Hourly live ocean buoy timestamps
        if i < 25:
            val = 10.0
        elif i < 55:
            val = 28.0  # Shift 1 at t0 + 90000s
        else:
            val = 48.0  # Shift 2 at t0 + 198000s
        series.append({"t": t_epoch, "value": val})

    res = kalman_adaptive.run_adaptive_benchmark(series, base_q=0.05, r=1.0, nis_threshold=3.84)
    pkt = res["compact_packet"]
    assert "e+09" not in pkt.lower()
    assert f"t_origin={int(t0)}" in pkt
    # Both distinct shifts must produce distinct formatted timestamps in WIN rows
    win_lines = [ln for ln in pkt.splitlines() if ln and ln[0] == "+"]
    assert len(win_lines) == 2
    t_starts = {ln.split(",")[0] for ln in win_lines}
    assert len(t_starts) == 2


def test_streaming_matches_batch_exactly_on_full_preset_and_guards_1tick_glitch() -> None:
    """StreamingAdaptiveKF (two_tick mode) matches batch bit-for-bit across boss_fight and guards 1-tick glitches."""
    series = data_loaders.generate_boss_fight_demo(seed=77)
    batch = kalman_adaptive.run_adaptive_benchmark(
        series,
        base_q=0.05,
        r=1.0,
        nis_threshold=3.84,
        filter_mode="two_tick",
        source_url="preset:boss_fight_demo",
    )

    kf = kalman_adaptive.StreamingAdaptiveKF(
        base_q=0.05, r=1.0, nis_threshold=3.84, filter_mode="two_tick"
    )
    stream_out = [kf.step(pt["value"], t=pt["t"]) for pt in series]

    # Exact tick-by-tick parity on (estimate, nis, q_scale) across all 250 points
    for k, (s_row, b_row) in enumerate(zip(stream_out, batch["timeline"])):
        assert s_row["estimate"] == b_row["adaptive"], f"Estimate mismatch at t={k}"
        assert s_row["nis"] == b_row["nis"], f"NIS mismatch at t={k}"
        assert s_row["q_scale"] == b_row["q_scale"], f"q_scale mismatch at t={k}"

    # Persistence guard: 1-tick glitch at t=61 is flagged as an anomaly WITHOUT chasing Q onto 80x!
    assert stream_out[61]["gate_open"] is True
    assert stream_out[61]["q_scale"] == 1.0
    # Sustained regime jump starting at t=131 inflates q_scale once confirmed on t=132
    assert stream_out[131]["gate_open"] is True
    assert stream_out[132]["q_scale"] > 5.0


def test_default_fetch_response_smaller_than_raw_and_corrupt_store_handled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default fetch_and_benchmark_stream omits timeline (< raw payload size), reports csv_raw_tokens_est, and corrupt JSON returns CORRUPT_STORE."""
    raw_series = data_loaders.generate_boss_fight_demo(seed=77)
    raw_json_len = len(json.dumps([{"t": p["t"], "value": p["value"]} for p in raw_series]))

    default_resp = server.fetch_and_benchmark_stream(source_url="preset:boss_fight_demo")
    assert isinstance(default_resp, dict)
    assert "timeline" not in default_resp
    assert "compressed_packet" not in default_resp
    assert len(json.dumps(default_resp)) < raw_json_len

    tc = default_resp["token_compression"]
    assert tc["csv_raw_tokens_est"] < tc["raw_tokens_est"]
    assert tc["compact_tokens_est"] < tc["csv_raw_tokens_est"]
    assert tc["tokens_saved_vs_csv_pct"] > 70.0

    # Corrupt profiles.json returns actionable CORRUPT_STORE: error instead of crashing with JSONDecodeError
    bad_store = tmp_path / "profiles.json"
    bad_store.write_text("{corrupt json!!!", encoding="utf-8")
    monkeypatch.setattr(storage, "DEFAULT_PROFILES_PATH", bad_store)

    monkeypatch.setenv(server.ROLE_ENV_VAR, "reader")
    err_read = server.manage_filter_profiles(action="read", profile_id="any_id")
    assert isinstance(err_read, str)
    assert err_read.startswith("CORRUPT_STORE:")
    assert "Next step:" in err_read

    with pytest.raises(ToolError) as exc_info:
        server.render_adaptive_dashboard(profile_id="any_id")
    assert "CORRUPT_STORE:" in str(exc_info.value)
    assert "Next step:" in str(exc_info.value)


def test_cache_requires_explicit_benchmark_id_is_bounded_and_validates_window_bounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hydration requires explicit benchmark_id (never source_url fallback), cache stays <=32, and bad bounds return INVALID_BOUNDS."""
    temp_store = tmp_path / "profiles.json"
    monkeypatch.setattr(storage, "DEFAULT_PROFILES_PATH", temp_store)

    # Without benchmark_id, even a matching source_url must NOT pull a cached timeline from another run
    run_a = server.fetch_and_benchmark_stream(source_url="preset:regime_shift_demo", base_q=0.05)
    assert isinstance(run_a, dict)
    no_id_payload = {k: v for k, v in run_a.items() if k != "benchmark_id"}
    hydrated_none = server._hydrate_payload_with_cached_timeline(no_id_payload)
    assert isinstance(hydrated_none, dict) and "timeline" not in hydrated_none

    # With explicit benchmark_id, hydration attaches the exact matching run's timeline
    hydrated_ok = server._hydrate_payload_with_cached_timeline(run_a)
    assert isinstance(hydrated_ok, dict) and len(hydrated_ok["timeline"]) == run_a["points"]

    # Cache stays strictly bounded at MAX_CACHE_ENTRIES (32)
    for _ in range(server.MAX_CACHE_ENTRIES + 6):
        server._cache_full_benchmark({"source_url": "preset:regime_shift_demo", "timeline": []})
    assert len(server._BENCHMARK_CACHE) <= server.MAX_CACHE_ENTRIES

    # Non-numeric t_start/t_end in inspect_window returns actionable INVALID_BOUNDS + Next step:
    monkeypatch.setenv(server.ROLE_ENV_VAR, "writer")
    server.manage_filter_profiles(
        action="create",
        profile_id="bounds_check",
        payload=hydrated_ok,
    )
    monkeypatch.setenv(server.ROLE_ENV_VAR, "reader")
    bad_bounds = server.manage_filter_profiles(
        action="inspect_window",
        profile_id="bounds_check",
        payload={"t_start": "not-a-number", "t_end": "abc"},
    )
    assert isinstance(bad_bounds, str)
    assert bad_bounds.startswith("INVALID_BOUNDS:")
    assert "Next step:" in bad_bounds


def test_save_without_timeline_returns_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saving a profile with a missing or evicted benchmark_id succeeds but returns an explicit warning."""
    temp_store = tmp_path / "profiles.json"
    monkeypatch.setattr(storage, "DEFAULT_PROFILES_PATH", temp_store)

    run = server.fetch_and_benchmark_stream(source_url="preset:boss_fight_demo")
    assert isinstance(run, dict)

    monkeypatch.setenv(server.ROLE_ENV_VAR, "writer")
    # Hydrated save: timeline attached, short receipt (<600 bytes), no warning
    ok = server.manage_filter_profiles(action="create", profile_id="with_tl", payload=run)
    assert isinstance(ok, dict) and ok["ok"] is True
    assert "warning" not in ok
    assert ok["timeline_attached"] is True
    assert len(json.dumps(ok).encode("utf-8")) < 600
    full_read = server.manage_filter_profiles(action="read", profile_id="with_tl", include_series=True)
    assert isinstance(full_read, dict) and len(full_read["profile"]["timeline"]) == run["points"]

    # Missing benchmark_id: saved, but warned (receipt still compact)
    no_id = {k: v for k, v in run.items() if k != "benchmark_id"}
    warned = server.manage_filter_profiles(action="create", profile_id="no_id", payload=no_id)
    assert isinstance(warned, dict) and warned["ok"] is True
    assert warned["timeline_attached"] is False
    assert warned["warning"].startswith("No timeline attached")
    assert "Next step:" in warned["warning"]
    assert len(json.dumps(warned).encode("utf-8")) < 600

    # Evicted benchmark_id: saved, but warned with the id named
    server._BENCHMARK_CACHE.pop(run["benchmark_id"], None)
    evicted = server.manage_filter_profiles(action="create", profile_id="evicted", payload=run)
    assert isinstance(evicted, dict) and run["benchmark_id"] in evicted["warning"]
    assert len(json.dumps(evicted).encode("utf-8")) < 600

    # Updating a profile that already holds a timeline must not warn
    upd = server.manage_filter_profiles(action="update", profile_id="with_tl", payload={"note": "x"})
    assert isinstance(upd, dict) and "warning" not in upd
    assert upd["timeline_attached"] is True
    assert len(json.dumps(upd).encode("utf-8")) < 600

    # Refused writes in reader mode are returned unchanged (string), with no warning attached
    monkeypatch.setenv(server.ROLE_ENV_VAR, "reader")
    denied = server.manage_filter_profiles(action="create", profile_id="z", payload=no_id)
    assert isinstance(denied, str) and denied.startswith("PERMISSION_DENIED:")


def test_classifier_triggers_each_semantic_label() -> None:
    """ClassifierKF emits glitch, shift, storm, and ramp labels on their expected scenarios & in compact_packet."""
    # 1. Glitch: calm baseline with a single-tick +16 spike
    glitch_series = [
        {"t": float(t), "value": 20.0 + (16.0 if t == 25 else 0.0), "truth": 20.0}
        for t in range(50)
    ]
    g_res = kalman_adaptive.run_adaptive_benchmark(
        glitch_series, base_q=0.05, r=1.0, filter_mode="classifier"
    )
    assert g_res["label_counts"].get("glitch", 0) >= 1
    assert "GLITCH" in g_res["compact_packet"]
    assert g_res["adaptive_lag1_rmse"] <= g_res["adaptive_rmse"]

    # 2. Shift: calm baseline followed by sustained +20 step jump
    shift_series = [
        {"t": float(t), "value": 10.0 if t < 25 else 30.0, "truth": 10.0 if t < 25 else 30.0}
        for t in range(60)
    ]
    sh_res = kalman_adaptive.run_adaptive_benchmark(
        shift_series, base_q=0.05, r=1.0, filter_mode="classifier"
    )
    assert sh_res["label_counts"].get("shift", 0) >= 1
    assert "SHIFT" in sh_res["compact_packet"]
    assert sh_res["adaptive_rmse"] < sh_res["vanilla_rmse"]
    assert sh_res["adaptive_lag1_rmse"] <= sh_res["adaptive_rmse"]

    # 3. Storm: heteroscedastic noise storm (same mean, ~10x higher variance)
    storm_series = data_loaders.generate_heteroscedastic_storm_demo(seed=42)
    st_res = kalman_adaptive.run_adaptive_benchmark(
        storm_series, base_q=0.05, r=1.0, filter_mode="classifier"
    )
    assert st_res["label_counts"].get("storm", 0) >= 10
    assert st_res["peak_r_scale"] > 2.0
    assert st_res["final_r_scale"] == 1.0
    assert "STORM" in st_res["compact_packet"]
    assert st_res["adaptive_rmse"] < st_res["vanilla_rmse"]

    # 4. Ramp: sustained +0.6/step linear ramp after calm baseline
    ramp_series = [
        {
            "t": float(t),
            "value": 10.0 if t < 20 else 10.0 + 0.6 * (t - 19),
            "truth": 10.0 if t < 20 else 10.0 + 0.6 * (t - 19),
        }
        for t in range(80)
    ]
    rp_res = kalman_adaptive.run_adaptive_benchmark(
        ramp_series, base_q=0.05, r=1.0, filter_mode="classifier"
    )
    assert rp_res["label_counts"].get("ramp", 0) >= 5
    assert rp_res["peak_q_scale"] > 1.5
    assert "RAMP" in rp_res["compact_packet"]
    assert rp_res["adaptive_rmse"] < rp_res["vanilla_rmse"]


def test_classifier_batch_vs_streaming_exact_parity() -> None:
    """Batch and StreamingAdaptiveKF (filter_mode='classifier') produce identical (estimate, label, revised_prev) on every tick."""
    series = data_loaders.generate_boss_fight_demo(seed=77)
    batch = kalman_adaptive.run_adaptive_benchmark(
        series,
        base_q=0.05,
        r=1.0,
        filter_mode="classifier",
        source_url="preset:boss_fight_demo",
    )

    kf = kalman_adaptive.StreamingAdaptiveKF(base_q=0.05, r=1.0, filter_mode="classifier")
    stream_out: list[dict] = []
    for idx, pt in enumerate(series):
        # Exercise full serialization/deserialization mid-stream right when pending is active (t=131)
        if idx == 132:
            snap = kf.to_dict()
            kf = kalman_adaptive.StreamingAdaptiveKF.from_dict(snap)
        stream_out.append(kf.step(pt["value"], t=pt["t"]))

    # Reconstruct lag-1 hindsight array from streaming revised_prev_exact
    stream_lag1 = [row["estimate_exact"] for row in stream_out]
    for k, row in enumerate(stream_out):
        if row["revised_prev_exact"] is not None and k > 0:
            stream_lag1[k - 1] = row["revised_prev_exact"]

    for k, (s_row, b_row) in enumerate(zip(stream_out, batch["timeline"])):
        assert s_row["estimate"] == b_row["adaptive"], f"Causal estimate mismatch at t={k}"
        assert s_row["label"] == b_row["label"], f"Label mismatch at t={k}"
        assert round(stream_lag1[k], 3) == b_row["adaptive_lag1"], f"Lag-1 estimate mismatch at t={k}"
        assert s_row["nis"] == b_row["nis"], f"NIS mismatch at t={k}"
        assert s_row["q_scale"] == b_row["q_scale"], f"q_scale mismatch at t={k}"
        assert s_row["r_scale"] == b_row["r_scale"], f"r_scale mismatch at t={k}"

    # Verify both glitch and shift are classified and hindsight lag-1 beats or matches causal
    assert batch["label_counts"].get("glitch", 0) >= 1
    assert batch["label_counts"].get("shift", 0) >= 1
    assert batch["adaptive_lag1_rmse"] <= batch["adaptive_rmse"]


def test_classifier_heteroscedastic_storm_beats_vanilla_across_100_seeds() -> None:
    """Across 100 random seeds, ClassifierKF beats Vanilla KF on heteroscedastic_storm on the majority of seeds."""
    causal_wins = 0
    lag1_wins = 0
    vanilla_sum = 0.0
    causal_sum = 0.0
    lag1_sum = 0.0

    for seed in range(100):
        series = data_loaders.generate_heteroscedastic_storm_demo(seed=seed)
        res = kalman_adaptive.run_adaptive_benchmark(
            series, base_q=0.05, r=1.0, filter_mode="classifier"
        )
        v_rmse = res["vanilla_rmse"]
        c_rmse = res["adaptive_rmse"]
        l_rmse = res["adaptive_lag1_rmse"]
        vanilla_sum += v_rmse
        causal_sum += c_rmse
        lag1_sum += l_rmse
        if c_rmse < v_rmse:
            causal_wins += 1
        if l_rmse < v_rmse:
            lag1_wins += 1

    assert causal_wins >= 80, f"Expected ClassifierKF causal to beat Vanilla on >=80/100 seeds, got {causal_wins}"
    assert lag1_wins >= 80, f"Expected ClassifierKF lag-1 to beat Vanilla on >=80/100 seeds, got {lag1_wins}"
    assert (causal_sum / 100.0) < (vanilla_sum / 100.0)
    assert (lag1_sum / 100.0) < (vanilla_sum / 100.0)


def test_classifier_unseen_storm_with_embedded_shift() -> None:
    """Out-of-sample compound generator (variance storm + embedded level shift) triggers storm + storm+drift and recovers cleanly."""
    res = server.fetch_and_benchmark_stream(
        source_url="preset:storm_embedded_shift",
        base_q=0.05,
        r=1.0,
        filter_mode="classifier",
        include_series=True,
    )
    assert isinstance(res, dict)
    assert res["filter_mode"] == "classifier"
    assert res["points"] == 260
    assert res["adaptive_rmse"] > 0 and res["adaptive_lag1_rmse"] > 0
    assert res["vanilla_rmse"] > 0
    # Must detect both the variance storm and the embedded level shift (storm+drift), then recover cleanly
    assert res["label_counts"].get("storm", 0) >= 10
    assert res["label_counts"].get("storm+drift", 0) >= 1
    assert res["peak_r_scale"] > 2.0
    assert res["peak_q_scale"] > 5.0
    assert res["final_r_scale"] == 1.0
    assert res["stream_summary"]["net_drift"] == pytest.approx(14.0, abs=3.0)
    assert "STORM+DRIFT" in res["compact_packet"]


def test_concurrent_profile_saves_preserve_all_20_profiles_and_valid_json(tmp_path: Path) -> None:
    """20 parallel profile saves use exclusive locking + atomic temp-file replace with zero lost updates or corruption."""
    from concurrent.futures import ThreadPoolExecutor
    import threading

    store_file = tmp_path / "profiles.json"
    n_workers = 20
    barrier = threading.Barrier(n_workers)

    def _save_one(idx: int) -> dict | str:
        pid = f"concurrent_prof_{idx:02d}"
        payload = {
            "source_url": f"preset:worker_{idx:02d}",
            "base_q": round(0.01 * (idx + 1), 4),
            "r": 1.0,
            "worker_index": idx,
        }
        barrier.wait(timeout=10.0)
        return storage.manage_profile(
            action="create",
            profile_id=pid,
            payload=payload,
            caller_role="editor",
            approved=True,
            store_path=store_file,
        )

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_save_one, range(n_workers)))

    for idx, res in enumerate(results):
        assert isinstance(res, dict) and res.get("ok") is True, f"Worker {idx} failed: {res!r}"

    # Disk file must be valid JSON containing all 20 profiles intact
    raw = store_file.read_text(encoding="utf-8")
    parsed = json.loads(raw)
    assert isinstance(parsed, dict)
    expected_ids = {f"concurrent_prof_{i:02d}" for i in range(n_workers)}
    assert set(parsed.keys()) == expected_ids
    for i in range(n_workers):
        rec = parsed[f"concurrent_prof_{i:02d}"]
        assert rec["profile_id"] == f"concurrent_prof_{i:02d}"
        assert rec["worker_index"] == i

    # No stray temp files left in the folder
    leftover_tmps = list(tmp_path.glob("*.tmp"))
    assert leftover_tmps == []



