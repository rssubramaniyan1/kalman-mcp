"""Deterministic offline contract tests for Phase 2: Claims Ledger Prefab UI & Demo Fixtures."""

from __future__ import annotations

import asyncio
import inspect
from pathlib import Path
from typing import Any

import pytest
from fastmcp.exceptions import ToolError
from prefab_ui.app import PrefabApp

try:
    from . import demo_claims, provenance, server, ui_prefab
    from .benchmarks import bench_nab
except ImportError:
    import demo_claims
    import provenance
    import server
    import ui_prefab
    from benchmarks import bench_nab


# User-visible text/label fields in Prefab wire JSON (explicitly excludes JSON keys and internal
# structural/styling fields such as `type`, `variant`, `dataKey`, `xAxis`, `cssClass`, `action`, `key`).
_VISIBLE_TEXT_FIELDS: frozenset[str] = frozenset(
    {
        "content",
        "label",
        "title",
        "xAxisLabel",
        "yAxisLabel",
        "placeholder",
        "searchPlaceholder",
        "expandLabel",
        "description",
        "message",
    }
)

_BANNED_PHRASES: tuple[str, ...] = ("correct", "right answer")
_BANNED_SYMBOLS: tuple[str, ...] = ("✓", "✔", "✅", "☑")


def _extract_visible_texts(node: Any, out: list[str]) -> None:
    """Recursively collect user-visible text and label strings from a serialized Prefab wire tree."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k in _VISIBLE_TEXT_FIELDS and isinstance(v, str):
                out.append(v)
            elif k in ("children", "cases", "branches", "series", "columns", "rows", "view"):
                _extract_visible_texts(v, out)
            elif k in ("then", "else", "else_", "detail", "_detail") and isinstance(v, (dict, list)):
                _extract_visible_texts(v, out)
            elif isinstance(v, (dict, list)) and k not in ("data", "state", "css", "$prefab", "onClick", "onChange"):
                _extract_visible_texts(v, out)
    elif isinstance(node, list):
        for item in node:
            _extract_visible_texts(item, out)


def _collect_component_types(node: Any, out: list[str]) -> None:
    if isinstance(node, dict):
        t = node.get("type")
        if isinstance(t, str):
            out.append(t)
        for v in node.values():
            if isinstance(v, (dict, list)):
                _collect_component_types(v, out)
    elif isinstance(node, list):
        for item in node:
            _collect_component_types(item, out)


def _collect_badges(node: Any, out: list[tuple[str, str | None]]) -> None:
    if isinstance(node, dict):
        if node.get("type") == "Badge" and isinstance(node.get("label"), str):
            out.append((node["label"], node.get("variant")))
        for v in node.values():
            if isinstance(v, (dict, list)):
                _collect_badges(v, out)
    elif isinstance(node, list):
        for item in node:
            _collect_badges(item, out)


def _assert_word_ban_and_fixed_note(app: PrefabApp) -> list[str]:
    """Assert strict word/symbol ban on user-visible strings and presence of the fixed note."""
    wire = app.to_json()
    visible: list[str] = []
    if isinstance(app.title, str):
        visible.append(app.title)
    _extract_visible_texts(wire.get("view"), visible)

    joined_lower = "\n".join(visible).lower()
    for phrase in _BANNED_PHRASES:
        assert phrase not in joined_lower, f"Banned phrase {phrase!r} found in user-visible UI text."
    joined_raw = "\n".join(visible)
    for sym in _BANNED_SYMBOLS:
        assert sym not in joined_raw, f"Banned symbol {sym!r} found in user-visible UI text."

    assert any(provenance.VERIFICATION_NOTE in txt for txt in visible), (
        f"Fixed verification note missing from visible UI text: {provenance.VERIFICATION_NOTE!r}"
    )
    return visible


def _require_nab_available() -> None:
    nab_dir = bench_nab.resolve_nab_dir()
    if not (nab_dir / "labels" / "combined_windows.json").exists():
        pytest.skip(f"Local NAB checkout not found at {nab_dir}.")


def test_demo_cases_render_with_expected_statuses_and_word_ban() -> None:
    """Cases A, B, C, and D render cleanly, expose expected statuses/certificates/charts, and pass word ban."""
    _require_nab_available()

    # Case A: Fully traced (verified, 0 unclaimed, >= 3 LineCharts: main + 2 source-call range charts)
    app_a = server.render_claims_demo("A")
    assert isinstance(app_a, PrefabApp)
    vis_a = _assert_word_ban_and_fixed_note(app_a)
    wire_a = app_a.to_json()
    badges_a: list[tuple[str, str | None]] = []
    _collect_badges(wire_a, badges_a)
    badge_labels_a = [lbl for lbl, _ in badges_a]
    assert "verified" in badge_labels_a
    assert "mismatch" not in badge_labels_a
    assert demo_claims.DEMO_D_CAPTION not in "\n".join(vis_a)
    types_a: list[str] = []
    _collect_component_types(wire_a, types_a)
    assert types_a.count("LineChart") >= 3  # main stream + 2 dedicated call range charts

    # Case B: Verified + 1 unclaimed number under "Numbers with no claim"
    built_b = demo_claims.build_demo_case("B")
    assert len(built_b["verification"]["unclaimed_numbers"]) == 1
    app_b = server.render_claims_demo("B")
    assert isinstance(app_b, PrefabApp)
    vis_b = _assert_word_ban_and_fixed_note(app_b)
    wire_b = app_b.to_json()
    badges_b: list[tuple[str, str | None]] = []
    _collect_badges(wire_b, badges_b)
    assert any(lbl == "verified" for lbl, _ in badges_b)
    assert any(txt == "Numbers with no claim" for txt in vis_b)
    assert any(lbl == "14.5" and var == "warning" for lbl, var in badges_b)

    # Case C: Mismatch with recomputed value shown
    built_c = demo_claims.build_demo_case("C")
    recomp_c = built_c["verification"]["claims"][0]["recomputed"]
    assert built_c["verification"]["claims"][0]["status"] == "mismatch"
    app_c = server.render_claims_demo("C")
    assert isinstance(app_c, PrefabApp)
    vis_c = _assert_word_ban_and_fixed_note(app_c)
    wire_c = app_c.to_json()
    badges_c: list[tuple[str, str | None]] = []
    _collect_badges(wire_c, badges_c)
    assert any(lbl == "mismatch" for lbl, _ in badges_c)
    assert any(str(recomp_c) in txt for txt in vis_c)

    # Case D: MiniMax C9 Q164 replayed dynamically -> 7.0 & 8.53 -> -1.53 verified + demo-only caption
    built_d = demo_claims.build_demo_case("D")
    calls_d = built_d["ledger"].list_calls(built_d["session_id"])
    assert len(calls_d) == 2
    assert {c["numeric_value"] for c in calls_d} == {7.0, 8.53}
    assert built_d["verification"]["claims"][0]["value"] == -1.53
    assert built_d["verification"]["claims"][0]["status"] == "verified"

    app_d = server.render_claims_demo("D")
    assert isinstance(app_d, PrefabApp)
    vis_d = _assert_word_ban_and_fixed_note(app_d)
    wire_d = app_d.to_json()
    badges_d: list[tuple[str, str | None]] = []
    _collect_badges(wire_d, badges_d)
    assert any(lbl == "verified" for lbl, _ in badges_d)
    assert any(demo_claims.DEMO_D_CAPTION in txt for txt in vis_d)
    # Phase 3 Part 1a: share of stream next to count (322/2500 = 12.9%, 492/2500 = 19.7%)
    joined_d = "\n".join(vis_d)
    assert "322 of 2,500 (12.9% of stream)" in joined_d
    assert "492 of 2,500 (19.7% of stream)" in joined_d


def test_missing_nab_data_returns_structured_error_not_exception_or_empty_view(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When NAB data is missing, render_claims_ledger and render_claims_demo return a structured error dict."""
    missing_dir = tmp_path / "no_such_nab_checkout"
    monkeypatch.setenv(bench_nab.NAB_DIR_ENV_VAR, str(missing_dir))

    res_ledger = server.render_claims_ledger(
        stream="realTraffic/occupancy_t4013.csv",
        answer_text="Median diff is -1.91.",
        claims=[{"value": -1.91, "source_calls": [1, 2], "how": "diff"}],
        session_id="missing_nab_test",
    )
    assert isinstance(res_ledger, dict)
    assert not isinstance(res_ledger, PrefabApp)
    assert res_ledger["error"] == "NAB_DATA_NOT_FOUND"
    assert str(missing_dir) in res_ledger["expected_location"]
    assert bench_nab.NAB_DIR_ENV_VAR in res_ledger["how_to_set"]

    for case in ("A", "D"):
        res_demo = server.render_claims_demo(case)
        assert isinstance(res_demo, dict)
        assert res_demo["error"] == "NAB_DATA_NOT_FOUND"
        assert str(missing_dir) in res_demo["expected_location"]
        assert bench_nab.NAB_DIR_ENV_VAR in res_demo["how_to_set"]

    # Also verify via FastMCP call_tool that no unhandled exception occurs
    tool_res = asyncio.run(
        server.mcp.call_tool(
            "render_claims_demo",
            {"case": "A"},
        )
    )
    assert isinstance(tool_res.structured_content, dict)
    assert tool_res.structured_content["error"] == "NAB_DATA_NOT_FOUND"


def test_render_claims_ledger_uses_default_session_and_supports_multiple_claims_and_unknown_call() -> None:
    """session_id=None resolves to the current/default session ledger; unknown_call and multi-claim selection work."""
    _require_nab_available()
    server._CALL_LEDGER.clear(provenance.DEFAULT_SESSION_ID)
    try:
        agg = server.exact_aggregate(
            op="median",
            stream="realTraffic/occupancy_t4013.csv",
            session_id=None,
        )
        assert "call_id" in agg and "result" in agg
        val = agg["result"]
        cid = agg["call_id"]

        app = server.render_claims_ledger(
            stream="realTraffic/occupancy_t4013.csv",
            answer_text=f"Overall median is {val} (call #{cid}), while call #99 is unrecorded as 42.0.",
            claims=[
                {"value": val, "source_calls": [cid], "how": "returned"},
                {"value": 42.0, "source_calls": [99], "how": "returned"},
            ],
            session_id=None,
        )
        assert isinstance(app, PrefabApp)
        _assert_word_ban_and_fixed_note(app)
        wire = app.to_json()
        badges: list[tuple[str, str | None]] = []
        _collect_badges(wire, badges)
        labels = {lbl for lbl, _ in badges}
        assert "verified" in labels
        assert "unknown_call" in labels
        assert wire["state"]["selected_claim"] == 0
    finally:
        server._CALL_LEDGER.clear(provenance.DEFAULT_SESSION_ID)


def _collect_actions(node: Any, out: list[dict[str, Any]]) -> None:
    """Recursively collect all Prefab action dicts (`action` key present) in a wire tree."""
    if isinstance(node, dict):
        if isinstance(node.get("action"), str):
            out.append(node)
        for v in node.values():
            if isinstance(v, (dict, list)):
                _collect_actions(v, out)
    elif isinstance(node, list):
        for item in node:
            _collect_actions(item, out)


def test_server_exact_aggregate_returns_nab_data_not_found_when_nab_dir_empty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When NAB_DIR points to an empty temp dir, server.exact_aggregate returns NAB_DATA_NOT_FOUND with next_step."""
    empty_dir = tmp_path / "empty_nab"
    empty_dir.mkdir()
    monkeypatch.setenv(bench_nab.NAB_DIR_ENV_VAR, str(empty_dir))

    res = server.exact_aggregate(
        op="median",
        stream="realTraffic/occupancy_t4013.csv",
        session_id="missing_nab_agg",
    )
    assert isinstance(res, dict)
    assert res["error"] == "NAB_DATA_NOT_FOUND"
    assert str(empty_dir) in res["expected_location"]
    assert bench_nab.NAB_DIR_ENV_VAR in res["next_step"]
    assert bench_nab.NAB_DIR_ENV_VAR in res["how_to_set"]

    # With raise_on_error=True (used by Investigation Board UI), raises ToolError with message + Next step
    with pytest.raises(ToolError) as exc_info:
        server.exact_aggregate(
            op="median",
            stream="realTraffic/occupancy_t4013.csv",
            session_id="missing_nab_agg",
            raise_on_error=True,
        )
    assert "NAB_DATA_NOT_FOUND" in str(exc_info.value)
    assert "Next step:" in str(exc_info.value)


def test_pinned_summary_reads_strictly_from_ledger_and_ignores_unknown_ids() -> None:
    """pinned_summary ignores unknown call IDs, has no client value parameters, and emits no raw rows."""
    _require_nab_available()
    sig_params = list(inspect.signature(server.pinned_summary).parameters.keys())
    assert sig_params == ["session_id", "call_ids"]

    sid = "pinned_summary_unit"
    server._CALL_LEDGER.clear(sid)
    try:
        c1 = server.exact_aggregate(
            op="median",
            stream="realTraffic/occupancy_t4013.csv",
            t_start="2015-09-01 11:30:00",
            t_end="2015-09-04 04:52:00",
            session_id=sid,
        )
        c2 = server.exact_aggregate(
            op="max",
            stream="realTraffic/occupancy_t4013.csv",
            t_start="2015-09-16 16:35:00",
            t_end="2015-09-17 16:24:00",
            session_id=sid,
        )
        out = server.pinned_summary(
            session_id=sid,
            call_ids=[c1["call_id"], 99999, c2["call_id"], c1["call_id"], -5],
        )
        assert out["session_id"] == sid
        assert out["included_call_ids"] == [c1["call_id"], c2["call_id"]]
        assert 99999 in out["ignored_call_ids"]
        assert -5 in out["ignored_call_ids"]
        summary_txt = out["summary"]
        assert f"call #{c1['call_id']}" in summary_txt
        assert f"call #{c2['call_id']}" in summary_txt
        assert "99999" not in summary_txt
        assert str(c1["result"]) in summary_txt
        assert str(c2["result"]) in summary_txt
        assert out["note"] == provenance.VERIFICATION_NOTE

        # Word/symbol ban on pinned_summary output
        low = summary_txt.lower()
        for phrase in _BANNED_PHRASES:
            assert phrase not in low
        for sym in _BANNED_SYMBOLS:
            assert sym not in summary_txt
    finally:
        server._CALL_LEDGER.clear(sid)


def test_investigation_board_renders_with_calltool_sendmessage_detector_flags_and_word_ban() -> None:
    """Investigation board renders for a real NAB stream, wires read-only CallTool + SendMessage, and passes word ban."""
    _require_nab_available()
    sid = "board_smoke_session"
    app = server.render_investigation_board(
        stream="realTraffic/occupancy_t4013.csv",
        session_id=sid,
    )
    assert isinstance(app, PrefabApp)
    vis = _assert_word_ban_and_fixed_note(app)
    assert any(txt == "Detector flags (not confirmed anomalies)" for txt in vis)

    wire = app.to_json()
    actions: list[dict[str, Any]] = []
    _collect_actions(wire, actions)

    # Verify CallTool -> exact_aggregate (with explicit session_id) and pinned_summary -> SendMessage
    tool_calls = [a for a in actions if a.get("action") == "toolCall"]
    tool_names = {a.get("tool") for a in tool_calls}
    assert "exact_aggregate" in tool_names
    assert "pinned_summary" in tool_names
    # Strictly read-only tools only: never reference mutating profile tools
    assert "manage_filter_profiles" not in tool_names

    exact_calls = [a for a in tool_calls if a.get("tool") == "exact_aggregate"]
    assert exact_calls[0]["arguments"]["session_id"] == sid
    assert exact_calls[0]["arguments"]["stream"] == "realTraffic/occupancy_t4013.csv"

    send_msgs = [a for a in actions if a.get("action") == "sendMessage"]
    assert len(send_msgs) == 1
    assert "{{ $result.summary }}" in str(send_msgs[0].get("content"))

    # Verify PopState exists for removing pinned cards
    pop_actions = [a for a in actions if a.get("action") == "popState"]
    assert any(a.get("key") == "pinned" for a in pop_actions)

    # Verify Select contains all 9 valid ops
    wire_str = str(wire)
    for op_name in ("min", "max", "mean", "median", "count", "count_above", "crossings_above", "argmax", "argmin"):
        assert f"'value': '{op_name}'" in wire_str

