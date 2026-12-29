"""Offline deterministic contract tests for `adaptive_lab/agent_lab.py` and server-side RBAC (zero live LLM calls)."""

from __future__ import annotations

import asyncio
import json
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastmcp import Client

try:
    from . import agent_lab, server, storage
except ImportError:
    import agent_lab  # type: ignore[no-redef]
    import server  # type: ignore[no-redef]
    import storage  # type: ignore[no-redef]


def test_run_logger_redacts_keys_headers_and_tokens(tmp_path: Path) -> None:
    """RunLogger redacts Authorization headers, sensitive keys, query tokens, and literal secrets on disk."""
    fake_api_key = "fw_FAKE_TEST_SECRET_999888777"
    fake_host_token = "host_tok_SECRET_1122334455"
    logger = agent_lab.RunLogger(
        tmp_path,
        role="reader",
        secrets_to_mask=(fake_api_key, fake_host_token),
    )
    logger.log(
        "llm_request",
        {
            "headers": {
                "Authorization": f"Bearer {fake_api_key}",
                "x-api-key": fake_api_key,
                "Content-Type": "application/json",
            },
            "note": f"raw Bearer {fake_api_key} and http://127.0.0.1:9999/open?id=abc&token={fake_host_token}",
            "nested": [{"api_key": fake_api_key, "echo": f"leaked:{fake_api_key}"}],
        },
    )

    raw_text = logger.path.read_text(encoding="utf-8")
    assert fake_api_key not in raw_text
    assert fake_host_token not in raw_text

    rec = json.loads(raw_text.splitlines()[0])
    assert rec["role"] == "reader"
    assert rec["headers"]["Authorization"] == "[REDACTED]"
    assert rec["headers"]["x-api-key"] == "[REDACTED]"
    assert rec["headers"]["Content-Type"] == "application/json"
    assert "Bearer [REDACTED]" in rec["note"]
    assert "token=[REDACTED]" in rec["note"]
    assert rec["nested"][0]["api_key"] == "[REDACTED]"
    assert rec["nested"][0]["echo"] == "leaked:[REDACTED]"


def test_reader_role_refuses_create_update_delete_and_cannot_escalate_over_mcp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Over MCP, reader role refuses create/update/delete with Next step, and tool args cannot escalate role."""
    temp_store = tmp_path / "profiles.json"
    initial = json.dumps({"traffic_t4013": {"profile_id": "traffic_t4013", "base_q": 0.05}}, indent=2)
    temp_store.write_text(initial, encoding="utf-8")
    monkeypatch.setattr(storage, "DEFAULT_PROFILES_PATH", temp_store)
    monkeypatch.setattr(server, "_SERVER_ROLE_OVERRIDE", None)
    monkeypatch.setenv(server.ROLE_ENV_VAR, "reader")

    async def _run() -> None:
        async with Client(server.mcp) as client:
            tools = {t.name: t for t in await client.list_tools()}
            props = (tools["manage_filter_profiles"].input_schema or {}).get("properties") or {}
            assert "caller_role" not in props
            assert "approved" not in props

            # Reader refused on create, update, and delete with actionable Next step
            for act, pid, payload in (
                ("create", "new_prof", {"base_q": 0.05}),
                ("update", "traffic_t4013", {"base_q": 0.2}),
                ("delete", "traffic_t4013", None),
            ):
                args: dict[str, Any] = {"action": act, "profile_id": pid}
                if payload is not None:
                    args["payload"] = payload
                res = await client.call_tool("manage_filter_profiles", args, raise_on_error=False)
                out, _, _ = agent_lab._extract_tool_call_result(res)
                out_str = str(out)
                assert "PERMISSION_DENIED:" in out_str
                assert "Next step:" in out_str
                assert "writer" in out_str.lower()

            # Attempt to escalate role via tool arguments must be rejected or ignored; reader still cannot write
            esc = await client.call_tool(
                "manage_filter_profiles",
                {
                    "action": "delete",
                    "profile_id": "traffic_t4013",
                    "caller_role": "editor",
                    "approved": True,
                },
                raise_on_error=False,
            )
            esc_out, esc_err, _ = agent_lab._extract_tool_call_result(esc)
            assert esc_err or "PERMISSION_DENIED:" in str(esc_out)

    asyncio.run(_run())
    assert temp_store.read_text(encoding="utf-8") == initial


def test_fastmcp_apps_dev_internals_check_fails_clearly_if_missing() -> None:
    """Option 1 private fastmcp symbol check passes on installed fastmcp and fails loudly if any symbol vanishes."""
    # Must pass on installed fastmcp
    agent_lab.verify_fastmcp_apps_dev_internals()

    # Must fail clearly naming the missing symbol if any private symbol is absent
    broken_mod = types.SimpleNamespace(
        _EXT_APPS_VERSION="1.0.1",
        _MCP_SDK_VERSION="1.25.2",
        _UNFORWARDED_PROXY_HEADERS=frozenset(),
        _fetch_app_bridge_bundle=lambda *a, **k: None,
        _read_mcp_resource=lambda *a, **k: None,
        _json_for_script=json.dumps,
        # intentionally missing _HOST_HTML_TEMPLATE
    )
    with pytest.raises(RuntimeError) as exc_info:
        agent_lab.verify_fastmcp_apps_dev_internals(broken_mod)
    assert "_HOST_HTML_TEMPLATE" in str(exc_info.value)
    assert "fastmcp.cli.apps_dev" in str(exc_info.value)


def test_loopback_app_host_enforces_token_cookie_host_and_shuts_down() -> None:
    """LoopbackAppHost binds to 127.0.0.1 random port, requires per-run token + cookie, and shuts down cleanly."""
    host = agent_lab.LoopbackAppHost(
        mcp_url="http://127.0.0.1:9/mcp",
        app_bridge_js="export const AppBridge = {};",
        import_map_tag='<script type="importmap">{}</script>',
    )
    assert host.host == "127.0.0.1"
    assert host.port > 0
    assert len(host.token) >= 24

    async def _run() -> None:
        await host.start()
        try:
            open_url = host.register_launch("render_adaptive_dashboard", {"profile_id": "traffic_t4013"})
            launch_id = open_url.split("id=")[1].split("&")[0]

            async with httpx.AsyncClient(follow_redirects=False) as hc:
                # 1. Unauthenticated /launch -> 403
                r_unauth = await hc.get(f"{host.base_url}/launch?id={launch_id}")
                assert r_unauth.status_code == 403

                # 2. Wrong per-run token -> 403
                r_bad_tok = await hc.get(f"{host.base_url}/open?id={launch_id}&token=wrong-token")
                assert r_bad_tok.status_code == 403

                # 3. Cross-origin header -> 403
                r_cors = await hc.get(open_url, headers={"Origin": "https://evil.example"})
                assert r_cors.status_code == 403

                # 4. Valid per-run token -> 303 redirect to /launch with HttpOnly cookie
                r_open = await hc.get(open_url)
                assert r_open.status_code == 303
                assert r_open.headers["location"] == f"/launch?id={launch_id}"
                assert host.cookie_name in r_open.cookies

                # 5. Follow to /launch with session cookie -> 200 HTML referencing toolName & /js/app-bridge.js
                r_launch = await hc.get(f"{host.base_url}/launch?id={launch_id}")
                assert r_launch.status_code == 200
                assert "render_adaptive_dashboard" in r_launch.text
                assert "traffic_t4013" in r_launch.text
                assert "/js/app-bridge.js" in r_launch.text

                # 6. Bridge JS served cleanly to authenticated session
                r_js = await hc.get(f"{host.base_url}/js/app-bridge.js")
                assert r_js.status_code == 200
                assert "AppBridge" in r_js.text
        finally:
            host.stop()

        # After stop(), server thread is dead
        assert host._thread is None

    asyncio.run(_run())


def test_agent_session_reuses_root_agent_logs_redacted_and_handles_fatal_401(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_agent_session reuses root agent._call_chat_completions over MCP, redacts keys, opens UI, and stops on 401."""
    temp_store = tmp_path / "profiles.json"
    monkeypatch.setattr(storage, "DEFAULT_PROFILES_PATH", temp_store)
    monkeypatch.setattr(server, "_SERVER_ROLE_OVERRIDE", None)
    monkeypatch.setenv(server.ROLE_ENV_VAR, "writer")

    fake_key = "fw_FAKE_END_TO_END_KEY_555666"
    monkeypatch.setenv("LLM_API_KEY", fake_key)
    monkeypatch.setenv("LLM_BASE_URL", "https://mock-llm.local/v1")
    monkeypatch.setenv("LLM_MODEL", "mock-deepseek")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    # 3 scripted OpenAI Chat Completions responses (tool 1 -> tool 2 -> tool 3 -> final answer)
    turn_idx = {"n": 0}
    captured_bm_id = {"id": None}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        # Pick up benchmark_id returned by fetch_and_benchmark_stream in turn 1
        for m in body.get("messages", []):
            if m.get("role") == "tool" and m.get("name") == "fetch_and_benchmark_stream":
                try:
                    d = json.loads(m["content"])
                    if isinstance(d, dict) and d.get("benchmark_id"):
                        captured_bm_id["id"] = d["benchmark_id"]
                except Exception:
                    pass

        turn_idx["n"] += 1
        n = turn_idx["n"]
        if n == 1:
            msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "fetch_and_benchmark_stream",
                            "arguments": json.dumps({"source_url": "preset:regime_shift_demo"}),
                        },
                    }
                ],
            }
        elif n == 2:
            msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "manage_filter_profiles",
                            "arguments": json.dumps(
                                {
                                    "action": "create",
                                    "profile_id": "mock_profile_1",
                                    "payload": {"benchmark_id": captured_bm_id["id"], "base_q": 0.05},
                                }
                            ),
                        },
                    }
                ],
            }
        elif n == 3:
            msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_3",
                        "type": "function",
                        "function": {
                            "name": "render_adaptive_dashboard",
                            "arguments": json.dumps({"profile_id": "mock_profile_1"}),
                        },
                    }
                ],
            }
        else:
            msg = {"role": "assistant", "content": "Benchmarked, saved mock_profile_1, and opened the dashboard."}

        return httpx.Response(
            200,
            json={
                "choices": [{"message": msg}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        )

    mock_transport = httpx.MockTransport(_mock_handler)
    real_async_client = httpx.AsyncClient

    def _patched_async_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = mock_transport
        return real_async_client(*args, **kwargs)

    # Stub LoopbackAppHost (offline, no network)
    stub_host = agent_lab.LoopbackAppHost(
        mcp_url="http://127.0.0.1:9/mcp",
        app_bridge_js="export {};",
        import_map_tag="",
    )
    opened_urls: list[str] = []

    async def _run_e2e() -> dict[str, Any]:
        async with Client(server.mcp) as client:
            with (
                patch.object(agent_lab.httpx, "AsyncClient", side_effect=_patched_async_client),
                patch.object(agent_lab.webbrowser, "open", side_effect=lambda u: opened_urls.append(u) or True),
            ):
                return await agent_lab.run_agent_session(
                    prompt="Benchmark preset, save as mock_profile_1, and show dashboard.",
                    role="writer",
                    log_dir=tmp_path / "logs",
                    open_browser=True,
                    mcp_client_override=client,
                    app_host_override=stub_host,
                )

    res = asyncio.run(_run_e2e())
    assert res["status"] == "ok"
    assert [tc["tool"] for tc in res["tool_calls"]] == [
        "fetch_and_benchmark_stream",
        "manage_filter_profiles",
        "render_adaptive_dashboard",
    ]
    assert len(opened_urls) == 1 and "/open?id=" in opened_urls[0]
    assert res["total_tokens"] == {"prompt_tokens": 400, "completion_tokens": 80, "total_tokens": 480}

    # Verify JSONL log redacts fake_key and host token completely
    log_raw = Path(res["log_path"]).read_text(encoding="utf-8")
    assert fake_key not in log_raw
    assert stub_host.token not in log_raw
    events = [json.loads(line)["event"] for line in log_raw.splitlines()]
    assert events[0] == "run_start"
    assert "llm_request" in events and "llm_response" in events and "tool_call" in events
    assert events[-1] == "run_end"

    # Verify HTTP 401 stops immediately as FatalLLMError
    transport_401 = httpx.MockTransport(lambda req: httpx.Response(401, json={"error": "bad key"}))

    def _patched_401(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport_401
        return real_async_client(*args, **kwargs)

    async def _run_401() -> None:
        async with Client(server.mcp) as client:
            with patch.object(agent_lab.httpx, "AsyncClient", side_effect=_patched_401):
                await agent_lab.run_agent_session(
                    prompt="test 401",
                    role="reader",
                    log_dir=tmp_path / "logs_401",
                    open_browser=False,
                    mcp_client_override=client,
                )

    with pytest.raises(agent_lab.FatalLLMError) as exc_401:
        asyncio.run(_run_401())
    assert exc_401.value.status_code == 401


def test_managed_mcp_server_process_streamable_http_enforces_cli_role_and_proxies() -> None:
    """ManagedMCPServerProcess starts adaptive_lab/server.py on 127.0.0.1 random port, enforces --role reader, and shuts down."""
    proc = agent_lab.ManagedMCPServerProcess(role="reader")
    host = agent_lab.LoopbackAppHost(
        mcp_url=proc.mcp_url,
        app_bridge_js="export {};",
        import_map_tag="",
    )

    async def _run() -> None:
        proc.start()
        try:
            async with Client(proc.mcp_url) as client:
                tools = {t.name for t in await client.list_tools()}
                assert "fetch_and_benchmark_stream" in tools
                assert "manage_filter_profiles" in tools
                assert "render_adaptive_dashboard" in tools

                # Reader CLI role must refuse delete over real Streamable HTTP MCP
                res = await client.call_tool(
                    "manage_filter_profiles",
                    {"action": "delete", "profile_id": "nonexistent_x"},
                    raise_on_error=False,
                )
                out, _, _ = agent_lab._extract_tool_call_result(res)
                assert "PERMISSION_DENIED:" in str(out)
                assert "Next step:" in str(out)

            # Verify LoopbackAppHost /mcp proxy reaches the live subprocess after token auth
            await host.start()
            try:
                open_url = host.register_launch("render_adaptive_dashboard", {"profile_id": "x"})
                async with httpx.AsyncClient(follow_redirects=False) as hc:
                    r_open = await hc.get(open_url)
                    assert r_open.status_code == 303
                    r_mcp = await hc.post(
                        f"{host.base_url}/mcp",
                        headers={
                            "Content-Type": "application/json",
                            "Accept": "application/json, text/event-stream",
                        },
                        json={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {
                                "protocolVersion": "2025-03-26",
                                "capabilities": {},
                                "clientInfo": {"name": "test-proxy", "version": "1.0"},
                            },
                        },
                    )
                    assert r_mcp.status_code == 200
                    assert "kalman-adaptive-lab-mcp" in r_mcp.text
            finally:
                host.stop()
        finally:
            proc.stop()
        assert proc.proc is None

    asyncio.run(_run())


def test_save_by_benchmark_id_short_receipt_compact_read_and_nonzero_token_panel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fixes 1, 2, 3: save by benchmark_id needs no payload, returns <600B receipt, read omits series by default, dashboard shows real tokens."""
    temp_store = tmp_path / "profiles.json"
    monkeypatch.setattr(storage, "DEFAULT_PROFILES_PATH", temp_store)
    monkeypatch.setattr(server, "_SERVER_ROLE_OVERRIDE", None)
    monkeypatch.setenv(server.ROLE_ENV_VAR, "writer")

    bench = server.fetch_and_benchmark_stream(source_url="preset:boss_fight_demo")
    assert isinstance(bench, dict)
    bm_id = bench["benchmark_id"]
    tc = bench["token_compression"]
    assert tc["raw_tokens_est"] > 0 and tc["compressed_tokens_est"] > 0 and tc["compact_tokens_est"] > 0

    # 1. Create purely by benchmark_id reference (no payload dict supplied by caller!)
    receipt = server.manage_filter_profiles(
        action="create",
        profile_id="ref_saved_01",
        benchmark_id=bm_id,
    )
    assert isinstance(receipt, dict) and receipt["ok"] is True
    assert receipt["action"] == "create"
    assert receipt["profile_id"] == "ref_saved_01"
    assert receipt["benchmark_id"] == bm_id
    assert receipt["timeline_attached"] is True
    assert "profile" not in receipt
    assert len(json.dumps(receipt).encode("utf-8")) < 600

    # 2. Read returns compact summary by default (no timeline), and full series only with include_series=True
    r_compact = server.manage_filter_profiles(action="read", profile_id="ref_saved_01")
    assert isinstance(r_compact, dict) and r_compact["ok"] is True
    assert r_compact["timeline_attached"] is True
    assert "timeline" not in r_compact["profile"]

    r_full = server.manage_filter_profiles(action="read", profile_id="ref_saved_01", include_series=True)
    assert isinstance(r_full, dict) and isinstance(r_full["profile"]["timeline"], list)
    assert len(r_full["profile"]["timeline"]) == bench["points"]

    # Update & delete receipts are also < 600 bytes
    upd = server.manage_filter_profiles(action="update", profile_id="ref_saved_01", benchmark_id=bm_id)
    assert isinstance(upd, dict) and len(json.dumps(upd).encode("utf-8")) < 600

    # 3. Dashboard for ref-saved profile shows real non-zero raw -> JSON -> compact tokens (NOT 0 -> 0 -> 0)
    dash = server.render_adaptive_dashboard("ref_saved_01")
    blob = json.dumps(dash.to_json(), ensure_ascii=False)
    assert "0 → 0 → 0" not in blob
    expected_tok_str = f"{tc['raw_tokens_est']:,} → {tc['compressed_tokens_est']:,} → {tc['compact_tokens_est']:,} tok"
    assert expected_tok_str in blob

    deleted = server.manage_filter_profiles(action="delete", profile_id="ref_saved_01")
    assert isinstance(deleted, dict) and deleted["deleted"] is True
    assert len(json.dumps(deleted).encode("utf-8")) < 600


def test_truncation_reporting_conditional_caption_epoch_dates_and_no_hex_in_headings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fixes 4, 5, 6, 7: N of M samples when truncated, caption reflects measured RMSE, epoch dates formatted, no hex codes in headings."""
    temp_store = tmp_path / "profiles.json"
    monkeypatch.setattr(storage, "DEFAULT_PROFILES_PATH", temp_store)
    monkeypatch.setattr(server, "_SERVER_ROLE_OVERRIDE", None)
    monkeypatch.setenv(server.ROLE_ENV_VAR, "writer")

    # Build a synthetic 450-row epoch-timestamp CSV so max_points=300 truncates 450 -> 300
    rows = ["timestamp,value"]
    from datetime import datetime, timedelta, timezone

    t0 = datetime(2015, 9, 1, 11, 30, 0, tzinfo=timezone.utc)
    for i in range(450):
        ts_str = (t0 + timedelta(minutes=5 * i)).strftime("%Y-%m-%d %H:%M:%S")
        val = 10.0 + (2.5 if i % 2 == 0 else -2.5)
        rows.append(f"{ts_str},{val}")
    csv_body = "\n".join(rows)

    class _FakeResp:
        headers = {"Content-Type": "text/csv"}

        def read(self) -> bytes:
            return csv_body.encode("utf-8")

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    with patch("urllib.request.urlopen", return_value=_FakeResp()):
        bench = server.fetch_and_benchmark_stream(
            source_url="https://example.invalid/occupancy_450.csv",
            max_points=300,
        )

    assert isinstance(bench, dict)
    assert bench["points"] == 300
    assert bench["total_samples"] == 450
    assert bench["truncated"] is True
    assert "300 of 450" in bench["sample_window_note"]

    server.manage_filter_profiles(action="create", profile_id="trunc_prof", benchmark_id=bench["benchmark_id"])
    dash_wire = server.render_adaptive_dashboard("trunc_prof").to_json()
    blob = json.dumps(dash_wire)

    # Fix 4: "300 of 450 samples" shown on dashboard
    assert "300 of 450 samples" in blob

    # Fix 6: epoch seconds formatted as readable dates on chart axis (not raw 1441... floats)
    assert "09-02 " in blob or "09-01 " in blob
    assert '"xAxis": "t_label"' in blob

    # Fix 7: no hex colour codes like (#f59e0b), (#00ff41), (#334155), #38bdf8 in visible text/titles
    from adaptive_lab import test_claims_ledger_ui as ui_test

    visible: list[str] = []
    ui_test._extract_visible_texts(dash_wire.get("view"), visible)
    for txt in visible:
        assert "#f59e0b" not in txt.lower()
        assert "#00ff41" not in txt.lower()
        assert "#334155" not in txt.lower()
        assert "#38bdf8" not in txt.lower()

    # Fix 5: Caption follows measured RMSE honestly — test both worse (<0%) and better (>0%)
    worse_prof = {
        **server.manage_filter_profiles(action="read", profile_id="trunc_prof", include_series=True)["profile"],
        "vanilla_rmse": 3.756,
        "adaptive_rmse": 4.139,
        "rmse_improvement_pct": -10.2,
    }
    vis_worse: list[str] = []
    ui_test._extract_visible_texts(
        server.build_adaptive_comparison_ui(worse_prof).to_json().get("view"),
        vis_worse,
    )
    joined_worse = "\n".join(vis_worse)
    assert "10.2% higher for Adaptive KF" in joined_worse
    assert "lags during sudden regime shifts" not in joined_worse

    better_prof = {
        **worse_prof,
        "vanilla_rmse": 5.0,
        "adaptive_rmse": 3.0,
        "rmse_improvement_pct": 40.0,
    }
    vis_better: list[str] = []
    ui_test._extract_visible_texts(
        server.build_adaptive_comparison_ui(better_prof).to_json().get("view"),
        vis_better,
    )
    assert "40.0% lower for Adaptive KF" in "\n".join(vis_better)


def test_agent_trace_classifies_refused_and_errors_and_hides_browser_token(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 8: trace prints REFUSED:PERMISSION_DENIED and ERROR:UNKNOWN_STREAM (never 'ok') and omits per-run token in browser printout."""
    # Direct unit checks for _classify_tool_outcome & _strip_token_from_url
    assert (
        agent_lab._classify_tool_outcome(
            {"result": "PERMISSION_DENIED: Server is running in reader mode..."},
            is_error=False,
            ui_url=None,
        )
        == "REFUSED:PERMISSION_DENIED"
    )
    assert (
        agent_lab._classify_tool_outcome(
            {"error": "UNKNOWN_STREAM", "suggestions": ["realTraffic/occupancy_t4013.csv"]},
            is_error=False,
            ui_url=None,
        )
        == "ERROR:UNKNOWN_STREAM"
    )
    assert (
        agent_lab._strip_token_from_url("http://127.0.0.1:41234/open?id=abc123&token=SUPER_SECRET_TOK")
        == "http://127.0.0.1:41234/open?id=abc123"
    )

    # End-to-end stdout check through run_agent_session with mocked LLM triggering PERMISSION_DENIED + UI open
    temp_store = tmp_path / "profiles.json"
    temp_store.write_text(json.dumps({"p1": {"profile_id": "p1", "base_q": 0.05}}), encoding="utf-8")
    monkeypatch.setattr(storage, "DEFAULT_PROFILES_PATH", temp_store)
    monkeypatch.setattr(server, "_SERVER_ROLE_OVERRIDE", None)
    monkeypatch.setenv(server.ROLE_ENV_VAR, "reader")
    monkeypatch.setenv("LLM_API_KEY", "fw_FAKE_KEY_TRACE_888")
    monkeypatch.setenv("LLM_BASE_URL", "https://mock-llm.local/v1")
    monkeypatch.setenv("LLM_MODEL", "mock-deepseek")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    turn = {"n": 0}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        turn["n"] += 1
        if turn["n"] == 1:
            msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "manage_filter_profiles",
                            "arguments": json.dumps({"action": "delete", "profile_id": "p1"}),
                        },
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {
                            "name": "render_adaptive_dashboard",
                            "arguments": json.dumps({"profile_id": "p1"}),
                        },
                    },
                ],
            }
        else:
            msg = {"role": "assistant", "content": "Delete was refused; dashboard opened."}
        return httpx.Response(
            200,
            json={"choices": [{"message": msg}], "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}},
        )

    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(_mock_handler)

    def _patched_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    stub_host = agent_lab.LoopbackAppHost(
        mcp_url="http://127.0.0.1:9/mcp",
        app_bridge_js="export {};",
        import_map_tag="",
    )

    async def _run() -> dict[str, Any]:
        async with Client(server.mcp) as client:
            with (
                patch.object(agent_lab.httpx, "AsyncClient", side_effect=_patched_client),
                patch.object(agent_lab.webbrowser, "open", return_value=True),
            ):
                return await agent_lab.run_agent_session(
                    prompt="Delete p1 and open dashboard",
                    role="reader",
                    log_dir=tmp_path / "logs",
                    open_browser=True,
                    mcp_client_override=client,
                    app_host_override=stub_host,
                )

    asyncio.run(_run())
    captured = capsys.readouterr().out
    assert "-> REFUSED:PERMISSION_DENIED" in captured
    assert "-> UI-OPENED" in captured
    assert "browser tab opened" in captured
    assert stub_host.token not in captured
    assert "token=" not in captured


def test_run_end_logged_and_summary_printed_before_browser_hold_and_ctrl_c_exits_cleanly(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 1: run_end and final summary are written BEFORE hold_browser_seconds sleep, and Ctrl+C exits cleanly."""
    temp_store = tmp_path / "profiles.json"
    temp_store.write_text(json.dumps({"p1": {"profile_id": "p1", "base_q": 0.05}}), encoding="utf-8")
    monkeypatch.setattr(storage, "DEFAULT_PROFILES_PATH", temp_store)
    monkeypatch.setattr(server, "_SERVER_ROLE_OVERRIDE", None)
    monkeypatch.setenv(server.ROLE_ENV_VAR, "reader")
    monkeypatch.setenv("LLM_API_KEY", "fw_FAKE_KEY_HOLD_777")
    monkeypatch.setenv("LLM_BASE_URL", "https://mock-llm.local/v1")
    monkeypatch.setenv("LLM_MODEL", "mock-deepseek")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    turn = {"n": 0}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        turn["n"] += 1
        if turn["n"] == 1:
            msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "render_adaptive_dashboard",
                            "arguments": json.dumps({"profile_id": "p1"}),
                        },
                    }
                ],
            }
        else:
            msg = {"role": "assistant", "content": "Dashboard is ready for inspection."}
        return httpx.Response(
            200,
            json={"choices": [{"message": msg}], "usage": {"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52}},
        )

    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(_mock_handler)

    def _patched_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    stub_host = agent_lab.LoopbackAppHost(
        mcp_url="http://127.0.0.1:9/mcp",
        app_bridge_js="export {};",
        import_map_tag="",
    )
    log_dir = tmp_path / "hold_logs"
    observed_at_hold: dict[str, Any] = {}

    async def _fake_sleep(seconds: float) -> None:
        # At the exact instant the hold starts, run_end MUST already be on disk AND summary already printed!
        log_files = list(log_dir.glob("*.jsonl"))
        assert len(log_files) == 1
        events = [json.loads(l)["event"] for l in log_files[0].read_text(encoding="utf-8").splitlines()]
        observed_at_hold["events_before_interrupt"] = events
        observed_at_hold["stdout_before_interrupt"] = capsys.readouterr().out
        observed_at_hold["slept_seconds"] = seconds
        # Simulate user hitting Ctrl+C during the browser hold
        raise KeyboardInterrupt()

    async def _run() -> dict[str, Any]:
        async with Client(server.mcp) as client:
            with (
                patch.object(agent_lab.httpx, "AsyncClient", side_effect=_patched_client),
                patch.object(agent_lab.webbrowser, "open", return_value=True),
                patch.object(agent_lab.asyncio, "sleep", side_effect=_fake_sleep),
            ):
                return await agent_lab.run_agent_session(
                    prompt="Open dashboard p1",
                    role="reader",
                    log_dir=log_dir,
                    open_browser=True,
                    hold_browser_seconds=30.0,
                    on_complete_before_hold=agent_lab._print_run_summary,
                    mcp_client_override=client,
                    app_host_override=stub_host,
                )

    res = asyncio.run(_run())
    assert observed_at_hold["slept_seconds"] == 30.0
    assert "run_end" in observed_at_hold["events_before_interrupt"]
    assert "Dashboard is ready for inspection." in observed_at_hold["stdout_before_interrupt"]
    assert "[done]" in observed_at_hold["stdout_before_interrupt"]
    assert res["final_answer"] == "Dashboard is ready for inspection."


def test_stage2_codec_wording_epoch_event_dates_and_short_payload_mass_labels() -> None:
    """Fixes 2, 3, 4: sign-safe Stage-2 codec wording, epoch dates in event lines (codec preview untouched), unclipped bar labels."""
    from adaptive_lab import ui_prefab

    assert ui_prefab._format_stage2_delta(77.7) == "77.7% smaller"
    assert ui_prefab._format_stage2_delta(-12.5) == "12.5% larger"
    assert ui_prefab._format_stage2_delta(0.0) == "0.0% change"

    literal_codec = "DRIFT start=10.0 end=12.0 net=+2.0\nWIN 1441107000,1441107600,1441107300,25.0,10.0,18.2,4.0,3"
    profile = {
        "profile_id": "polish_test",
        "source_url": "https://example.invalid/t4013.csv",
        "points": 300,
        "total_samples": 2500,
        "truncated": True,
        "vanilla_rmse": 3.75,
        "adaptive_rmse": 3.20,
        "rmse_improvement_pct": 14.7,
        "token_compression": {
            "raw_tokens_est": 2400,
            "csv_raw_tokens_est": 900,
            "compressed_tokens_est": 224,
            "compact_tokens_est": 50,
            "tokens_saved_pct": 90.7,
            "compact_tokens_saved_pct": 97.9,
            "tokens_saved_vs_csv_pct": 94.4,
            "codec_extra_savings_pct": 77.7,
        },
        "stream_summary": {
            "start_estimate": 10.0,
            "current_estimate": 12.0,
            "net_drift": 2.0,
            "regime_status": "calm_stable",
            "total_surprises": 2,
            "returned_surprises": 1,
        },
        "timeline": [
            {"t": 1441107000.0, "raw": 10.0, "vanilla": 10.0, "adaptive": 10.0, "nis": 0.2, "q_scale": 1.0},
            {"t": 1441107300.0, "raw": 25.0, "vanilla": 11.0, "adaptive": 14.0, "nis": 18.2, "q_scale": 4.0},
        ],
        "surprise_events": [
            {
                "t_start": 1441107000.0,
                "t_end": 1441107600.0,
                "t_peak": 1441107300.0,
                "raw_peak": 25.0,
                "expected_at_peak": 10.0,
                "peak_nis": 18.2,
                "peak_q_scale": 4.0,
                "duration_points": 3,
                "label": "SHIFT",
            }
        ],
        "overflow_bucket": {
            "count": 1,
            "t_start": 1441108200.0,
            "t_end": 1441108800.0,
            "mean_nis": 5.1,
            "max_nis": 5.1,
            "total_duration_points": 2,
        },
        "compact_packet": literal_codec,
    }
    wire = ui_prefab.build_adaptive_comparison_ui(profile).to_json()
    blob = json.dumps(wire, ensure_ascii=False)

    # Fix 2: positive codec savings says "77.7% smaller", never "-77.7% more"
    assert "Stage 2 Codec: 77.7% smaller" in blob
    assert "-77.7% more" not in blob

    # Fix 3: human-readable event & overflow lines show UTC dates; literal Stage-2 codec preview stays intact
    assert "2015-09-01 11:30 to 2015-09-01 11:40 (peak 2015-09-01 11:35, 3 pts)" in blob
    assert "[2015-09-01 11:50 to 2015-09-01 12:00]" in blob
    assert literal_codec.replace("\n", "\\n") in blob

    # Fix 4: Payload Mass Ratio horizontal bar uses concise unclipped labels
    assert '"payload": "Raw"' in blob
    assert '"payload": "JSON"' in blob
    assert '"payload": "Compact"' in blob



