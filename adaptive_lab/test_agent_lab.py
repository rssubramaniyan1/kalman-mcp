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

