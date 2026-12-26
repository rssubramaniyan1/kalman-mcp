"""Suite 4: Streamable HTTP /mcp Protocol Contract, Error Propagation & Security Tests."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import server
from test_smoke import build_synthetic_replay

MCP_HEADERS = {"Accept": "application/json, text/event-stream"}


def _mcp_rpc(client: TestClient, method: str, params: dict, req_id: int = 1, headers: dict | None = None):
    return client.post(
        "/mcp",
        headers=headers or MCP_HEADERS,
        json={"jsonrpc": "2.0", "id": req_id, "method": method, "params": params},
    )


def test_mcp_initialize_and_tool_schema_contract() -> None:
    """POST /mcp exposes exact JSON Schemas and required parameters for all 3 custom MCP tools."""
    with TestClient(server.app) as client:
        r_init = _mcp_rpc(
            client,
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "pytest-mcp", "version": "1.0"},
            },
            req_id=1,
        )
        assert r_init.status_code == 200
        info = r_init.json()["result"]["serverInfo"]
        assert info["name"] == "kalman-replay-coach"

        r_list = _mcp_rpc(client, "tools/list", {}, req_id=2)
        assert r_list.status_code == 200
        tools = {t["name"]: t for t in r_list.json()["result"]["tools"]}
        assert set(tools.keys()) == {"run_kalman_replay", "inspect_jukes", "compare_qr_settings"}

        assert set(tools["run_kalman_replay"]["inputSchema"]["required"]) == {"session_id", "q", "r"}
        assert set(tools["inspect_jukes"]["inputSchema"]["required"]) == {"run_id"}
        assert set(tools["compare_qr_settings"]["inputSchema"]["required"]) == {"run_id", "q", "r"}
        for t in tools.values():
            assert t.get("description") and len(t["description"]) > 20


def test_mcp_tool_error_propagation_over_http() -> None:
    """ToolError raised inside MCP tools propagates cleanly over /mcp with isError=True and actionable text."""
    with TestClient(server.app) as client:
        r_missing = _mcp_rpc(
            client,
            "tools/call",
            {"name": "inspect_jukes", "arguments": {"run_id": "r_99"}},
            req_id=10,
        )
        assert r_missing.status_code == 200
        res_obj = r_missing.json()["result"]
        assert res_obj["isError"] is True
        assert "run_kalman_replay" in res_obj["content"][0]["text"]

        # Seed session, then pass negative q over /mcp
        synth = build_synthetic_replay(seed=42)
        payload = {k: v for k, v in synth.items() if not k.startswith("_")}
        sid = client.post("/api/sessions", json=payload).json()["session_id"]

        r_bad_q = _mcp_rpc(
            client,
            "tools/call",
            {"name": "run_kalman_replay", "arguments": {"session_id": sid, "q": -50.0, "r": 225.0}},
            req_id=11,
        )
        assert r_bad_q.status_code == 200
        bad_obj = r_bad_q.json()["result"]
        assert bad_obj["isError"] is True
        assert "must be > 0" in bad_obj["content"][0]["text"]


def test_mcp_dns_rebinding_host_protection(monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /mcp rejects untrusted Host headers (DNS rebinding protection) and respects MCP_ALLOWED_HOSTS."""
    with TestClient(server.app) as client:
        spoofed_headers = {**MCP_HEADERS, "Host": "evil.example.com"}
        r_blocked = _mcp_rpc(client, "tools/list", {}, req_id=20, headers=spoofed_headers)
        assert r_blocked.status_code == 421

    monkeypatch.setenv("MCP_ALLOWED_HOSTS", "demo.trycloudflare.com, custom.ngrok-free.app")
    sec = server._build_mcp_transport_security()
    assert sec.enable_dns_rebinding_protection is True
    assert "demo.trycloudflare.com" in sec.allowed_hosts
    assert "custom.ngrok-free.app" in sec.allowed_hosts
    assert "https://demo.trycloudflare.com" in sec.allowed_origins


def test_shared_state_across_rest_and_mcp_endpoints() -> None:
    """A session saved via REST POST /api/sessions is immediately callable over POST /mcp and readable via GET /api/runs."""
    with TestClient(server.app) as client:
        synth = build_synthetic_replay(seed=42)
        payload = {k: v for k, v in synth.items() if not k.startswith("_")}
        sid = client.post("/api/sessions", json=payload).json()["session_id"]
        assert sid == "s_01"

        # Step 1: run_kalman_replay via /mcp
        r1 = _mcp_rpc(
            client,
            "tools/call",
            {"name": "run_kalman_replay", "arguments": {"session_id": sid, "q": 10000.0, "r": 225.0}},
            req_id=30,
        )
        run1 = json.loads(r1.json()["result"]["content"][0]["text"])
        assert run1["run_id"] == "r_01"

        # Step 2: inspect_jukes via /mcp
        r2 = _mcp_rpc(
            client,
            "tools/call",
            {"name": "inspect_jukes", "arguments": {"run_id": "r_01"}},
            req_id=31,
        )
        insp = json.loads(r2.json()["result"]["content"][0]["text"])
        assert len(insp["juke_events"]) == 1
        assert len(insp["measurement_spikes"]) == 1

        # Step 3: compare_qr_settings via /mcp
        r3 = _mcp_rpc(
            client,
            "tools/call",
            {"name": "compare_qr_settings", "arguments": {"run_id": "r_01", "q": 45000.0, "r": 225.0}},
            req_id=32,
        )
        cmp_out = json.loads(r3.json()["result"]["content"][0]["text"])
        assert cmp_out["new_run_id"] == "r_02"
        assert cmp_out["avg_recovery_delta_ms"] < 0

        # Step 4: verify REST GET /api/runs/r_02 sees the run created over /mcp!
        r_get = client.get("/api/runs/r_02")
        assert r_get.status_code == 200
        run2_rest = r_get.json()
        assert run2_rest["session_id"] == "s_01"
        assert run2_rest["q"] == 45000.0
        assert len(run2_rest["estimates"]) == len(synth["true_path"])
