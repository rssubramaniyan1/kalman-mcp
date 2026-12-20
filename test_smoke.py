"""Deterministic smoke test for the Kalman Filter MCP tools, ToolError paths, and agent loop."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, patch

import numpy as np
from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ToolError

import agent
import server


def build_synthetic_replay(
    *,
    dt: float = 0.016,
    straight_s: float = 2.5,
    post_juke_s: float = 3.5,
    speed_px_s: float = 300.0,
    noise_sigma_px: float = 15.0,
    spike_time_s: float = 4.5,
    spike_magnitude_px: float = 180.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a deterministic replay: straight line -> 180-deg juke -> one noisy measurement spike."""
    rng = np.random.default_rng(seed)
    n1 = int(round(straight_s / dt))
    n2 = int(round(post_juke_s / dt))

    true_path: list[list[float]] = []
    x, y = 100.0, 250.0
    for _ in range(n1):
        true_path.append([round(x, 3), round(y, 3)])
        x += speed_px_s * dt
    for _ in range(n2):
        true_path.append([round(x, 3), round(y, 3)])
        x -= speed_px_s * dt

    tp_arr = np.array(true_path, dtype=np.float64)
    meas_arr = tp_arr + rng.normal(0.0, noise_sigma_px, size=tp_arr.shape)

    spike_idx = int(round(spike_time_s / dt))
    meas_arr[spike_idx] += np.array([0.0, spike_magnitude_px])

    return {
        "dt": dt,
        "true_path": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in tp_arr],
        "measurements": [[round(float(m[0]), 3), round(float(m[1]), 3)] for m in meas_arr],
        "current_q": 10000.0,
        "current_r": 225.0,
        "_expected_juke_time_s": n1 * dt,
        "_expected_spike_time_s": spike_idx * dt,
    }


def _call_mcp_json(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Invoke a tool through MCPServer and parse its JSON text response."""
    res = asyncio.run(server.mcp_server.call_tool(name, args))
    assert not res.is_error, f"Unexpected MCP error for {name}: {res}"
    return json.loads(res.content[0].text)


def _assert_mcp_tool_error(name: str, args: dict[str, Any], expected_substr: str) -> None:
    """Assert that invoking a tool through MCPServer raises ToolError with an actionable message."""
    try:
        asyncio.run(server.mcp_server.call_tool(name, args))
    except ToolError as exc:
        assert expected_substr.lower() in str(exc).lower(), (
            f"Expected '{expected_substr}' in ToolError, got: {exc}"
        )
        return
    raise AssertionError(f"Expected ToolError for {name}({args}), but call succeeded.")


def run_smoke_tests() -> None:
    server.reset_store()
    client = TestClient(server.app)

    # 1. Verify UI and MCP tool listing endpoints
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Kalman Physics Sandbox" in r_index.text
    assert "Roast this replay" in r_index.text
    assert "Aura Reply" in r_index.text
    assert "Show the nerdy math" in r_index.text

    r_tools = client.get("/api/tools")
    assert r_tools.status_code == 200
    tool_names = {t["name"] for t in r_tools.json()}
    assert tool_names == {"run_kalman_replay", "inspect_jukes", "compare_qr_settings"}
    print("[PASS] Endpoints GET / and GET /api/tools verified (3 MCP tools registered)")

    # 2. Save synthetic replay via POST /api/sessions
    synth = build_synthetic_replay()
    payload = {k: v for k, v in synth.items() if not k.startswith("_")}
    r_sess = client.post("/api/sessions", json=payload)
    assert r_sess.status_code == 200, r_sess.text
    sess_info = r_sess.json()
    session_id = sess_info["session_id"]
    assert session_id == "s_01"
    assert sess_info["detected_jukes"] == 1
    print(
        f"[PASS] Saved synthetic replay {session_id}: "
        f"{sess_info['frames']} frames, {sess_info['duration_s']}s, "
        f"detected_jukes={sess_info['detected_jukes']}"
    )

    # 3. Verify Tool 1: run_kalman_replay
    baseline = _call_mcp_json(
        "run_kalman_replay",
        {"session_id": session_id, "q": 10000.0, "r": 225.0},
    )
    assert baseline["run_id"] == "r_01"
    assert baseline["session_id"] == session_id
    for key in ("pos_rmse_px", "pred_05s_rmse_px", "straight_rmse_px"):
        assert key in baseline and baseline[key] > 0
    print(f"[PASS] run_kalman_replay -> {baseline}")

    # 4. Verify Tool 2: inspect_jukes (180-deg juke separated from 1 noisy spike)
    inspected = _call_mcp_json("inspect_jukes", {"run_id": baseline["run_id"]})
    jukes = inspected["juke_events"]
    spikes = inspected["measurement_spikes"]
    assert len(jukes) == 1, f"Expected 1 sharp juke, got {jukes}"
    assert abs(jukes[0]["time_s"] - synth["_expected_juke_time_s"]) < 0.08
    assert jukes[0]["turn_angle_deg"] >= 170.0
    assert jukes[0]["overshoot_px"] > 20.0
    assert jukes[0]["recovery_ms"] > 100.0

    assert len(spikes) == 1, f"Expected 1 isolated measurement spike, got {spikes}"
    assert abs(spikes[0]["time_s"] - synth["_expected_spike_time_s"]) < 0.08
    assert spikes[0]["innovation_sigma"] >= 6.0
    print(f"[PASS] inspect_jukes -> juke={jukes[0]}, spike={spikes[0]}")

    # 5. Verify Tool 3: compare_qr_settings (higher Q -> faster juke recovery, higher straight-line RMSE)
    comparison = _call_mcp_json(
        "compare_qr_settings",
        {"run_id": baseline["run_id"], "q": 150000.0, "r": 225.0},
    )
    assert comparison["baseline_run_id"] == "r_01"
    assert comparison["new_run_id"] == "r_02"
    assert comparison["post_juke_rmse_delta_px"] < 0, f"Expected post-juke improvement: {comparison}"
    assert comparison["avg_recovery_delta_ms"] < 0, f"Expected faster recovery: {comparison}"
    assert comparison["straight_rmse_delta_px"] > 0, f"Expected straight-line jitter trade-off: {comparison}"
    print(f"[PASS] compare_qr_settings -> {comparison}")

    # 6. Verify all ToolError paths
    _assert_mcp_tool_error(
        "run_kalman_replay",
        {"session_id": "s_99", "q": 10000.0, "r": 225.0},
        "Play and save a run first",
    )
    _assert_mcp_tool_error(
        "run_kalman_replay",
        {"session_id": session_id, "q": 0.0, "r": 225.0},
        "must be > 0",
    )
    _assert_mcp_tool_error(
        "run_kalman_replay",
        {"session_id": session_id, "q": 10000.0, "r": -5.0},
        "must be > 0",
    )
    _assert_mcp_tool_error(
        "inspect_jukes",
        {"run_id": "r_99"},
        "Call run_kalman_replay first",
    )
    _assert_mcp_tool_error(
        "compare_qr_settings",
        {"run_id": "r_99", "q": 50000.0, "r": 225.0},
        "Call run_kalman_replay first",
    )
    _assert_mcp_tool_error(
        "compare_qr_settings",
        {"run_id": baseline["run_id"], "q": -10.0, "r": 225.0},
        "must be > 0",
    )
    print("[PASS] All ToolError validation paths verified")

    # 7. Verify multi-turn agent loop + follow-up continuity with mocked LLM responses
    mock_responses = [
        # Turn 1, step 1: run baseline
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "run_kalman_replay",
                        "arguments": json.dumps({"session_id": session_id, "q": 10000.0, "r": 225.0}),
                    },
                }
            ],
        },
        # Turn 1, step 2: inspect jukes on r_03
        {
            "role": "assistant",
            "content": "Baseline r_03 is ready; inspecting jukes vs. sensor glitches next.",
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "inspect_jukes",
                        "arguments": json.dumps({"run_id": "r_03"}),
                    },
                }
            ],
        },
        # Turn 1, step 3: compare higher Q
        {
            "role": "assistant",
            "content": "Found a 180-deg juke with 46.27 px overshoot; testing higher Q=150000.",
            "tool_calls": [
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {
                        "name": "compare_qr_settings",
                        "arguments": json.dumps({"run_id": "r_03", "q": 150000.0, "r": 225.0}),
                    },
                }
            ],
        },
        # Turn 1, final reply
        {
            "role": "assistant",
            "content": "Baseline r_03 overshot the 180-deg juke; raising Q to 150000 (r_04) cut recovery time at a modest straight-line jitter cost.",
        },
        # Turn 2 (follow-up), step 1: test intermediate Q on same baseline r_03
        {
            "role": "assistant",
            "content": "Testing intermediate Q=50000 against r_03 to calm straight-line wobble.",
            "tool_calls": [
                {
                    "id": "call_4",
                    "type": "function",
                    "function": {
                        "name": "compare_qr_settings",
                        "arguments": json.dumps({"run_id": "r_03", "q": 50000.0, "r": 225.0}),
                    },
                }
            ],
        },
        # Turn 2, final reply
        {
            "role": "assistant",
            "content": "Intermediate Q=50000 (r_05) keeps straight lines steadier while preserving most of the post-juke gain.",
        },
    ]

    mock_llm = AsyncMock(side_effect=mock_responses)
    with (
        patch.object(agent, "_resolve_llm_config", return_value=("openai", "test-key", "https://example.invalid/v1", "mock-model")),
        patch.object(agent, "_call_chat_completions", new=mock_llm),
    ):
        r_turn1 = client.post(
            "/api/coach",
            json={"session_id": session_id, "message": "Roast this replay.", "history": []},
        )
        assert r_turn1.status_code == 200, r_turn1.text
        t1 = r_turn1.json()
        assert t1["tone"] == "Sarcastic Friend"
        assert "Sarcastic Friend" in mock_llm.call_args_list[0].kwargs["messages"][0]["content"]
        assert len(t1["trace"]) == 3
        assert [s["tool"] for s in t1["trace"]] == [
            "run_kalman_replay",
            "inspect_jukes",
            "compare_qr_settings",
        ]
        assert [s["step"] for s in t1["trace"]] == [1, 2, 3]
        assert "inspecting jukes" in t1["trace"][1]["reasoning"]
        assert "180-deg juke" in t1["trace"][2]["reasoning"]
        # Confirm every call inside Turn 1 carried all prior interactions (strictly growing messages)
        msg_counts_t1 = [len(c.kwargs["messages"]) for c in mock_llm.call_args_list[:4]]
        assert msg_counts_t1 == sorted(msg_counts_t1) and len(set(msg_counts_t1)) == 4
        assert all(not s["is_error"] for s in t1["trace"])
        assert t1["active_run_id"] == "r_04"

        r_turn2 = client.post(
            "/api/coach",
            json={
                "session_id": session_id,
                "message": "Make it less twitchy on straight lines",
                "history": t1["history"],
                "tone": "Cricket Umpire",
            },
        )
        assert r_turn2.status_code == 200, r_turn2.text
        t2 = r_turn2.json()
        assert t2["tone"] == "Cricket Umpire"
        assert "Cricket Umpire" in mock_llm.call_args_list[-1].kwargs["messages"][0]["content"]
        assert len(t2["trace"]) == 1
        assert t2["trace"][0]["tool"] == "compare_qr_settings"
        assert "intermediate Q=50000" in t2["trace"][0]["reasoning"]
        assert t2["active_run_id"] == "r_05"
        assert len(t2["history"]) > len(t1["history"])
    print("[PASS] Multi-turn /api/coach loop, reasoning chain, tone selector & history continuity verified")

    # 8. Verify live Streamable HTTP /mcp endpoint (for Claude Desktop/Code & ChatGPT MCP clients)
    with TestClient(server.app) as mcp_client:
        mcp_headers = {"Accept": "application/json, text/event-stream"}
        r_init = mcp_client.post(
            "/mcp",
            headers=mcp_headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "smoke-test", "version": "1.0"},
                },
            },
        )
        assert r_init.status_code == 200, r_init.text
        assert r_init.json()["result"]["serverInfo"]["name"] == "kalman-replay-coach"

        r_list = mcp_client.post(
            "/mcp",
            headers=mcp_headers,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert r_list.status_code == 200, r_list.text
        listed_names = {t["name"] for t in r_list.json()["result"]["tools"]}
        assert listed_names == {"run_kalman_replay", "inspect_jukes", "compare_qr_settings"}

        r_call = mcp_client.post(
            "/mcp",
            headers=mcp_headers,
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "run_kalman_replay",
                    "arguments": {"session_id": session_id, "q": 45000.0, "r": 225.0},
                },
            },
        )
        assert r_call.status_code == 200, r_call.text
        call_payload = json.loads(r_call.json()["result"]["content"][0]["text"])
        assert call_payload["session_id"] == session_id
        assert call_payload["run_id"] == "r_06"
    print("[PASS] Streamable HTTP /mcp endpoint verified (initialize, tools/list, tools/call)")

    # 9. Verify native Anthropic Claude /v1/messages adapter
    class _FakeHttpResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self.status_code = 200
            self._body = body
            self.text = json.dumps(body)

        def json(self) -> dict[str, Any]:
            return self._body

    anthropic_resps = [
        _FakeHttpResp(
            {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "inspect_jukes",
                        "input": {"run_id": "r_06"},
                    }
                ]
            }
        ),
        _FakeHttpResp(
            {
                "content": [
                    {
                        "type": "text",
                        "text": "Claude reviewed r_06: 40.5 px overshoot, 224 ms recovery, and a separate 10.04 glitch.",
                    }
                ]
            }
        ),
    ]
    mock_post = AsyncMock(side_effect=anthropic_resps)
    with (
        patch.object(
            agent,
            "_resolve_llm_config",
            return_value=("anthropic", "sk-ant-test", "https://api.anthropic.com", "claude-sonnet-4-20250514"),
        ),
        patch("httpx.AsyncClient.post", new=mock_post),
    ):
        r_claude = client.post(
            "/api/coach",
            json={
                "session_id": session_id,
                "message": "Inspect r_06 via Claude.",
                "history": [],
                "tone": "Sports Commentator",
            },
        )
        assert r_claude.status_code == 200, r_claude.text
        c_data = r_claude.json()
        assert c_data["tone"] == "Sports Commentator"
        assert len(c_data["trace"]) == 1
        assert c_data["trace"][0]["tool"] == "inspect_jukes"
        assert not c_data["trace"][0]["is_error"]
        assert "Claude reviewed r_06" in c_data["reply"]
        # Confirm second call sent grouped tool_result block to /v1/messages
        second_payload = mock_post.call_args_list[1].kwargs["json"]
        assert second_payload["messages"][-1]["role"] == "user"
        assert second_payload["messages"][-1]["content"][0]["type"] == "tool_result"
    print("[PASS] Native Anthropic Claude /v1/messages adapter verified")
    print("\nALL SMOKE TESTS PASSED.")


if __name__ == "__main__":
    run_smoke_tests()
