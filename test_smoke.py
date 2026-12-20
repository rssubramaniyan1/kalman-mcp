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
            "content": "",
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
            "content": "",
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
            "content": "",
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
        patch.object(agent, "_resolve_llm_config", return_value=("test-key", "https://example.invalid/v1", "mock-model")),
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
        assert t2["active_run_id"] == "r_05"
        assert len(t2["history"]) > len(t1["history"])
    print("[PASS] Multi-turn /api/coach loop, tone selector & follow-up history continuity verified")
    print("\nALL SMOKE TESTS PASSED.")


if __name__ == "__main__":
    run_smoke_tests()
