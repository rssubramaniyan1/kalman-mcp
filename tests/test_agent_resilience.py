"""Suite 3: Agent Loop, Budget Cap, Error Self-Correction, Provider Adapters & Tone Tests."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

import agent
import server
from test_smoke import build_synthetic_replay


def _seed_session(client: TestClient) -> str:
    synth = build_synthetic_replay(seed=42)
    payload = {k: v for k, v in synth.items() if not k.startswith("_")}
    res = client.post("/api/sessions", json=payload)
    assert res.status_code == 200
    return res.json()["session_id"]


def test_max_tool_calls_budget_enforced_and_synthesizes_final_reply() -> None:
    """An infinite tool-calling LLM is capped at MAX_TOOL_CALLS_PER_TURN (6) and forced to synthesize a final reply."""
    client = TestClient(server.app)
    sid = _seed_session(client)

    call_count = 0

    async def endless_llm(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        # When tools=None (budget exhausted), return final answer
        if kwargs.get("tools") is None:
            return {"role": "assistant", "content": "Budget cap reached — final synthesized roast."}
        return {
            "role": "assistant",
            "content": f"Attempting tool step {call_count}.",
            "tool_calls": [
                {
                    "id": f"call_{call_count}",
                    "type": "function",
                    "function": {
                        "name": "run_kalman_replay",
                        "arguments": json.dumps({"session_id": sid, "q": 10000.0 + call_count * 1000.0, "r": 225.0}),
                    },
                }
            ],
        }

    with (
        patch.object(agent, "_resolve_llm_config", return_value=("openai", "k", "https://example.invalid/v1", "m")),
        patch.object(agent, "_call_chat_completions", side_effect=endless_llm),
    ):
        res = client.post("/api/coach", json={"session_id": sid, "message": "Roast it", "history": []})
        assert res.status_code == 200, res.text
        data = res.json()
        assert len(data["trace"]) == agent.MAX_TOOL_CALLS_PER_TURN
        assert call_count == agent.MAX_TOOL_CALLS_PER_TURN + 1
        assert "Budget cap reached" in data["reply"]


def test_agent_self_corrects_after_tool_error() -> None:
    """When the LLM passes invalid args, ToolError is recorded (is_error=True) and fed back so it self-corrects."""
    client = TestClient(server.app)
    sid = _seed_session(client)

    responses = [
        # Step 1: invalid call (unknown run_id + negative q)
        {
            "role": "assistant",
            "content": "Trying compare_qr_settings directly.",
            "tool_calls": [
                {
                    "id": "bad_1",
                    "type": "function",
                    "function": {
                        "name": "compare_qr_settings",
                        "arguments": json.dumps({"run_id": "r_99", "q": -10.0, "r": 225.0}),
                    },
                }
            ],
        },
        # Step 2: self-corrected call to run_kalman_replay
        {
            "role": "assistant",
            "content": "Oops, I need a valid run_id first — calling run_kalman_replay.",
            "tool_calls": [
                {
                    "id": "good_1",
                    "type": "function",
                    "function": {
                        "name": "run_kalman_replay",
                        "arguments": json.dumps({"session_id": sid, "q": 10000.0, "r": 225.0}),
                    },
                }
            ],
        },
        # Step 3: final answer
        {
            "role": "assistant",
            "content": "Recovered cleanly and evaluated r_01!",
        },
    ]

    with (
        patch.object(agent, "_resolve_llm_config", return_value=("openai", "k", "https://example.invalid/v1", "m")),
        patch.object(agent, "_call_chat_completions", new=AsyncMock(side_effect=responses)),
    ):
        res = client.post("/api/coach", json={"session_id": sid, "message": "Roast it", "history": []})
        assert res.status_code == 200
        data = res.json()
        assert len(data["trace"]) == 2
        assert data["trace"][0]["is_error"] is True
        assert "error" in data["trace"][0]["result"]
        assert data["trace"][1]["is_error"] is False
        assert data["active_run_id"] == "r_01"


def test_malformed_json_arguments_handled_without_crashing() -> None:
    """Malformed JSON in tool arguments is captured as is_error=True instead of raising 500."""
    client = TestClient(server.app)
    sid = _seed_session(client)

    responses = [
        {
            "role": "assistant",
            "content": "Calling tool with malformed JSON.",
            "tool_calls": [
                {
                    "id": "bad_json",
                    "type": "function",
                    "function": {"name": "run_kalman_replay", "arguments": "{not valid json"},
                }
            ],
        },
        {"role": "assistant", "content": "Handled invalid JSON gracefully."},
    ]

    with (
        patch.object(agent, "_resolve_llm_config", return_value=("openai", "k", "https://example.invalid/v1", "m")),
        patch.object(agent, "_call_chat_completions", new=AsyncMock(side_effect=responses)),
    ):
        res = client.post("/api/coach", json={"session_id": sid, "message": "Roast it", "history": []})
        assert res.status_code == 200
        data = res.json()
        assert data["trace"][0]["is_error"] is True
        assert "Invalid JSON" in data["trace"][0]["result"]["error"]


def test_missing_api_key_returns_actionable_400(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing API key returns HTTP 400 with setup guidance rather than HTTP 500."""
    for env_key in ("LLM_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(env_key, raising=False)

    client = TestClient(server.app)
    sid = _seed_session(client)
    res = client.post("/api/coach", json={"session_id": sid, "message": "Roast it", "history": []})
    assert res.status_code == 400
    assert ".env" in res.json()["detail"]


def test_upstream_429_and_500_return_clean_400() -> None:
    """Upstream OpenAI 429 and Anthropic 500 errors surface cleanly as HTTP 400."""
    client = TestClient(server.app)
    sid = _seed_session(client)

    class _ErrResp:
        def __init__(self, code: int, text: str) -> None:
            self.status_code = code
            self.text = text

    with (
        patch.object(agent, "_resolve_llm_config", return_value=("openai", "k", "https://api.openai.com/v1", "gpt-4o-mini")),
        patch("httpx.AsyncClient.post", new=AsyncMock(return_value=_ErrResp(429, "rate limit exceeded"))),
    ):
        r1 = client.post("/api/coach", json={"session_id": sid, "message": "Roast", "history": []})
        assert r1.status_code == 400
        assert "429" in r1.json()["detail"]

    with (
        patch.object(agent, "_resolve_llm_config", return_value=("anthropic", "k", "https://api.anthropic.com", "claude-sonnet-4-20250514")),
        patch("httpx.AsyncClient.post", new=AsyncMock(return_value=_ErrResp(500, "overloaded"))),
    ):
        r2 = client.post("/api/coach", json={"session_id": sid, "message": "Roast", "history": []})
        assert r2.status_code == 400
        assert "Anthropic API error (500)" in r2.json()["detail"]


def test_parallel_tool_calls_and_anthropic_history_grouping() -> None:
    """Two parallel tool calls in one assistant message share step, avoid duplicate reasoning, and group cleanly for Anthropic."""
    client = TestClient(server.app)
    sid = _seed_session(client)

    responses = [
        {
            "role": "assistant",
            "content": "Running two candidate Q values in parallel.",
            "tool_calls": [
                {
                    "id": "p_1",
                    "type": "function",
                    "function": {
                        "name": "run_kalman_replay",
                        "arguments": json.dumps({"session_id": sid, "q": 10000.0, "r": 225.0}),
                    },
                },
                {
                    "id": "p_2",
                    "type": "function",
                    "function": {
                        "name": "run_kalman_replay",
                        "arguments": json.dumps({"session_id": sid, "q": 50000.0, "r": 225.0}),
                    },
                },
            ],
        },
        {"role": "assistant", "content": "Compared both runs."},
    ]

    with (
        patch.object(agent, "_resolve_llm_config", return_value=("openai", "k", "https://example.invalid/v1", "m")),
        patch.object(agent, "_call_chat_completions", new=AsyncMock(side_effect=responses)),
    ):
        res = client.post("/api/coach", json={"session_id": sid, "message": "Compare two Qs", "history": []})
        assert res.status_code == 200
        data = res.json()
        assert len(data["trace"]) == 2
        assert data["trace"][0]["step"] == 1 and data["trace"][1]["step"] == 1
        assert data["trace"][0]["reasoning"] == "Running two candidate Q values in parallel."
        assert data["trace"][1]["reasoning"] == ""

        # Verify Anthropic converter groups the 2 consecutive tool results into ONE user turn
        anth_msgs = agent._openai_history_to_anthropic(data["history"])
        roles = [m["role"] for m in anth_msgs]
        assert roles == ["user", "assistant", "user", "assistant"]
        grouped_tool_turn = anth_msgs[2]["content"]
        assert isinstance(grouped_tool_turn, list) and len(grouped_tool_turn) == 2
        assert all(b["type"] == "tool_result" for b in grouped_tool_turn)


@pytest.mark.parametrize(
    ("requested_tone", "expected_tone"),
    [
        ("Sarcastic Friend", "Sarcastic Friend"),
        ("Sports Commentator", "Sports Commentator"),
        ("Cricket Umpire", "Cricket Umpire"),
        ("Unknown Pirate Mode", "Sarcastic Friend"),
    ],
)
def test_all_tones_and_unknown_fallback(requested_tone: str, expected_tone: str) -> None:
    """All 3 Aura Reply tones work and any unknown tone falls back cleanly to Sarcastic Friend."""
    client = TestClient(server.app)
    sid = _seed_session(client)
    mock_llm = AsyncMock(return_value={"role": "assistant", "content": "Short roast."})

    with (
        patch.object(agent, "_resolve_llm_config", return_value=("openai", "k", "https://example.invalid/v1", "m")),
        patch.object(agent, "_call_chat_completions", new=mock_llm),
    ):
        res = client.post(
            "/api/coach",
            json={"session_id": sid, "message": "Roast it", "history": [], "tone": requested_tone},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["tone"] == expected_tone
        sys_msg = mock_llm.call_args.kwargs["messages"][0]["content"]
        assert expected_tone in sys_msg
