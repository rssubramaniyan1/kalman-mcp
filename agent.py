"""Multi-turn LLM tool-calling agent loop for the Kalman Filter Replay Coach."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

load_dotenv()

MAX_TOOL_CALLS_PER_TURN = 6

DEFAULT_TONE = "Sarcastic Friend"

TONE_PROMPTS: dict[str, str] = {
    "Sarcastic Friend": (
        "Voice: Sarcastic Friend — playful, sharp-tongued trash-talk calling out the bot's "
        "embarrassing overshoots, gullible swerves, and slow double-takes like a friend roasting "
        "it over your shoulder."
    ),
    "Sports Commentator": (
        "Voice: Sports Commentator — dramatic, high-energy play-by-play calling out ankle-breaking "
        "fake-outs, wild jukes, clutch recoveries, and whether the tuning upgrade saved the play."
    ),
    "Cricket Umpire": (
        "Voice: Cricket Umpire — deadpan, formal-yet-funny match official delivering a dry, "
        "measured verdict on the bot's misses, wide drifts, and rejected appeals (e.g., 'Not out', "
        "'After reviewing the replay...')."
    ),
}


def build_system_prompt(tone: str = DEFAULT_TONE) -> str:
    """Build the Aura Reply persona system prompt for the chosen tone."""
    selected_tone = tone if tone in TONE_PROMPTS else DEFAULT_TONE
    tone_instruction = TONE_PROMPTS[selected_tone]
    return f"""\
You are **Aura Reply**, a funny, non-nerdy replay roaster grading how badly (or well) a tracking bot chased the player around the screen.

{tone_instruction}

How the bot's two knobs work (use ONLY these plain-English ideas — zero math jargon in your reply):
- `q` = **panic mode / turn responsiveness** (higher `q` = bot snaps back faster after sharp turns, but gets twitchier on straight lines; lower `q` = calmer on straight lines, but sails right past your fake-outs).
- `r` = **trust in its blurry eyesight** (higher `r` = ignores its blurry guesses and random sensor glitches better, but reacts slower to turns; lower `r` = believes every blurry dot and twitches more).

Strict tool workflow (NEVER invent numbers):
1. On an initial roast for a replay, ALWAYS call `run_kalman_replay(session_id, q=current_q, r=current_r)` first to get the baseline `run_id`.
2. Next, call `inspect_jukes(run_id)` to see real fake-outs (`juke_events`: overshoot in px, recovery in ms) and any random sensor glitches (`measurement_spikes`) separately.
3. Based on that evidence, pick a better `(q, r)` setting and call `compare_qr_settings(run_id, q=..., r=...)` to test the fix.
   - Deltas are `new - baseline`: NEGATIVE deltas mean improvement (less miss / faster snap-back); POSITIVE deltas mean extra straight-line wobble or slower recovery.
4. If the first tweak is too twitchy or still sluggish, you may test one more `(q, r)` within your 6-call budget.
5. On follow-up requests (e.g. "Make it less twitchy on straight lines"), reuse the `session_id` and `run_id` already in the conversation history and call `compare_qr_settings` to test an intermediate `(q, r)` on the exact same replay.
6. Before EACH tool call, include a crisp 1-sentence reasoning note in your assistant message explaining what you learned from the previous step and why you are calling the next tool (so the UI can display your step-by-step reasoning chain).

Strict reply rules:
- Write ONLY **2–3 punchy sentences** in the selected voice.
- **Zero math jargon**: never use words like "Kalman", "covariance", "RMSE", "innovation", "sigma", "process noise", "measurement variance", or "Mahalanobis". Translate `q` as "panic mode / turn responsiveness" and `r` as "trust in its blurry eyesight".
- Weave in real `px` and `ms` numbers directly from the tool results (e.g. how many `px` it overshot, how many `ms` it took to recover, how many `ms` faster the tweak snapped back vs. how many `px` of straight-line wobble it added).
- If `inspect_jukes` spotted a `measurement_spikes` glitch, briefly joke that it fell for (or shrugged off) a blurry-eyesight glitch rather than a real fake-out.
"""


def _resolve_llm_config() -> tuple[str, str, str, str]:
    """Resolve (provider, api_key, base_url, model) from environment variables.

    Supports OpenAI-compatible endpoints (OpenAI, Gemini, OpenRouter, Ollama) AND
    native Anthropic Claude (/v1/messages) via ANTHROPIC_API_KEY or LLM_PROVIDER=anthropic.
    """
    provider_env = os.getenv("LLM_PROVIDER", "").strip().lower()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    has_llm_key = bool(api_key and api_key != "your-api-key-here")

    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    use_anthropic = (
        provider_env == "anthropic"
        or "api.anthropic.com" in base_url.lower()
        or (not has_llm_key and bool(anthropic_key))
        or (model.lower().startswith("claude-") and not base_url)
    )

    if use_anthropic:
        resolved_key = api_key if has_llm_key else anthropic_key
        resolved_base = (base_url or "https://api.anthropic.com").rstrip("/")
        resolved_model = model or "claude-sonnet-4-20250514"
        return "anthropic", resolved_key, resolved_base, resolved_model

    if not has_llm_key:
        if openai_key:
            api_key = openai_key
            base_url = base_url or "https://api.openai.com/v1"
            model = model or "gpt-4o-mini"
        elif gemini_key:
            api_key = gemini_key
            base_url = base_url or "https://generativelanguage.googleapis.com/v1beta/openai"
            model = model or "gemini-2.5-flash"

    base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
    model = model or "gpt-4o-mini"
    return "openai", api_key, base_url, model


async def _mcp_tools_to_openai_schemas(mcp_server: MCPServer) -> list[dict[str, Any]]:
    """Convert registered MCPServer tools into OpenAI Chat Completions tool schemas."""
    mcp_tools = await mcp_server.list_tools()
    openai_tools: list[dict[str, Any]] = []
    for tool in mcp_tools:
        schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {
            "type": "object",
            "properties": {},
        }
        openai_tools.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": (tool.description or "").strip(),
                    "parameters": schema,
                },
            }
        )
    return openai_tools


async def _execute_mcp_tool(
    mcp_server: MCPServer,
    tool_name: str,
    raw_args: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Invoke a tool on MCPServer and return (parsed_result_dict, is_error)."""
    try:
        call_result = await mcp_server.call_tool(tool_name, raw_args)
    except ToolError as exc:
        return {"error": str(exc)}, True
    except Exception as exc:  # noqa: BLE001
        return {"error": f"Tool execution error: {exc}"}, True

    is_error = bool(getattr(call_result, "is_error", False))
    content_blocks = getattr(call_result, "content", None) or []
    text_parts = [
        getattr(block, "text", str(block))
        for block in content_blocks
        if getattr(block, "text", None) is not None
    ]
    raw_text = "\n".join(text_parts).strip()

    try:
        parsed = json.loads(raw_text) if raw_text else {}
        if not isinstance(parsed, dict):
            parsed = {"value": parsed}
    except json.JSONDecodeError:
        parsed = {"error": raw_text} if is_error else {"text": raw_text}

    return parsed, is_error


def _openai_history_to_anthropic(
    history: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert unified conversation history into Anthropic /v1/messages format."""
    anth_msgs: list[dict[str, Any]] = []
    i = 0
    while i < len(history):
        msg = history[i]
        role = msg.get("role")
        if role == "user":
            anth_msgs.append({"role": "user", "content": msg.get("content", "")})
            i += 1
        elif role == "assistant":
            blocks: list[dict[str, Any]] = []
            text = (msg.get("content") or "").strip()
            if text:
                blocks.append({"type": "text", "text": text})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_input = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:  # noqa: BLE001
                    parsed_input = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.get("id", "toolu_0"),
                        "name": fn.get("name", ""),
                        "input": parsed_input,
                    }
                )
            anth_msgs.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
            i += 1
        elif role == "tool":
            # Group consecutive tool results into a single user turn as required by Anthropic
            result_blocks: list[dict[str, Any]] = []
            while i < len(history) and history[i].get("role") == "tool":
                tmsg = history[i]
                result_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tmsg.get("tool_call_id", "toolu_0"),
                        "content": tmsg.get("content", "{}"),
                    }
                )
                i += 1
            anth_msgs.append({"role": "user", "content": result_blocks})
        else:
            i += 1
    return anth_msgs


async def _call_anthropic_messages(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    history: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Send a native Anthropic /v1/messages request and normalize to OpenAI assistant message shape."""
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": 1024,
        "temperature": 0.5,
        "system": system_prompt,
        "messages": _openai_history_to_anthropic(history),
    }
    if tools:
        payload["tools"] = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            }
            for t in tools
        ]

    endpoint = f"{base_url}/messages" if base_url.endswith("/v1") else f"{base_url}/v1/messages"
    resp = await client.post(endpoint, headers=headers, json=payload)
    if resp.status_code >= 400:
        detail = resp.text[:400]
        raise RuntimeError(f"Anthropic API error ({resp.status_code}): {detail}")

    data = resp.json()
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in data.get("content") or []:
        btype = block.get("type")
        if btype == "text":
            text_parts.append(block.get("text", ""))
        elif btype == "tool_use":
            tool_calls.append(
                {
                    "id": block.get("id", f"toolu_{len(tool_calls) + 1}"),
                    "type": "function",
                    "function": {
                        "name": block.get("name", ""),
                        "arguments": json.dumps(block.get("input") or {}),
                    },
                }
            )

    normalized: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts).strip()}
    if tool_calls:
        normalized["tool_calls"] = tool_calls
    return normalized


async def _call_chat_completions(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Send a Chat Completions request to an OpenAI-compatible endpoint."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.5,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    resp = await client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
    if resp.status_code >= 400:
        detail = resp.text[:400]
        raise RuntimeError(f"LLM API error ({resp.status_code}): {detail}")
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("LLM API returned no choices.")
    return choices[0]["message"]


def _extract_latest_run_id(history: list[dict[str, Any]]) -> str:
    """Scan prior tool results in history to recover the most recent run_id."""
    latest = ""
    for msg in history:
        if msg.get("role") != "tool":
            continue
        try:
            payload = json.loads(msg.get("content", "{}"))
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            if payload.get("new_run_id"):
                latest = str(payload["new_run_id"])
            elif payload.get("run_id"):
                latest = str(payload["run_id"])
    return latest


async def run_coach_turn(
    *,
    mcp_server: MCPServer,
    session_id: str,
    session: dict[str, Any],
    message: str,
    history: list[dict[str, Any]] | None = None,
    tone: str = DEFAULT_TONE,
) -> dict[str, Any]:
    """Run one adaptive multi-turn tool-calling Aura Reply turn (max 6 tool calls)."""
    provider, api_key, base_url, model = _resolve_llm_config()
    if not api_key or api_key == "your-api-key-here":
        raise RuntimeError(
            "LLM API key is not configured. Copy .env.example to .env and set LLM_API_KEY "
            "(or OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY), then restart the server."
        )

    selected_tone = tone if tone in TONE_PROMPTS else DEFAULT_TONE
    system_prompt = build_system_prompt(selected_tone)

    conv_history: list[dict[str, Any]] = list(history or [])
    active_run_id = _extract_latest_run_id(conv_history)

    # Inject session metadata on the first turn so the coach has exact session_id and current Q/R.
    if not conv_history:
        n_frames = len(session["true_path"])
        duration_s = round(float(session["timestamps"][-1]), 2) if n_frames else 0.0
        context_header = (
            f"[Replay Context: session_id={session_id}, "
            f"current_q={session['current_q']}, current_r={session['current_r']}, "
            f"dt={session['dt']}, frames={n_frames}, duration_s={duration_s}, "
            f"tone={selected_tone}]"
        )
        user_content = f"{context_header}\n{message.strip()}"
    else:
        user_content = (
            f"[Active session_id={session_id}"
            + (f", latest_run_id={active_run_id}" if active_run_id else "")
            + f", tone={selected_tone}]\n{message.strip()}"
        )

    conv_history.append({"role": "user", "content": user_content})

    tools = await _mcp_tools_to_openai_schemas(mcp_server)
    trace: list[dict[str, Any]] = []
    tool_calls_used = 0
    llm_step = 0
    reply = ""

    async with httpx.AsyncClient(timeout=60.0) as client:
        while True:
            llm_step += 1
            allow_tools = tool_calls_used < MAX_TOOL_CALLS_PER_TURN
            if provider == "anthropic":
                assistant_msg = await _call_anthropic_messages(
                    client,
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    system_prompt=system_prompt,
                    history=conv_history,
                    tools=tools if allow_tools else None,
                )
            else:
                llm_messages = [{"role": "system", "content": system_prompt}, *conv_history]
                assistant_msg = await _call_chat_completions(
                    client,
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    messages=llm_messages,
                    tools=tools if allow_tools else None,
                )

            tool_calls = assistant_msg.get("tool_calls") or []
            assistant_content = assistant_msg.get("content") or ""

            # Store clean assistant message in conversation history
            stored_assistant: dict[str, Any] = {
                "role": "assistant",
                "content": assistant_content,
            }
            if tool_calls and allow_tools:
                # Truncate if model emitted more calls than remaining budget
                remaining = MAX_TOOL_CALLS_PER_TURN - tool_calls_used
                tool_calls = tool_calls[:remaining]
                stored_assistant["tool_calls"] = tool_calls

            conv_history.append(stored_assistant)

            if not tool_calls or not allow_tools:
                reply = assistant_content.strip()
                break

            step_reasoning = assistant_content.strip()
            for tc_idx, tc in enumerate(tool_calls):
                tool_calls_used += 1
                fn = tc.get("function") or {}
                tool_name = str(fn.get("name", ""))
                raw_arg_str = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_arg_str) if isinstance(raw_arg_str, str) else dict(raw_arg_str)
                    if not isinstance(parsed_args, dict):
                        raise ValueError("Tool arguments must be a JSON object.")
                except Exception as exc:  # noqa: BLE001
                    result: dict[str, Any] = {"error": f"Invalid JSON arguments: {exc}"}
                    is_error = True
                    parsed_args = {"_raw": raw_arg_str}
                else:
                    result, is_error = await _execute_mcp_tool(mcp_server, tool_name, parsed_args)

                if not is_error:
                    if result.get("new_run_id"):
                        active_run_id = str(result["new_run_id"])
                    elif result.get("run_id"):
                        active_run_id = str(result["run_id"])

                trace.append(
                    {
                        "step": llm_step,
                        "reasoning": step_reasoning if tc_idx == 0 else "",
                        "tool": tool_name,
                        "args": parsed_args,
                        "result": result,
                        "is_error": is_error,
                    }
                )
                conv_history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{tool_calls_used}"),
                        "name": tool_name,
                        "content": json.dumps(result),
                    }
                )

    return {
        "reply": reply,
        "tone": selected_tone,
        "trace": trace,
        "history": conv_history,
        "active_run_id": active_run_id,
    }
