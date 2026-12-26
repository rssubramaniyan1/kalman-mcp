"""Suite 5: End-to-End Browser Test (Playwright + Live Uvicorn Server + Real Canvas Recording)."""

from __future__ import annotations

import json
import shutil
import socket
import threading
import time
from typing import Any

import httpx
import pytest
import uvicorn

import server

playwright_sync = pytest.importorskip("playwright.sync_api")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def live_server_url() -> str:
    """Start a real Uvicorn server in a background thread on an ephemeral localhost port."""
    port = _find_free_port()
    config = uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning")
    uv_server = uvicorn.Server(config)
    thread = threading.Thread(target=uv_server.run, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 10.0
    while time.time() < deadline:
        try:
            if httpx.get(url, timeout=0.5).status_code == 200:
                break
        except Exception:  # noqa: BLE001
            time.sleep(0.05)
    else:
        uv_server.should_exit = True
        raise RuntimeError("Live Uvicorn server failed to start in time.")

    yield url

    uv_server.should_exit = True
    thread.join(timeout=5.0)


def _launch_browser(p: Any):
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome:
        return p.chromium.launch(executable_path=chrome, headless=True)
    return p.chromium.launch(headless=True)


def test_e2e_record_juke_roast_apply_copy_and_followup(live_server_url: str) -> None:
    """Full UI flow: record mouse juke + glitch on canvas -> save s_01 -> Roast -> Apply Q/R -> Copy -> Follow-up."""
    console_errors: list[str] = []
    page_errors: list[str] = []
    captured_coach_requests: list[dict[str, Any]] = []

    with playwright_sync.sync_playwright() as p:
        browser = _launch_browser(p)
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            permissions=["clipboard-read", "clipboard-write"],
        )
        page = context.new_page()
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        # Intercept /api/coach to keep E2E deterministic & offline while verifying exact browser requests
        def handle_coach(route: Any) -> None:
            body = json.loads(route.request.post_data or "{}")
            captured_coach_requests.append(body)
            turn_idx = len(captured_coach_requests)
            sid = body["session_id"]
            tone = body.get("tone", "Sarcastic Friend")

            if turn_idx == 1:
                resp = {
                    "reply": "After reviewing the replay, the bot overshot by 46.3 px and took 352 ms to settle. Dialling Panic Mode to 45,000 trims 128 ms off recovery—not out.",
                    "tone": tone,
                    "active_run_id": "r_02",
                    "trace": [
                        {
                            "step": 1,
                            "reasoning": f"Running baseline Kalman replay on {sid} first.",
                            "tool": "run_kalman_replay",
                            "args": {"session_id": sid, "q": 15000, "r": 225},
                            "result": {"run_id": "r_01", "session_id": sid, "q": 15000, "r": 225, "pos_rmse_px": 10.57, "pred_05s_rmse_px": 86.74, "straight_rmse_px": 7.14},
                            "is_error": False,
                        },
                        {
                            "step": 2,
                            "reasoning": "Inspecting real jukes separately from sensor glitches.",
                            "tool": "inspect_jukes",
                            "args": {"run_id": "r_01"},
                            "result": {
                                "run_id": "r_01",
                                "session_id": sid,
                                "juke_events": [{"time_s": 1.1, "turn_angle_deg": 178.0, "overshoot_px": 46.3, "recovery_ms": 352.0}],
                                "measurement_spikes": [{"time_s": 1.4, "innovation_sigma": 10.2}],
                            },
                            "is_error": False,
                        },
                        {
                            "step": 3,
                            "reasoning": "Testing Q=45000 against r_01 to speed up recovery.",
                            "tool": "compare_qr_settings",
                            "args": {"run_id": "r_01", "q": 45000, "r": 225},
                            "result": {
                                "baseline_run_id": "r_01",
                                "new_run_id": "r_02",
                                "q": 45000,
                                "r": 225,
                                "full_rmse_delta_px": -0.77,
                                "pred_05s_rmse_delta_px": -2.04,
                                "straight_rmse_delta_px": 1.35,
                                "post_juke_rmse_delta_px": -8.75,
                                "avg_recovery_delta_ms": -128.0,
                            },
                            "is_error": False,
                        },
                    ],
                    "history": [
                        {"role": "user", "content": body["message"]},
                        {"role": "assistant", "content": "Turn 1 complete (r_02)."},
                    ],
                }
            else:
                resp = {
                    "reply": "Steadier tuning at 30,000 keeps straight lines calmer while preserving 96 ms of turn recovery.",
                    "tone": tone,
                    "active_run_id": "r_03",
                    "trace": [
                        {
                            "step": 1,
                            "reasoning": "Testing calmer intermediate Q=30000 against r_01.",
                            "tool": "compare_qr_settings",
                            "args": {"run_id": "r_01", "q": 30000, "r": 225},
                            "result": {
                                "baseline_run_id": "r_01",
                                "new_run_id": "r_03",
                                "q": 30000,
                                "r": 225,
                                "full_rmse_delta_px": -0.62,
                                "pred_05s_rmse_delta_px": -1.5,
                                "straight_rmse_delta_px": 0.85,
                                "post_juke_rmse_delta_px": -6.4,
                                "avg_recovery_delta_ms": -96.0,
                            },
                            "is_error": False,
                        }
                    ],
                    "history": body["history"] + [
                        {"role": "user", "content": body["message"]},
                        {"role": "assistant", "content": "Turn 2 complete (r_03)."},
                    ],
                }

            route.fulfill(status=200, content_type="application/json", body=json.dumps(resp))

        page.route("**/api/coach", handle_coach)
        page.goto(live_server_url, wait_until="networkidle")

        # 1. Verify Aura Reply & non-nerdy labels are visible
        legend = page.locator(".legend")
        assert legend.get_by_text("You", exact=True).is_visible()
        assert legend.get_by_text("Bot's Blurry Guess").is_visible()
        assert legend.get_by_text("Bot's Brain").is_visible()
        assert legend.get_by_text("Where It Thinks You're Going").is_visible()
        assert page.locator(".slider-label", has_text="Panic Mode").is_visible()
        assert page.locator(".slider-label", has_text="Blurry Eyes").is_visible()
        assert page.locator("#coachBtn").inner_text() == "Roast this replay"
        assert page.locator("#coachBtn").is_disabled()

        # 2. Record a real mouse trajectory (straight right -> 180-deg juke left + Space glitch)
        box = page.locator("#sandbox").bounding_box()
        assert box is not None
        cy = box["y"] + box["height"] * 0.5

        page.mouse.move(box["x"] + 80, cy)
        page.locator("#recordBtn").click()
        # Move right (~25 frames)
        for i in range(22):
            page.mouse.move(box["x"] + 80 + i * 16, cy)
            page.wait_for_timeout(16)
        # Sharp 180-deg juke back left + inject a glitch mid-way
        for i in range(22):
            if i == 10:
                page.keyboard.press("Space")
            page.mouse.move(box["x"] + 80 + (21 - i) * 16, cy)
            page.wait_for_timeout(16)

        with page.expect_response(lambda r: "/api/sessions" in r.url and r.status == 200):
            page.locator("#stopSaveBtn").click()

        # Verify session saved cleanly on live backend
        page.wait_for_selector("#headerSessionBadge:has-text('s_01')")
        assert "s_01" in server.sessions
        assert not page.locator("#coachBtn").is_disabled()

        # 3. Switch tone pill to Cricket Umpire and click Roast this replay
        page.locator(".tone-pill[data-tone='Cricket Umpire']").click()
        page.locator("#coachBtn").click()

        page.wait_for_selector(".roast-card")
        assert page.locator(".roast-tone-tag").first.inner_text() == "Cricket Umpire"
        assert "46.3 px" in page.locator(".roast-card").first.inner_text()
        assert page.locator("#headerRunBadge").inner_text() == "r_02"

        # 4. Reasoning chain & tool calls drawer is open by default and displays reasoning + JSON
        details_loc = page.locator("details.activity-panel").first
        assert details_loc.get_attribute("open") is not None
        assert "Step 1 · run_kalman_replay" in details_loc.inner_text()
        assert "Running baseline Kalman replay on s_01 first." in details_loc.inner_text()

        # 5. Apply r_02 to sliders updates live Q readout to 45,000
        apply_btn = page.locator(".apply-btn").first
        apply_btn.click()
        assert page.locator("#qValueLabel").inner_text() == "45,000"

        # 6. Copy Roast updates button state to Copied!
        copy_btn = page.locator(".copy-btn").first
        copy_btn.click()
        page.wait_for_selector(".copy-btn:has-text('Copied!')")

        # 7. Send follow-up question and verify multi-turn history continuity
        page.locator("#followupInput").fill("Make it less twitchy on straight lines")
        page.locator("#sendFollowupBtn").click()
        page.wait_for_selector("#headerRunBadge:has-text('r_03')")
        assert page.locator(".turn-block").count() == 2

        # Verify exact payloads sent by browser across both turns
        assert len(captured_coach_requests) == 2
        assert captured_coach_requests[0]["session_id"] == "s_01"
        assert captured_coach_requests[0]["tone"] == "Cricket Umpire"
        assert captured_coach_requests[0]["history"] == []
        assert len(captured_coach_requests[1]["history"]) == 2
        assert captured_coach_requests[1]["message"] == "Make it less twitchy on straight lines"

        browser.close()

    assert console_errors == [], f"Unexpected browser console errors: {console_errors}"
    assert page_errors == [], f"Unexpected browser page errors: {page_errors}"
