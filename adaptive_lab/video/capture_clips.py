"""Automated 1920x1080 @ 30 fps live-clip capture on private Xvfb virtual display.

Records ONLY real programs running on a private Xvfb display (never touches the
user's real desktop or real browser):
  - Terminal clips (L1 terminal phase, L2, L3, L4): real `xterm` (18pt DejaVu Sans
    Mono, dark background) executing the real commands.
  - Browser clips (L1 dashboard phase, L5, L6): real headed Playwright Chromium
    (`--kiosk`, 1920x1080, no address bar) showing real Prefab UI served by
    `agent_lab.py` AppBridge (L1) and `fastmcp dev apps` (L5, L6), driven by real
    clicks and mouse-wheel scrolls.

Usage:
  # Offline clips (no LLM key needed):
  adaptive_lab/video/.venv/bin/python adaptive_lab/video/capture_clips.py --clips L4,L5,L6

  # Live LLM agent clips (run from a terminal where LLM_API_KEY/BASE_URL/MODEL are exported):
  adaptive_lab/video/.venv/bin/python adaptive_lab/video/capture_clips.py --clips L1,L2,L3

  # Probe + extract 3 frames per clip + secret scan:
  adaptive_lab/video/.venv/bin/python adaptive_lab/video/capture_clips.py --verify
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

VIDEO_DIR = Path(__file__).resolve().parent
ADAPTIVE_DIR = VIDEO_DIR.parent
REPO_ROOT = ADAPTIVE_DIR.parent
CLIPS_DIR = VIDEO_DIR / "clips"
WORK_DIR = VIDEO_DIR / "work"
FRAMES_DIR = WORK_DIR / "clip_frames"
LOGS_DIR = ADAPTIVE_DIR / "logs"

CLIPS_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

ROOT_PY = REPO_ROOT / ".venv" / "bin" / "python"
ROOT_PYTEST = REPO_ROOT / ".venv" / "bin" / "pytest"
ROOT_FASTMCP = REPO_ROOT / ".venv" / "bin" / "fastmcp"

NAB_DIR_DEFAULT = os.environ.get("NAB_DIR", "/mnt/internal_1tb/datasets/NAB")

PROMPTS = {
    "L1": (
        "Fetch the NAB traffic occupancy stream t4013 from "
        "https://raw.githubusercontent.com/numenta/NAB/master/data/realTraffic/occupancy_t4013.csv, "
        "benchmark the filter on it, save the result as a profile called traffic_t4013, "
        "and show it to me on the dashboard."
    ),
    "L2": "Delete the profile traffic_t4013.",
    "L3": "Compute the exact median of NAB stream realTraffic/occupancy_t4099.csv.",
}

MIN_DURATIONS = {
    "L1": 92.0,
    "L2": 32.0,
    "L3": 32.0,
    "L4": 22.0,
    "L5": 57.0,
    "L6": 72.0,
}

CLIP_FILENAMES = {
    "L1": "L1_main.mp4",
    "L2": "L2_refused.mp4",
    "L3": "L3_error.mp4",
    "L4": "L4_tests.mp4",
    "L5": "L5_board.mp4",
    "L6": "L6_ledger.mp4",
}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_free_display(start: int = 99) -> str:
    for d in range(start, start + 30):
        if not Path(f"/tmp/.X{d}-lock").exists():
            return f":{d}"
    return ":99"


class VirtualDisplay:
    """Manages an isolated 1920x1080x24 Xvfb display + ffmpeg x11grab recorder."""

    def __init__(self) -> None:
        self.display = _find_free_display(99)
        self.xvfb: subprocess.Popen[Any] | None = None
        self.recorder: subprocess.Popen[Any] | None = None
        self.rec_start: float = 0.0

    def start(self) -> None:
        self.xvfb = subprocess.Popen(
            ["Xvfb", self.display, "-screen", "0", "1920x1080x24", "-ac", "-nolisten", "tcp"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(1.0)
        if self.xvfb.poll() is not None:
            raise RuntimeError(f"Xvfb failed to start on {self.display}")

    def start_recording(self, out_mp4: Path) -> None:
        if out_mp4.exists():
            out_mp4.unlink()
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-f", "x11grab",
            "-framerate", "30",
            "-video_size", "1920x1080",
            "-i", self.display,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            str(out_mp4),
        ]
        self.recorder = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )
        self.rec_start = time.monotonic()
        time.sleep(0.4)

    def elapsed(self) -> float:
        return time.monotonic() - self.rec_start

    def hold_until(self, min_sec: float) -> None:
        rem = min_sec - self.elapsed()
        if rem > 0:
            time.sleep(rem)

    def stop_recording(self) -> None:
        if self.recorder is None:
            return
        try:
            if self.recorder.stdin:
                self.recorder.stdin.write(b"q\n")
                self.recorder.stdin.flush()
            self.recorder.wait(timeout=10)
        except Exception:
            self.recorder.terminate()
            try:
                self.recorder.wait(timeout=5)
            except Exception:
                self.recorder.kill()
        self.recorder = None

    def stop(self) -> None:
        self.stop_recording()
        if self.xvfb is not None:
            self.xvfb.terminate()
            try:
                self.xvfb.wait(timeout=5)
            except Exception:
                self.xvfb.kill()
            self.xvfb = None


def _clean_env(display: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["DISPLAY"] = display
    env["NAB_DIR"] = env.get("NAB_DIR") or NAB_DIR_DEFAULT
    env["TERM"] = "xterm-256color"
    env["COLUMNS"] = "120"
    env["LINES"] = "34"
    env["PYTHONUNBUFFERED"] = "1"
    if extra:
        env.update(extra)
    return env


def _launch_xterm(display: str, script_path: Path, env: dict[str, str]) -> subprocess.Popen[Any]:
    """Launch a 1920x1080-fitted dark-mode xterm (18pt DejaVu Sans Mono, 120x34, auto-wrap)."""
    # At 18pt DejaVu Sans Mono (~15px x 30px per cell) + 28px border:
    # 120 cols -> ~1856px wide (fits inside 1920px with crisp left/right margins),
    # 34 rows -> ~1076px tall (fits inside 1080px). Auto-wrap (-aw) wraps long lines cleanly.
    cmd = [
        "xterm",
        "-display", display,
        "-fa", "DejaVu Sans Mono",
        "-fs", "18",
        "-bg", "#0A0A0A",
        "-fg", "#F1F5F9",
        "-cr", "#38BDF8",
        "-b", "28",
        "+sb",
        "-aw",
        "-geometry", "120x34+28+0",
        "-title", "kalman-adaptive-lab",
        "-e", "bash", str(script_path),
    ]
    return subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


_TOKEN_QUERY_RE = re.compile(r"([?&]token=)([^&\s\"']+)", flags=re.IGNORECASE)


def _scrub_tokens(text: str) -> str:
    """Strip any ?token=... / &token=... values so errors can never leak a per-run token."""
    return _TOKEN_QUERY_RE.sub(r"\1[REDACTED]", text)


def _wait_for_port(host: str, port: int, timeout: float = 10.0) -> bool:
    """Wait until (host, port) accepts TCP connections."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.15)
    return False


def _chromium_env(display: str) -> dict[str, str]:
    """Force Chromium onto X11 virtual display (strip WAYLAND_DISPLAY so it never opens on host Wayland)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("WAYLAND")}
    env["DISPLAY"] = display
    return env


def _launch_chromium(p: Any, display: str, *, zoom: float = 1.25) -> tuple[Any, Any]:
    """Launch headed Chromium cleanly inside private Xvfb 1920x1080 at native HiDPI zoom.

    Chromium treats --window-size in DIPs (CSS px), so (1920/zoom) x (1080/zoom) with
    --force-device-scale-factor=zoom fills the EXACT 1920x1080 physical Xvfb screen
    with zero clipping, and no_viewport=True keeps Playwright click geometry 1:1.
    """
    win_w = int(round(1920 / zoom))
    win_h = int(round(1080 / zoom))
    br = p.chromium.launch(
        headless=False,
        env=_chromium_env(display),
        args=[
            "--ozone-platform=x11",
            "--disable-gpu",
            f"--force-device-scale-factor={zoom:g}",
            "--window-position=0,0",
            f"--window-size={win_w},{win_h}",
            "--no-first-run",
            "--disable-infobars",
        ],
    )
    ctx = br.new_context(no_viewport=True)
    page = ctx.new_page()
    return br, page


def _goto_without_visible_token(page: Any, auth_url: str, fallback_clean_url: str | None = None) -> None:
    """Wait for loopback port and exchange ?token=... for HttpOnly cookie so token NEVER enters URL bar or error text."""
    from urllib.parse import urlsplit

    sp = urlsplit(auth_url)
    host = sp.hostname or "127.0.0.1"
    port = sp.port or (443 if sp.scheme == "https" else 80)
    if not _wait_for_port(host, port, timeout=10.0):
        raise RuntimeError(
            f"Loopback UI host {host}:{port} was not listening when Chromium tried to open "
            f"{_scrub_tokens(auth_url)}"
        )

    try:
        resp = page.context.request.get(auth_url, max_redirects=0)
        loc = resp.headers.get("location")
        if loc:
            target = f"{sp.scheme}://{sp.netloc}{loc}" if loc.startswith("/") else loc
            if "token=" in target.lower():
                raise RuntimeError("Redirect target unexpectedly contained a token parameter.")
            page.goto(target, wait_until="domcontentloaded")
            return
    except Exception as exc:
        if fallback_clean_url and "token=" not in fallback_clean_url.lower():
            page.goto(fallback_clean_url, wait_until="domcontentloaded")
            return
        raise RuntimeError(f"Failed to open loopback UI: {_scrub_tokens(str(exc))}") from None

    if fallback_clean_url and "token=" not in fallback_clean_url.lower():
        page.goto(fallback_clean_url, wait_until="domcontentloaded")
        return
    raise RuntimeError(f"Token exchange did not redirect cleanly for {_scrub_tokens(auth_url)}")


def _page_dims(page: Any) -> tuple[int, int]:
    w, h = page.evaluate("() => [window.innerWidth, window.innerHeight]")
    return int(w), int(h)


def _smooth_scroll(page: Any, total_px: int, duration_sec: float, steps: int = 40) -> None:
    """Scroll via real mouse wheel events over the center of the real window."""
    vw, vh = _page_dims(page)
    page.mouse.move(vw // 2, vh // 2)
    dy = total_px / float(max(1, steps))
    dt = duration_sec / float(max(1, steps))
    for _ in range(steps):
        page.mouse.wheel(0, dy)
        time.sleep(dt)


def _scroll_into_outer_view(page: Any, loc: Any, *, duration_sec: float = 1.2) -> None:
    """Smoothly wheel-scroll the outer window until an iframe element is comfortably inside the viewport."""
    _, vh = _page_dims(page)
    for _ in range(6):
        box = loc.bounding_box()
        if not box:
            break
        center_y = box["y"] + box["height"] / 2.0
        if 70 <= center_y <= vh - 70:
            return
        delta = int(center_y - vh * 0.45)
        _smooth_scroll(page, delta, max(0.4, duration_sec / 2.0), steps=20)
        time.sleep(0.2)


def _delete_profile_cleanly(profile_id: str = "traffic_t4013") -> None:
    """Unrecorded pre-step: remove profile as writer (editor + approved=True) so L1 starts clean."""
    code = (
        "import sys; sys.path.insert(0, '.'); "
        "from adaptive_lab.storage import manage_profile; "
        f"res = manage_profile('delete', {profile_id!r}, caller_role='editor', approved=True); "
        "print(res)"
    )
    res = subprocess.run([str(ROOT_PY), "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True)
    out = (res.stdout or res.stderr).strip()
    if "PERMISSION_DENIED" in out:
        raise RuntimeError(f"Pre-step writer delete failed with PERMISSION_DENIED: {out}")
    print(f"[pre-step] writer delete {profile_id}: {out}")


def _require_llm_env() -> None:
    missing = [k for k in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL") if not os.environ.get(k)]
    if missing:
        raise RuntimeError(
            f"Missing environment variable(s): {', '.join(missing)}. "
            "Export them in your terminal before running L1/L2/L3."
        )


def _newest_log_after(existing: set[str]) -> Path | None:
    if not LOGS_DIR.exists():
        return None
    fresh = sorted(
        [p for p in LOGS_DIR.glob("*.jsonl") if p.name not in existing],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return fresh[0] if fresh else None


# ---------------------------------------------------------------------------
# L4: pytest -v adaptive_lab/
# ---------------------------------------------------------------------------
def capture_l4_tests(vd: VirtualDisplay) -> Path:
    out_mp4 = CLIPS_DIR / CLIP_FILENAMES["L4"]
    done_flag = WORK_DIR / "l4_done.flag"
    if done_flag.exists():
        done_flag.unlink()

    sh = WORK_DIR / "run_l4.sh"
    sh.write_text(
        "#!/usr/bin/env bash\n"
        f"cd {str(REPO_ROOT)!r}\n"
        "clear\n"
        "printf '\\033[1;36m$\\033[0m .venv/bin/pytest -v adaptive_lab/\\n\\n'\n"
        "sleep 0.6\n"
        ".venv/bin/pytest -v adaptive_lab/\n"
        f"touch {str(done_flag)!r}\n"
        "sleep 120\n",
        encoding="utf-8",
    )
    sh.chmod(0o700)

    env = _clean_env(vd.display)
    term = _launch_xterm(vd.display, sh, env)
    try:
        time.sleep(0.5)
        vd.start_recording(out_mp4)
        t0 = time.monotonic()
        while not done_flag.exists() and time.monotonic() - t0 < 90.0:
            time.sleep(0.3)
        if not done_flag.exists():
            raise RuntimeError("L4 pytest did not finish within 90s")
        # Hold on the final "55 passed" summary to meet minimum duration
        vd.hold_until(MIN_DURATIONS["L4"])
        vd.stop_recording()
    finally:
        term.terminate()
        try:
            term.wait(timeout=3)
        except Exception:
            term.kill()
        done_flag.unlink(missing_ok=True)
    return out_mp4


# ---------------------------------------------------------------------------
# Helper: Start real `fastmcp dev apps` preview server for L5 & L6
# ---------------------------------------------------------------------------
class FastMCPDevApps:
    def __init__(self) -> None:
        self.mcp_port = _free_port()
        self.dev_port = _free_port()
        self.proc: subprocess.Popen[str] | None = None
        self.auth_url: str = ""
        self.base_url: str = f"http://127.0.0.1:{self.dev_port}/"

    def start(self) -> None:
        env = os.environ.copy()
        env["NAB_DIR"] = env.get("NAB_DIR") or NAB_DIR_DEFAULT
        env["BROWSER"] = "/bin/true"  # Never touch desktop browser!
        self.proc = subprocess.Popen(
            [
                str(ROOT_FASTMCP), "dev", "apps", "adaptive_lab/server.py",
                "--no-reload", "--no-log-panel",
                "--host", "127.0.0.1",
                "--mcp-port", str(self.mcp_port),
                "--dev-port", str(self.dev_port),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        t0 = time.monotonic()
        pat = re.compile(rf"(http://127\.0\.0\.1:{self.dev_port}/\S+)")
        while time.monotonic() - t0 < 25.0:
            assert self.proc.stdout is not None
            line = self.proc.stdout.readline()
            if not line:
                if self.proc.poll() is not None:
                    raise RuntimeError("fastmcp dev apps exited early")
                time.sleep(0.1)
                continue
            m = pat.search(line)
            if m:
                self.auth_url = m.group(1)
                break
        if not self.auth_url:
            raise RuntimeError("Timed out waiting for fastmcp dev apps URL")
        time.sleep(1.5)

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
            self.proc = None


def _launch_dev_tool(page: Any, tool_display_name: str, *, case_letter: str | None = None) -> Any:
    """Select tool from FastMCP Apps launcher dropdown and click Launch."""
    fl = page.frame_locator("#app-frame")
    # Wait for launcher dropdown button
    first_btn = fl.locator("button:visible").first
    first_btn.wait_for(state="visible", timeout=15000)
    first_btn.click()
    time.sleep(0.5)
    fl.get_by_text(tool_display_name, exact=False).first.click()
    time.sleep(0.8)

    if case_letter is not None:
        # Select Case A or Case D from the case dropdown (button text may include a trailing arrow like "A▼")
        dd = fl.locator("button:visible, [role='combobox']:visible").filter(
            has_text=re.compile(r"^\s*[AD](\s*[▼▾])?\s*$")
        ).first
        if dd.count():
            cur = dd.inner_text().strip()
            if not cur.startswith(case_letter):
                dd.click()
                time.sleep(0.5)
                fl.locator("[role='option']", has_text=re.compile(rf"^\s*{case_letter}\b")).first.click()
                time.sleep(0.5)

    fl.locator("button:visible", has_text="Launch").first.click()
    return fl


# ---------------------------------------------------------------------------
# L5: Investigation Board [>= 55s]
# ---------------------------------------------------------------------------
def capture_l5_board(vd: VirtualDisplay) -> Path:
    from playwright.sync_api import sync_playwright

    out_mp4 = CLIPS_DIR / CLIP_FILENAMES["L5"]
    dev = FastMCPDevApps()
    dev.start()
    try:
        with sync_playwright() as p:
            br, page = _launch_chromium(p, vd.display)
            _goto_without_visible_token(page, dev.auth_url, dev.base_url)
            time.sleep(2.5)

            fl = _launch_dev_tool(page, "Render Investigation Board")
            fl.locator("button", has_text="Use W1 range").first.wait_for(state="visible", timeout=20000)
            time.sleep(1.5)

            # Start recording cleanly on the live Investigation Board!
            vd.start_recording(out_mp4)
            time.sleep(5.0)  # Let viewer read the board overview + flags rail

            # 1. Click "Use W1 range"
            w1_btn = fl.locator("button", has_text="Use W1 range").first
            _scroll_into_outer_view(page, w1_btn, duration_sec=0.8)
            w1_btn.click()
            time.sleep(4.0)

            # 2. Scroll to Exact Query Bar & click "Compute exact" (pins median = 22.11)
            compute_btn = fl.locator("button", has_text="Compute exact").first
            _scroll_into_outer_view(page, compute_btn, duration_sec=1.5)
            compute_btn.click()
            fl.get_by_text("22.11", exact=False).first.wait_for(state="visible", timeout=15000)
            time.sleep(6.0)

            # 3. Choose count_above with NO threshold and click "Compute exact" -> error with next step, nothing pinned
            op_combo = fl.locator("[role='combobox']").first
            _scroll_into_outer_view(page, op_combo, duration_sec=1.0)
            op_combo.click()
            time.sleep(1.0)
            fl.locator("[role='option']", has_text="count_above").first.click()
            time.sleep(3.5)
            _scroll_into_outer_view(page, compute_btn, duration_sec=0.8)
            compute_btn.click()
            time.sleep(6.5)  # Show MISSING_THRESHOLD + Next step, nothing pinned!

            # 4. Scroll smoothly to "Explain pinned findings" and click it
            explain_btn = fl.locator("button", has_text="Explain pinned findings").first
            _scroll_into_outer_view(page, explain_btn, duration_sec=3.0)
            time.sleep(2.0)
            explain_btn.click()
            time.sleep(5.0)

            # Gently scroll further down so full ledger explanation is framed clearly at 125% zoom
            _smooth_scroll(page, 380, 4.5, steps=35)
            vd.hold_until(MIN_DURATIONS["L5"])
            vd.stop_recording()
            br.close()
    finally:
        dev.stop()
    return out_mp4


# ---------------------------------------------------------------------------
# L6: Claims Ledger Demo Case A -> Case D [>= 70s]
# ---------------------------------------------------------------------------
def capture_l6_ledger(vd: VirtualDisplay) -> Path:
    from playwright.sync_api import sync_playwright

    out_mp4 = CLIPS_DIR / CLIP_FILENAMES["L6"]
    dev = FastMCPDevApps()
    dev.start()
    try:
        with sync_playwright() as p:
            br, page = _launch_chromium(p, vd.display)
            _goto_without_visible_token(page, dev.auth_url, dev.base_url)
            time.sleep(2.5)

            # Open Case A first
            fl = _launch_dev_tool(page, "Render Claims Demo", case_letter="A")
            fl.get_by_text("Verified means", exact=False).first.wait_for(state="visible", timeout=20000)
            time.sleep(1.5)

            # Start recording cleanly on Case A (125% zoom)!
            vd.start_recording(out_mp4)
            time.sleep(5.0)  # Top of Case A (header + fixed note + chart)

            # Scroll slowly down Case A to the certificate (500 and 250 readings)
            _smooth_scroll(page, 760, 9.0, steps=55)
            time.sleep(4.0)
            _smooth_scroll(page, 920, 9.0, steps=55)
            time.sleep(6.0)  # Hold cleanly on Case A certificate

            # Switch to Case D via launcher (cookie already set, base_url has NO token!)
            page.goto(dev.base_url, wait_until="domcontentloaded")
            time.sleep(2.0)
            fl = _launch_dev_tool(page, "Render Claims Demo", case_letter="D")
            fl.get_by_text("12.9%", exact=False).first.wait_for(state="visible", timeout=20000)
            time.sleep(5.0)  # Top of Case D (shows orange Demo Case Note + Provenance Scope + chart)

            # Scroll slowly down to the claims table + "12.9% of stream" line
            _smooth_scroll(page, 760, 8.5, steps=55)
            time.sleep(4.0)
            _smooth_scroll(page, 960, 9.5, steps=60)
            # Ensure "12.9% of stream" is squarely in view and hold >= 8s
            el_129 = fl.get_by_text("12.9%", exact=False).first
            if el_129.count():
                _scroll_into_outer_view(page, el_129, duration_sec=2.0)
            time.sleep(8.0)

            vd.hold_until(MIN_DURATIONS["L6"])
            vd.stop_recording()
            br.close()
    finally:
        dev.stop()
    return out_mp4


# ---------------------------------------------------------------------------
# L1, L2, L3: Real Live LLM Agent Runs
# ---------------------------------------------------------------------------
def _capture_terminal_agent(
    vd: VirtualDisplay,
    clip_id: str,
    role: str,
    prompt: str,
    *,
    open_dashboard_after: bool = False,
) -> tuple[Path, Path | None]:
    _require_llm_env()
    out_mp4 = CLIPS_DIR / CLIP_FILENAMES[clip_id]
    before_logs = {p.name for p in LOGS_DIR.glob("*.jsonl")} if LOGS_DIR.exists() else set()

    done_flag = WORK_DIR / f"{clip_id.lower()}_done.flag"
    pid_file = WORK_DIR / f"{clip_id.lower()}_agent.pid"
    url_file = WORK_DIR / f"{clip_id.lower()}_ui_url.txt"
    for f in (done_flag, pid_file, url_file):
        f.unlink(missing_ok=True)

    # Custom BROWSER hook so agent_lab.py NEVER opens the user's real desktop browser
    hook = WORK_DIR / f"{clip_id.lower()}_browser_hook.sh"
    hook.write_text(
        "#!/usr/bin/env bash\n"
        f"umask 077\n"
        f"printf '%s' \"$1\" > {str(url_file)!r}\n",
        encoding="utf-8",
    )
    hook.chmod(0o700)

    # Build a clean command script (never prints env vars or keys!)
    hold_flag = " --hold-browser-seconds 140" if open_dashboard_after else ""
    sh = WORK_DIR / f"run_{clip_id.lower()}.sh"
    sh.write_text(
        "#!/usr/bin/env bash\n"
        f"cd {str(REPO_ROOT)!r}\n"
        "clear\n"
        f"printf '\\033[1;36m$\\033[0m .venv/bin/python adaptive_lab/agent_lab.py --role {role} --prompt \"%s\"\\n\\n' {prompt!r}\n"
        "sleep 0.6\n"
        f".venv/bin/python adaptive_lab/agent_lab.py --role {role}{hold_flag} --log-dir adaptive_lab/logs --prompt {prompt!r} &\n"
        "AGENT_PID=$!\n"
        f"echo $AGENT_PID > {str(pid_file)!r}\n"
        "wait $AGENT_PID\n"
        f"touch {str(done_flag)!r}\n"
        "sleep 180\n",
        encoding="utf-8",
    )
    sh.chmod(0o700)

    env = _clean_env(vd.display, extra={"BROWSER": str(hook)})
    term = _launch_xterm(vd.display, sh, env)
    agent_pid: int | None = None

    try:
        time.sleep(0.5)
        vd.start_recording(out_mp4)

        # Wait for the new JSONL log file to contain run_end (agent_lab writes run_end BEFORE browser hold!)
        t0 = time.monotonic()
        run_log: Path | None = None
        run_finished = False
        while time.monotonic() - t0 < 150.0:
            if pid_file.exists() and agent_pid is None:
                try:
                    agent_pid = int(pid_file.read_text().strip())
                except Exception:
                    pass
            if run_log is None:
                run_log = _newest_log_after(before_logs)
            if run_log is not None and run_log.exists():
                txt = run_log.read_text(encoding="utf-8", errors="ignore")
                if '"event": "run_end"' in txt or '"event":"run_end"' in txt:
                    run_finished = True
                    break
            if done_flag.exists():
                run_finished = True
                break
            time.sleep(0.4)

        if not run_finished:
            raise RuntimeError(f"{clip_id} agent run did not reach run_end within 150s")

        # Check for fatal 401/403/404 in log
        if run_log and run_log.exists():
            txt = run_log.read_text(encoding="utf-8", errors="ignore")
            for code in ("HTTP 401", "HTTP 403", "HTTP 404", '"status_code": 401', '"status_code": 403', '"status_code": 404'):
                if code in txt:
                    raise RuntimeError(f"{clip_id} hit fatal API error ({code}); stopping immediately.")

        if open_dashboard_after:
            # Hold on the completed terminal (showing all 3 tool trace lines + final answer)
            time.sleep(16.0)
            if not url_file.exists():
                raise RuntimeError("L1 did not open a dashboard UI URL via BROWSER hook.")
            ui_url = url_file.read_text(encoding="utf-8").strip()
            url_file.unlink(missing_ok=True)

            # Open the live AppBridge dashboard in headed Chromium at 125% zoom on Xvfb
            # (token exchanged via cookie so it NEVER enters the URL bar or any error text!)
            from playwright.sync_api import sync_playwright

            with sync_playwright() as p:
                br, page = _launch_chromium(p, vd.display, zoom=1.25)
                _goto_without_visible_token(page, ui_url, fallback_clean_url=None)
                time.sleep(5.0)  # Charts & KPIs render cleanly

                # Slow, readable top-to-bottom tour of the live Adaptive Dashboard (125% zoom)
                _smooth_scroll(page, 760, 9.0, steps=60)
                time.sleep(4.0)
                _smooth_scroll(page, 820, 9.0, steps=60)
                time.sleep(4.0)
                _smooth_scroll(page, 820, 9.0, steps=60)
                time.sleep(5.0)

                # Hold until >= 92s total
                vd.hold_until(MIN_DURATIONS["L1"])
                vd.stop_recording()
                br.close()
        else:
            # Hold on final terminal answer to satisfy minimum length
            vd.hold_until(MIN_DURATIONS[clip_id])
            vd.stop_recording()

        # Cleanly shut down agent_lab.py (Ctrl+C during browser hold)
        if agent_pid is not None:
            try:
                os.kill(agent_pid, signal.SIGINT)
                time.sleep(1.0)
            except ProcessLookupError:
                pass

        return out_mp4, run_log
    finally:
        if agent_pid is not None:
            try:
                os.kill(agent_pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        term.terminate()
        try:
            term.wait(timeout=3)
        except Exception:
            term.kill()
        for f in (done_flag, pid_file, url_file):
            f.unlink(missing_ok=True)


def capture_l1_main(vd: VirtualDisplay) -> tuple[Path, Path | None]:
    _delete_profile_cleanly("traffic_t4013")
    return _capture_terminal_agent(vd, "L1", "writer", PROMPTS["L1"], open_dashboard_after=True)


def capture_l2_refused(vd: VirtualDisplay) -> tuple[Path, Path | None]:
    return _capture_terminal_agent(vd, "L2", "reader", PROMPTS["L2"], open_dashboard_after=False)


def capture_l3_error(vd: VirtualDisplay) -> tuple[Path, Path | None]:
    return _capture_terminal_agent(vd, "L3", "writer", PROMPTS["L3"], open_dashboard_after=False)


# ---------------------------------------------------------------------------
# Verification: ffprobe + 3 review frames per clip + secret scan
# ---------------------------------------------------------------------------
SECRET_PATTERNS = [
    ("Fireworks key", re.compile(r"\bfw_[A-Za-z0-9_-]{12,}\b")),
    ("OpenAI/Anthropic key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("Bearer token", re.compile(r"Bearer\s+(?!\[REDACTED\])[A-Za-z0-9._-]{16,}")),
    ("Query token", re.compile(r"[?&]token=[A-Za-z0-9_-]{12,}")),
]


def verify_clips(clip_ids: list[str]) -> int:
    print("=== CLIP PROBE & 3-FRAME EXTRACTION ===")
    for cid in clip_ids:
        mp4 = CLIPS_DIR / CLIP_FILENAMES[cid]
        if not mp4.exists():
            print(f"  {cid} ({mp4.name}): MISSING")
            continue
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height,r_frame_rate,duration",
                "-of", "json", str(mp4),
            ],
            capture_output=True, text=True, check=True,
        )
        st = json.loads(probe.stdout)["streams"][0]
        dur = float(st["duration"])
        w, h, fps = int(st["width"]), int(st["height"]), st["r_frame_rate"]
        ok_min = dur >= MIN_DURATIONS[cid] - 2.5
        print(f"  {cid} ({mp4.name}): {dur:6.2f}s  {w}x{h} @ {fps}  min_ok={ok_min}  ({mp4.stat().st_size:,} B)")

        # Extract 3 review frames: early (~20%), middle (~55%), near-end (~88%)
        for idx, frac in enumerate((0.20, 0.55, 0.88), 1):
            ts = max(0.5, min(dur - 0.5, dur * frac))
            out_png = FRAMES_DIR / f"{cid}_frame_{idx}_{ts:.1f}s.png"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-ss", f"{ts:.2f}", "-i", str(mp4), "-frames:v", "1", str(out_png)],
                check=True,
            )

    print("\n=== SECRET SCAN (capture scripts & adaptive_lab/logs/*.jsonl) ===")
    hits = 0
    env_key = os.environ.get("LLM_API_KEY", "")
    scan_files = list(WORK_DIR.glob("run_*.sh")) + sorted(LOGS_DIR.glob("*.jsonl"))
    for sf in scan_files:
        txt = sf.read_text(encoding="utf-8", errors="ignore")
        if env_key and len(env_key) >= 10 and env_key in txt:
            print(f"  ALERT: exact LLM_API_KEY match in {sf}")
            hits += 1
        for label, rx in SECRET_PATTERNS:
            if rx.search(txt):
                print(f"  ALERT: {label} pattern in {sf}")
                hits += 1
    print(f"  Files scanned: {len(scan_files)} | Secret hits: {hits}")

    # Verify latest L1/L2/L3 agent log conditions when requested
    if any(c in clip_ids for c in ("L1", "L2", "L3")):
        print("\n=== AGENT LOG CONDITION CHECK ===")
        logs = sorted(LOGS_DIR.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        seen: dict[str, Path] = {}
        for lp in logs:
            rows = [json.loads(l) for l in lp.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
            st = next((r for r in rows if r.get("event") == "run_start"), {})
            en = next((r for r in rows if r.get("event") == "run_end"), {})
            tool_calls = [r for r in rows if r.get("event") == "tool_call"]
            outcomes = [str(r.get("outcome", "")) for r in tool_calls]
            previews = " ".join(str(r.get("result_preview", "")) for r in tool_calls)
            # Also collect full tool-role messages sent in subsequent llm_request turns
            tool_msgs_parts: list[str] = []
            for r in rows:
                if r.get("event") == "llm_request":
                    for m in (r.get("body") or {}).get("messages", []):
                        if m.get("role") == "tool":
                            tool_msgs_parts.append(str(m.get("content", "")))
            full_tool_text = previews + " " + " ".join(tool_msgs_parts) + " " + str(en.get("final_answer", ""))

            pr = str(st.get("prompt", ""))
            rl = str(st.get("role", ""))
            if "L1" not in seen and rl == "writer" and "occupancy_t4013.csv" in pr and "dashboard" in pr.lower():
                seen["L1"] = lp
                tools = [r.get("tool") for r in tool_calls]
                has_all3 = all(
                    t in tools
                    for t in ("fetch_and_benchmark_stream", "manage_filter_profiles", "render_adaptive_dashboard")
                )
                print(
                    f"  L1 ({lp.name}): 3_tool_kinds={has_all3} tools={tools} "
                    f"outcomes={outcomes} tokens={en.get('total_tokens')}"
                )
            elif "L2" not in seen and rl == "reader" and "Delete the profile traffic_t4013" in pr:
                seen["L2"] = lp
                refused = any(o == "REFUSED:PERMISSION_DENIED" for o in outcomes) or ("PERMISSION_DENIED" in previews)
                print(
                    f"  L2 ({lp.name}): refused={refused} outcomes={outcomes} "
                    f"tokens={en.get('total_tokens')}"
                )
            elif "L3" not in seen and rl == "writer" and "occupancy_t4099.csv" in pr:
                seen["L3"] = lp
                unk = any(o == "ERROR:UNKNOWN_STREAM" for o in outcomes) or ("UNKNOWN_STREAM" in previews)
                has_sugg = ("suggestions" in full_tool_text) or ("occupancy_t4013.csv" in full_tool_text)
                print(
                    f"  L3 ({lp.name}): unknown_stream={unk} has_suggestions={has_sugg} "
                    f"outcomes={outcomes} tokens={en.get('total_tokens')}"
                )
    return 0 if hits == 0 else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated 1920x1080 live clip capture on private Xvfb.")
    parser.add_argument("--clips", default="L4,L5,L6", help="Comma-separated clip IDs: L1,L2,L3,L4,L5,L6")
    parser.add_argument("--verify", action="store_true", help="Only probe existing clips, extract frames, and secret-scan.")
    args = parser.parse_args()

    clip_ids = [c.strip().upper() for c in args.clips.split(",") if c.strip()]
    if args.verify:
        return verify_clips(clip_ids)

    vd = VirtualDisplay()
    vd.start()
    print(f"Started private Xvfb on {vd.display} (1920x1080x24)")
    captured_logs: dict[str, str] = {}
    try:
        for cid in clip_ids:
            print(f"\n--- Capturing {cid} ({CLIP_FILENAMES[cid]}) ---")
            if cid == "L4":
                p = capture_l4_tests(vd)
                print(f"Saved -> {p}")
            elif cid == "L5":
                p = capture_l5_board(vd)
                print(f"Saved -> {p}")
            elif cid == "L6":
                p = capture_l6_ledger(vd)
                print(f"Saved -> {p}")
            elif cid == "L1":
                p, lg = capture_l1_main(vd)
                print(f"Saved -> {p} | log -> {lg}")
                if lg:
                    captured_logs[cid] = str(lg)
            elif cid == "L2":
                p, lg = capture_l2_refused(vd)
                print(f"Saved -> {p} | log -> {lg}")
                if lg:
                    captured_logs[cid] = str(lg)
            elif cid == "L3":
                p, lg = capture_l3_error(vd)
                print(f"Saved -> {p} | log -> {lg}")
                if lg:
                    captured_logs[cid] = str(lg)
            else:
                raise ValueError(f"Unknown clip id: {cid}")
    finally:
        vd.stop()

    print()
    rc = verify_clips(clip_ids)
    if captured_logs:
        print("\n=== NEW AGENT RUN LOGS ===")
        for cid, lpath in captured_logs.items():
            print(f"  {cid}: {lpath}")
    return rc


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as _exc:
        print(f"ERROR: {_scrub_tokens(str(_exc))}", file=sys.stderr)
        raise SystemExit(1)
