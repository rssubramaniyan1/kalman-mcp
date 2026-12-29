"""Adaptive Lab MCP Agent Runner — reuses root `agent.py` LLM callers against `adaptive_lab/server.py`.

Connects to `adaptive_lab/server.py` over real MCP (Streamable HTTP on 127.0.0.1:<random_port>),
enforces server-side role (`--role reader|writer` via `ADAPTIVE_LAB_ROLE`), logs every redacted
LLM request/response and tool call to JSONL, prints a live 1-line trace per tool call, and
opens Prefab UI tool results in a browser tab through a token-authenticated loopback AppBridge
host so interactive buttons (`CallTool`, `SetState`, `PopState`, `SendMessage`) work live.

CLI:
    .venv/bin/python adaptive_lab/agent_lab.py \\
      --prompt "..." \\
      --role writer \\
      --log-dir adaptive_lab/logs
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

import httpx
import uvicorn
from fastmcp import Client
from fastmcp.cli import apps_dev as _fastmcp_apps_dev
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response
from starlette.routing import Route

# Ensure repo root is on sys.path so we import the existing root `agent.py` directly without modifying it.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import agent as root_agent  # noqa: E402

try:
    from . import server as adaptive_server
except ImportError:
    import server as adaptive_server  # type: ignore[no-redef]

DEFAULT_LOG_DIR = Path(__file__).resolve().parent / "logs"
MAX_AGENT_STEPS = 12
FATAL_HTTP_STATUSES = frozenset({401, 403, 404})

# Private symbols from `fastmcp.cli.apps_dev` required for Option 1 (live AppBridge loopback host).
REQUIRED_FASTMCP_APPS_DEV_SYMBOLS: tuple[str, ...] = (
    "_EXT_APPS_VERSION",
    "_MCP_SDK_VERSION",
    "_HOST_HTML_TEMPLATE",
    "_UNFORWARDED_PROXY_HEADERS",
    "_fetch_app_bridge_bundle",
    "_read_mcp_resource",
    "_json_for_script",
)

_SENSITIVE_KEY_NAMES = frozenset(
    {
        "authorization",
        "x-api-key",
        "api-key",
        "api_key",
        "apikey",
        "token",
        "access_token",
        "secret",
        "password",
        "cookie",
        "set-cookie",
    }
)
_BEARER_RE = re.compile(r"(Bearer\s+)(\S+)", flags=re.IGNORECASE)
_QUERY_TOKEN_RE = re.compile(r"([?&]token=)([^&\s\"']+)", flags=re.IGNORECASE)

LAB_SYSTEM_PROMPT = """\
You are the Kalman Adaptive Lab MCP agent connected to `kalman-adaptive-lab-mcp`.

Tool rules:
- Use only the connected MCP tools; never invent numbers, URLs, or stream names.
- For fetching & benchmarking internet CSV/JSON/NDBC/ERDDAP/USGS telemetry (or presets), call `fetch_and_benchmark_stream`.
- To save, read, update, delete, or list calibrated filter profiles in `profiles.json`, call `manage_filter_profiles`.
  - When saving a benchmark result as a profile, pass `benchmark_id` from `fetch_and_benchmark_stream` directly (`manage_filter_profiles(action="create", profile_id="...", benchmark_id="bm_001")`) — do NOT copy the benchmark dict into `payload`; the server attaches all cached metrics, token figures, and the timeline automatically.
  - Write actions (`create`, `update`, `delete`) are enforced by server-side role (`reader` vs `writer`). If a write returns `PERMISSION_DENIED:`, do NOT retry or invent workarounds; clearly report the refusal and the exact next step required.
- To show a saved profile's Adaptive vs. Vanilla dashboard, call `render_adaptive_dashboard(profile_id=...)`.
- For exact queries or visual inspection on local NAB streams, use `list_streams`, `exact_aggregate`, `verify_answer`, `render_investigation_board`, or `render_claims_ledger`.
- If a stream name is unknown and a tool returns `UNKNOWN_STREAM` with `suggestions` and a `next_step` to call `list_streams`, follow the hint (`list_streams` or one of the suggested valid stream paths) to recover cleanly.
- Never claim an answer is "correct" or use checkmark symbols; report verified tool outputs concisely and accurately.
"""


class FatalLLMError(RuntimeError):
    """Raised immediately on HTTP 401/403/404 from the LLM endpoint (no retries)."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def verify_fastmcp_apps_dev_internals(module: Any = _fastmcp_apps_dev) -> None:
    """Fail loudly with exact symbol names if private `fastmcp.cli.apps_dev` internals are missing."""
    missing = [name for name in REQUIRED_FASTMCP_APPS_DEV_SYMBOLS if not hasattr(module, name)]
    if missing:
        raise RuntimeError(
            f"Option 1 loopback AppBridge host cannot start: missing required private symbols "
            f"in fastmcp.cli.apps_dev: {missing}. Do not silently fall back to static export."
        )


def redact_secrets(value: Any, *, extra_secrets: tuple[str, ...] = ()) -> Any:
    """Recursively redact Authorization headers, sensitive keys, Bearer tokens, and explicit secret strings."""
    secret_literals = tuple(s for s in extra_secrets if isinstance(s, str) and len(s) >= 4)

    def _scrub_str(text: str) -> str:
        out = _BEARER_RE.sub(r"\1[REDACTED]", text)
        out = _QUERY_TOKEN_RE.sub(r"\1[REDACTED]", out)
        for sec in secret_literals:
            if sec in out:
                out = out.replace(sec, "[REDACTED]")
        return out

    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            kl = str(k).strip().lower()
            if kl in _SENSITIVE_KEY_NAMES:
                cleaned[str(k)] = "[REDACTED]"
            else:
                cleaned[str(k)] = redact_secrets(v, extra_secrets=secret_literals)
        return cleaned
    if isinstance(value, list):
        return [redact_secrets(item, extra_secrets=secret_literals) for item in value]
    if isinstance(value, tuple):
        return [redact_secrets(item, extra_secrets=secret_literals) for item in value]
    if isinstance(value, str):
        return _scrub_str(value)
    return value


class RunLogger:
    """JSONL structured run logger with guaranteed secret redaction on every written record."""

    def __init__(
        self,
        log_dir: Path,
        *,
        role: str,
        secrets_to_mask: tuple[str, ...] = (),
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.role = role
        self._secrets = tuple(s for s in secrets_to_mask if isinstance(s, str) and len(s) >= 4)
        ts_slug = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_id = secrets.token_hex(3)
        self.path = self.log_dir / f"run_{ts_slug}_{role}_{run_id}.jsonl"

    def add_secret(self, secret: str) -> None:
        if isinstance(secret, str) and len(secret) >= 4 and secret not in self._secrets:
            self._secrets = (*self._secrets, secret)

    def log(self, event: str, payload: dict[str, Any]) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "role": self.role,
            "event": event,
            **payload,
        }
        redacted = redact_secrets(record, extra_secrets=self._secrets)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(redacted, ensure_ascii=False, default=str) + "\n")


def _find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_tcp_port(host: str, port: int, *, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.25)
            if s.connect_ex((host, port)) == 0:
                return
        time.sleep(0.08)
    raise RuntimeError(f"Timed out waiting for local server on {host}:{port}.")


class LoopbackAppHost:
    """Option 1 loopback AppBridge host (127.0.0.1, random port, per-run token, clean shutdown).

    Reuses `fastmcp.cli.apps_dev` private host template & bridge bundle so Prefab UI views open
    directly in a browser tab with working `CallTool` / `SetState` / `PopState` / `SendMessage`
    buttons connected to the live `adaptive_lab/server.py` MCP endpoint.
    """

    def __init__(
        self,
        *,
        mcp_url: str,
        app_bridge_js: str | None = None,
        import_map_tag: str | None = None,
    ) -> None:
        verify_fastmcp_apps_dev_internals()
        self.mcp_url = mcp_url.rstrip("/")
        self.host = "127.0.0.1"
        self.port = _find_free_loopback_port()
        self.token = secrets.token_urlsafe(32)
        self.session_secret = secrets.token_urlsafe(32)
        self.cookie_name = "adaptive_lab_app_session"
        self._launches: dict[str, tuple[str, dict[str, Any]]] = {}
        self._app_bridge_js = app_bridge_js
        self._import_map_tag = import_map_tag
        self._uvicorn_server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _valid_host(self, host_header: str) -> bool:
        try:
            parsed = urlsplit(f"//{host_header}")
        except ValueError:
            return False
        if parsed.netloc != host_header or parsed.username or parsed.password:
            return False
        port = parsed.port if parsed.port is not None else 80
        return port == self.port and (parsed.hostname or "") in ("127.0.0.1", "localhost")

    def _same_origin(self, request: Request) -> bool:
        origin = request.headers.get("origin")
        if origin is not None and origin != f"http://{request.headers.get('host', '')}":
            return False
        fetch_site = request.headers.get("sec-fetch-site")
        return fetch_site is None or fetch_site in ("same-origin", "none")

    def _has_session(self, request: Request) -> bool:
        cookie = request.cookies.get(self.cookie_name, "")
        return bool(cookie) and secrets.compare_digest(cookie.encode(), self.session_secret.encode())

    def build_starlette_app(self) -> Starlette:
        """Build the authenticated loopback Starlette AppBridge host app."""
        verify_fastmcp_apps_dev_internals()
        if self._app_bridge_js is None or self._import_map_tag is None:
            raise RuntimeError("LoopbackAppHost bridge bundle is not loaded; call start() first.")

        app_bridge_js = self._app_bridge_js
        import_map_tag = self._import_map_tag
        host_template = _fastmcp_apps_dev._HOST_HTML_TEMPLATE
        mcp_sdk_version = _fastmcp_apps_dev._MCP_SDK_VERSION
        json_for_script = _fastmcp_apps_dev._json_for_script
        read_mcp_resource = _fastmcp_apps_dev._read_mcp_resource
        unforwarded = _fastmcp_apps_dev._UNFORWARDED_PROXY_HEADERS

        async def _guard(request: Request, *, require_cookie: bool = True) -> Response | None:
            if not self._valid_host(request.headers.get("host", "")):
                return PlainTextResponse("Invalid Host header", status_code=400)
            if not self._same_origin(request):
                return PlainTextResponse("Cross-origin request", status_code=403)
            if require_cookie and not self._has_session(request):
                return PlainTextResponse("Missing or invalid loopback app session.", status_code=403)
            return None

        async def open_launch(request: Request) -> Response:
            err = await _guard(request, require_cookie=False)
            if err is not None:
                return err
            req_token = request.query_params.get("token", "")
            launch_id = request.query_params.get("id", "")
            if not req_token or not secrets.compare_digest(req_token.encode(), self.token.encode()):
                return PlainTextResponse("Invalid per-run token.", status_code=403)
            if launch_id not in self._launches:
                return PlainTextResponse("Unknown launch id.", status_code=404)
            target = "/launch?" + urlencode({"id": launch_id})
            resp = RedirectResponse(target, status_code=303)
            resp.set_cookie(
                self.cookie_name,
                self.session_secret,
                httponly=True,
                samesite="strict",
                path="/",
            )
            return resp

        async def launch_view(request: Request) -> Response:
            err = await _guard(request, require_cookie=True)
            if err is not None:
                return err
            launch_id = request.query_params.get("id", "")
            entry = self._launches.get(launch_id)
            if entry is None:
                return PlainTextResponse("Unknown launch id.", status_code=404)
            tool_name, tool_args = entry
            page = host_template.format(
                tool_name=html.escape(tool_name, quote=True),
                import_map_tag=import_map_tag,
                tool_name_json=json_for_script(tool_name),
                tool_args_json=json_for_script(tool_args),
                mcp_sdk_version=mcp_sdk_version,
            )
            return HTMLResponse(page, headers={"Cache-Control": "no-store"})

        async def ui_resource(request: Request) -> Response:
            err = await _guard(request, require_cookie=True)
            if err is not None:
                return err
            uri = request.query_params.get("uri", "")
            if not uri:
                return PlainTextResponse("Missing uri parameter", status_code=400)
            res_html = await read_mcp_resource(self.mcp_url, uri)
            if res_html is None:
                return PlainTextResponse(f"Could not read MCP resource: {uri}", status_code=502)
            return HTMLResponse(res_html, headers={"Cache-Control": "no-store"})

        async def serve_app_bridge_js(request: Request) -> Response:
            err = await _guard(request, require_cookie=True)
            if err is not None:
                return err
            return Response(content=app_bridge_js, media_type="application/javascript")

        async def proxy_mcp(request: Request) -> Response:
            err = await _guard(request, require_cookie=True)
            if err is not None:
                return err
            body = await request.body()
            fwd_headers = {
                k: v for k, v in request.headers.items() if k.lower() not in unforwarded
            }
            async with httpx.AsyncClient(timeout=60.0) as proxy_client:
                upstream = await proxy_client.request(
                    method=request.method,
                    url=self.mcp_url,
                    headers=fwd_headers,
                    content=body,
                )
            resp_headers = {
                k: v
                for k, v in upstream.headers.items()
                if k.lower() not in ("content-length", "transfer-encoding", "connection", "content-encoding")
            }
            return Response(
                content=upstream.content,
                status_code=upstream.status_code,
                headers=resp_headers,
            )

        return Starlette(
            routes=[
                Route("/open", open_launch, methods=["GET"]),
                Route("/launch", launch_view, methods=["GET"]),
                Route("/ui-resource", ui_resource, methods=["GET"]),
                Route("/js/app-bridge.js", serve_app_bridge_js, methods=["GET"]),
                Route("/mcp", proxy_mcp, methods=["GET", "POST", "DELETE", "PUT", "PATCH", "OPTIONS"]),
            ]
        )

    async def start(self) -> None:
        verify_fastmcp_apps_dev_internals()
        if self._app_bridge_js is None or self._import_map_tag is None:
            bridge_js, import_map_json = await _fastmcp_apps_dev._fetch_app_bridge_bundle(
                _fastmcp_apps_dev._EXT_APPS_VERSION,
                _fastmcp_apps_dev._MCP_SDK_VERSION,
            )
            self._app_bridge_js = bridge_js
            self._import_map_tag = (
                f'  <script type="importmap">{import_map_json}</script>'
                if import_map_json
                else ""
            )

        starlette_app = self.build_starlette_app()
        config = uvicorn.Config(
            starlette_app,
            host=self.host,
            port=self.port,
            log_level="error",
            access_log=False,
        )
        self._uvicorn_server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._uvicorn_server.run, daemon=True)
        self._thread.start()
        _wait_for_tcp_port(self.host, self.port, timeout_s=10.0)

    def register_launch(self, tool_name: str, tool_args: dict[str, Any]) -> str:
        launch_id = secrets.token_urlsafe(12)
        self._launches[launch_id] = (tool_name, dict(tool_args))
        return f"{self.base_url}/open?" + urlencode({"id": launch_id, "token": self.token})

    def stop(self) -> None:
        if self._uvicorn_server is not None:
            self._uvicorn_server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._uvicorn_server = None
        self._thread = None


class ManagedMCPServerProcess:
    """Starts `adaptive_lab/server.py` on 127.0.0.1:<random_port> with explicit `--role` and shuts it down cleanly."""

    def __init__(self, *, role: str) -> None:
        self.role = "writer" if role == "writer" else "reader"
        self.host = "127.0.0.1"
        self.port = _find_free_loopback_port()
        self.proc: subprocess.Popen[str] | None = None

    @property
    def mcp_url(self) -> str:
        return f"http://{self.host}:{self.port}/mcp"

    def start(self) -> None:
        server_script = Path(__file__).resolve().parent / "server.py"
        env = {
            **os.environ,
            adaptive_server.ROLE_ENV_VAR: self.role,
        }
        cmd = [
            sys.executable,
            str(server_script),
            "--role",
            self.role,
            "--transport",
            "streamable-http",
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(_REPO_ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _wait_for_tcp_port(self.host, self.port, timeout_s=15.0)
        except Exception:
            stderr_tail = ""
            if self.proc.poll() is not None and self.proc.stderr is not None:
                stderr_tail = self.proc.stderr.read()[-500:]
            self.stop()
            raise RuntimeError(f"adaptive_lab/server.py failed to start on {self.mcp_url}: {stderr_tail}")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2.0)
        if self.proc is not None and self.proc.stderr is not None:
            try:
                self.proc.stderr.close()
            except OSError:
                pass
        self.proc = None


def _mcp_client_tools_to_openai(mcp_tools: list[Any]) -> tuple[list[dict[str, Any]], set[str]]:
    """Convert `fastmcp.Client.list_tools()` entries to OpenAI function schemas and identify Prefab UI tools."""
    openai_tools: list[dict[str, Any]] = []
    ui_tool_names: set[str] = set()
    for tool in mcp_tools:
        schema = getattr(tool, "input_schema", None) or {"type": "object", "properties": {}}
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
        meta = getattr(tool, "meta", None)
        if isinstance(meta, dict) and isinstance(meta.get("ui"), dict) and meta["ui"].get("resourceUri"):
            ui_tool_names.add(tool.name)
    return openai_tools, ui_tool_names


def _extract_tool_call_result(call_result: Any) -> tuple[Any, bool, int]:
    """Extract structured/text payload, error flag, and raw byte size from a FastMCP `CallToolResult`."""
    is_error = bool(getattr(call_result, "is_error", False))
    structured = getattr(call_result, "structured_content", None)
    content_blocks = getattr(call_result, "content", None) or []
    text_parts = [
        getattr(block, "text", str(block))
        for block in content_blocks
        if getattr(block, "text", None) is not None
    ]
    raw_text = "\n".join(text_parts).strip()
    raw_bytes = len(raw_text.encode("utf-8")) if raw_text else len(json.dumps(structured or {}, default=str).encode("utf-8"))

    if structured is not None:
        return structured, is_error, raw_bytes
    if not raw_text:
        return {}, is_error, 0
    try:
        return json.loads(raw_text), is_error, raw_bytes
    except json.JSONDecodeError:
        return raw_text, is_error, raw_bytes


def _extract_usage_counts(resp_json: dict[str, Any]) -> dict[str, int]:
    usage = resp_json.get("usage")
    if not isinstance(usage, dict):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    prompt_t = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
    comp_t = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
    total_t = int(usage.get("total_tokens", prompt_t + comp_t) or (prompt_t + comp_t))
    return {
        "prompt_tokens": prompt_t,
        "completion_tokens": comp_t,
        "total_tokens": total_t,
    }


_ERROR_PREFIX_RE = re.compile(r"^([A-Z][A-Z0-9_]{2,}):")


def _classify_tool_outcome(tool_payload: Any, *, is_error: bool, ui_url: str | None) -> str:
    """Derive honest terminal trace status (`REFUSED:<code>`, `ERROR:<code>`, `UI-OPENED`, or `ok`)."""
    unwrapped = (
        tool_payload["result"]
        if isinstance(tool_payload, dict) and set(tool_payload.keys()) == {"result"}
        else tool_payload
    )
    if isinstance(unwrapped, dict) and unwrapped.get("error"):
        code = str(unwrapped["error"]).strip().upper()
        return f"REFUSED:{code}" if code == "PERMISSION_DENIED" else f"ERROR:{code}"
    if isinstance(unwrapped, str):
        m = _ERROR_PREFIX_RE.match(unwrapped.strip())
        if m:
            code = m.group(1)
            return f"REFUSED:{code}" if code == "PERMISSION_DENIED" else f"ERROR:{code}"
    if is_error:
        return "ERROR:TOOL_ERROR"
    if ui_url:
        return "UI-OPENED"
    return "ok"


def _strip_token_from_url(url: str) -> str:
    """Return a displayable localhost URL with the per-run `token` query parameter removed."""
    parts = urlsplit(url)
    kept_pairs = [
        p for p in parts.query.split("&") if p and not p.lower().startswith("token=")
    ]
    query = "&".join(kept_pairs)
    base = f"{parts.scheme}://{parts.netloc}{parts.path}"
    return f"{base}?{query}" if query else base


def _compact_args_str(args: dict[str, Any], *, max_len: int = 90) -> str:
    parts: list[str] = []
    for k, v in args.items():
        if isinstance(v, dict):
            parts.append(f"{k}={{...}}")
        else:
            s = repr(v)
            if len(s) > 48:
                s = s[:45] + "..."
            parts.append(f"{k}={s}")
    joined = ", ".join(parts)
    return joined if len(joined) <= max_len else joined[: max_len - 3] + "..."


async def run_agent_session(
    *,
    prompt: str,
    role: str = "reader",
    log_dir: Path = DEFAULT_LOG_DIR,
    model_override: str | None = None,
    open_browser: bool = True,
    max_steps: int = MAX_AGENT_STEPS,
    hold_browser_seconds: float = 0.0,
    on_complete_before_hold: Callable[[dict[str, Any]], None] | None = None,
    mcp_client_override: Any | None = None,
    app_host_override: LoopbackAppHost | None = None,
) -> dict[str, Any]:
    """Run one complete multi-turn agent session against `adaptive_lab/server.py` over MCP."""
    norm_role = "writer" if str(role).strip().lower() == "writer" else "reader"
    provider, api_key, base_url, resolved_model = root_agent._resolve_llm_config()
    model = (model_override or "").strip() or resolved_model
    if not api_key or api_key == "your-api-key-here":
        raise RuntimeError(
            "LLM_API_KEY is not set in the environment. Export LLM_API_KEY (and LLM_BASE_URL / LLM_MODEL) before running."
        )

    logger = RunLogger(log_dir, role=norm_role, secrets_to_mask=(api_key,))
    managed_server: ManagedMCPServerProcess | None = None
    managed_host: LoopbackAppHost | None = None
    active_host: LoopbackAppHost | None = app_host_override

    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    tool_trace: list[dict[str, Any]] = []
    ui_urls_opened: list[str] = []
    final_answer = ""
    status = "ok"

    try:
        if mcp_client_override is None:
            managed_server = ManagedMCPServerProcess(role=norm_role)
            managed_server.start()
            mcp_url = managed_server.mcp_url
            if open_browser and active_host is None:
                managed_host = LoopbackAppHost(mcp_url=mcp_url)
                await managed_host.start()
                active_host = managed_host
        else:
            mcp_url = "in-memory-override"

        if active_host is not None:
            logger.add_secret(active_host.token)
            logger.add_secret(active_host.session_secret)

        async def _run_with_client(mcp_client: Any) -> None:
            nonlocal final_answer
            mcp_tools = await mcp_client.list_tools()
            openai_tools, ui_tool_names = _mcp_client_tools_to_openai(mcp_tools)

            logger.log(
                "run_start",
                {
                    "prompt": prompt,
                    "provider": provider,
                    "base_url": base_url,
                    "model": model,
                    "mcp_url": mcp_url,
                    "tools_count": len(openai_tools),
                    "ui_tools": sorted(ui_tool_names),
                },
            )

            conv_history: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
            step_holder = {"step": 0}
            fatal_holder: dict[str, FatalLLMError | None] = {"err": None}

            async def _on_http_request(request: httpx.Request) -> None:
                body_obj: Any = None
                if request.content:
                    try:
                        body_obj = json.loads(request.content.decode("utf-8", errors="replace"))
                    except json.JSONDecodeError:
                        body_obj = request.content.decode("utf-8", errors="replace")[:500]
                logger.log(
                    "llm_request",
                    {
                        "step": step_holder["step"],
                        "method": request.method,
                        "url": str(request.url),
                        "headers": dict(request.headers),
                        "body": body_obj,
                    },
                )

            async def _on_http_response(response: httpx.Response) -> None:
                raw_bytes = await response.aread()
                raw_text = raw_bytes.decode("utf-8", errors="replace")
                parsed_json: dict[str, Any] = {}
                try:
                    obj = json.loads(raw_text)
                    if isinstance(obj, dict):
                        parsed_json = obj
                except json.JSONDecodeError:
                    pass
                usage = _extract_usage_counts(parsed_json)
                for k in total_usage:
                    total_usage[k] += usage[k]

                logger.log(
                    "llm_response",
                    {
                        "step": step_holder["step"],
                        "status_code": response.status_code,
                        "headers": dict(response.headers),
                        "usage": usage,
                        "body": parsed_json if parsed_json else raw_text[:1000],
                    },
                )
                if response.status_code in FATAL_HTTP_STATUSES:
                    fatal_holder["err"] = FatalLLMError(
                        response.status_code,
                        f"Fatal LLM HTTP {response.status_code}: {raw_text[:400]}",
                    )

            async with httpx.AsyncClient(
                timeout=90.0,
                event_hooks={"request": [_on_http_request], "response": [_on_http_response]},
            ) as http_client:
                for step_num in range(1, max_steps + 1):
                    step_holder["step"] = step_num
                    try:
                        if provider == "anthropic":
                            assistant_msg = await root_agent._call_anthropic_messages(
                                http_client,
                                api_key=api_key,
                                base_url=base_url,
                                model=model,
                                system_prompt=LAB_SYSTEM_PROMPT,
                                history=conv_history,
                                tools=openai_tools,
                            )
                        else:
                            llm_messages = [{"role": "system", "content": LAB_SYSTEM_PROMPT}, *conv_history]
                            assistant_msg = await root_agent._call_chat_completions(
                                http_client,
                                api_key=api_key,
                                base_url=base_url,
                                model=model,
                                messages=llm_messages,
                                tools=openai_tools,
                            )
                    except Exception:
                        if fatal_holder["err"] is not None:
                            raise fatal_holder["err"]
                        raise

                    if fatal_holder["err"] is not None:
                        raise fatal_holder["err"]

                    tool_calls = assistant_msg.get("tool_calls") or []
                    assistant_content = (assistant_msg.get("content") or "").strip()
                    stored_assistant: dict[str, Any] = {
                        "role": "assistant",
                        "content": assistant_content,
                    }
                    if tool_calls:
                        stored_assistant["tool_calls"] = tool_calls
                    conv_history.append(stored_assistant)

                    if not tool_calls:
                        final_answer = assistant_content
                        break

                    for tc in tool_calls:
                        fn = tc.get("function") or {}
                        tool_name = str(fn.get("name", ""))
                        raw_args = fn.get("arguments", "{}")
                        try:
                            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                            if not isinstance(parsed_args, dict):
                                raise ValueError("Tool arguments must be a JSON object.")
                        except Exception as exc:  # noqa: BLE001
                            parsed_args = {}
                            tool_payload: Any = {"error": f"Invalid JSON tool arguments: {exc}"}
                            is_error = True
                            result_bytes = len(json.dumps(tool_payload).encode("utf-8"))
                        else:
                            call_res = await mcp_client.call_tool(
                                tool_name, parsed_args, raise_on_error=False
                            )
                            tool_payload, is_error, result_bytes = _extract_tool_call_result(call_res)

                        ui_url: str | None = None
                        payload_for_llm: Any = tool_payload
                        is_prefab_ok = (
                            tool_name in ui_tool_names
                            and not is_error
                            and isinstance(tool_payload, dict)
                            and "$prefab" in tool_payload
                        )
                        if is_prefab_ok:
                            if active_host is not None:
                                ui_url = active_host.register_launch(tool_name, parsed_args)
                                ui_urls_opened.append(ui_url)
                                if open_browser:
                                    webbrowser.open(ui_url)
                            payload_for_llm = {
                                "ok": True,
                                "ui_rendered": True,
                                "tool": tool_name,
                                "opened_in_browser": bool(ui_url and open_browser),
                            }

                        preview_src = json.dumps(payload_for_llm, ensure_ascii=False, default=str)
                        result_preview = preview_src[:500]
                        status_tag = _classify_tool_outcome(
                            tool_payload,
                            is_error=is_error,
                            ui_url=ui_url,
                        )
                        call_idx = len(tool_trace) + 1
                        trace_entry = {
                            "step": step_num,
                            "call_index": call_idx,
                            "tool": tool_name,
                            "arguments": parsed_args,
                            "is_error": is_error,
                            "outcome": status_tag,
                            "result_bytes": result_bytes,
                            "result_preview": result_preview,
                            "ui_opened": bool(ui_url),
                        }
                        tool_trace.append(trace_entry)
                        logger.log(
                            "tool_call",
                            {
                                **trace_entry,
                                "ui_opened_url": _strip_token_from_url(ui_url) if ui_url else None,
                            },
                        )

                        # Compact live 1-line terminal trace per tool call (never prints per-run token)
                        print(
                            f"[tool {call_idx}] {tool_name}({_compact_args_str(parsed_args)}) "
                            f"-> {status_tag} ({result_bytes:,} bytes)",
                            flush=True,
                        )
                        if ui_url:
                            safe_url = _strip_token_from_url(ui_url)
                            opened_note = "browser tab opened" if open_browser else "launch registered (--no-browser)"
                            print(f"  -> {opened_note}: {safe_url}", flush=True)

                        conv_history.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id", f"call_{call_idx}"),
                                "name": tool_name,
                                "content": json.dumps(payload_for_llm, ensure_ascii=False, default=str),
                            }
                        )

        if mcp_client_override is not None:
            await _run_with_client(mcp_client_override)
        else:
            async with Client(mcp_url) as client:
                await _run_with_client(client)

        safe_ui_urls = [_strip_token_from_url(u) for u in ui_urls_opened]
        logger.log(
            "run_end",
            {
                "status": status,
                "final_answer": final_answer,
                "total_tool_calls": len(tool_trace),
                "total_tokens": total_usage,
                "ui_urls_opened": safe_ui_urls,
            },
        )
        result_summary: dict[str, Any] = {
            "status": status,
            "role": norm_role,
            "log_path": str(logger.path),
            "tool_calls": tool_trace,
            "ui_urls_opened": safe_ui_urls,
            "total_tokens": total_usage,
            "final_answer": final_answer,
        }
        if on_complete_before_hold is not None:
            on_complete_before_hold(result_summary)

        # Hold the loopback AppBridge host ONLY after run_end is logged and summary is printed.
        if ui_urls_opened and active_host is not None and hold_browser_seconds > 0:
            print(
                f"\n[ui] Holding local browser host for {hold_browser_seconds:g}s (Ctrl+C to close cleanly)...",
                flush=True,
            )
            try:
                await asyncio.sleep(hold_browser_seconds)
            except (KeyboardInterrupt, asyncio.CancelledError):
                print("\n[ui] Closing local browser host.", flush=True)

        return result_summary

    except Exception as exc:
        status = f"error: {exc}"
        logger.log(
            "run_end",
            {
                "status": status,
                "final_answer": final_answer,
                "total_tool_calls": len(tool_trace),
                "total_tokens": total_usage,
                "ui_urls_opened": [_strip_token_from_url(u) for u in ui_urls_opened],
            },
        )
        raise
    finally:
        if managed_host is not None:
            managed_host.stop()
        if managed_server is not None:
            managed_server.stop()


def _print_run_summary(result: dict[str, Any]) -> None:
    """Print the final answer and [done] summary line before any browser hold begins."""
    print("\n--- Final Answer ---", flush=True)
    print(result["final_answer"], flush=True)
    print(
        f"\n[done] role={result['role']} | tool_calls={len(result['tool_calls'])} | "
        f"tokens={result['total_tokens']['total_tokens']} | log={result['log_path']}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the Kalman Adaptive Lab MCP agent (reusing root agent.py LLM callers)."
    )
    parser.add_argument("--prompt", required=True, help="User prompt to execute.")
    parser.add_argument(
        "--role",
        choices=("reader", "writer"),
        default="reader",
        help="Server-side role enforced on adaptive_lab/server.py (default: reader).",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help="Directory for per-run JSONL logs (default: adaptive_lab/logs).",
    )
    parser.add_argument("--model", default=None, help="Optional override for LLM_MODEL.")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not start the browser AppBridge host or open browser tabs.",
    )
    parser.add_argument(
        "--hold-browser-seconds",
        type=float,
        default=0.0,
        help="Optional seconds to keep the loopback AppBridge host alive after completion before shutting down.",
    )
    args = parser.parse_args(argv)

    try:
        asyncio.run(
            run_agent_session(
                prompt=args.prompt,
                role=args.role,
                log_dir=args.log_dir,
                model_override=args.model,
                open_browser=not args.no_browser,
                hold_browser_seconds=args.hold_browser_seconds,
                on_complete_before_hold=_print_run_summary,
            )
        )
    except KeyboardInterrupt:
        print("\n[ui] Interrupted; local host shut down cleanly.", flush=True)


if __name__ == "__main__":
    main()
