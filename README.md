# Kalman Physics Sandbox + Aura Reply Agentic Replay Coach

A minimalist, single-file HTML5 Canvas **4-state Kalman Filter Physics Sandbox** paired with an **MCP-powered multi-turn agent** and the **Aura Reply** roast persona.

Steer your player dot, fake out a tracking bot observing you through blurry Gaussian noise (`σ = 15 px`), optionally inject a sensor glitch (`Space`), and let the agent inspect your replay through 3 custom MCP tools before roasting the bot's performance in **Sarcastic Friend**, **Sports Commentator**, or **Cricket Umpire** mode.

---

## Which MCP Tools the Agent Used (Per Example)

Full copy-pasted conversation transcripts, tool call arguments, and verbatim JSON tool results live in [LLM_LOGS.md](LLM_LOGS.md).

| Example | Scenario & Tone | Tools Called (in order) | Outcome |
| :--- | :--- | :--- | :--- |
| **Example 1** — Initial Roast & 180° Juke Diagnosis | Baseline replay `s_01` (`Q=10000`, `R=225`) with a 180° fake-out at `2.496s` and a 180 px glitch at `4.496s` · **Sarcastic Friend** | 1. `run_kalman_replay(session_id="s_01", q=10000, r=225)` → `r_01`<br>2. `inspect_jukes(run_id="r_01")`<br>3. `compare_qr_settings(run_id="r_01", q=150000, r=225)` → `r_02` | Diagnosed `46.27 px` overshoot / `352 ms` recovery and separated the `10.4σ` glitch from the real juke. Raising `Q` cut recovery by `-192 ms` at a `+2.76 px` straight-line wobble cost. |
| **Example 2** — Multi-Turn Follow-Up ("Make it less twitchy on straight lines") | Same replay `s_01` & baseline `r_01` preserved in conversation history · **Cricket Umpire** | 1. `compare_qr_settings(run_id="r_01", q=45000, r=225)` → `r_03`<br>2. `inspect_jukes(run_id="r_03")` | Found the sweet spot: cut straight-line wobble in half (`+1.35 px` vs `+2.76 px`), still saved `-128 ms` on recovery (`224 ms`), and improved both overall RMSE (`-0.77 px`) and 0.5s look-ahead (`-2.04 px`). |
| **Example 3** — Glitch Skepticism & `ToolError` Guardrails | Handling invalid `run_id` / negative `q` errors and tuning both Panic Mode (`Q`) & Blurry Eyes (`R`) · **Sports Commentator** | 1. `inspect_jukes(run_id="r_99")` → `ToolError`<br>2. `compare_qr_settings(run_id="r_01", q=-500, r=225)` → `ToolError`<br>3. `compare_qr_settings(run_id="r_01", q=80000, r=400)` → `r_04`<br>4. `inspect_jukes(run_id="r_04")` | Demonstrated actionable `ToolError` recovery and showed that raising both `Q` and `R` keeps `-128 ms` faster juke recovery while improving 0.5s look-ahead (`-2.66 px`) and damping the glitch (`10.4σ` → `7.53σ`). |

---

## Architecture & Math (Under the Hood)

- **`server.py`**: FastAPI backend, in-memory session/run store (`s_01`, `r_01`, `r_02`, ...), NumPy **4-state constant-velocity Kalman filter** `[x, y, vx, vy]` with dynamic `dt` (Continuous White-Noise Acceleration process noise $Q(dt, q)$ and Joseph-form covariance updates), and an `MCPServer` (`mcp` v2.x) exposing:
  1. `run_kalman_replay(session_id, q, r)` — full position RMSE, 0.5s forward prediction RMSE, and straight-line RMSE.
  2. `inspect_jukes(run_id)` — detects real sharp turns from `true_path` (`overshoot_px`, `recovery_ms`) separately from isolated sensor spikes using Mahalanobis innovation residual $\sqrt{d^T S^{-1} d}$.
  3. `compare_qr_settings(run_id, q, r)` — evaluates a candidate `(q, r)` on the exact same measurements and returns signed metric deltas (`new - baseline`).
- **`agent.py`**: Adaptive multi-turn tool-calling loop (`max 6` tool calls/turn) with Aura Reply tone prompts (`Sarcastic Friend`, `Sports Commentator`, `Cricket Umpire`) that translate `Q` into *Panic Mode / turn responsiveness* and `R` into *trust in blurry eyesight* while citing real `px` and `ms` tool numbers.
- **`index.html`**: Single-file HTML5 Canvas UI (no build step, no CSS frameworks) with live Kalman rendering, tone pills, highlighted roast card + **Copy Roast**, and a collapsible **"Show the nerdy math & tool calls"** trace drawer.

---

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
# Add your LLM_API_KEY (or OPENAI_API_KEY / GEMINI_API_KEY) and LLM_MODEL to .env
```

Run the deterministic smoke test (verifies all 3 MCP tools, `ToolError` paths, and multi-turn coach history):

```bash
.venv/bin/python test_smoke.py
```

Start the server and open the sandbox:

```bash
.venv/bin/uvicorn server:app --host 127.0.0.1 --port 8000 --reload
xdg-open http://127.0.0.1:8000
```

---

## Connect to Claude or ChatGPT

### 1. Inside the Browser UI (`index.html`)
Edit `.env` to pick your LLM brain for **Roast this replay**:
- **ChatGPT (OpenAI):** set `LLM_API_KEY=sk-...` (or `OPENAI_API_KEY`) and `LLM_MODEL=gpt-4o-mini` (or `gpt-4o`).
- **Claude (Anthropic native API):** set `ANTHROPIC_API_KEY=sk-ant-...` and optionally `LLM_MODEL=claude-sonnet-4-20250514` (`agent.py` automatically speaks Anthropic's `/v1/messages` tool-use API).

### 2. Connect Your Live `/mcp` Tools Directly Into Claude or ChatGPT
`server.py` mounts all 3 MCP tools over **Streamable HTTP** at `http://127.0.0.1:8000/mcp`, sharing the exact same in-memory `sessions` (`s_01`, ...) and `runs` (`r_01`, ...) as the browser sandbox.

- **Claude Code (1 command):**
  ```bash
  claude mcp add --transport http kalman-sandbox http://127.0.0.1:8000/mcp
  ```
- **Claude Desktop (`claude_desktop_config.json`):**
  ```json
  {
    "mcpServers": {
      "kalman-sandbox": {
        "command": "npx",
        "args": ["-y", "mcp-remote", "http://127.0.0.1:8000/mcp"]
      }
    }
  }
  ```
- **ChatGPT (Developer Mode / Remote MCP Connector):**
  1. Start a quick HTTPS tunnel to your local server (e.g. `cloudflared tunnel --url http://127.0.0.1:8000`).
  2. Put the tunnel hostname in `.env` as `MCP_ALLOWED_HOSTS=<your-subdomain>.trycloudflare.com` and restart `uvicorn`.
  3. Add `https://<your-subdomain>.trycloudflare.com/mcp` as an MCP Connector in ChatGPT.
  4. Play and save a replay in the browser (`s_01`), then ask ChatGPT or Claude: *"Inspect `s_01`, separate my jukes from sensor glitches, and find a better Q and R."*

---

## Companion Files
- [LLM_LOGS.md](LLM_LOGS.md) — Copy-paste conversation logs, exact MCP tool call arguments, and verbatim JSON results.
- [VIDEO_SCRIPT.md](VIDEO_SCRIPT.md) — Cinematic James Bond trailer script + shot list for the YouTube demo.
