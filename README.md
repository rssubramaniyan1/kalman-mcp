# Kalman Physics Sandbox + Aura Reply Agentic Replay Coach

A minimalist, single-file HTML5 Canvas **4-state Kalman Filter Physics Sandbox** paired with an **MCP-powered multi-turn agent** and the **Aura Reply** roast persona.

Steer your player dot, fake out a tracking bot observing you through blurry Gaussian noise (`σ = 15 px`), optionally inject a sensor glitch (`Space`), and let the agent inspect your replay through 3 custom MCP tools before roasting the bot's performance in **Sarcastic Friend**, **Sports Commentator**, or **Cricket Umpire** mode.

---

## 1. What Is the Objective of the Game?

It's a **cat-and-mouse physics game** between **you** and a **shortsighted tracking bot**—and then an **AI coach** diagnoses and tunes the bot based on your replay.

1. **You try to break the bot's ankles:** You move your mouse (**You**) around the canvas. The bot **never sees your exact position**—it only sees noisy, scattered guesses (**Bot's Blurry Guess**, $\sigma = 15\text{ px}$ of Gaussian error) plus any fake glitches you throw at it (`Space` / **Inject Glitch**).
2. **The bot tries to predict your next move:** Every ~16 ms, **Bot's Brain** (a 4-state Kalman filter) guesses your true position *and* velocity, drawing a dashed line (**Where It Thinks You're Going**) 0.5 seconds into the future.
3. **The fundamental trade-off (the "puzzle"):** You control two knobs:
   - **Panic Mode (`Q`):** How fast the bot abandons its old velocity when you suddenly turn.
     - Too low → smooth on straight lines, but sails straight past your 180° fake-out.
     - Too high → snaps back fast after turns, but gets jittery and twitchy on straight lines.
   - **Blurry Eyes (`R`):** How skeptical the bot is of each noisy dot it sees.
     - Too low → believes every noisy dot and swerves into random sensor glitches.
     - Too high → ignores glitches, but reacts sluggishly to real movement.
4. **The Agentic Twist:** Instead of guessing slider settings by eye, you record a 5–10s run and click **Roast this replay**. An LLM agent runs real physics tools on your exact recorded frames, separates your real jukes from sensor glitches, A/B-tests better `(Q, R)` values, and delivers the verdict in **Aura Reply** style (while letting you follow up in plain English like *"Make it less twitchy on straight lines"*).

---

## 2. What Is Happening in the Code?

The whole app is just **3 files** working in a clean loop:

### A. [index.html](index.html) — Live Browser Sandbox + UI
- **60 Hz physics loop (`requestAnimationFrame`):** Reads your mouse `(x, y)`, adds Gaussian noise via Box-Muller (`randn()`), and runs a 4-state JS `KalmanFilter2D` live so you immediately see the estimate dot, 2σ uncertainty ring, and 0.5s prediction arrow.
- **Recording (`POST /api/sessions`):** When you click **Record Run** (or drag) and **Stop & Save**, it sends `{ dt, true_path, measurements, current_q, current_r }` to the backend and gets back a short ID (`s_01`).
- **Aura Reply panel (`POST /api/coach`):** Sends `{ session_id, message, history, tone }` to the agent, displays the 2–3 sentence roast card + **Copy Roast** + **Apply to sliders**, and hides the raw JSON tool calls inside **"Show the nerdy math & tool calls"**.

### B. [server.py](server.py) — Physics Engine + MCP Tool Server
- **In-memory store:** Saves raw replays in `sessions` (`s_01`, `s_02`, ...) and evaluated filter runs in `runs` (`r_01`, `r_02`, ...).
- **4-state Kalman Filter (`_run_kalman_filter`):** Tracks `[x, y, vx, vy]` with dynamic `dt`:
  1. **Predict:** Moves the state forward assuming constant velocity (`x_pred = F @ x`), growing uncertainty by `Q(dt, q)`.
  2. **Innovation (Surprise check):** Measures how shocking the new noisy dot is relative to its expected uncertainty using Mahalanobis distance $\sigma = \sqrt{d^T S^{-1} d}$.
  3. **Update:** Computes Kalman Gain `K` (the optimal balance between prediction and measurement) and updates state + covariance (Joseph form for numerical stability).
- **Geometry & Glitch Separation (`_analyze_true_path_geometry`):**
  - Detects **real sharp turns** strictly from `true_path` (80 ms incoming vs. outgoing heading angle $\ge 60^\circ$), measuring peak `overshoot_px` and `recovery_ms`.
  - Flags **sensor glitches** (`measurement_spikes`) separately when $\sigma \ge 4.0$ is an isolated jump rather than a real player turn.
- **3 MCP Tools (`MCPServer`):**
  1. `run_kalman_replay(session_id, q, r)` — Runs the filter, saves `run_id`, returns overall, 0.5s-prediction, and straight-line RMSE.
  2. `inspect_jukes(run_id)` — Returns `juke_events` and `measurement_spikes` separately.
  3. `compare_qr_settings(run_id, q, r)` — Re-runs the exact same saved measurements with a new `(q, r)`, stores `new_run_id`, and returns signed deltas (`new - baseline`, so negative = improvement).
  - Invalid inputs (`q <= 0`, unknown `session_id`/`run_id`) raise actionable `ToolError`s so the LLM can self-correct.

### C. [agent.py](agent.py) — Multi-Turn LLM Tool-Calling Loop
- Reads the 3 tool schemas dynamically from `mcp_server.list_tools()` and passes them to the LLM along with the selected **Aura Reply** tone prompt (`Sarcastic Friend`, `Sports Commentator`, or `Cricket Umpire`).
- Runs an adaptive loop (up to **6 tool calls per turn**):
  1. Calls `run_kalman_replay` on your current `(Q, R)` → gets `r_01`.
  2. Calls `inspect_jukes("r_01")` → sees exact overshoot, recovery time, and any glitches.
  3. Picks a candidate `(Q, R)` based on that evidence and calls `compare_qr_settings("r_01", ...)` → gets `r_02` + deltas.
  4. Translates those real `px` / `ms` numbers into a 2–3 sentence jargon-free roast.
- **Conversation memory:** Returns the full `history` (including `session_id` and `run_id`s) to the browser, which sends it back on follow-up messages—so when you ask *"Make it less twitchy on straight lines"*, the agent tests an intermediate `Q` (`r_03`) against the exact same `s_01` baseline.

### End-to-End Flow in One Line
`Mouse drag (index.html)` → `Save replay s_01 (server.py)` → `LLM picks & runs 3 MCP tools (agent.py ↔ server.py)` → `Roast card + Apply tuned Q/R sliders (index.html)` → `Follow-up refines on same s_01`.

---

## Which MCP Tools the Agent Used (Per Example)

Full copy-pasted conversation transcripts, tool call arguments, and verbatim JSON tool results live in [LLM_LOGS.md](LLM_LOGS.md).

| Example | Scenario & Tone | Tools Called (in order) | Outcome |
| :--- | :--- | :--- | :--- |
| **Example 1** — Initial Roast & 180° Juke Diagnosis | Baseline replay `s_01` (`Q=10000`, `R=225`) with a 180° fake-out at `2.496s` and a 180 px glitch at `4.496s` · **Sarcastic Friend** | 1. `run_kalman_replay(session_id="s_01", q=10000, r=225)` → `r_01`<br>2. `inspect_jukes(run_id="r_01")`<br>3. `compare_qr_settings(run_id="r_01", q=150000, r=225)` → `r_02` | Diagnosed `46.27 px` overshoot / `352 ms` recovery and separated the `10.4σ` glitch from the real juke. Raising `Q` cut recovery by `-192 ms` at a `+2.76 px` straight-line wobble cost. |
| **Example 2** — Multi-Turn Follow-Up ("Make it less twitchy on straight lines") | Same replay `s_01` & baseline `r_01` preserved in conversation history · **Cricket Umpire** | 1. `compare_qr_settings(run_id="r_01", q=45000, r=225)` → `r_03`<br>2. `inspect_jukes(run_id="r_03")` | Found the sweet spot: cut straight-line wobble in half (`+1.35 px` vs `+2.76 px`), still saved `-128 ms` on recovery (`224 ms`), and improved both overall RMSE (`-0.77 px`) and 0.5s look-ahead (`-2.04 px`). |
| **Example 3** — Glitch Skepticism & `ToolError` Guardrails | Handling invalid `run_id` / negative `q` errors and tuning both Panic Mode (`Q`) & Blurry Eyes (`R`) · **Sports Commentator** | 1. `inspect_jukes(run_id="r_99")` → `ToolError`<br>2. `compare_qr_settings(run_id="r_01", q=-500, r=225)` → `ToolError`<br>3. `compare_qr_settings(run_id="r_01", q=80000, r=400)` → `r_04`<br>4. `inspect_jukes(run_id="r_04")` | Demonstrated actionable `ToolError` recovery and showed that raising both `Q` and `R` keeps `-128 ms` faster juke recovery while improving 0.5s look-ahead (`-2.66 px`) and damping the glitch (`10.4σ` → `7.53σ`). |

---

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
# Add your LLM_API_KEY (or OPENAI_API_KEY / GEMINI_API_KEY) and LLM_MODEL to .env
```

Run the full automated test suite (28 tests across physics invariants, JS↔Python Kalman parity, agent resilience, `/mcp` protocol/security, and Playwright E2E browser flow) plus the smoke test:

```bash
.venv/bin/pytest -v tests/
.venv/bin/python test_smoke.py
```

Start the server and open the sandbox:

```bash
.venv/bin/uvicorn server:app --host 127.0.0.1 --port 8000 --reload
xdg-open http://127.0.0.1:8000
```

---

## Connect to Antigravity, Claude, or ChatGPT

### 1. Inside the Browser UI (`index.html`)
Edit `.env` to pick your LLM brain for **Roast this replay**:
- **ChatGPT (OpenAI):** set `LLM_API_KEY=sk-...` (or `OPENAI_API_KEY`) and `LLM_MODEL=gpt-4o-mini` (or `gpt-4o`).
- **Claude (Anthropic native API):** set `ANTHROPIC_API_KEY=sk-ant-...` and optionally `LLM_MODEL=claude-sonnet-4-20250514` (`agent.py` automatically speaks Anthropic's `/v1/messages` tool-use API).

### 2. Connect Your Live `/mcp` Tools Directly Into Antigravity, Claude, or ChatGPT
`server.py` mounts all 3 MCP tools over **Streamable HTTP** at `http://127.0.0.1:8000/mcp`, sharing the exact same in-memory `sessions` (`s_01`, ...) and `runs` (`r_01`, ...) as the browser sandbox.

- **Google Antigravity (`~/.gemini/config/mcp_config.json`):**
  1. Start the local server: `.venv/bin/uvicorn server:app --host 127.0.0.1 --port 8000 --reload`
  2. Add `kalman-sandbox` to `~/.gemini/config/mcp_config.json` (or inside a plugin's `mcp_config.json`):
     ```json
     {
       "mcpServers": {
         "kalman-sandbox": {
           "url": "http://127.0.0.1:8000/mcp"
         }
       }
     }
     ```
  3. Verify discovery in Antigravity via **Additional Options (`...`) > MCP Servers** — you'll see `run_kalman_replay`, `inspect_jukes`, and `compare_qr_settings`.
  4. Play and save a replay in `http://127.0.0.1:8000` (`s_01`), then prompt Antigravity: *"Inspect `s_01` with kalman-sandbox, separate my jukes from glitches, and tune Q and R."*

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

---

## Adaptive Lab: MCP server, agent and Prefab UI

The time-series MCP server (internet, file CRUD and Prefab UI tools), the agent that drives it, its logs, tests and benchmark results are in [`adaptive_lab/`](adaptive_lab/README.md). Demo video: https://youtu.be/7pW5C9XrxW0
