# Kalman Adaptive Lab MCP (`kalman-adaptive-lab-mcp`)

A self-contained FastMCP 3.2+ (`fastmcp[apps]`) + `prefab-ui` MCP server that upgrades a vanilla linear Kalman filter with **NIS-adaptive Q scaling** (with a 2-tick persistence guard), performs **two-stage lossless-summary token compression** for LLM agents, enforces **read-only permission guards and corruption recovery with actionable `"Next step:"` hints**, and renders a **3Blue1Brown-style dark-mode Prefab UI dashboard**.

---

## Why NIS-Adaptive KF + Two-Stage Token Compression?

- **Vanilla KF (static `Q`):** Must choose one fixed process noise `Q`. Small `Q` stays smooth during calm stretches but lags heavily on sudden regime shifts; large `Q` adapts fast but amplifies noise during calm periods.
- **NIS-Adaptive KF + 2-Tick Persistence Guard:** Monitors Normalized Innovation Squared ($\text{NIS}_k = \nu_k^2 / S_k$) through a shared single-tick helper (`_adaptive_kf_tick`) used identically by both batch and $O(1)$ `StreamingAdaptiveKF.step()`.
  - **2-tick persistence trade-off:** Isolated 1-tick sensor glitches are still flagged as high-NIS anomalies (`gate_open=True`), but `q_scale` only inflates once high NIS persists across 2+ ticks. This stops the *estimate* from chasing a 1-tick glitch (on the glitch tick the adaptive filter moves about as far as vanilla: +3.2 vs. +3.2 error on `boss_fight_demo`, +4.1 vs. +3.1 on `regime_shift_demo`, down from +12.9 and +11.2 before the guard). It does **not** keep `q_scale` low afterwards: the bounce-back tick is also high-NIS, so `q_scale` can still spike to `80×` on the tick *after* the glitch. The cost is that every real step change is also confirmed one tick late, which lowers the RMSE gain on step-heavy streams:

    | Preset | RMSE improvement before guard | With 2-tick guard |
    | :--- | :--- | :--- |
    | `regime_shift_demo` | 57.9% | 37.9% |
    | `event_storm` | 84.6% | 40.5% |
    | `boss_fight_demo` | 35.5% | 36.5% |
    | `heteroscedastic_storm` | −154.7% | −135.5% |

    Improvement is relative to the vanilla KF; negative means the adaptive filter is *worse* than vanilla. `heteroscedastic_storm` (a pure noise-variance storm with no level change) remains a case where vanilla wins, because inflating `Q` there only makes the filter follow noise.
- **Two-Stage Lossless-Summary Token Compression:**
  - **Stage 1 (NIS Math Gate + Tiered Overflow):** Consecutive `NIS > nis_threshold` ticks collapse into debounced window summaries ranked by `peak_nis` descending, capped at `max_events`. Under optional `token_budget`, lower-ranked windows are folded into `overflow_bucket` (`returned_surprises + overflow_bucket["count"] == total_surprises`, zero silent loss) and `budget_met: bool` reports whether the target budget was met.
  - **Stage 2 (Compact Tuple/CSV Codec):** Emits a dense `DRIFT ... / WIN ... / OVERFLOW ...` packet with lossless `t_origin` epoch offsets and reports honest savings against **both** verbose JSON (`raw_tokens_est`) and compact CSV (`csv_raw_tokens_est`).
  - **Compact Default Tool Response (`include_series=False`):** `fetch_and_benchmark_stream` omits the full raw `timeline` array by default, keeping responses smaller than the verbose-JSON raw stream (`raw_tokens_est`) but not always smaller than compact CSV — on `heteroscedastic_storm` the default response is about 822 tokens vs. 664 for the raw stream as compact CSV — and caches the full trace server-side (bounded LRU cache of 32 entries, hydrated only on explicit `benchmark_id` match) for `render_adaptive_dashboard` and `inspect_window`. Saving a profile whose `benchmark_id` is missing or evicted still succeeds but returns a `warning` ("No timeline attached — ...") so the gap is visible at save time.

---

## The 3 MCP Tools

| Tool | Purpose | Guardrails / Highlights |
| :--- | :--- | :--- |
| `fetch_and_benchmark_stream(source_url, base_q=0.05, r=1.0, max_events=8, nis_threshold=3.84, value_col=None, max_points=300, token_budget=None, include_compact_packet=True, include_series=False)` | Auto-detects & fetches NOAA ERDDAP CSV, NOAA NDBC `.txt`, USGS Earthquake GeoJSON, generic JSON/CSV, or built-in presets, runs Vanilla KF vs. NIS-Adaptive KF, and returns compact metrics + `compact_packet` + `overflow_bucket` + `budget_met` + `csv_raw_tokens_est`. | Actionable `FETCH_ERROR:` + `"Next step:"` fallback to built-in presets; omits raw `timeline` unless `include_series=True`. |
| `manage_filter_profiles(action, profile_id, payload=None, caller_role="readonly", approved=False, t_start=None, t_end=None)` | Local JSON CRUD (`adaptive_lab/profiles.json`) supporting `create`, `read`, `update`, `delete`, `list`, and read-only `inspect_window` zoom (`t_start`..`t_end`). | Refuses writes for `readonly` callers without touching disk (`PERMISSION_DENIED:` explains approval is required without coaching self-escalation); handles corrupt JSON (`CORRUPT_STORE:`) and non-numeric bounds (`INVALID_BOUNDS:`). |
| `render_adaptive_dashboard(profile_id)` (`@mcp.tool(app=True)`) | Loads a saved profile and returns a 3Blue1Brown dark-mode `PrefabApp`: Top KPI Row (RMSE, 2-Stage Token Footprint, Peak/Final Q status), Vanilla vs. Adaptive `LineChart`, Token Gate Strip `BarChart`, `q_scale` Proof Strip, 3-Tier Payload Mass Ratio (`Raw` → `JSON` → `Compact Codec`), and Overflow + Compact Packet preview. | Actionable `NOT_FOUND:` / `CORRUPT_STORE:` + `"Next step:"` hints; regime status badge reflects settled vs. active `final_q_scale`. |

---

## Install & Run

```bash
pip install -r adaptive_lab/requirements.txt
```

### 1. Run Deterministic Contract Tests (Zero LLM Calls)
```bash
pytest -v adaptive_lab/test_adaptive_contract.py
```

### 2. Launch Interactive Prefab UI Dev Host
```bash
fastmcp dev apps adaptive_lab/server.py
```
*(Starts the MCP server on port `8000` and opens the FastMCP Apps Dev UI on `http://127.0.0.1:8080` with the tool picker and live Prefab dashboard preview.)*

---

## Ready-to-Run Live Datasets (Zero API Keys)

All sources below work directly with `fetch_and_benchmark_stream(source_url=...)`:

1. **NOAA ERDDAP (RAMA Indian Ocean Buoy — Sea Surface Temp CSV):**
   - `https://upwell.pfeg.noaa.gov/erddap/tabledap/pmelTao5dayIso.csv?time,latitude,longitude,T_25&station=%220n80.5e%22&time>=2024-01-01T00:00:00Z`
   - Automatically skips ERDDAP's 2nd units row, parses ISO-8601 `time`, selects `T_25` (or any `value_col`), and drops `NaN` rows.
2. **NOAA NDBC Realtime2 Buoy (`41002.txt` — South Hatteras Wave Height):**
   - `https://www.ndbc.noaa.gov/data/realtime2/41002.txt`
   - Automatically skips `#` comment lines, picks `WVHT` (falling back to `WSPD`/`PRES`), filters `MM`/`99.0`/`999.0` sentinels, and reverses newest-first rows into ascending chronological order.
3. **USGS Earthquakes GeoJSON (Live Global M2.5+ Feed):**
   - `https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/2.5_day.geojson`
   - Extracts `(properties.time / 1000, properties.mag)` and sorts ascending by event time.
4. **Offline Built-In Presets (Zero Network Required):**
   - `preset:boss_fight_demo` — 250 pts: calm → 1-tick glitch → slow drift → step jump → high plateau (`36.5%` RMSE improvement vs. vanilla)
   - `preset:regime_shift_demo` — 180 pts: calm → step + ramp → drop + spike → calm (`37.9%` RMSE improvement)
   - `preset:event_storm` — 300 pts: 14 spaced regime shifts testing `max_events`, `overflow_bucket`, and `token_budget` (`40.5%` RMSE improvement)
   - `preset:heteroscedastic_storm` — 200 pts: calm → 10× noise storm → calm decay (`−135.5%`: adaptive is worse than vanilla here)

---

## Single End-to-End Demo Prompt (Chains All 3 Tools)

Copy-paste this single prompt into your MCP host (Antigravity / Claude / FastMCP Apps):

> Benchmark `preset:boss_fight_demo` with `fetch_and_benchmark_stream` (`base_q=0.05`, `r=1.0`, `max_events=8`), save the calibrated result as profile `"boss_demo_01"` using `manage_filter_profiles` (first show what happens when called as `readonly`, then after my approval save it), and render the comparison dashboard with `render_adaptive_dashboard("boss_demo_01")`.

### Intentional Failure + Recovery Demo Prompts
- **Permission Guard:** `manage_filter_profiles(action="create", profile_id="test_guard", payload={"base_q": 0.05}, caller_role="readonly")` → returns `PERMISSION_DENIED:` explaining that read-only callers are not authorized and explicit human approval via an authorized editor session is required.
- **Bad URL Fallback:** `fetch_and_benchmark_stream(source_url="https://example.invalid/telemetry.json")` → returns `FETCH_ERROR:` with `"Next step:"` directing the agent to verify the URL or fall back to built-in presets.
