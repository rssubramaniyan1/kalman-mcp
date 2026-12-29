# Kalman Adaptive Lab MCP

An MCP server for exploring time-series streams with an LLM agent, plus the agent that drives it and three Prefab UI views. It started as an experiment in compressing a stream into a small "surprise packet" for a model. The benchmark in this folder showed which parts of that idea hold up and which do not, and both are reported below.

- **Server:** `adaptive_lab/server.py` (FastMCP, 10 tools)
- **Agent:** `adaptive_lab/agent_lab.py` (reuses the LLM loop from the repo's `agent.py`, connects over MCP)
- **UI:** Prefab views that open in a browser tab with working buttons
- **Demo video:** https://youtu.be/7pW5C9XrxW0 (9 min 40 s; script and captions in [`video/`](video/))
- **Whitepaper:** [The AI got the maths right. It still answered the wrong question.](WHITEPAPER.md) What the benchmark found, written for a non-specialist reader.

## How it fits together

```mermaid
flowchart LR
    U["User"] --> A["agent_lab.py<br/>LLM loop + redacted JSONL log"]
    A -->|"MCP over Streamable HTTP"| S

    subgraph S["adaptive_lab/server.py (FastMCP, started as reader or writer)"]
        direction TB
        F["fetch_and_benchmark_stream<br/>internet CSV, JSON, NOAA, USGS"]
        P["manage_filter_profiles<br/>profiles.json, save by benchmark_id"]
        E["exact_aggregate<br/>9 server-side ops"]
        L[("Session call ledger")]
        V["verify_answer and pinned_summary"]
        E --> L
        L --> V
    end

    B["Browser tab (local app host)<br/>Dashboard, Investigation Board, Claims Ledger"]
    B -->|"CallTool: exact_aggregate, pinned_summary<br/>no model tokens"| S
    A -.->|"opens a tab when a render tool is called"| B
```

## The tools

| Kind | Tool | What it does |
|---|---|---|
| Internet | `fetch_and_benchmark_stream` | Fetches a public CSV, JSON, NOAA or USGS stream over HTTP (or a built-in preset), runs a plain and an adaptive Kalman filter over it, and returns a compact summary with a `benchmark_id` |
| Local file (CRUD) | `manage_filter_profiles` | Create, read, update, delete and list profiles in `adaptive_lab/profiles.json`. Saves by reference: pass a `benchmark_id` and the server attaches the data. Writes return a receipt under 600 bytes |
| Prefab UI | `render_adaptive_dashboard` | Dashboard for a saved profile: filter comparison, token footprint, the events kept for the model |
| Prefab UI | `render_investigation_board` | Pick a time range (or a detector flag), compute exact statistics from the UI with no model tokens, pin results, and send only the pinned facts to the model |
| Prefab UI | `render_claims_ledger` | Shows each number in an answer next to the tool calls it came from, with the exact arguments and a chart of each queried range |
| Prefab UI | `render_claims_demo` | Four fixed examples of the Claims Ledger (A to D) |
| Read-only | `exact_aggregate` | Exact min, max, mean, median, count, count above, crossings, argmax and argmin over a time range. Every call is recorded in a per-session ledger |
| Read-only | `verify_answer` | Recomputes each claimed number from the ledger calls it names. Reports `verified`, `mismatch` or `unknown_call` |
| Read-only | `pinned_summary` | Builds the text for pinned findings from the ledger only |
| Read-only | `list_streams` | Lists the available benchmark streams with row counts and time spans |

## One prompt that uses all three kinds

```bash
python adaptive_lab/agent_lab.py --role writer --hold-browser-seconds 120 \
  --prompt "Fetch the NAB traffic occupancy stream t4013 from https://raw.githubusercontent.com/numenta/NAB/master/data/realTraffic/occupancy_t4013.csv, benchmark the filter on it, save the result as a profile called traffic_t4013, and show it to me on the dashboard."
```

What the agent does, from the log of that run:

```text
[tool 1] fetch_and_benchmark_stream(source_url='https://raw.githubusercontent.com/numenta/NA...) -> ok (4,288 bytes)
[tool 2] manage_filter_profiles(action='create', profile_id='traffic_t4013', benchmark_id='bm_001') -> ok (260 bytes)
[tool 3] render_adaptive_dashboard(profile_id='traffic_t4013') -> UI-OPENED (20 bytes)
```

The dashboard opens in a browser tab. On this stream the agent reports that the adaptive filter did about 10% worse than the plain one, and the dashboard says the same.

## Safety

- **Permissions are set on the server, not by the model.** The server runs as `reader` (the default) or `writer`, chosen by `--role` or `ADAPTIVE_LAB_ROLE` when it starts. The write tool has no role or approval argument, so a model cannot grant itself access. A reader's create, update or delete is refused before anything touches disk:
  ```text
  [tool 1] manage_filter_profiles(action='delete', profile_id='traffic_t4013') -> REFUSED:PERMISSION_DENIED (245 bytes)
  ```
- **Errors say what to do next.** Examples:
  - Unknown stream: `UNKNOWN_STREAM`, with up to 10 closest valid names and `"call list_streams"`.
  - Missing argument: `MISSING_THRESHOLD: Op 'count_above' requires ... Next step: Provide a finite numeric value in 'threshold' and retry.`
  - Data not installed: `NAB_DATA_NOT_FOUND`, with the expected location and how to set `NAB_DIR`.
  - Unreachable URL: `FETCH_ERROR`, with a next step.
- **Contract tests run without an LLM.** 55 tests at the time of writing, including: a reader cannot write and cannot escalate through tool arguments; the file tool's full create, read, update, delete cycle; error messages carry a next step; the logger redacts keys; UI text never claims an answer is right. Output is saved in [`test_output.txt`](test_output.txt).

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r adaptive_lab/requirements.txt

# benchmark streams (only needed for exact_aggregate, the board and the ledger)
git clone --depth 1 https://github.com/numenta/NAB.git /path/to/NAB
export NAB_DIR=/path/to/NAB

# tests, no LLM needed
.venv/bin/pytest -v adaptive_lab/

# browse the UI views without an agent
source .venv/bin/activate
fastmcp dev apps adaptive_lab/server.py --mcp-port 8765

# run the agent (any OpenAI-compatible endpoint with tool calling)
export LLM_API_KEY=...        # never commit this
export LLM_BASE_URL=...
export LLM_MODEL=...
python adaptive_lab/agent_lab.py --role writer --prompt "..."
```

Keys are read from the environment only. `.env` and `adaptive_lab/profiles.json` are not tracked. The UI preview (`fastmcp dev apps`) and the agent's browser tab download a small bridge script from the internet the first time they open. The contract tests need no network. A view exported as a static HTML file opens offline, but its buttons that call server tools do not work there.

## Logs

Every agent run writes one JSONL file to [`logs/`](logs/): each LLM request and response with keys redacted, each tool call with its arguments and a result preview, token counts and the final answer. [`logs/README.md`](logs/README.md) lists the runs, including the first main run before save-by-reference (84,283 tokens) and the final one (27,042 tokens).

## What the benchmark found

239 questions over 31 real streams from the Numenta Anomaly Benchmark (NAB), two models (`deepseek-v4p1-flash` and `minimax-m3p1-flash`), graded strictly: a truncated or declined answer counts as wrong. The "surprise packet" in these runs was built with a windowed Gaussian detector, not the Kalman filter, because the Kalman detector had already lost on NAB (see below). Code and results are in [`benchmarks/`](benchmarks/).

| What the model is given | DeepSeek | MiniMax |
|---|---:|---:|
| Surprise packet only | 59.4% | 59.8% |
| Plain min/mean/max buckets only | 56.1% | 58.6% |
| Packet + a zoom tool | 77.8% | 79.5% |
| Buckets + a zoom tool | 77.0% | 80.3% |
| Buckets + `exact_aggregate` | 91.2% | 94.6% |
| Packet + `exact_aggregate` | 95.0% | 97.5% |
| Stream name, dates and row count only + `exact_aggregate` | 92.5% | 96.7% |

- **The exact query tool is what matters.** Adding it took accuracy from about 78–80% to 91–97% and cut tokens per correct answer from about 14,500–18,400 to about 5,600–6,300 with the packet (about 8,600–9,000 with buckets).
- **The surprise packet barely beat plain buckets.** Alone or with the zoom tool, the differences were within the confidence intervals on both models. With `exact_aggregate`, the packet scored 3 to 4 points higher than buckets (clear of zero on MiniMax, borderline on DeepSeek).
- **A summary barely matters once the tool exists.** Giving the model only the stream's name, dates and row count (no packet and no buckets) scored 92.5% and 96.7%, and was the cheapest setup per correct answer.
- **Finding anomalies is the detector's job.** A simple detector alone scored F1 42.5. Model setups ranged from 32.5 to 46.5 and none was significantly better.
- **Provenance check.** Replayed over 186 recorded answers to one question type, 132 traced to their tool calls and 1 of those was wrong; of 47 wrong answers, 46 did not trace. Most of those 47 (39) were simply unfinished, so the check's own contribution rests on a handful of cases. The replay matched each answer against differences of that question's recorded median calls; the structured `verify_answer(claims=...)` path, where the model names its source calls, has tests but has not been measured on live answers. Tracing shows where a number came from. It does not show the right question was asked: demo case D is a real answer that traces perfectly and is still wrong. A later check of the 132 traced answers found that 26 did not query the slices the question specified: 22 ran their medians over a different number of rows (9 of them off by one or two rows), and 4 had the right row count but shifted time boundaries. Of those 26, 15 matched the answer key exactly, 10 passed only within the grading tolerance and 1 failed, so even exact-match grading would have missed 15. These figures and the misread results below are reproduced by [`benchmarks/audit_answer_scope.py`](benchmarks/audit_answer_scope.py), written by an outside reviewer; it reads only the committed results and makes no model calls (`python adaptive_lab/benchmarks/audit_answer_scope.py adaptive_lab/benchmarks --details`). It matches answers to calls after the fact, so it shows which slices could have produced each number, not which calls the model relied on.
- **The model can misread a correct tool result.** DeepSeek answered yes in 12 of the 42 attempts where its count query returned zero; MiniMax did so in none of 51. All 12 were graded wrong.

## What was retired

- **The Kalman filter as an anomaly detector.** On the full 58-stream NAB benchmark it scored about 17, against 39.65 for a simple windowed Gaussian baseline and 70.10 for HTM, Numenta's own detector (NAB's results file lists a higher top score, 74.85 for ARTime).
- **"Adaptive beats plain filtering."** It does on some presets and loses on others, including the traffic stream in the demo.
- **Server-side argument validation as an accuracy feature.** It would have rejected 2 of 3,445 recorded calls. It stays as plain error handling.
- **Token-saving multiples as a headline.** The packet is much smaller than raw data, but that did not translate into better answers.

## Limits

Two mid-size models, one public benchmark, 31 streams, and questions that suit a query tool. The zoom tool was allowed 3 calls per question and the exact tool 6, so the two are not compared on an equal call budget. Numeric answers are graded within a tolerance that varies by question type (for median differences, 15% of the true value or 5% of the stream's interquartile range, whichever is larger), so a graded-correct answer is not always an exact one. The filter comparison in the dashboard uses the last 300 points of a stream by default and says so.

## Filter notes

The adaptive filter raises its process noise when the normalised innovation stays high. A two-tick guard stops the estimate chasing single-tick glitches; the classifier mode labels glitch, shift, storm and ramp. Improvement over the plain filter, by preset:

| Preset | Before the guard | With the guard |
|---|---:|---:|
| `regime_shift_demo` | 57.9% | 37.9% |
| `event_storm` | 84.6% | 40.5% |
| `boss_fight_demo` | 35.5% | 36.5% |
| `heteroscedastic_storm` | −154.7% | −135.5% |

Negative means the adaptive filter is worse than the plain one.

## Live sources that work with `fetch_and_benchmark_stream`

- Any two-column `timestamp,value` CSV, such as the NAB files on GitHub
- NOAA ERDDAP CSV, NOAA NDBC realtime `.txt`, USGS earthquake GeoJSON
- Built-in presets with no network: `preset:boss_fight_demo`, `preset:regime_shift_demo`, `preset:event_storm`, `preset:heteroscedastic_storm`