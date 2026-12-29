# Narration Script — Kalman Adaptive Lab MCP

> Target runtime: ~8.5–9.5 minutes (1,250–1,400 spoken words, 1920×1080 @ 30 fps).
> Voice: Kokoro TTS (`bm_george` primary / `am_michael` fallback).
> Style: Calm, plain, engineer to engineer. Pose the question before showing the answer.
> Format: Each scene separates **Visual**, **ON SCREEN** (exact figures, identifiers, labels), and **SPOKEN** (written for the ear, at most two numbers per sentence, no code identifiers/filenames/IPs/URLs).

---

## Scene 1 — Cold Open (~20s)

**Visual:** Title card over a subtle dark-mode trace fading into a three-part architecture line.

**ON SCREEN:**
- Title: `Kalman Adaptive Lab MCP`
- Subtitle: `What survived testing on real telemetry`

**SPOKEN:**
Raw sensor streams fill a language model's context fast. We started with a simple idea: put an adaptive Kalman filter in front of the model and pass along only surprising moments. Then we tested that idea on real data. Most of it did not survive. Here is what held up, and the tool server built around it.

---

## Scene 2 — One Prompt, Three Tools — Clip L1 (~90s)

**Visual:** Live recording `L1_main.mp4` — terminal running `agent_lab.py --role writer` with one user prompt, live tool trace lines, and the browser tab opening the Adaptive Dashboard.

**ON SCREEN:**
- Command: `agent_lab.py --role writer`
- Tools called: `fetch_and_benchmark_stream` → `manage_filter_profiles` → `render_adaptive_dashboard`
- Stream: `realTraffic/occupancy_t4013.csv` (`300 of 2,500 samples`)
- RMSE: `Adaptive 4.139` vs `Vanilla 3.756` (`10.2%` higher error)
- Save-by-reference (`benchmark_id`): receipt `46,997 B → 260 B`; total run `84,283 → 27,042 tokens`
- Host: loopback AppBridge on `127.0.0.1` + redacted JSONL run log

**SPOKEN:**
What does a clean agent loop look like when one prompt pulls web data, writes a local file, and opens an interactive view?

One prompt drives our agent across a ten-tool server: fetch a public traffic stream, benchmark the filter, save a profile, and open the dashboard.

First, the fetch tool downloads the stream, capping it at the last 300 of 2,500 samples and caching the series under a short reference ID. Look at the error card. Here, the adaptive filter has about 10 percent higher error than a plain static filter, and the caption says so plainly.

Second, the file tool saves the profile. On our first run, the model copied the benchmark data by hand, and the tool echoed the whole series back. That receipt was nearly 47,000 bytes, and the run spent over 84,000 tokens. Worse, the model dropped the token figures, leaving zeros on screen. Saving by reference fixed that. The model passes only the reference ID, and the server attaches the cached metrics and series. The receipt drops to 260 bytes, and the run drops to about 27,000 tokens.

Third, the dashboard tool opens a live browser tab through an authenticated local host, while redacted requests, responses, and token totals go to a run log.

---

## Scene 3 — Safe to Use — Clips L2 and L3 (~60s)

**Visual:** Live recordings `L2_refused.mp4` (reader-role delete refusal) followed by `L3_error.mp4` (unknown stream error listing suggestions).

**ON SCREEN:**
- Clip L2 (`--role reader`): `manage_filter_profiles(action="delete", profile_id="traffic_t4013")` → `REFUSED:PERMISSION_DENIED` (`ADAPTIVE_LAB_ROLE=reader`, no role argument in MCP schema)
- Clip L3 (`--role writer`): `exact_aggregate(op="median", stream="realTraffic/occupancy_t4099.csv")` → `ERROR:UNKNOWN_STREAM` + up to 10 closest valid names + `Next step: Call list_streams`

**SPOKEN:**
Two safety questions follow. How do you stop an agent from deleting local files without permission, and what happens when it names a stream that does not exist?

In the first clip, the server starts in reader mode, and the user asks to delete the saved profile. Earlier, our file tool exposed a role parameter, letting a model escalate itself in one call. We removed it from the schema. The role is set on the server at launch, and the model has no argument to change it. The trace prints a refusal, disk stays untouched, and the agent explains what a writer session needs.

Next, in writer mode, we ask for a missing stream. The exact query tool returns an unknown-stream error with up to ten closest valid names and points to the catalog. The agent follows the hint: it checks the stream catalog, offers the closest match clearly labelled as a substitute, and asks which stream was meant.

---

## Scene 4 — Tests — Clip L4 (~15s)

**Visual:** Live recording `L4_tests.mp4` — terminal running `pytest -v adaptive_lab/`, finishing with `55 passed`.

**ON SCREEN:**
- Command: `pytest -v adaptive_lab/`
- Result: `55 passed` (0 LLM calls, offline)

**SPOKEN:**
Can we check those paths without spending model calls? All 55 contract tests run offline in seconds with no language model involved. They cover filter math, server-side permissions, dropdown schemas, log redaction, and view structure.

---

## Scene 5 — What the Filter Does — ANIMATED (~60s)

**Visual:** Manim animation on dark `#0A0A0A` canvas: raw noisy curve transforming into a running estimate, innovation residual crossing the threshold to open a green gate, calm ticks fading out, and kept windows collapsing into a compact packet.

**ON SCREEN:**
- Raw stream → Running estimate + prediction variance
- Gate open: `NIS > threshold` (merged surprise windows + overflow bucket)
- Calm ticks: dropped locally (`0` LLM tokens) + header tracks `start`, `current`, `net_drift`

**SPOKEN:**
What is the filter doing between a noisy stream and a language model?

Readings arrive one tick at a time. Each step predicts the next value and scores how surprising the new reading is against expected noise.

When readings stay calm, the gate stays closed, and those points are dropped locally at zero tokens. A small header still tracks the starting estimate, current estimate, and net drift, so slow changes are not lost.

When a sudden jump hits, surprise crosses the threshold and opens the gate. Adjacent spikes merge into one window ranked by peak surprise, and extra windows fold into an overflow summary instead of vanishing. Dense formatting strips repeated keys, shrinking hundreds of rows into a handful of lines. It looks tidy. Does it help a model answer questions?

---

## Scene 6 — The Honest Experiment — ANIMATED (~150s)

**Visual:** Manim animated charts drawn directly from committed benchmark JSONs (constant colour per method): NAB detector bar chart, lookup accuracy dot-and-interval chart across conditions for DeepSeek and MiniMax, tokens-per-correct-answer comparison, and anomaly discovery F1 with 95% confidence intervals.

**ON SCREEN:**
- NAB (full 58 streams, Standard): `HTM 70.10` | `Windowed Gaussian 39.65` | `Kalman detector ~17` (`17.29` causal / `17.50` 2-tick)
- Lookup benchmark: `239` strict-graded questions, `31` real streams (`DeepSeek / MiniMax`)
  - Packet only: `59.4% / 59.8%` vs Buckets only: `56.1% / 58.6%` (95% CI crosses 0 — no measurable difference)
  - Packet + zoom (`inspect_window`): `77.8% / 79.5%` (`14,491 / 18,369` tok/correct) vs Buckets + zoom: `77.0% / 80.3%` (95% CI crosses 0)
  - Buckets + `exact_aggregate`: `91.2% / 94.6%` vs Packet + `exact_aggregate`: `95.0% / 97.5%` (`5,635 / 6,335` tok/correct; diff `+3.8 pp` borderline DeepSeek, `+2.9 pp` clear of 0 MiniMax)
  - No-summary control (name, dates, row count + `exact_aggregate`): `92.5% / 96.7%` (`4,809 / 5,782` tok/correct)
- Anomaly discovery F1 (31 streams): Detector alone `42.5` vs Model setups `32.5–46.5` (95% CIs cross 0)

**SPOKEN:**
To find out, we ran controlled benchmarks on public data.

First: is the Kalman filter a good anomaly detector? On the Numenta Anomaly Benchmark, HTM scores 70.10, and a simple windowed Gaussian baseline scores 39.65. Our Kalman detector scored about 17 on the full 58-stream benchmark. A rolling mean and standard deviation beat it cleanly, so we switched the packet's detector to windowed Gaussian and tested the packet itself.

Second: across 239 strict-graded questions on 31 real streams with DeepSeek and MiniMax, does the packet beat plain equal-width time buckets at the same token count?

No. Packet only scored about 59 percent on DeepSeek and 60 percent on MiniMax. Plain buckets scored about 56 percent and 59 percent. Their confidence intervals cross zero—no measurable difference.

What if we add a zoom tool to pull raw rows in a range? Both jumped together. Packet plus zoom reached about 78 percent on DeepSeek and 80 percent on MiniMax, matching buckets plus zoom with no measurable difference.

Now add an exact server-side query tool. With buckets, accuracy jumped to about 91 percent on DeepSeek and about 95 on MiniMax. With the packet, accuracy reached 95 percent and 97.5 percent. Packet plus exact query dropped cost to about 5,600 and 6,300 tokens per correct answer. With the exact tool, the packet scored 3 to 4 points above buckets—clear of zero on MiniMax, borderline on DeepSeek.

Then we ran the control. We removed every summary, leaving only the stream name, start and end dates, row count, and the exact query tool. That no-summary control still scored about 93 percent on DeepSeek and 97 percent on MiniMax. It spent roughly 4,800 and 5,800 tokens per correct answer. Almost all the lift came from the query tool.

Finally, what about finding anomalies without being told where to look? Across the 31 streams, we tested anomaly discovery. The windowed Gaussian detector alone reached an F1 score of 42.5 out of 100. Model setups ranged from about 33 to 47, and none beat the detector alone by a measurable margin.

---

## Scene 7 — Investigation Board — Clip L5 (~60s)

**Visual:** Live recording `L5_board.mp4` — Prefab Investigation Board: clicking the top detector flag, clicking `Compute exact` to pin `median 22.11`, triggering a missing-threshold error, and clicking `Explain pinned findings`.

**ON SCREEN:**
- Tool: `render_investigation_board` (read-only tools only: `exact_aggregate`, `pinned_summary`)
- Left rail: `Detector flags (not confirmed anomalies)` (`W1` selected)
- Pinned card: `median = 22.11` | `7 of 2,500 readings (0.3% of stream)` | `0 LLM tokens`
- Error demo: `count_above` with blank threshold → `MISSING_THRESHOLD` + `Next step` (not pinned)
- Button: `Explain pinned findings` → `pinned_summary` (ledger-only: call IDs, args, returned values)

**SPOKEN:**
Those numbers reshaped the interface. If a detector flags candidates and a tool computes exact values, why pay model tokens for routine inspection?

The Investigation Board puts detector windows in a left rail, labeled as detector flags rather than confirmed anomalies. Picking a flag fills the start and end times in the query bar. Clicking compute runs the exact query tool straight over the local bridge at zero model tokens. Here it pins a median of 22.11. That covers just 7 of 2,500 readings.

Running a threshold query with no threshold shows the error and its next step, and pins nothing. Clicking explain builds its text strictly from the server's call log—only call IDs, arguments, and returned values.

---

## Scene 8 — Claims Ledger — Clip L6 (~60s)

**Visual:** Live recording `L6_ledger.mp4` — Prefab Claims Ledger showing Case A (`verified`, 500 and 250 readings), then switching to Case D (`verified` yet wrong, highlighting 322/2,500 = 12.9% and 492/2,500 = 19.7%).

**ON SCREEN:**
- Tool: `render_claims_demo` (`case="A"` → `case="D"`) & `render_claims_ledger`
- Case A: `verified` (`500` & `250` readings → `-1.91`)
- Case D (MiniMax replay, `Q164`): medians `7.0` & `8.53` → claim `-1.53` (`verified`) | true answer `-1.91`
- Certificate share of stream: `322 of 2,500 (12.9%)` & `492 of 2,500 (19.7%)` vs intended `10%` (`250`) & `20%` (`500`)
- Fixed note: `"Verified means each number traces to a tool call. It does not mean the answer addresses the question."`
- On-screen caption during clip: `"Replay, one question type: 132 of 186 answers traced, 1 of those wrong; 46 of 47 wrong answers did not trace (39 unfinished)"`

**SPOKEN:**
When a model does write an answer, how much can a provenance check tell you?

The Claims Ledger recomputes every claim from its named calls in the session ledger. In Case A, median calls cover the intended 500-reading early window and 250-reading late window, and the difference traces cleanly.

Now look at Case D, replayed from MiniMax. Its median calls returned 7.0 and 8.53. The claim of negative 1.53 shows as verified, yet the true answer is negative 1.91. Case D traces to its calls and is still wrong.

Every view keeps a fixed note visible: verified means each number traces to a tool call, not that it addresses the question. What lets a person see why Case D failed is the share-of-stream figure on each certificate. The question meant the last 10 percent and the first 20 percent of the stream. The calls covered about 13 percent and just under 20.

---

## Scene 9 — What Was Retired, and the Limits (~40s)

**Visual:** Split summary card contrasting retired ideas (muted slate) against retained pieces (crisp cyan/white), with study scope limits listed plainly below.

**ON SCREEN:**
- Retired: Kalman anomaly detector | Packet as accuracy lift | Argument validation as major catcher (`2` of `3,445` calls)
- Scope limits: `2` mid-size models (`DeepSeek`, `MiniMax`) · `1` public benchmark (`NAB`) · `31` real streams · aggregate-friendly lookup questions

**SPOKEN:**
Three ideas were retired once we measured them. First, the Kalman filter as an anomaly detector. Second, expecting compression to raise accuracy: the packet is much smaller than raw data, but that did not translate into better answers. Third, server-side argument validation as a major catcher: across 3,445 recorded tool calls, it would have rejected only 2.

Keep the limits clear as well. Every finding here comes from two mid-size models on one public benchmark. It covers 31 streams and questions that suit a query tool.

---

## Scene 10 — Close (~20s)

**Visual:** Closing card: three-role split (`Detector finds · Tool computes · Model plans and explains`), all 10 MCP tools in two columns, and repo URL `https://github.com/rssubramaniyan1/kalman-mcp`.

**ON SCREEN:**
- `Detector finds · Tool computes · Model plans and explains`
- 10 MCP tools: `fetch_and_benchmark_stream`, `manage_filter_profiles`, `list_streams`, `exact_aggregate`, `verify_answer`, `pinned_summary`, `render_adaptive_dashboard`, `render_investigation_board`, `render_claims_ledger`, `render_claims_demo`
- Repo: `https://github.com/rssubramaniyan1/kalman-mcp`

**SPOKEN:**
The split that held up is plain: the detector finds, the tool computes, and the model plans and explains. All ten tools, the offline tests, the benchmark logs, and the interactive views are in the repository linked below.
