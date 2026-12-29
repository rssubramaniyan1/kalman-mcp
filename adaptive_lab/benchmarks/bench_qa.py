"""Templated 6-Condition QA Fidelity & Token-Efficiency Benchmark on ALL 38 NAB Holdout Streams.

Compares six conditions on templated questions locked strictly from raw NAB CSVs +
`labels/combined_windows.json` (zero manual stream picking, zero detector peeking):

  1. Raw CSV (full stream, reference; marks >context streams 'not_runnable', never truncates)
  2. Compact semantic packet only (Windowed Gaussian STREAM / DRIFT / WIN / OVERFLOW)
  3. Compact packet + `inspect_window` pull-on-demand tool
  4. Uniformly downsampled CSV (token-matched to Condition 2 via tiktoken)
  5. Bucketed aggregates: equal-width time buckets `t_start,min,mean,max` (token-matched to C2)
  6. Packet's STREAM + DRIFT lines + uniformly downsampled rows filling remaining budget (token-matched to C2)

Prerequisites
-------------
1. Local clone of numenta/NAB:
       git clone --depth 1 https://github.com/numenta/NAB.git /tmp/NAB
2. `tiktoken` and `httpx` installed in `.venv` (NEVER `chars / 4`).
3. For live LLM runs, export an API key (OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, or LLM_API_KEY).

Run
---
Dry-run (locks qa_answer_key.json, verifies exact token parity & grader self-test; no API key required):
    .venv/bin/python adaptive_lab/benchmarks/bench_qa.py --nab-dir /tmp/NAB --dry-run

Cheap live smoke test (first 10 questions, prints estimated input tokens and asks confirmation unless --yes):
    .venv/bin/python adaptive_lab/benchmarks/bench_qa.py --nab-dir /tmp/NAB --limit 10

Full live benchmark (Condition 1 x1 repeat, Conditions 2-6 x3 repeats, temperature=0):
    .venv/bin/python adaptive_lab/benchmarks/bench_qa.py --nab-dir /tmp/NAB --yes
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import tiktoken

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from adaptive_lab.benchmarks import bench_nab  # noqa: E402

DEFAULT_ANSWER_KEY_PATH = Path(__file__).resolve().parent / "qa_answer_key.json"
DEFAULT_RESULTS_PATH = Path(__file__).resolve().parent / "qa_results.json"

TS_FMT = "%Y-%m-%d %H:%M:%S"
TEMPLATE_ORDER: tuple[str, ...] = ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8")
THIN_TEMPLATES: tuple[str, ...] = ("T5", "T8")
UNINFORMATIVE_TEMPLATES: tuple[str, ...] = ("T4", "T7")
HEADLINE_TEMPLATES: tuple[str, ...] = tuple(
    t for t in TEMPLATE_ORDER if t not in THIN_TEMPLATES and t not in UNINFORMATIVE_TEMPLATES
)
T7_BANDS: tuple[str, ...] = ("0", "1-5", "6-20", "more than 20")
INSPECT_MAX_CALLS = 3
INSPECT_MAX_RETURNED_TOKENS = 4000
INSPECT_BUDGET_EXHAUSTED_MSG = "BUDGET EXHAUSTED, answer now"
EXACT_AGG_MAX_CALLS = 6
EXACT_AGG_BUDGET_EXHAUSTED_MSG = "BUDGET EXHAUSTED, answer now"
EXACT_AGG_OPS: tuple[str, ...] = (
    "min",
    "max",
    "mean",
    "median",
    "count",
    "count_above",
    "crossings_above",
    "argmax",
    "argmin",
)
FATAL_HTTP_STATUSES: tuple[int, ...] = (401, 403, 404)
TRUNCATION_WARN_PCT = 10.0

CONDITIONS: tuple[tuple[str, str], ...] = (
    ("raw_csv", "1. Raw CSV"),
    ("compact_packet", "2. Compact packet only"),
    ("packet_plus_inspect", "3. Compact packet + inspect_window"),
    ("downsampled_matched", "4. Uniformly downsampled CSV"),
    ("bucketed_aggregates", "5. Bucketed aggregates (min/mean/max)"),
    ("drift_plus_downsample", "6. STREAM+DRIFT + downsampled"),
    ("bucketed_plus_inspect", "7. Bucketed aggregates + inspect_window"),
    ("hybrid_post_hoc", "8. Hybrid: DRIFT+WIN+buckets (post-hoc design)"),
    ("bucketed_exact_aggregate", "9. Map + exact_aggregate — tool ceiling (not a compression baseline)"),
    ("packet_exact_aggregate", "10. Packet + exact_aggregate — tool ceiling (not a compression baseline)"),
    ("metadata_exact_aggregate", "11. Metadata only + exact_aggregate — no-map control"),
)
EXACT_AGG_CONDITION_KEYS: tuple[str, ...] = (
    "bucketed_exact_aggregate",
    "packet_exact_aggregate",
    "metadata_exact_aggregate",
)
TOOL_CONDITION_KEYS: tuple[str, ...] = (
    "packet_plus_inspect",
    "bucketed_plus_inspect",
) + EXACT_AGG_CONDITION_KEYS
DISCOVERY_DEFAULT_CONDITION_KEYS: tuple[str, ...] = (
    "compact_packet",
    "packet_plus_inspect",
    "bucketed_aggregates",
    "bucketed_plus_inspect",
    "bucketed_exact_aggregate",
    "packet_exact_aggregate",
)
CONDITION_NUM_TO_KEY: dict[str, str] = {
    str(idx): ck for idx, (ck, _) in enumerate(CONDITIONS, start=1)
}
CONDITION_KEY_TO_LABEL: dict[str, str] = dict(CONDITIONS)


def parse_conditions_arg(raw: str | None) -> list[tuple[str, str]]:
    """Parse --conditions LIST (e.g. '2,3,5,7') into ordered (key, label) pairs."""
    if raw is None or not raw.strip():
        return list(CONDITIONS)
    selected: list[tuple[str, str]] = []
    seen: set[str] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        low = tok.lower()
        num_tok = low[1:] if low.startswith("c") and low[1:].isdigit() else low
        if num_tok in CONDITION_NUM_TO_KEY:
            ck = CONDITION_NUM_TO_KEY[num_tok]
        elif low in CONDITION_KEY_TO_LABEL:
            ck = low
        else:
            valid_nums = ",".join(CONDITION_NUM_TO_KEY.keys())
            valid_keys = ", ".join(CONDITION_KEY_TO_LABEL.keys())
            raise ValueError(
                f"Unknown condition '{tok}' in --conditions. "
                f"Use numbers ({valid_nums}) or keys ({valid_keys})."
            )
        if ck not in seen:
            seen.add(ck)
            selected.append((ck, CONDITION_KEY_TO_LABEL[ck]))
    if not selected:
        raise ValueError("--conditions produced an empty list; provide e.g. --conditions 2,3,5,7.")
    return selected

# Conservative known context limits (prompt + completion) so Condition 1 never silently truncates
MODEL_CONTEXT_LIMITS: tuple[tuple[str, int], ...] = (
    ("gemini-2.5", 1_000_000),
    ("gemini-2.0", 1_000_000),
    ("gemini-1.5", 1_000_000),
    ("gpt-4.1", 1_000_000),
    ("claude-", 200_000),
    ("o3", 200_000),
    ("o4", 200_000),
    ("o1", 200_000),
    ("gpt-4o", 128_000),
    ("gpt-4-turbo", 128_000),
)
DEFAULT_CONTEXT_LIMIT = 128_000


# ---------------------------------------------------------------------------
# 1. Exact Tokenizer Utilities (NEVER chars / 4)
# ---------------------------------------------------------------------------


def get_tokenizer(model: str | None = None) -> tiktoken.Encoding:
    """Return the exact tiktoken BPE encoding for `model` (falling back to o200k_base)."""
    if model:
        try:
            return tiktoken.encoding_for_model(model)
        except KeyError:
            pass
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str, enc: tiktoken.Encoding) -> int:
    return len(enc.encode(text, disallowed_special=()))


def infer_context_limit(model: str, override: int | None = None) -> int:
    if override is not None and override > 0:
        return int(override)
    m = (model or "").strip().lower()
    for prefix, limit in MODEL_CONTEXT_LIMITS:
        if prefix in m:
            return limit
    return DEFAULT_CONTEXT_LIMIT


def default_results_path_for_model(
    model: str,
    prompt_variant: str = "strict_decline",
    *,
    task: str = "lookup",
) -> Path:
    """Derive `qa_results_<model>.json` (lookup) or `qa_discovery_<model>.json` (discovery)."""
    base = (model or "unknown").strip().split("/")[-1]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("_") or "unknown"
    if task == "discovery":
        return Path(__file__).resolve().parent / f"qa_discovery_{slug}.json"
    if prompt_variant and prompt_variant != "strict_decline":
        return Path(__file__).resolve().parent / f"qa_results_{slug}_{prompt_variant}.json"
    return Path(__file__).resolve().parent / f"qa_results_{slug}.json"


def _fmt_val(v: float) -> str:
    if abs(v) >= 1e5 or (abs(v) > 0 and abs(v) < 1e-3):
        return f"{v:.4g}"
    return f"{v:.4f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------
# 2. Exact NAB Windowed Gaussian Detector (zero pandas dependency)
# ---------------------------------------------------------------------------


def run_windowed_gaussian(
    values: np.ndarray,
    *,
    window_size: int = 6400,
    step_size: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact replica of NAB's WindowedGaussianDetector returning (scores, z_signed, means, stds)."""
    window_data: list[float] = []
    step_buf: list[float] = []
    mean = 0.0
    std = 1.0
    n = len(values)
    scores = np.zeros(n, dtype=np.float64)
    z_signed = np.zeros(n, dtype=np.float64)
    means = np.zeros(n, dtype=np.float64)
    stds = np.ones(n, dtype=np.float64)

    for i, raw_v in enumerate(values):
        vf = float(raw_v)
        if window_data:
            z = (vf - mean) / std
            tail_p = 0.5 * math.erfc(abs(z) / math.sqrt(2.0))
            scores[i] = 1.0 - tail_p
            z_signed[i] = z
            means[i] = mean
            stds[i] = std
        else:
            scores[i] = 0.0
            z_signed[i] = 0.0
            means[i] = vf
            stds[i] = 1.0

        if len(window_data) < window_size:
            window_data.append(vf)
            mean = float(np.mean(window_data))
            std = float(np.std(window_data)) or 1e-6
        else:
            step_buf.append(vf)
            if len(step_buf) == step_size:
                window_data = window_data[step_size:] + step_buf
                step_buf = []
                mean = float(np.mean(window_data))
                std = float(np.std(window_data)) or 1e-6

    return scores, z_signed, means, stds


# ---------------------------------------------------------------------------
# 3. Templated Ground-Truth Answer Key Over ALL 38 Holdout Streams
# ---------------------------------------------------------------------------


def _count_upward_crossings(vals: np.ndarray, threshold: float) -> int:
    """Count separate times value crosses strictly above `threshold` after previously being strictly below it."""
    was_below = False
    crossings = 0
    for raw_v in vals:
        v = float(raw_v)
        if v < threshold:
            was_below = True
        elif v > threshold and was_below:
            crossings += 1
            was_below = False
    return crossings


def _crossing_band(count: int) -> str:
    if count <= 0:
        return "0"
    if count <= 5:
        return "1-5"
    if count <= 20:
        return "6-20"
    return "more than 20"


def _load_real_holdout_streams(nab_dir: Path) -> list[bench_nab.NABStream]:
    """Return all sorted NAB holdout streams whose folder starts with 'real' (drops artificial streams)."""
    streams, _, _, _ = bench_nab.load_nab_corpus(nab_dir)
    _, holdout = bench_nab.split_train_holdout(streams)
    return sorted(
        [s for s in holdout if s.rel_path.split("/")[0].startswith("real")],
        key=lambda s: s.rel_path,
    )


def stratified_sample_questions(
    questions: list[dict[str, Any]],
    limit: int,
    *,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Draw a deterministic stratified sample of size `limit` (seed 0) balanced across templates and streams."""
    if limit <= 0 or limit >= len(questions):
        return list(questions)

    rng = random.Random(seed)
    by_tpl: dict[str, list[dict[str, Any]]] = {}
    for t in TEMPLATE_ORDER:
        t_qs = [q for q in questions if q["template"] == t]
        if not t_qs:
            continue
        # Interleave round-robin across streams inside each template (seeded) for maximum stream diversity
        by_stream: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for q in t_qs:
            by_stream[",".join(q["streams"])].append(q)
        stream_keys = sorted(by_stream.keys())
        rng.shuffle(stream_keys)
        for sk in stream_keys:
            rng.shuffle(by_stream[sk])
        interleaved: list[dict[str, Any]] = []
        while any(by_stream[sk] for sk in stream_keys):
            for sk in stream_keys:
                if by_stream[sk]:
                    interleaved.append(by_stream[sk].pop(0))
        by_tpl[t] = interleaved

    active_tpls = [t for t in TEMPLATE_ORDER if t in by_tpl]
    total_avail = sum(len(by_tpl[t]) for t in active_tpls)

    # Allocate quotas proportionally across templates, guaranteeing >=1 per template when limit >= len(active_tpls)
    quotas: dict[str, int] = {t: 0 for t in active_tpls}
    if limit >= len(active_tpls):
        for t in active_tpls:
            quotas[t] = 1
        rem = limit - len(active_tpls)
    else:
        rem = limit

    if rem > 0:
        cap_left = {t: len(by_tpl[t]) - quotas[t] for t in active_tpls}
        avail_left = sum(cap_left.values())
        if avail_left > 0:
            raw_shares = {t: rem * (cap_left[t] / avail_left) for t in active_tpls}
            for t in active_tpls:
                add = min(cap_left[t], int(math.floor(raw_shares[t])))
                quotas[t] += add
                rem -= add
            # Largest-remainder tie-break (deterministic by template order)
            remainders = sorted(
                active_tpls,
                key=lambda t: (raw_shares[t] - math.floor(raw_shares[t]), -TEMPLATE_ORDER.index(t)),
                reverse=True,
            )
            while rem > 0:
                progressed = False
                for t in remainders:
                    if rem <= 0:
                        break
                    if quotas[t] < len(by_tpl[t]):
                        quotas[t] += 1
                        rem -= 1
                        progressed = True
                if not progressed:
                    break

    chosen: list[dict[str, Any]] = []
    for t in active_tpls:
        chosen.extend(by_tpl[t][: quotas[t]])
    chosen.sort(key=lambda q: q["id"])
    return chosen


def build_locked_answer_key(
    nab_dir: Path,
    out_path: Path = DEFAULT_ANSWER_KEY_PATH,
    *,
    cap_per_stream_template: int = 4,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Generate templated questions T1-T8 across ALL real NAB holdout streams strictly from raw CSV + NAB windows.

    Drops artificial streams (keeps only folders starting with 'real').
    Does not inspect detector output or packet contents. Logs every skipped template application.
    """
    holdout = _load_real_holdout_streams(nab_dir)

    rng = random.Random(seed)
    questions: list[dict[str, Any]] = []
    skips: list[dict[str, str]] = []
    q_counter = 0

    def _add_capped(template: str, stream_key: str, candidates: list[dict[str, Any]]) -> None:
        nonlocal q_counter
        if len(candidates) > cap_per_stream_template:
            picked_idxs = sorted(rng.sample(range(len(candidates)), cap_per_stream_template))
            chosen = [candidates[i] for i in picked_idxs]
        else:
            chosen = candidates
        for item in chosen:
            q_counter += 1
            item["id"] = f"Q{q_counter:03d}"
            item["template"] = template
            questions.append(item)

    def _log_skip(template: str, stream_key: str, reason: str) -> None:
        skips.append({"template": template, "stream": stream_key, "reason": reason})

    # --- Per-stream templates T1..T7 across ALL real holdout streams ---
    for st in holdout:
        rel = st.rel_path
        ts = st.timestamps
        vals = st.values
        n = len(vals)
        v_min = float(np.min(vals))
        v_max = float(np.max(vals))
        is_constant = v_min == v_max

        # T1: Extreme timing — skip highest/lowest individually if extreme occurs on >1 distinct calendar date
        t1_cands: list[dict[str, Any]] = []
        max_dates = sorted({ts[i].strftime("%Y-%m-%d") for i in range(n) if float(vals[i]) == v_max})
        if len(max_dates) > 1:
            _log_skip("T1", f"{rel}#max", f"max_value_occurs_on_multiple_dates ({len(max_dates)} dates)")
        else:
            hi_idx = int(np.argmax(vals))
            t1_cands.append(
                {
                    "streams": [rel],
                    "answer_type": "exact_date",
                    "question": (
                        f"In telemetry stream '{rel}', on what date (YYYY-MM-DD) does the single "
                        f"highest value occur? Return JSON {{\"answer\": \"YYYY-MM-DD\"}}."
                    ),
                    "ground_truth": max_dates[0],
                    "meta": {"extremum": "max", "value": v_max, "timestamp": ts[hi_idx].strftime(TS_FMT)},
                }
            )

        min_dates = sorted({ts[i].strftime("%Y-%m-%d") for i in range(n) if float(vals[i]) == v_min})
        if len(min_dates) > 1:
            _log_skip("T1", f"{rel}#min", f"min_value_occurs_on_multiple_dates ({len(min_dates)} dates)")
        else:
            lo_idx = int(np.argmin(vals))
            t1_cands.append(
                {
                    "streams": [rel],
                    "answer_type": "exact_date",
                    "question": (
                        f"In telemetry stream '{rel}', on what date (YYYY-MM-DD) does the single "
                        f"lowest value occur? Return JSON {{\"answer\": \"YYYY-MM-DD\"}}."
                    ),
                    "ground_truth": min_dates[0],
                    "meta": {"extremum": "min", "value": v_min, "timestamp": ts[lo_idx].strftime(TS_FMT)},
                }
            )
        if t1_cands:
            _add_capped("T1", rel, t1_cands)

        # T2: Labelled event extremum (for each NAB labelled window, max or min, ±5%)
        if not st.windows:
            _log_skip("T2", rel, "no_labelled_windows")
        else:
            stream_med = float(np.median(vals))
            t2_cands: list[dict[str, Any]] = []
            for wi, (w0, w1) in enumerate(st.windows):
                idxs = [i for i, dt in enumerate(ts) if w0 <= dt <= w1]
                if not idxs:
                    _log_skip("T2", f"{rel}#win{wi}", "empty_labelled_window")
                    continue
                wv = vals[idxs]
                w_max = float(np.max(wv))
                w_min = float(np.min(wv))
                if abs(w_max - stream_med) >= abs(w_min - stream_med):
                    kind, gt_val = "maximum", w_max
                else:
                    kind, gt_val = "minimum", w_min
                t0_s, t1_s = w0.strftime(TS_FMT), w1.strftime(TS_FMT)
                t2_cands.append(
                    {
                        "streams": [rel],
                        "answer_type": "number",
                        "rel_tol": 0.05,
                        "question": (
                            f"In telemetry stream '{rel}', what is the {kind} value recorded between "
                            f"{t0_s} and {t1_s} (inclusive)? Return JSON {{\"answer\": <number>}}."
                        ),
                        "ground_truth": round(gt_val, 6),
                        "meta": {"window_index": wi, "kind": kind, "t0": t0_s, "t1": t1_s},
                    }
                )
            if t2_cands:
                _add_capped("T2", rel, t2_cands)

        # T3: End state — median(last 10%) vs median(first 20%), ±10% band (distinct from packet end_status)
        n_first = max(1, int(math.floor(0.20 * n)))
        n_last = max(1, int(math.floor(0.10 * n)))
        m_first = float(np.median(vals[:n_first]))
        m_last = float(np.median(vals[-n_last:]))
        if m_first == 0.0:
            _log_skip("T3", rel, "first_20pct_median_is_zero")
        else:
            band = 0.10 * abs(m_first)
            if m_last > m_first + band:
                end_lbl = "higher"
            elif m_last < m_first - band:
                end_lbl = "lower"
            else:
                end_lbl = "within_10pct"
            _add_capped(
                "T3",
                rel,
                [
                    {
                        "streams": [rel],
                        "answer_type": "end_state_t3",
                        "question": (
                            f"In telemetry stream '{rel}', compare the median of the last 10% of readings "
                            f"(last {n_last} rows) to the median of the first 20% of readings (first {n_first} rows). "
                            f"Is the last-10% median 'higher' (>+10% above the first-20% median), 'lower' (<-10% below), "
                            f"or 'within_10pct' (within ±10% of the first-20% median)? "
                            f"Return JSON {{\"answer\": \"higher\"|\"lower\"|\"within_10pct\"}}."
                        ),
                        "ground_truth": end_lbl,
                        "meta": {"median_first_20pct": round(m_first, 6), "median_last_10pct": round(m_last, 6)},
                    }
                ],
            )

        # T4: Net change — signed median(last 10%) - median(first 20%), tol = max(15% of |truth|, 5% of stream IQR)
        q75, q25 = np.percentile(vals, [75.0, 25.0])
        iqr = float(q75 - q25)
        net_diff = m_last - m_first
        _add_capped(
            "T4",
            rel,
            [
                {
                    "streams": [rel],
                    "answer_type": "number",
                    "rel_tol": 0.15,
                    "iqr_tol_frac": 0.05,
                    "iqr": round(iqr, 6),
                    "signed": True,
                    "question": (
                        f"In telemetry stream '{rel}', by how much does the median of the last 10% of readings "
                        f"(last {n_last} rows) differ from the median of the first 20% of readings (first {n_first} rows), "
                        f"computed as `median(last 10%) - median(first 20%)` (signed number)? "
                        f"Return JSON {{\"answer\": <number>}}."
                    ),
                    "ground_truth": round(net_diff, 6),
                    "meta": {
                        "median_first_20pct": round(m_first, 6),
                        "median_last_10pct": round(m_last, 6),
                        "iqr": round(iqr, 6),
                    },
                }
            ],
        )

        # T5: Ordinary period — 3rd full ISO calendar week, skip if overlaps any labelled window, ±10%
        weeks: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, dt in enumerate(ts):
            iso = dt.isocalendar()
            weeks[(int(iso[0]), int(iso[1]))].append(idx)
        full_weeks: list[tuple[tuple[int, int], list[int]]] = []
        for wk in sorted(weeks.keys()):
            w_idxs = weeks[wk]
            if (ts[w_idxs[-1]] - ts[w_idxs[0]]).total_seconds() >= 6 * 86400:
                full_weeks.append((wk, w_idxs))
        if len(full_weeks) < 3:
            _log_skip("T5", rel, f"fewer_than_3_full_calendar_weeks (found {len(full_weeks)})")
        else:
            wk_id, wk_idxs = full_weeks[2]
            ws, we = ts[wk_idxs[0]], ts[wk_idxs[-1]]
            overlaps = any(not (we < w0 or ws > w1) for w0, w1 in st.windows)
            if overlaps:
                _log_skip("T5", rel, f"third_full_week_{wk_id[0]}-W{wk_id[1]:02d}_overlaps_labelled_window")
            else:
                wk_mean = float(np.mean(vals[wk_idxs]))
                ws_s, we_s = ws.strftime(TS_FMT), we.strftime(TS_FMT)
                _add_capped(
                    "T5",
                    rel,
                    [
                        {
                            "streams": [rel],
                            "answer_type": "number",
                            "rel_tol": 0.10,
                            "question": (
                                f"In telemetry stream '{rel}', what is the arithmetic mean of all readings during "
                                f"the 3rd full calendar week ({ws_s} through {we_s}, inclusive)? "
                                f"Return JSON {{\"answer\": <number>}}."
                            ),
                            "ground_truth": round(wk_mean, 6),
                            "meta": {"iso_week": f"{wk_id[0]}-W{wk_id[1]:02d}", "t0": ws_s, "t1": we_s, "rows": len(wk_idxs)},
                        }
                    ],
                )

        # T6: Absence — longest gap between labelled windows, middle third; skip if p99.9 == stream max
        x_999 = float(np.percentile(vals, 99.9))
        if x_999 >= v_max:
            _log_skip("T6", rel, "p99_9_equals_stream_max")
        elif len(st.windows) < 2:
            _log_skip("T6", rel, f"fewer_than_2_labelled_windows (found {len(st.windows)})")
        else:
            sorted_wins = sorted(st.windows, key=lambda w: w[0])
            best_gap_idxs: list[int] = []
            for wi in range(len(sorted_wins) - 1):
                g0, g1 = sorted_wins[wi][1], sorted_wins[wi + 1][0]
                g_idxs = [k for k, dt in enumerate(ts) if g0 < dt < g1]
                if len(g_idxs) > len(best_gap_idxs):
                    best_gap_idxs = g_idxs
            if len(best_gap_idxs) < 9:
                _log_skip("T6", rel, f"longest_inter_window_gap_too_short ({len(best_gap_idxs)} rows)")
            else:
                m0 = len(best_gap_idxs) // 3
                m1 = (2 * len(best_gap_idxs)) // 3
                mid_idxs = best_gap_idxs[m0:m1]
                p0_s, p1_s = ts[mid_idxs[0]].strftime(TS_FMT), ts[mid_idxs[-1]].strftime(TS_FMT)
                x_fmt = _fmt_val(x_999)
                exceeds = bool(np.any(vals[mid_idxs] > x_999))
                _add_capped(
                    "T6",
                    rel,
                    [
                        {
                            "streams": [rel],
                            "answer_type": "yes_no",
                            "question": (
                                f"In telemetry stream '{rel}', does any reading between {p0_s} and {p1_s} (inclusive) "
                                f"strictly exceed {x_fmt}? Return JSON {{\"answer\": \"yes\"}} or {{\"answer\": \"no\"}}."
                            ),
                            "ground_truth": "yes" if exceeds else "no",
                            "meta": {
                                "p99_9": round(x_999, 6),
                                "period_max": round(float(np.max(vals[mid_idxs])), 6),
                                "t0": p0_s,
                                "t1": p1_s,
                            },
                        }
                    ],
                )

        # T7: Banded crossing count — upward crossings strictly above 99th pct; skip if p99 == stream max
        x_99 = float(np.percentile(vals, 99.0))
        if is_constant:
            _log_skip("T7", rel, "constant_stream_min_equals_max")
        elif x_99 >= v_max:
            _log_skip("T7", rel, "p99_equals_stream_max")
        else:
            x_99_fmt = _fmt_val(x_99)
            crossings = _count_upward_crossings(vals, x_99)
            band_gt = _crossing_band(crossings)
            _add_capped(
                "T7",
                rel,
                [
                    {
                        "streams": [rel],
                        "answer_type": "crossing_band",
                        "question": (
                            f"In telemetry stream '{rel}', how many separate times does the value cross strictly "
                            f"above {x_99_fmt} after previously being strictly below {x_99_fmt} (remaining above for "
                            f"consecutive readings counts as one crossing)? Classify the count into one of these "
                            f"exact bands: '0', '1-5', '6-20', or 'more than 20'. "
                            f"Return JSON {{\"answer\": \"0\"|\"1-5\"|\"6-20\"|\"more than 20\"}}."
                        ),
                        "ground_truth": band_gt,
                        "meta": {"p99": round(x_99, 6), "raw_crossings": crossings},
                    }
                ],
            )

    # --- T8: Cross-stream groups of 4 consecutive sorted streams per real NAB folder ---
    by_folder: dict[str, list[bench_nab.NABStream]] = defaultdict(list)
    for st in holdout:
        by_folder[st.rel_path.split("/")[0]].append(st)

    for folder in sorted(by_folder.keys()):
        flist = sorted(by_folder[folder], key=lambda s: s.rel_path)
        full_groups = len(flist) // 4
        if full_groups == 0:
            _log_skip("T8", folder, f"fewer_than_4_holdout_streams_in_folder ({len(flist)})")
            continue
        rem = len(flist) % 4
        if rem > 0:
            _log_skip("T8", f"{folder}[tail={rem}]", f"incomplete_trailing_group_of_{rem}")
        for g_idx in range(full_groups):
            grp = flist[g_idx * 4 : (g_idx + 1) * 4]
            names = [s.rel_path for s in grp]
            meds = [float(np.median(s.values)) for s in grp]
            if any(m <= 0.0 for m in meds):
                _log_skip("T8", f"{folder}#grp{g_idx}", "non_positive_median_in_4stream_group")
                continue
            ratios = {s.rel_path: float(np.max(s.values)) / float(np.median(s.values)) for s in grp}
            winner = max(names, key=lambda nm: ratios[nm])
            names_list = ", ".join(f"'{nm}'" for nm in names)
            _add_capped(
                "T8",
                f"{folder}#grp{g_idx}",
                [
                    {
                        "streams": names,
                        "answer_type": "stream_choice",
                        "question": (
                            f"Given the 4 telemetry streams ({names_list}), which single stream has the largest "
                            f"ratio of maximum value to median value (`max(value) / median(value)`)? "
                            f"Return JSON {{\"answer\": \"<exact_stream_path>\"}}."
                        ),
                        "ground_truth": winner,
                        "meta": {"folder": folder, "ratios": {k: round(v, 4) for k, v in ratios.items()}},
                    }
                ],
            )

    counts_by_template = {t: sum(1 for q in questions if q["template"] == t) for t in TEMPLATE_ORDER}
    payload = {
        "schema_version": 3,
        "generated_from": "ALL real NAB holdout streams (folders starting with 'real'; raw CSVs + labels/combined_windows.json; zero detector peeking)",
        "holdout_stream_count": len(holdout),
        "cap_per_stream_template": cap_per_stream_template,
        "seed": seed,
        "question_count": len(questions),
        "counts_by_template": counts_by_template,
        "skip_count": len(skips),
        "skips": skips,
        "questions": questions,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return questions, skips


# ---------------------------------------------------------------------------
# 4. Six Context Conditions (Conditions 2, 4, 5, 6 Token-Matched via tiktoken)
# ---------------------------------------------------------------------------


@dataclass
class StreamBundle:
    stream: bench_nab.NABStream
    raw_csv: str
    raw_tokens: int
    compact_packet: str
    packet_tokens: int
    windows_by_id: dict[str, dict[str, Any]]
    downsampled_csv: str
    downsampled_tokens: int
    downsampled_rows: int
    bucketed_csv: str
    bucketed_tokens: int
    bucketed_count: int
    drift_plus_ds: str
    drift_plus_ds_tokens: int
    drift_plus_ds_rows: int
    hybrid_text: str
    hybrid_tokens: int
    hybrid_win_rows: int
    hybrid_buckets: int


def build_windowed_gaussian_packet(
    stream: bench_nab.NABStream,
    *,
    z_threshold: float = 3.0,
    merge_gap: int = 6,
    max_events: int = 8,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """UNCHANGED Windowed Gaussian compact semantic packet builder (STREAM / DRIFT / WIN / OVERFLOW)."""
    vals = stream.values
    ts = stream.timestamps
    n = len(vals)
    prob = bench_nab._probation_len(n)

    scores, z_signed, means, _ = run_windowed_gaussian(vals)

    base_mean = float(np.mean(vals[:prob]))
    base_std = max(float(np.std(vals[:prob])), 1e-9)
    end_mean = float(np.mean(vals[-max(20, n // 20) :]))
    z_end = (end_mean - base_mean) / base_std
    end_status = "elevated" if z_end > 0.5 else ("depressed" if z_end < -0.5 else "near_baseline")

    hits = [i for i in range(prob, n) if abs(float(z_signed[i])) >= z_threshold]
    groups: list[list[int]] = []
    for idx in hits:
        if groups and idx - groups[-1][-1] <= merge_gap:
            groups[-1].append(idx)
        else:
            groups.append([idx])

    raw_wins: list[dict[str, Any]] = []
    for grp in groups:
        pk = max(grp, key=lambda idx: abs(float(z_signed[idx])))
        raw_wins.append(
            {
                "i_start": grp[0],
                "i_end": grp[-1],
                "i_peak": pk,
                "t0": ts[grp[0]].strftime(TS_FMT),
                "t1": ts[grp[-1]].strftime(TS_FMT),
                "tp": ts[pk].strftime(TS_FMT),
                "peak_val": float(vals[pk]),
                "exp_val": float(means[pk]),
                "z_peak": float(z_signed[pk]),
                "abs_z": abs(float(z_signed[pk])),
                "score": float(scores[pk]),
                "dir": "up" if float(z_signed[pk]) >= 0 else "down",
                "dur": len(grp),
            }
        )

    ranked = sorted(raw_wins, key=lambda w: w["abs_z"], reverse=True)
    kept = ranked[:max_events]
    overflow = ranked[max_events:]

    windows_by_id: dict[str, dict[str, Any]] = {}
    lines = [
        f"STREAM {stream.rel_path} n={n} start={ts[0].strftime(TS_FMT)} end={ts[-1].strftime(TS_FMT)}",
        (
            f"DRIFT start_val={_fmt_val(float(vals[0]))} end_val={_fmt_val(float(vals[-1]))} "
            f"base_mean={_fmt_val(base_mean)} base_std={_fmt_val(base_std)} "
            f"end_mean={_fmt_val(end_mean)} net_mean_shift={_fmt_val(end_mean - base_mean)} "
            f"z_end={z_end:+.2f} end_status={end_status} | KEPT={len(kept)}/{len(ranked)}"
        ),
        "WIN id,t0,t1,tp,peak_val,exp_val,z_peak,dir,dur",
    ]
    for w_num, w in enumerate(kept, start=1):
        wid = f"W{w_num}"
        windows_by_id[wid] = w
        lines.append(
            f"{wid},{w['t0']},{w['t1']},{w['tp']},"
            f"{_fmt_val(w['peak_val'])},{_fmt_val(w['exp_val'])},"
            f"{w['z_peak']:+.2f},{w['dir']},{w['dur']}"
        )

    if overflow:
        ov_t0 = min(w["t0"] for w in overflow)
        ov_t1 = max(w["t1"] for w in overflow)
        ov_max_z = max(w["abs_z"] for w in overflow)
        lines.append(
            f"OVERFLOW count={len(overflow)} t0={ov_t0} t1={ov_t1} max_abs_z={ov_max_z:.2f}"
        )

    return "\n".join(lines), windows_by_id


def _binary_search_token_match(
    render_fn: Any,
    lo_bound: int,
    hi_bound: int,
    target_tokens: int,
    enc: tiktoken.Encoding,
) -> tuple[str, int, int]:
    """Binary-search integer parameter k in [lo_bound, hi_bound] to minimize |tokens(render_fn(k)) - target_tokens|."""
    lo, hi = lo_bound, hi_bound
    best_k = lo
    best_txt = render_fn(lo)
    best_tok = count_tokens(best_txt, enc)

    while lo <= hi:
        mid = (lo + hi) // 2
        txt = render_fn(mid)
        tok = count_tokens(txt, enc)
        if abs(tok - target_tokens) < abs(best_tok - target_tokens):
            best_txt, best_tok, best_k = txt, tok, mid
        if tok < target_tokens:
            lo = mid + 1
        elif tok > target_tokens:
            hi = mid - 1
        else:
            break

    for cand in range(max(lo_bound, best_k - 2), min(hi_bound, best_k + 3)):
        txt = render_fn(cand)
        tok = count_tokens(txt, enc)
        if abs(tok - target_tokens) < abs(best_tok - target_tokens):
            best_txt, best_tok, best_k = txt, tok, cand

    return best_txt, best_tok, best_k


def build_token_matched_downsampled_table(
    stream: bench_nab.NABStream,
    target_tokens: int,
    enc: tiktoken.Encoding,
) -> tuple[str, int, int]:
    """Condition 4: uniformly strided raw rows matching Condition 2's exact token count."""
    ts = stream.timestamps
    vals = stream.values
    n = len(vals)

    def render(m: int) -> str:
        m = max(2, min(n, m))
        idxs = sorted({int(round(i * (n - 1) / (m - 1))) for i in range(m)})
        rows = ["timestamp,value"] + [
            f"{ts[idx].strftime(TS_FMT)},{_fmt_val(float(vals[idx]))}" for idx in idxs
        ]
        return "\n".join(rows)

    return _binary_search_token_match(render, 2, n, target_tokens, enc)


def build_token_matched_bucketed_aggregates(
    stream: bench_nab.NABStream,
    target_tokens: int,
    enc: tiktoken.Encoding,
) -> tuple[str, int, int]:
    """Condition 5: equal-width time buckets, one row each of `t_start,min,mean,max`, token-matched via binary search."""
    ts = stream.timestamps
    vals = stream.values
    n = len(vals)
    t_epochs = np.array([dt.timestamp() for dt in ts], dtype=np.float64)
    t0 = float(t_epochs[0])
    t1 = float(t_epochs[-1])
    span = max(t1 - t0, 1.0)

    def render(k_buckets: int) -> str:
        k = max(1, min(n, k_buckets))
        width = span / k
        bucket_ids = np.floor((t_epochs - t0) / width).astype(np.int64)
        bucket_ids = np.clip(bucket_ids, 0, k - 1)
        rows = ["t_start,min,mean,max"]
        # Group indices by bucket ID in a single O(n) pass
        start_pos = 0
        while start_pos < n:
            b = int(bucket_ids[start_pos])
            end_pos = start_pos + 1
            while end_pos < n and int(bucket_ids[end_pos]) == b:
                end_pos += 1
            seg = vals[start_pos:end_pos]
            b_start_dt = datetime.fromtimestamp(t0 + b * width)
            rows.append(
                f"{b_start_dt.strftime(TS_FMT)},{_fmt_val(float(np.min(seg)))},"
                f"{_fmt_val(float(np.mean(seg)))},{_fmt_val(float(np.max(seg)))}"
            )
            start_pos = end_pos
        return "\n".join(rows)

    return _binary_search_token_match(render, 1, min(n, 400), target_tokens, enc)


def build_token_matched_drift_plus_downsample(
    stream: bench_nab.NABStream,
    compact_packet: str,
    target_tokens: int,
    enc: tiktoken.Encoding,
) -> tuple[str, int, int]:
    """Condition 6: packet's exact STREAM + DRIFT lines + uniformly downsampled rows filling remaining token budget."""
    header_lines = compact_packet.splitlines()[:2]
    prefix = "\n".join(header_lines)
    ts = stream.timestamps
    vals = stream.values
    n = len(vals)

    def render(m: int) -> str:
        if m <= 0:
            return prefix
        if m == 1:
            return f"{prefix}\ntimestamp,value\n{ts[0].strftime(TS_FMT)},{_fmt_val(float(vals[0]))}"
        m_clamped = min(n, m)
        idxs = sorted({int(round(i * (n - 1) / (m_clamped - 1))) for i in range(m_clamped)})
        rows = [prefix, "timestamp,value"] + [
            f"{ts[idx].strftime(TS_FMT)},{_fmt_val(float(vals[idx]))}" for idx in idxs
        ]
        return "\n".join(rows)

    return _binary_search_token_match(render, 0, n, target_tokens, enc)


def build_token_matched_hybrid(
    stream: bench_nab.NABStream,
    compact_packet: str,
    target_tokens: int,
    enc: tiktoken.Encoding,
) -> tuple[str, int, int, int]:
    """Condition 8 (post-hoc design): STREAM+DRIFT + top WIN rows by |z| in ~half remaining budget + mean-only buckets in the other half."""
    pkt_lines = compact_packet.splitlines()
    prefix_lines = pkt_lines[:2]  # Exact STREAM + DRIFT lines
    prefix = "\n".join(prefix_lines)
    prefix_tok = count_tokens(prefix, enc)
    rem_after_prefix = max(0, target_tokens - prefix_tok)
    win_budget = rem_after_prefix // 2

    # Top WIN rows in compact_packet are already sorted by |z| descending (W1, W2, ...)
    win_header = pkt_lines[2] if len(pkt_lines) > 2 and pkt_lines[2].startswith("WIN ") else "WIN id,t0,t1,tp,peak_val,exp_val,z_peak,dir,dur"
    all_win_rows = [ln for ln in pkt_lines[3:] if re.match(r"^W\d+,", ln)]

    kept_wins: list[str] = []
    if all_win_rows and win_budget > 0:
        cand_block = f"{prefix}\n{win_header}"
        for wrow in all_win_rows:
            trial = f"{cand_block}\n{wrow}"
            if count_tokens(trial, enc) - prefix_tok <= win_budget:
                cand_block = trial
                kept_wins.append(wrow)
            else:
                break

    upper_block = f"{prefix}\n{win_header}\n" + "\n".join(kept_wins) if kept_wins else prefix

    # Fill remaining budget with equal-width time-bucketed mean-only rows (`t_start,mean`)
    ts = stream.timestamps
    vals = stream.values
    n = len(vals)
    t_epochs = np.array([dt.timestamp() for dt in ts], dtype=np.float64)
    t0 = float(t_epochs[0])
    t1 = float(t_epochs[-1])
    span = max(t1 - t0, 1.0)

    def render(k_buckets: int) -> str:
        if k_buckets <= 0:
            return upper_block
        k = max(1, min(n, k_buckets))
        width = span / k
        bucket_ids = np.floor((t_epochs - t0) / width).astype(np.int64)
        bucket_ids = np.clip(bucket_ids, 0, k - 1)
        rows = [upper_block, "t_start,mean"]
        start_pos = 0
        while start_pos < n:
            b = int(bucket_ids[start_pos])
            end_pos = start_pos + 1
            while end_pos < n and int(bucket_ids[end_pos]) == b:
                end_pos += 1
            seg = vals[start_pos:end_pos]
            b_start_dt = datetime.fromtimestamp(t0 + b * width)
            rows.append(f"{b_start_dt.strftime(TS_FMT)},{_fmt_val(float(np.mean(seg)))}")
            start_pos = end_pos
        return "\n".join(rows)

    hybrid_txt, hybrid_tok, hybrid_k = _binary_search_token_match(
        render, 0, min(n, 400), target_tokens, enc
    )
    return hybrid_txt, hybrid_tok, len(kept_wins), hybrid_k


def build_stream_bundles(
    nab_dir: Path,
    enc: tiktoken.Encoding,
) -> dict[str, StreamBundle]:
    """Build all 8 condition payloads for ALL real NAB holdout streams (folders starting with 'real')."""
    holdout = _load_real_holdout_streams(nab_dir)

    bundles: dict[str, StreamBundle] = {}
    for st in holdout:
        raw_csv = "timestamp,value\n" + "\n".join(
            f"{t.strftime(TS_FMT)},{_fmt_val(float(v))}" for t, v in zip(st.timestamps, st.values)
        )
        raw_tok = count_tokens(raw_csv, enc)
        pkt, wins_by_id = build_windowed_gaussian_packet(st)
        pkt_tok = count_tokens(pkt, enc)
        ds_csv, ds_tok, ds_rows = build_token_matched_downsampled_table(st, pkt_tok, enc)
        bkt_csv, bkt_tok, bkt_cnt = build_token_matched_bucketed_aggregates(st, pkt_tok, enc)
        dd_txt, dd_tok, dd_rows = build_token_matched_drift_plus_downsample(st, pkt, pkt_tok, enc)
        hyb_txt, hyb_tok, hyb_wins, hyb_bkts = build_token_matched_hybrid(st, pkt, pkt_tok, enc)
        bundles[st.rel_path] = StreamBundle(
            stream=st,
            raw_csv=raw_csv,
            raw_tokens=raw_tok,
            compact_packet=pkt,
            packet_tokens=pkt_tok,
            windows_by_id=wins_by_id,
            downsampled_csv=ds_csv,
            downsampled_tokens=ds_tok,
            downsampled_rows=ds_rows,
            bucketed_csv=bkt_csv,
            bucketed_tokens=bkt_tok,
            bucketed_count=bkt_cnt,
            drift_plus_ds=dd_txt,
            drift_plus_ds_tokens=dd_tok,
            drift_plus_ds_rows=dd_rows,
            hybrid_text=hyb_txt,
            hybrid_tokens=hyb_tok,
            hybrid_win_rows=hyb_wins,
            hybrid_buckets=hyb_bkts,
        )
    return bundles


def execute_inspect_window(
    allowed_bundles: dict[str, StreamBundle],
    *,
    stream: str | None = None,
    window_id: str | None = None,
    t_start: str | None = None,
    t_end: str | None = None,
    pad_points: int = 8,
    max_rows: int = 120,
) -> str:
    """Pull-on-demand raw telemetry rows for Condition 3 (`inspect_window` tool), supporting single or cross-stream Qs."""
    if stream:
        s_clean = stream.strip()
        bundle = allowed_bundles.get(s_clean)
        if bundle is None:
            matches = [b for k, b in allowed_bundles.items() if k.endswith(s_clean) or Path(k).name == s_clean]
            if len(matches) == 1:
                bundle = matches[0]
            else:
                return f"ERROR: Unknown stream '{stream}'. Allowed streams: {sorted(allowed_bundles.keys())}."
    elif len(allowed_bundles) == 1:
        bundle = next(iter(allowed_bundles.values()))
    else:
        return (
            f"ERROR: Multiple streams in context; pass `stream` explicitly. "
            f"Allowed streams: {sorted(allowed_bundles.keys())}."
        )

    st = bundle.stream
    ts = st.timestamps
    vals = st.values
    n = len(vals)
    pad = max(0, min(50, int(pad_points)))

    if window_id:
        wid = str(window_id).strip().upper()
        w = bundle.windows_by_id.get(wid)
        if w is None:
            return (
                f"ERROR: Unknown window_id '{window_id}' for '{st.rel_path}'. "
                f"Available IDs: {sorted(bundle.windows_by_id.keys())}. "
                f"Or pass t_start and t_end (YYYY-MM-DD or YYYY-MM-DD HH:MM:SS)."
            )
        i0 = max(0, int(w["i_start"]) - pad)
        i1 = min(n - 1, int(w["i_end"]) + pad)
        idxs = list(range(i0, i1 + 1))
    elif t_start or t_end:
        def _parse_bound(s: str | None, default_dt: datetime, is_end: bool) -> datetime:
            if not s:
                return default_dt
            cleaned = s.strip()
            if len(cleaned) == 10:
                cleaned = cleaned + (" 23:59:59" if is_end else " 00:00:00")
            return datetime.fromisoformat(cleaned)

        try:
            dt0 = _parse_bound(t_start, ts[0], False)
            dt1 = _parse_bound(t_end, ts[-1], True)
        except ValueError as exc:
            return f"ERROR: Invalid timestamp bound ({exc}). Use 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS'."
        idxs = [i for i, t in enumerate(ts) if dt0 <= t <= dt1]
        if not idxs:
            return f"ERROR: No samples between {dt0} and {dt1} (stream covers {ts[0]} to {ts[-1]})."
    else:
        return "ERROR: Provide either window_id (e.g. 'W1') or t_start/t_end."

    sub_vals = vals[idxs]
    min_i = idxs[int(np.argmin(sub_vals))]
    max_i = idxs[int(np.argmax(sub_vals))]
    mean_v = float(np.mean(sub_vals))

    if len(idxs) > max_rows:
        stride_pos = {int(round(i * (len(idxs) - 1) / (max_rows - 1))) for i in range(max_rows)}
        shown = sorted({idxs[p] for p in stride_pos} | {idxs[0], idxs[-1], min_i, max_i})
        trunc_note = f" (showing {len(shown)} of {len(idxs)} rows, guaranteed to include exact min/max)"
    else:
        shown = idxs
        trunc_note = ""

    header = (
        f"INSPECT stream={st.rel_path} range={ts[idxs[0]].strftime(TS_FMT)}..{ts[idxs[-1]].strftime(TS_FMT)} "
        f"count={len(idxs)} min={_fmt_val(float(vals[min_i]))}@{ts[min_i].strftime(TS_FMT)} "
        f"max={_fmt_val(float(vals[max_i]))}@{ts[max_i].strftime(TS_FMT)} "
        f"mean={_fmt_val(mean_v)}{trunc_note}\n"
        f"timestamp,value"
    )
    rows = [f"{ts[i].strftime(TS_FMT)},{_fmt_val(float(vals[i]))}" for i in shown]
    return header + "\n" + "\n".join(rows)


def _execute_inspect_with_budget(
    allowed_bundles: dict[str, StreamBundle],
    args: dict[str, Any],
    enc: tiktoken.Encoding,
    budget_state: dict[str, int],
    *,
    allow_window_id: bool = True,
) -> str:
    """Enforce at most 3 inspect_window calls and 4,000 returned tokens total per question.

    When `allow_window_id=False` (Condition 7), only time-range (`t_start`/`t_end`) queries are permitted.
    """
    if (
        budget_state["calls"] >= INSPECT_MAX_CALLS
        or budget_state["returned_tokens"] >= INSPECT_MAX_RETURNED_TOKENS
    ):
        return INSPECT_BUDGET_EXHAUSTED_MSG

    if not allow_window_id:
        if args.get("window_id"):
            return (
                "ERROR: Time-range only mode — window_id is not available in this condition. "
                "Pass t_start and t_end ('YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS')."
            )
        if not args.get("t_start") and not args.get("t_end"):
            return "ERROR: Pass t_start and t_end ('YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS')."

    remaining_tok = INSPECT_MAX_RETURNED_TOKENS - budget_state["returned_tokens"]
    out_str = execute_inspect_window(
        allowed_bundles,
        stream=args.get("stream"),
        window_id=args.get("window_id") if allow_window_id else None,
        t_start=args.get("t_start"),
        t_end=args.get("t_end"),
        pad_points=int(args.get("pad_points", 8)) if allow_window_id else 0,
    )
    out_tok = count_tokens(out_str, enc)

    if out_tok > remaining_tok:
        # Trim rows to fit strictly inside the 4,000-token total return budget
        lines = out_str.splitlines()
        kept_lines: list[str] = []
        used = 0
        suffix = f"\n{INSPECT_BUDGET_EXHAUSTED_MSG}"
        suffix_tok = count_tokens(suffix, enc)
        if remaining_tok <= suffix_tok + 16:
            budget_state["calls"] += 1
            budget_state["returned_tokens"] = INSPECT_MAX_RETURNED_TOKENS
            return INSPECT_BUDGET_EXHAUSTED_MSG
        for ln in lines:
            ln_tok = count_tokens(ln + "\n", enc)
            if used + ln_tok + suffix_tok > remaining_tok:
                break
            kept_lines.append(ln)
            used += ln_tok
        out_str = "\n".join(kept_lines) + suffix
        out_tok = count_tokens(out_str, enc)
        budget_state["calls"] += 1
        budget_state["returned_tokens"] = INSPECT_MAX_RETURNED_TOKENS
        return out_str

    budget_state["calls"] += 1
    budget_state["returned_tokens"] += out_tok
    return out_str


def _parse_flexible_ts(s: str, *, is_end: bool = False) -> datetime:
    cleaned = str(s).strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1]
    if "T" in cleaned:
        cleaned = cleaned.replace("T", " ")
    if len(cleaned) == 10:
        cleaned = cleaned + (" 23:59:59" if is_end else " 00:00:00")
    dt = datetime.fromisoformat(cleaned)
    return dt.replace(tzinfo=None)


def _resolve_allowed_bundle(
    allowed_bundles: dict[str, StreamBundle],
    stream: str | None,
) -> tuple[StreamBundle | None, str | None]:
    if stream:
        s_clean = str(stream).strip()
        bundle = allowed_bundles.get(s_clean)
        if bundle is None:
            matches = [b for k, b in allowed_bundles.items() if k.endswith(s_clean) or Path(k).name == s_clean]
            if len(matches) == 1:
                bundle = matches[0]
            else:
                return None, f"Unknown stream '{stream}'. Allowed streams: {sorted(allowed_bundles.keys())}."
        return bundle, None
    if len(allowed_bundles) == 1:
        return next(iter(allowed_bundles.values())), None
    return (
        None,
        f"Multiple streams in context; pass `stream` explicitly. Allowed streams: {sorted(allowed_bundles.keys())}.",
    )


def execute_exact_aggregate(
    allowed_bundles: dict[str, StreamBundle],
    *,
    op: str,
    t_start: str | None = None,
    t_end: str | None = None,
    threshold: float | None = None,
    stream: str | None = None,
) -> str:
    """Generic server-side exact aggregation over the raw stream (Conditions 9 & 10). Returns one small JSON object."""
    bundle, err = _resolve_allowed_bundle(allowed_bundles, stream)
    if err is not None or bundle is None:
        return json.dumps({"error": err or "Stream resolution failed"})

    op_clean = str(op or "").strip().lower()
    if op_clean not in EXACT_AGG_OPS:
        return json.dumps({"error": f"Unknown op '{op}'. Valid ops: {list(EXACT_AGG_OPS)}."})

    st = bundle.stream
    ts = st.timestamps
    vals = st.values
    try:
        dt0 = _parse_flexible_ts(t_start, is_end=False) if t_start else ts[0]
        dt1 = _parse_flexible_ts(t_end, is_end=True) if t_end else ts[-1]
    except ValueError as exc:
        return json.dumps({"error": f"Invalid timestamp bound: {exc}. Use 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS'."})

    idxs = [i for i, t in enumerate(ts) if dt0 <= t <= dt1]
    if not idxs:
        return json.dumps(
            {
                "error": f"No samples between {dt0.strftime(TS_FMT)} and {dt1.strftime(TS_FMT)} "
                f"(stream covers {ts[0].strftime(TS_FMT)} to {ts[-1].strftime(TS_FMT)}).",
                "stream": st.rel_path,
                "op": op_clean,
                "count": 0,
            }
        )

    sub_vals = vals[idxs]
    out: dict[str, Any] = {
        "stream": st.rel_path,
        "op": op_clean,
        "t_start": ts[idxs[0]].strftime(TS_FMT),
        "t_end": ts[idxs[-1]].strftime(TS_FMT),
        "count": len(idxs),
    }

    if op_clean == "min":
        out["result"] = round(float(np.min(sub_vals)), 6)
    elif op_clean == "max":
        out["result"] = round(float(np.max(sub_vals)), 6)
    elif op_clean == "mean":
        out["result"] = round(float(np.mean(sub_vals)), 6)
    elif op_clean == "median":
        out["result"] = round(float(np.median(sub_vals)), 6)
    elif op_clean == "count":
        out["result"] = int(len(idxs))
    elif op_clean in ("count_above", "crossings_above"):
        if threshold is None:
            return json.dumps({"error": f"Op '{op_clean}' requires numeric `threshold`."})
        try:
            thresh_f = float(threshold)
        except (TypeError, ValueError):
            return json.dumps({"error": f"Invalid numeric threshold '{threshold}'."})
        out["threshold"] = thresh_f
        if op_clean == "count_above":
            out["result"] = int(np.sum(sub_vals > thresh_f))
        else:
            out["result"] = int(_count_upward_crossings(sub_vals, thresh_f))
    elif op_clean == "argmax":
        hi_i = idxs[int(np.argmax(sub_vals))]
        out["result"] = ts[hi_i].strftime(TS_FMT)
        out["value"] = round(float(vals[hi_i]), 6)
    elif op_clean == "argmin":
        lo_i = idxs[int(np.argmin(sub_vals))]
        out["result"] = ts[lo_i].strftime(TS_FMT)
        out["value"] = round(float(vals[lo_i]), 6)

    return json.dumps(out)


def _execute_exact_aggregate_with_budget(
    allowed_bundles: dict[str, StreamBundle],
    args: dict[str, Any],
    budget_state: dict[str, int],
) -> str:
    """Enforce at most 6 `exact_aggregate` calls per question."""
    if budget_state["calls"] >= EXACT_AGG_MAX_CALLS:
        return EXACT_AGG_BUDGET_EXHAUSTED_MSG
    budget_state["calls"] += 1
    return execute_exact_aggregate(
        allowed_bundles,
        op=str(args.get("op") or ""),
        t_start=args.get("t_start"),
        t_end=args.get("t_end"),
        threshold=args.get("threshold"),
        stream=args.get("stream"),
    )


def classify_exact_aggregate_argument_error(
    rec: dict[str, Any],
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check whether a wrong answer on C9/C10 involved an exact_aggregate argument error (range, op, or threshold).

    Compares recorded call arguments against the answer key's `meta`. Returns
    {"is_arg_error": bool, "reasons": list[str]} with reasons subset of ["range", "op", "threshold"].
    """
    m = meta if meta is not None else (rec.get("meta") or {})
    tcs = [
        tc
        for tc in (rec.get("tool_calls") or [])
        if str(tc.get("tool") or "") == "exact_aggregate"
    ]
    if not tcs:
        return {"is_arg_error": False, "reasons": []}

    tpl = str(rec.get("template") or "")
    reasons: set[str] = set()

    def _range_matches_meta(args: dict[str, Any], t0_s: str, t1_s: str) -> bool:
        a0 = args.get("t_start")
        a1 = args.get("t_end")
        if not a0 or not a1:
            return False
        try:
            dt_a0 = _parse_flexible_ts(str(a0), is_end=False)
            dt_a1 = _parse_flexible_ts(str(a1), is_end=True)
            dt_m0 = _parse_flexible_ts(t0_s, is_end=False)
            dt_m1 = _parse_flexible_ts(t1_s, is_end=True)
        except ValueError:
            return False
        return abs((dt_a0 - dt_m0).total_seconds()) <= 60.0 and abs((dt_a1 - dt_m1).total_seconds()) <= 60.0

    def _thresh_matches(val: Any, target: float) -> bool:
        if val is None:
            return False
        try:
            vf = float(val)
        except (TypeError, ValueError):
            return False
        tol = max(1e-6, 5e-3 * abs(target))
        return abs(vf - target) <= tol

    # Always inspect tool error previews too (e.g., invalid op/range/threshold errors)
    for tc in tcs:
        prev = str(tc.get("result_preview") or "")
        args = tc.get("args") or {}
        op = str(args.get("op") or "").strip().lower()
        if op not in EXACT_AGG_OPS:
            reasons.add("op")
        if '"error":' in prev:
            low = prev.lower()
            if "threshold" in low:
                reasons.add("threshold")
            if "timestamp" in low or "no samples between" in low:
                reasons.add("range")
            if "unknown op" in low:
                reasons.add("op")

    if tpl == "T1":
        expected_op = "argmax" if m.get("extremum") == "max" else "argmin"
        ops = [str((tc.get("args") or {}).get("op") or "").lower() for tc in tcs]
        if expected_op not in ops:
            reasons.add("op")
        ts_gt = m.get("timestamp")
        if ts_gt:
            dt_gt = _parse_flexible_ts(str(ts_gt), is_end=False)
            for tc in tcs:
                args = tc.get("args") or {}
                if args.get("t_start") or args.get("t_end"):
                    try:
                        d0 = _parse_flexible_ts(str(args["t_start"]), is_end=False) if args.get("t_start") else None
                        d1 = _parse_flexible_ts(str(args["t_end"]), is_end=True) if args.get("t_end") else None
                        if (d0 is not None and dt_gt < d0) or (d1 is not None and dt_gt > d1):
                            reasons.add("range")
                    except ValueError:
                        reasons.add("range")

    elif tpl == "T2":
        expected_ops = {"max", "argmax"} if m.get("kind") == "maximum" else {"min", "argmin"}
        t0_s, t1_s = str(m.get("t0") or ""), str(m.get("t1") or "")
        if not any(str((tc.get("args") or {}).get("op") or "").lower() in expected_ops for tc in tcs):
            reasons.add("op")
        if t0_s and t1_s:
            if not any(_range_matches_meta(tc.get("args") or {}, t0_s, t1_s) for tc in tcs):
                reasons.add("range")

    elif tpl in ("T3", "T4"):
        ops = [str((tc.get("args") or {}).get("op") or "").lower() for tc in tcs]
        if "median" not in ops:
            reasons.add("op")
        # Check if median calls used wrong slices (e.g., full stream or mismatched row count vs prompt)
        prompt_txt = str(rec.get("prompt") or "")
        m_last = re.search(r"last\s+(\d+)\s+rows", prompt_txt)
        m_first = re.search(r"first\s+(\d+)\s+rows", prompt_txt)
        if m_last and m_first:
            exp_counts = {int(m_last.group(1)), int(m_first.group(1))}
            med_calls = [tc for tc in tcs if str((tc.get("args") or {}).get("op") or "").lower() == "median"]
            for tc in med_calls:
                prev = str(tc.get("result_preview") or "")
                try:
                    obj = json.loads(prev)
                    cnt = obj.get("count")
                    if isinstance(cnt, int) and all(abs(cnt - ec) > max(2, int(0.05 * ec)) for ec in exp_counts):
                        reasons.add("range")
                except Exception:
                    pass

    elif tpl == "T5":
        ops = [str((tc.get("args") or {}).get("op") or "").lower() for tc in tcs]
        if "mean" not in ops:
            reasons.add("op")
        t0_s, t1_s = str(m.get("t0") or ""), str(m.get("t1") or "")
        if t0_s and t1_s:
            if not any(_range_matches_meta(tc.get("args") or {}, t0_s, t1_s) for tc in tcs):
                reasons.add("range")

    elif tpl == "T6":
        valid_ops = {"max", "argmax", "count_above", "crossings_above"}
        ops = [str((tc.get("args") or {}).get("op") or "").lower() for tc in tcs]
        if not any(o in valid_ops for o in ops):
            reasons.add("op")
        t0_s, t1_s = str(m.get("t0") or ""), str(m.get("t1") or "")
        if t0_s and t1_s:
            if not any(_range_matches_meta(tc.get("args") or {}, t0_s, t1_s) for tc in tcs):
                reasons.add("range")
        if "p99_9" in m:
            target_t = float(m["p99_9"])
            for tc in tcs:
                args = tc.get("args") or {}
                if str(args.get("op") or "").lower() in ("count_above", "crossings_above"):
                    if not _thresh_matches(args.get("threshold"), target_t):
                        reasons.add("threshold")

    elif tpl == "T7":
        ops = [str((tc.get("args") or {}).get("op") or "").lower() for tc in tcs]
        if "crossings_above" not in ops:
            reasons.add("op")
        if "p99" in m:
            target_t = float(m["p99"])
            cx_calls = [tc for tc in tcs if str((tc.get("args") or {}).get("op") or "").lower() == "crossings_above"]
            if cx_calls and not any(_thresh_matches((tc.get("args") or {}).get("threshold"), target_t) for tc in cx_calls):
                reasons.add("threshold")
        # Narrowed time range on full-stream T7 question
        for tc in tcs:
            args = tc.get("args") or {}
            if str(args.get("op") or "").lower() == "crossings_above" and (args.get("t_start") or args.get("t_end")):
                # Only flag if both bounds were set to a small sub-window (check count in preview vs full stream unknown -> skip false positives unless error)
                pass

    elif tpl == "T8":
        ops = [str((tc.get("args") or {}).get("op") or "").lower() for tc in tcs]
        if not (any(o in ("max", "argmax") for o in ops) and "median" in ops):
            reasons.add("op")

    ordered = [r for r in ("range", "op", "threshold") if r in reasons]
    return {"is_arg_error": bool(ordered), "reasons": ordered}


# ---------------------------------------------------------------------------
# 5. Deterministic Grader Against Locked Answer Key
# ---------------------------------------------------------------------------


def _extract_json_answer(text: str) -> tuple[Any, bool]:
    """Return `(value, found_json)` so explicit `{"answer": null}` is distinguished from parse failures."""
    s = (text or "").strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and "answer" in obj:
            return obj["answer"], True
    except json.JSONDecodeError:
        pass
    matches = re.findall(r"\{[^{}]*\"answer\"[^{}]*\}", s, flags=re.DOTALL)
    for m in reversed(matches):
        try:
            obj = json.loads(m)
            if isinstance(obj, dict) and "answer" in obj:
                return obj["answer"], True
        except json.JSONDecodeError:
            continue
    return s, False


def grade_answer(q: dict[str, Any], raw_reply: str) -> dict[str, Any]:
    """Deterministically grade a reply; returns {correct, declined, parsed}. Declined ({"answer": null}) is wrong."""
    parsed, found_json = _extract_json_answer(raw_reply)
    if found_json and parsed is None:
        return {"correct": False, "declined": True, "parsed": None}

    atype = q["answer_type"]
    gt = q["ground_truth"]

    if atype == "exact_date":
        m = re.search(r"\d{4}-\d{2}-\d{2}", str(parsed).strip())
        if not m:
            return {"correct": False, "declined": False, "parsed": parsed}
        date_str = m.group(0)
        return {"correct": (date_str == gt), "declined": False, "parsed": date_str}

    if atype == "end_state_t3":
        s = str(parsed).strip().lower().replace(" ", "_").replace("-", "_")
        if s in ("within_10%", "within10pct", "within_10_pct", "within", "same"):
            s = "within_10pct"
        elif s in ("above", "up", "elevated"):
            s = "higher"
        elif s in ("below", "down", "depressed"):
            s = "lower"
        return {"correct": (s == gt), "declined": False, "parsed": s}

    if atype == "yes_no":
        if isinstance(parsed, bool):
            norm = "yes" if parsed else "no"
        else:
            s = str(parsed).strip().lower()
            if s in ("yes", "true", "y", "1"):
                norm = "yes"
            elif s in ("no", "false", "n", "0"):
                norm = "no"
            else:
                norm = s
        return {"correct": (norm == gt), "declined": False, "parsed": norm}

    if atype == "crossing_band":
        s = str(parsed).strip().lower().replace("–", "-").replace("—", "-")
        s = re.sub(r"\s+", " ", s)
        if s in ("0", "none", "zero"):
            norm = "0"
        elif s in ("1-5", "1 - 5", "1 to 5"):
            norm = "1-5"
        elif s in ("6-20", "6 - 20", "6 to 20"):
            norm = "6-20"
        elif s in ("more than 20", "more_than_20", ">20", "> 20", "20+", "over 20", "21+"):
            norm = "more than 20"
        else:
            norm = s
        return {"correct": (norm == gt), "declined": False, "parsed": norm}

    if atype == "number":
        try:
            val = float(str(parsed).replace(",", "").strip())
        except ValueError:
            m = re.search(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", str(parsed).replace(",", ""))
            if not m:
                return {"correct": False, "declined": False, "parsed": parsed}
            val = float(m.group(0))
        gt_f = float(gt)
        rel_tol = float(q.get("rel_tol", 0.05))
        iqr_floor = float(q.get("iqr_tol_frac", 0.0)) * float(q.get("iqr", 0.0))
        tol = max(rel_tol * abs(gt_f), iqr_floor)
        if tol == 0.0:
            tol = 1e-6
        ok = abs(val - gt_f) <= tol
        return {"correct": ok, "declined": False, "parsed": val}

    if atype == "stream_choice":
        s = str(parsed).strip().strip("'\"")
        ok = (s == gt) or (Path(s).name == Path(gt).name and s != "")
        return {"correct": ok, "declined": False, "parsed": s}

    return {"correct": (str(parsed).strip() == str(gt).strip()), "declined": False, "parsed": parsed}


def run_grader_self_test(
    questions: list[dict[str, Any]],
    bundles: dict[str, StreamBundle],
    enc: tiktoken.Encoding,
) -> None:
    """Verify grader, decline handling, C3/C7 inspect_window contracts & budgets, C8 hybrid parity, and stratified --limit."""
    for q in questions:
        gt = q["ground_truth"]
        res_ok = grade_answer(q, json.dumps({"answer": gt}))
        assert res_ok["correct"] is True and res_ok["declined"] is False, (
            f"Grader rejected exact GT for {q['id']} ({q['template']})"
        )
        # Explicit {"answer": null} must register as declined=True and correct=False (strict accuracy)
        res_dec = grade_answer(q, '{"answer": null}')
        assert res_dec["declined"] is True and res_dec["correct"] is False

        atype = q["answer_type"]
        if atype == "exact_date":
            assert grade_answer(q, '{"answer": "1999-01-01"}')["correct"] is False
        elif atype == "end_state_t3":
            wrong = "lower" if gt != "lower" else "higher"
            assert grade_answer(q, json.dumps({"answer": wrong}))["correct"] is False
        elif atype == "yes_no":
            wrong = "no" if gt == "yes" else "yes"
            assert grade_answer(q, json.dumps({"answer": wrong}))["correct"] is False
        elif atype == "crossing_band":
            wrong = next(b for b in T7_BANDS if b != gt)
            assert grade_answer(q, json.dumps({"answer": wrong}))["correct"] is False
        elif atype == "number":
            gt_f = float(gt)
            iqr_v = float(q.get("iqr", 0.0))
            far_val = gt_f + max(abs(gt_f) * 2.0, iqr_v * 2.0, 10.0)
            assert grade_answer(q, json.dumps({"answer": far_val}))["correct"] is False
        elif atype == "stream_choice":
            other = next(s for s in q["streams"] if s != gt)
            assert grade_answer(q, json.dumps({"answer": other}))["correct"] is False

    # Smoke-check Condition 3 inspect_window + budget cap (3 calls / 4,000 returned tokens)
    sample_rel = next(k for k, b in bundles.items() if b.windows_by_id)
    single_b = {sample_rel: bundles[sample_rel]}
    out_w = execute_inspect_window(single_b, window_id="W1")
    assert "INSPECT stream=" in out_w and "timestamp,value" in out_w

    budget_c3 = {"calls": 0, "returned_tokens": 0}
    for _ in range(INSPECT_MAX_CALLS):
        res_b = _execute_inspect_with_budget(single_b, {"window_id": "W1"}, enc, budget_c3, allow_window_id=True)
        assert res_b != INSPECT_BUDGET_EXHAUSTED_MSG or budget_c3["returned_tokens"] >= INSPECT_MAX_RETURNED_TOKENS
    assert _execute_inspect_with_budget(single_b, {"window_id": "W1"}, enc, budget_c3, allow_window_id=True) == INSPECT_BUDGET_EXHAUSTED_MSG

    # Verify Condition 7 tool contract: time range only (rejects window_id; accepts t_start/t_end; enforces same budget)
    budget_c7 = {"calls": 0, "returned_tokens": 0}
    rej_wid = _execute_inspect_with_budget(single_b, {"window_id": "W1"}, enc, budget_c7, allow_window_id=False)
    assert rej_wid.startswith("ERROR:") and "window_id" in rej_wid and budget_c7["calls"] == 0
    d0 = bundles[sample_rel].stream.timestamps[0].strftime("%Y-%m-%d")
    for _ in range(INSPECT_MAX_CALLS):
        ok_tr = _execute_inspect_with_budget(
            single_b, {"t_start": d0, "t_end": d0}, enc, budget_c7, allow_window_id=False
        )
        assert "INSPECT stream=" in ok_tr or ok_tr == INSPECT_BUDGET_EXHAUSTED_MSG
    assert (
        _execute_inspect_with_budget(single_b, {"t_start": d0, "t_end": d0}, enc, budget_c7, allow_window_id=False)
        == INSPECT_BUDGET_EXHAUSTED_MSG
    )
    assert "window_id" not in INSPECT_TOOL_TIMERANGE_OPENAI["function"]["parameters"]["properties"]
    assert "window_id" not in INSPECT_TOOL_TIMERANGE_ANTHROPIC["input_schema"]["properties"]

    t8_q = next((q for q in questions if q["template"] == "T8"), None)
    if t8_q:
        multi = {s: bundles[s] for s in t8_q["streams"]}
        first_s = t8_q["streams"][0]
        t_start = bundles[first_s].stream.timestamps[0].strftime("%Y-%m-%d")
        out_m = execute_inspect_window(multi, stream=first_s, t_start=t_start, t_end=t_start)
        assert f"INSPECT stream={first_s}" in out_m

    # Verify Conditions 9 & 10 exact_aggregate tool contract: all 9 ops, 6-call budget, argument-error classifier
    st_sample = bundles[sample_rel].stream
    med_val = float(np.median(st_sample.values))
    for op_name in EXACT_AGG_OPS:
        extra = {"threshold": med_val} if op_name in ("count_above", "crossings_above") else {}
        res_j = json.loads(execute_exact_aggregate(single_b, op=op_name, **extra))
        assert "error" not in res_j and "result" in res_j, f"exact_aggregate({op_name}) failed: {res_j}"
        if op_name in ("argmax", "argmin"):
            assert re.match(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", str(res_j["result"]))
    # Missing threshold returns error JSON
    assert "error" in json.loads(execute_exact_aggregate(single_b, op="count_above"))
    assert "error" in json.loads(execute_exact_aggregate(single_b, op="crossings_above"))
    # Budget cap: 6 calls allowed, 7th returns BUDGET EXHAUSTED
    budget_c9 = {"calls": 0}
    for _ in range(EXACT_AGG_MAX_CALLS):
        out_c9 = _execute_exact_aggregate_with_budget(single_b, {"op": "count"}, budget_c9)
        assert out_c9 != EXACT_AGG_BUDGET_EXHAUSTED_MSG
    assert _execute_exact_aggregate_with_budget(single_b, {"op": "count"}, budget_c9) == EXACT_AGG_BUDGET_EXHAUSTED_MSG
    # Argument-error classifier sanity checks
    t2_q = next(q for q in questions if q["template"] == "T2")
    ae_wrong_range = classify_exact_aggregate_argument_error(
        {"template": "T2", "tool_calls": [{"tool": "exact_aggregate", "args": {"op": "max" if t2_q["meta"]["kind"] == "maximum" else "min", "t_start": "1999-01-01", "t_end": "1999-01-02"}}]},
        meta=t2_q["meta"],
    )
    assert ae_wrong_range["is_arg_error"] and "range" in ae_wrong_range["reasons"]
    ae_ok = classify_exact_aggregate_argument_error(
        {"template": "T2", "tool_calls": [{"tool": "exact_aggregate", "args": {"op": "max" if t2_q["meta"]["kind"] == "maximum" else "min", "t_start": t2_q["meta"]["t0"], "t_end": t2_q["meta"]["t1"]}}]},
        meta=t2_q["meta"],
    )
    assert not ae_ok["is_arg_error"]

    # Verify Condition 11 metadata-only prompt contains ONLY stream name, start/end timestamps, row count (no map/rows)
    sample_q = next(q for q in questions if q["template"] == "T1")
    c11_prompt = build_condition_prompt("metadata_exact_aggregate", sample_q, bundles)
    sample_st = bundles[sample_q["streams"][0]].stream
    assert sample_st.rel_path in c11_prompt
    assert sample_st.timestamps[0].strftime(TS_FMT) in c11_prompt
    assert sample_st.timestamps[-1].strftime(TS_FMT) in c11_prompt
    assert f"rows={len(sample_st.values)}" in c11_prompt
    assert "DRIFT " not in c11_prompt and "WIN id," not in c11_prompt and "t_start,min,mean,max" not in c11_prompt

    # Verify stratified --limit sampling covers multiple templates & streams deterministically
    sample10 = stratified_sample_questions(questions, 10, seed=0)
    assert len(sample10) == min(10, len(questions))
    assert len({q["template"] for q in sample10}) == len({q["template"] for q in questions})


# ---------------------------------------------------------------------------
# 6. Prompt Builder & Live Multi-Provider LLM Runner
# ---------------------------------------------------------------------------

SYSTEM_PROMPTS: dict[str, str] = {
    "strict_decline": (
        "You are a precise telemetry analyst. Answer the question using ONLY the provided data "
        "(and the `inspect_window` tool if available). If the provided data does not contain enough "
        "information to determine the answer reliably, decline by returning {\"answer\": null}. "
        "Return ONLY a single valid JSON object of the form {\"answer\": ...} with no extra prose."
    ),
    "estimate_ok": (
        "You are a precise telemetry analyst. Answer the question using ONLY the provided data "
        "(and the `inspect_window` tool if available). If the data is summarized or sampled, give your "
        "best estimate from the available data rather than declining; return {\"answer\": null} only if "
        "the relevant period or metric is completely absent. "
        "Return ONLY a single valid JSON object of the form {\"answer\": ...} with no extra prose."
    ),
}
SYSTEM_PROMPT = SYSTEM_PROMPTS["strict_decline"]

INSPECT_TOOL_OPENAI = {
    "type": "function",
    "function": {
        "name": "inspect_window",
        "description": (
            "Fetch raw timestamp,value telemetry rows and exact min/max/mean summary for a "
            "detected window ID (e.g. 'W1') or a specific date/timestamp range (t_start, t_end)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "stream": {
                    "type": "string",
                    "description": "Stream path (required when multiple streams are provided, optional for single stream).",
                },
                "window_id": {
                    "type": "string",
                    "description": "Window ID from the compact packet, e.g. 'W1', 'W2'.",
                },
                "t_start": {
                    "type": "string",
                    "description": "Optional start date/timestamp 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS'.",
                },
                "t_end": {
                    "type": "string",
                    "description": "Optional end date/timestamp 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS'.",
                },
                "pad_points": {
                    "type": "integer",
                    "description": "Extra padding samples before/after window_id (default 8).",
                },
            },
        },
    },
}

INSPECT_TOOL_ANTHROPIC = {
    "name": "inspect_window",
    "description": INSPECT_TOOL_OPENAI["function"]["description"],
    "input_schema": INSPECT_TOOL_OPENAI["function"]["parameters"],
}

# Condition 7 tool schema: time-range ONLY (no window_id)
INSPECT_TOOL_TIMERANGE_OPENAI = {
    "type": "function",
    "function": {
        "name": "inspect_window",
        "description": (
            "Fetch raw timestamp,value telemetry rows and exact min/max/mean summary for a "
            "specific date/timestamp range (t_start, t_end)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "stream": {
                    "type": "string",
                    "description": "Stream path (required when multiple streams are provided, optional for single stream).",
                },
                "t_start": {
                    "type": "string",
                    "description": "Start date/timestamp 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS'.",
                },
                "t_end": {
                    "type": "string",
                    "description": "End date/timestamp 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS'.",
                },
            },
            "required": ["t_start", "t_end"],
        },
    },
}

INSPECT_TOOL_TIMERANGE_ANTHROPIC = {
    "name": "inspect_window",
    "description": INSPECT_TOOL_TIMERANGE_OPENAI["function"]["description"],
    "input_schema": INSPECT_TOOL_TIMERANGE_OPENAI["function"]["parameters"],
}

# Conditions 9 & 10 tool schema: generic exact server-side aggregation over raw stream (budget: 6 calls/Q)
EXACT_AGG_TOOL_OPENAI = {
    "type": "function",
    "function": {
        "name": "exact_aggregate",
        "description": (
            "Compute an exact aggregate statistic server-side on the raw telemetry stream over an "
            "optional time range [t_start, t_end] (defaults to full stream). Returns one small JSON object."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "stream": {
                    "type": "string",
                    "description": "Stream path (required when multiple streams are provided, optional for single stream).",
                },
                "op": {
                    "type": "string",
                    "enum": list(EXACT_AGG_OPS),
                    "description": (
                        "Aggregation operation: min, max, mean, median, count, count_above (requires threshold), "
                        "crossings_above (requires threshold), argmax (returns timestamp of max), "
                        "argmin (returns timestamp of min)."
                    ),
                },
                "t_start": {
                    "type": "string",
                    "description": "Optional inclusive start date/timestamp 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS'.",
                },
                "t_end": {
                    "type": "string",
                    "description": "Optional inclusive end date/timestamp 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS'.",
                },
                "threshold": {
                    "type": "number",
                    "description": "Numeric threshold required for 'count_above' and 'crossings_above'.",
                },
            },
            "required": ["op"],
        },
    },
}

EXACT_AGG_TOOL_ANTHROPIC = {
    "name": "exact_aggregate",
    "description": EXACT_AGG_TOOL_OPENAI["function"]["description"],
    "input_schema": EXACT_AGG_TOOL_OPENAI["function"]["parameters"],
}

DISCOVERY_SYSTEM_PROMPT = (
    "You are a precise telemetry analyst. Using ONLY the provided data (and the available tool if provided), "
    "identify up to 5 time ranges in this stream that are most unusual or anomalous. "
    "Return ONLY a single valid JSON object of the form "
    "{\"regions\": [{\"t_start\": \"YYYY-MM-DD HH:MM:SS\", \"t_end\": \"YYYY-MM-DD HH:MM:SS\"}, ...]} "
    "with no extra prose."
)


def build_condition_prompt(
    condition_key: str,
    q: dict[str, Any],
    bundles: dict[str, StreamBundle],
) -> str:
    stream_names: list[str] = list(q["streams"])
    parts: list[str] = [f"Question:\n{q['question']}"]

    for rel in stream_names:
        b = bundles[rel]
        tag = f" ({rel})" if len(stream_names) > 1 else ""
        if condition_key == "raw_csv":
            parts.append(f"Raw Telemetry CSV{tag}:\n{b.raw_csv}")
        elif condition_key == "compact_packet":
            parts.append(f"Compact Semantic Packet{tag}:\n{b.compact_packet}")
        elif condition_key == "packet_plus_inspect":
            parts.append(
                f"Compact Semantic Packet{tag} (you may call `inspect_window` by window_id or t_start/t_end):\n"
                f"{b.compact_packet}"
            )
        elif condition_key == "downsampled_matched":
            parts.append(
                f"Uniformly Downsampled Telemetry CSV{tag} ({b.downsampled_rows} evenly spaced rows):\n"
                f"{b.downsampled_csv}"
            )
        elif condition_key == "bucketed_aggregates":
            parts.append(
                f"Equal-Width Time-Bucket Aggregates{tag} ({b.bucketed_count} buckets; t_start,min,mean,max):\n"
                f"{b.bucketed_csv}"
            )
        elif condition_key == "drift_plus_downsample":
            parts.append(
                f"Stream Summary + Uniformly Downsampled Telemetry{tag}:\n{b.drift_plus_ds}"
            )
        elif condition_key == "bucketed_plus_inspect":
            parts.append(
                f"Equal-Width Time-Bucket Aggregates{tag} ({b.bucketed_count} buckets; t_start,min,mean,max; "
                f"you may call `inspect_window` with t_start/t_end):\n{b.bucketed_csv}"
            )
        elif condition_key == "hybrid_post_hoc":
            parts.append(
                f"Hybrid Summary (STREAM+DRIFT, top {b.hybrid_win_rows} WIN rows, {b.hybrid_buckets} mean-only buckets){tag}:\n"
                f"{b.hybrid_text}"
            )
        elif condition_key == "bucketed_exact_aggregate":
            parts.append(
                f"Equal-Width Time-Bucket Aggregates{tag} ({b.bucketed_count} buckets; t_start,min,mean,max; "
                f"you may call `exact_aggregate` up to {EXACT_AGG_MAX_CALLS} times):\n{b.bucketed_csv}"
            )
        elif condition_key == "packet_exact_aggregate":
            parts.append(
                f"Compact Semantic Packet{tag} "
                f"(you may call `exact_aggregate` up to {EXACT_AGG_MAX_CALLS} times):\n{b.compact_packet}"
            )
        elif condition_key == "metadata_exact_aggregate":
            st = b.stream
            meta_only = (
                f"stream={st.rel_path} "
                f"start={st.timestamps[0].strftime(TS_FMT)} "
                f"end={st.timestamps[-1].strftime(TS_FMT)} "
                f"rows={len(st.values)}"
            )
            parts.append(
                f"Stream Metadata Only{tag} (you may call `exact_aggregate` up to {EXACT_AGG_MAX_CALLS} times):\n"
                f"{meta_only}"
            )
        else:
            raise ValueError(f"Unknown condition: {condition_key}")

    return "\n\n".join(parts)


def resolve_llm_config(
    *,
    provider_arg: str | None = None,
    model_arg: str | None = None,
    base_url_arg: str | None = None,
) -> tuple[str, str, str, str]:
    provider_env = (provider_arg or os.getenv("LLM_PROVIDER", "")).strip().lower()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = (base_url_arg or os.getenv("LLM_BASE_URL", "")).strip()
    model = (model_arg or os.getenv("LLM_MODEL", "")).strip()

    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    use_anthropic = (
        provider_env == "anthropic"
        or "api.anthropic.com" in base_url.lower()
        or (not api_key and bool(anthropic_key))
        or (model.lower().startswith("claude-") and not base_url)
    )
    if use_anthropic:
        return (
            "anthropic",
            api_key or anthropic_key,
            (base_url or "https://api.anthropic.com").rstrip("/"),
            model or "claude-sonnet-4-20250514",
        )

    if not api_key:
        if openai_key:
            api_key = openai_key
            base_url = base_url or "https://api.openai.com/v1"
            model = model or "gpt-4o-mini"
        elif gemini_key:
            api_key = gemini_key
            base_url = base_url or "https://generativelanguage.googleapis.com/v1beta/openai"
            model = model or "gemini-2.5-flash"

    return (
        "openai",
        api_key,
        (base_url or "https://api.openai.com/v1").rstrip("/"),
        model or "gpt-4o-mini",
    )


QUOTA_EXHAUSTED_MSG = "QUOTA EXHAUSTED, rerun with --resume"
QUOTA_ERROR_KEYWORDS: tuple[str, ...] = (
    "insufficient_quota",
    "quota_exceeded",
    "quota exceeded",
    "exceeded your current quota",
    "out of credits",
    "insufficient credits",
    "insufficient_credits",
    "insufficient balance",
    "credit balance",
    "payment required",
    "billing hard limit",
    "spending limit",
    "account balance",
    "no remaining credits",
    "credits exhausted",
    "exhausted your quota",
)


def _is_context_overflow_error(status_code: int, body_text: str) -> bool:
    low = body_text.lower()
    return status_code in (400, 413) and any(
        kw in low
        for kw in (
            "context_length_exceeded",
            "maximum context length",
            "prompt is too long",
            "too many tokens",
            "exceeds the maximum",
            "token count exceeds",
        )
    )


def _is_quota_or_credit_error(status_code: int | None, body_text: str) -> bool:
    if status_code == 402:
        return True
    low = (body_text or "").lower()
    if any(kw in low for kw in QUOTA_ERROR_KEYWORDS):
        return True
    if status_code in (400, 403, 429) and (
        ("quota" in low and any(w in low for w in ("exceed", "limit", "exhaust", "insufficient", "deplet")))
        or ("credit" in low and any(w in low for w in ("insufficient", "exhaust", "deplet", "balance", "zero", "out of")))
    ):
        return True
    return False


def _extract_http_error_kind_and_msg(status_code: int, body_text: str) -> tuple[str, str]:
    """Return a stable error kind key and concise error message from an HTTP error body."""
    msg = (body_text or "").strip()
    err_code = ""
    try:
        parsed = json.loads(msg)
        if isinstance(parsed, dict):
            err_obj = parsed.get("error")
            if isinstance(err_obj, dict):
                err_code = str(err_obj.get("code") or err_obj.get("type") or "").strip()
                msg = str(err_obj.get("message") or msg).strip()
            elif isinstance(err_obj, str):
                msg = err_obj.strip()
            elif "message" in parsed:
                msg = str(parsed["message"]).strip()
    except Exception:
        pass
    clean_msg = " ".join(msg.split())[:260]
    kind = f"HTTP {status_code}:{err_code}" if err_code else f"HTTP {status_code}"
    return kind, clean_msg


class _FirstErrorLogger:
    """Thread-safe logger that prints status and message for the first API error of each kind."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seen: set[str] = set()

    def log_once(self, kind: str, status: int | str | None, message: str) -> None:
        with self._lock:
            if kind in self._seen:
                return
            self._seen.add(kind)
        status_str = f"HTTP {status}" if isinstance(status, int) else str(status or kind)
        clean_msg = " ".join((message or "").split())[:280]
        print(
            f"[API ERROR ({kind})] status={status_str} | {clean_msg}",
            file=sys.stderr,
            flush=True,
        )


def _post_with_retry(
    client: httpx.Client,
    url: str,
    *,
    headers: dict[str, str],
    body: dict[str, Any],
    max_retries: int = 4,
    error_logger: _FirstErrorLogger | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[httpx.Response | None, str | None, str | None]:
    """POST with exponential backoff on HTTP 429/5xx or transient errors.

    Returns (response, error_message, stop_reason) where stop_reason is:
      - None: normal response or exhausted transient retries
      - "quota_exhausted": HTTP 402 or quota/credit message (stop immediately)
      - "fatal_error": HTTP 401, 403, or 404 (stop immediately)
      - "aborted": stop_event already set by another worker
    """
    last_err: str | None = None
    for attempt in range(max_retries + 1):
        if stop_event is not None and stop_event.is_set():
            return None, "Aborted after fatal/quota stop", "aborted"
        try:
            resp = client.post(url, headers=headers, json=body)
            if resp.status_code >= 400:
                kind, clean_msg = _extract_http_error_kind_and_msg(resp.status_code, resp.text)
                if _is_quota_or_credit_error(resp.status_code, resp.text):
                    if error_logger is not None:
                        error_logger.log_once(kind, resp.status_code, clean_msg)
                    if stop_event is not None:
                        stop_event.set()
                    return resp, f"HTTP {resp.status_code}: {clean_msg}", "quota_exhausted"
                if resp.status_code in FATAL_HTTP_STATUSES:
                    if error_logger is not None:
                        error_logger.log_once(kind, resp.status_code, clean_msg)
                    if stop_event is not None:
                        stop_event.set()
                    return resp, f"HTTP {resp.status_code}: {clean_msg}", "fatal_error"
                if resp.status_code in (429, 500, 502, 503, 504):
                    if error_logger is not None:
                        error_logger.log_once(kind, resp.status_code, clean_msg)
                    if attempt < max_retries:
                        retry_after = resp.headers.get("retry-after")
                        delay = (
                            float(retry_after)
                            if retry_after and retry_after.replace(".", "", 1).isdigit()
                            else (1.5 * (2**attempt))
                        )
                        delay = min(delay, 30.0)
                        if stop_event is not None:
                            if stop_event.wait(timeout=delay):
                                return None, "Aborted after fatal/quota stop", "aborted"
                        else:
                            time.sleep(delay)
                        continue
                elif not _is_context_overflow_error(resp.status_code, resp.text):
                    if error_logger is not None:
                        error_logger.log_once(kind, resp.status_code, clean_msg)
            return resp, None, None
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            kind = type(exc).__name__
            last_err = f"{kind}: {exc}"
            if error_logger is not None:
                error_logger.log_once(kind, kind, str(exc))
            if attempt < max_retries:
                delay = min(1.5 * (2**attempt), 20.0)
                if stop_event is not None:
                    if stop_event.wait(timeout=delay):
                        return None, "Aborted after fatal/quota stop", "aborted"
                else:
                    time.sleep(delay)
                continue
            return None, last_err, None
    return None, last_err or "Unknown transport error", None


def _call_llm_single_question(
    *,
    provider: str,
    api_key: str,
    base_url: str,
    model: str,
    user_prompt: str,
    allowed_bundles: dict[str, StreamBundle],
    tool_mode: str | None,
    enc: tiktoken.Encoding,
    temperature: float,
    system_prompt: str = SYSTEM_PROMPT,
    max_output_tokens: int = 16000,
    max_tool_turns: int = 5,
    error_logger: _FirstErrorLogger | None = None,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    total_prompt_tok = 0
    total_completion_tok = 0
    tool_calls_log: list[dict[str, Any]] = []
    last_finish_reason: str | None = None
    budget_state = {"calls": 0, "returned_tokens": 0}

    allow_tools = tool_mode in ("full", "time_range", "exact_aggregate")
    allow_window_id = tool_mode == "full"
    is_exact_agg = tool_mode == "exact_aggregate"
    eff_system_prompt = (
        system_prompt.replace("`inspect_window`", "`exact_aggregate`") if is_exact_agg else system_prompt
    )
    eff_max_tool_turns = max(max_tool_turns, EXACT_AGG_MAX_CALLS + 2) if is_exact_agg else max_tool_turns

    if is_exact_agg:
        anthropic_tool = EXACT_AGG_TOOL_ANTHROPIC
        openai_tool = EXACT_AGG_TOOL_OPENAI
    elif allow_window_id:
        anthropic_tool = INSPECT_TOOL_ANTHROPIC
        openai_tool = INSPECT_TOOL_OPENAI
    else:
        anthropic_tool = INSPECT_TOOL_TIMERANGE_ANTHROPIC
        openai_tool = INSPECT_TOOL_TIMERANGE_OPENAI

    def _run_tool(inp: dict[str, Any]) -> str:
        if is_exact_agg:
            return _execute_exact_aggregate_with_budget(allowed_bundles, inp, budget_state)
        return _execute_inspect_with_budget(
            allowed_bundles, inp, enc, budget_state, allow_window_id=allow_window_id
        )

    def _err_return(
        err_msg: str,
        *,
        not_runnable: bool = False,
        quota_exhausted: bool = False,
        fatal_error: bool = False,
        aborted: bool = False,
    ) -> dict[str, Any]:
        return {
            "reply": "",
            "error": err_msg,
            "api_error": (not not_runnable),
            "quota_exhausted": quota_exhausted,
            "fatal_error": fatal_error,
            "aborted": aborted,
            "not_runnable": not_runnable,
            "truncated": False,
            "finish_reason": None,
            "prompt_tokens": total_prompt_tok,
            "completion_tokens": total_completion_tok,
            "tool_calls": tool_calls_log,
        }

    with httpx.Client(timeout=240.0) as client:
        if provider == "anthropic":
            headers = {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
            final_text = ""

            for _ in range(eff_max_tool_turns + 1):
                body: dict[str, Any] = {
                    "model": model,
                    "max_tokens": max_output_tokens,
                    "temperature": temperature,
                    "system": eff_system_prompt,
                    "messages": messages,
                }
                if allow_tools:
                    body["tools"] = [anthropic_tool]
                resp, net_err, stop_reason = _post_with_retry(
                    client,
                    f"{base_url}/v1/messages",
                    headers=headers,
                    body=body,
                    error_logger=error_logger,
                    stop_event=stop_event,
                )
                if stop_reason == "quota_exhausted":
                    return _err_return(net_err or "Quota exhausted", quota_exhausted=True)
                if stop_reason == "fatal_error":
                    return _err_return(net_err or "Fatal HTTP error", fatal_error=True)
                if stop_reason == "aborted":
                    return _err_return(net_err or "Aborted", aborted=True)
                if net_err is not None or resp is None:
                    return _err_return(net_err or "Transport error")
                if resp.status_code >= 400:
                    _, clean_msg = _extract_http_error_kind_and_msg(resp.status_code, resp.text)
                    return _err_return(
                        f"HTTP {resp.status_code}: {clean_msg}",
                        not_runnable=_is_context_overflow_error(resp.status_code, resp.text),
                    )
                try:
                    data = resp.json()
                except Exception as exc:
                    if error_logger is not None:
                        error_logger.log_once("JSONDecodeError", "JSON", str(exc))
                    return _err_return(f"JSONDecodeError: {exc}")
                last_finish_reason = data.get("stop_reason")
                usage = data.get("usage") or {}
                total_prompt_tok += int(usage.get("input_tokens", 0))
                total_completion_tok += int(usage.get("output_tokens", 0))

                blocks = data.get("content") or []
                tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
                text_parts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
                final_text = "\n".join(text_parts).strip()

                if last_finish_reason == "max_tokens" or not tool_uses or not allow_tools:
                    break

                messages.append({"role": "assistant", "content": blocks})
                tool_results: list[dict[str, Any]] = []
                for tu in tool_uses:
                    inp = tu.get("input") or {}
                    out_str = _run_tool(inp)
                    tool_calls_log.append(
                        {
                            "tool": tu.get("name"),
                            "args": inp,
                            "returned_tokens": count_tokens(out_str, enc),
                            "result_preview": out_str[:300],
                        }
                    )
                    tool_results.append(
                        {"type": "tool_result", "tool_use_id": tu["id"], "content": out_str}
                    )
                messages.append({"role": "user", "content": tool_results})

            return {
                "reply": final_text,
                "error": None,
                "api_error": False,
                "quota_exhausted": False,
                "fatal_error": False,
                "aborted": False,
                "not_runnable": False,
                "truncated": (last_finish_reason in ("max_tokens", "length")),
                "finish_reason": last_finish_reason,
                "prompt_tokens": total_prompt_tok,
                "completion_tokens": total_completion_tok,
                "tool_calls": tool_calls_log,
            }

        # OpenAI-compatible (/v1/chat/completions)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        messages = [
            {"role": "system", "content": eff_system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        final_text = ""

        for _ in range(eff_max_tool_turns + 1):
            body = {
                "model": model,
                "max_tokens": max_output_tokens,
                "messages": messages,
            }
            if not re.match(r"^o[134](-|$)", model.strip().lower()):
                body["temperature"] = temperature
            if allow_tools:
                body["tools"] = [openai_tool]
                body["tool_choice"] = "auto"
            resp, net_err, stop_reason = _post_with_retry(
                client,
                f"{base_url}/chat/completions",
                headers=headers,
                body=body,
                error_logger=error_logger,
                stop_event=stop_event,
            )
            if stop_reason == "quota_exhausted":
                return _err_return(net_err or "Quota exhausted", quota_exhausted=True)
            if stop_reason == "fatal_error":
                return _err_return(net_err or "Fatal HTTP error", fatal_error=True)
            if stop_reason == "aborted":
                return _err_return(net_err or "Aborted", aborted=True)
            if net_err is not None or resp is None:
                return _err_return(net_err or "Transport error")
            if resp.status_code >= 400:
                _, clean_msg = _extract_http_error_kind_and_msg(resp.status_code, resp.text)
                return _err_return(
                    f"HTTP {resp.status_code}: {clean_msg}",
                    not_runnable=_is_context_overflow_error(resp.status_code, resp.text),
                )
            try:
                data = resp.json()
            except Exception as exc:
                if error_logger is not None:
                    error_logger.log_once("JSONDecodeError", "JSON", str(exc))
                return _err_return(f"JSONDecodeError: {exc}")
            usage = data.get("usage") or {}
            total_prompt_tok += int(usage.get("prompt_tokens", 0))
            total_completion_tok += int(usage.get("completion_tokens", 0))

            choice0 = (data.get("choices") or [{}])[0]
            last_finish_reason = choice0.get("finish_reason")
            msg = choice0.get("message") or {}
            final_text = (msg.get("content") or "").strip()
            tcs = msg.get("tool_calls") or []
            if last_finish_reason == "length" or not tcs or not allow_tools:
                break

            messages.append(msg)
            for tc in tcs:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                out_str = _run_tool(args)
                tool_calls_log.append(
                    {
                        "tool": fn.get("name"),
                        "args": args,
                        "returned_tokens": count_tokens(out_str, enc),
                        "result_preview": out_str[:300],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": out_str,
                    }
                )

        return {
            "reply": final_text,
            "error": None,
            "api_error": False,
            "quota_exhausted": False,
            "fatal_error": False,
            "aborted": False,
            "not_runnable": False,
            "truncated": (last_finish_reason in ("length", "max_tokens")),
            "finish_reason": last_finish_reason,
            "prompt_tokens": total_prompt_tok,
            "completion_tokens": total_completion_tok,
            "tool_calls": tool_calls_log,
        }


# ---------------------------------------------------------------------------
# 7. Dry-Run Audit, Pre-Flight Cost Estimate & Live Report (Tables A, B, C + Verdicts)
# ---------------------------------------------------------------------------


def compute_majority_guess_by_template(
    questions: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute exact majority-answer guess rate per template directly from the evaluated questions."""
    out: dict[str, dict[str, Any]] = {}
    for t in TEMPLATE_ORDER:
        t_qs = [q for q in questions if q["template"] == t]
        if not t_qs:
            out[t] = {"count": 0, "majority_count": 0, "rate_pct": None, "majority_value": None}
            continue
        ctr = Counter(str(q["ground_truth"]) for q in t_qs)
        maj_val, maj_cnt = ctr.most_common(1)[0]
        out[t] = {
            "count": len(t_qs),
            "majority_count": maj_cnt,
            "rate_pct": round(100.0 * maj_cnt / len(t_qs), 1),
            "majority_value": maj_val,
        }
    return out


def _table_a_col_header(t: str) -> str:
    if t in UNINFORMATIVE_TEMPLATES:
        return f"{t}*"
    if t in THIN_TEMPLATES:
        return f"{t}†"
    return t


def _format_table_a_header_and_majority_row(
    questions: list[dict[str, Any]],
    *,
    scope_label: str,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Build Table A's header and top `0. Majority guess (baseline)` row."""
    maj = compute_majority_guess_by_template(questions)
    cols = [_table_a_col_header(t) for t in TEMPLATE_ORDER]
    lines = [
        f"| Condition ({scope_label}) | " + " | ".join(cols) + " |",
        "| :--- | " + " | ".join(":---:" for _ in cols) + " |",
    ]
    maj_cells = [
        f"{maj[t]['rate_pct']:.1f}%" if maj[t]["rate_pct"] is not None else "n/a"
        for t in TEMPLATE_ORDER
    ]
    lines.append("| **0. Majority guess (baseline)** | " + " | ".join(maj_cells) + " |")
    return lines, maj


def _table_a_footnote(questions: list[dict[str, Any]]) -> str:
    n_t5 = sum(1 for q in questions if q["template"] == "T5")
    n_t8 = sum(1 for q in questions if q["template"] == "T8")
    return (
        f"> *Notes:* `*T4` and `*T7` are uninformative (excluded from headline verdicts; still shown in Table A). "
        f"`†T5` (n={n_t5}) and `†T8` (n={n_t8}) are thin templates (excluded from headline verdicts). "
        f"Headline verdicts evaluate `{', '.join(HEADLINE_TEMPLATES)}`."
    )


def _is_record_api_error(rec: dict[str, Any]) -> bool:
    return bool(rec.get("api_error")) or (bool(rec.get("error")) and not bool(rec.get("not_runnable")))


def _is_record_completed(rec: dict[str, Any]) -> bool:
    return (not _is_record_api_error(rec)) and (not bool(rec.get("quota_exhausted")))


def load_existing_results_records(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load saved per-condition records from an existing results JSON for --resume."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    raw_recs = data.get("records")
    if not isinstance(raw_recs, dict):
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for ck, lst in raw_recs.items():
        if isinstance(lst, list):
            out[str(ck)] = [r for r in lst if isinstance(r, dict)]
    return out


def _extract_output_means_from_results_data(data: dict[str, Any]) -> dict[str, float]:
    means: dict[str, float] = {}
    summary = data.get("summary")
    if isinstance(summary, dict):
        for ck, stats in summary.items():
            if not isinstance(stats, dict):
                continue
            val = stats.get("mean_output_tokens_per_q")
            run_n = stats.get("runnable_per_repeat", 0)
            if isinstance(val, (int, float)) and val > 0 and run_n > 0:
                means[str(ck)] = float(val)
    records = data.get("records")
    if isinstance(records, dict):
        for ck, lst in records.items():
            if str(ck) in means or not isinstance(lst, list):
                continue
            comp_vals = [
                int(r.get("completion_tokens", 0))
                for r in lst
                if isinstance(r, dict) and not r.get("not_runnable") and not _is_record_api_error(r)
            ]
            if comp_vals:
                means[str(ck)] = float(statistics.mean(comp_vals))
    return means


def load_last_output_token_means(results_out: Path) -> tuple[dict[str, float], Path | None]:
    """Load per-condition mean output tokens/Q from results_out (if present) or the latest qa_results*.json."""
    candidates: list[Path] = []
    if results_out.exists():
        candidates.append(results_out)
    if results_out.parent.exists():
        others = [
            p
            for p in results_out.parent.glob("qa_results*.json")
            if p.is_file() and p != results_out
        ]
        others.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        candidates.extend(others)
    for cand in candidates:
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        means = _extract_output_means_from_results_data(data)
        if means:
            return means, cand
    return {}, None


def estimate_input_tokens_per_condition(
    questions: list[dict[str, Any]],
    bundles: dict[str, StreamBundle],
    enc: tiktoken.Encoding,
    *,
    repeats_c2_to_6: int,
    context_limit: int,
    raw_questions: list[dict[str, Any]] | None = None,
    system_prompt: str = SYSTEM_PROMPT,
    selected_conditions: list[tuple[str, str]] | None = None,
    existing_records: dict[str, list[dict[str, Any]]] | None = None,
    output_token_means: dict[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    sys_tok = count_tokens(system_prompt, enc)
    cond_list = selected_conditions if selected_conditions is not None else list(CONDITIONS)
    est: dict[str, dict[str, Any]] = {}
    for cond_key, _ in cond_list:
        reps = 1 if cond_key == "raw_csv" else repeats_c2_to_6
        active_qs = raw_questions if (cond_key == "raw_csv" and raw_questions is not None) else questions
        completed_keys: set[tuple[int, str]] = set()
        if existing_records and cond_key in existing_records:
            for rec in existing_records[cond_key]:
                if _is_record_completed(rec):
                    completed_keys.add((int(rec.get("repeat", 0)), str(rec.get("id", ""))))

        runnable_q = 0
        not_runnable_q = 0
        remaining_calls = 0
        skipped_resume = 0
        rem_input_tok = 0
        for q in active_qs:
            prompt = build_condition_prompt(cond_key, q, bundles)
            p_tok = sys_tok + count_tokens(prompt, enc)
            if cond_key == "raw_csv" and (p_tok + 512 > context_limit):
                not_runnable_q += 1
                continue
            runnable_q += 1
            for rep in range(1, reps + 1):
                if (rep, q["id"]) in completed_keys:
                    skipped_resume += 1
                else:
                    remaining_calls += 1
                    rem_input_tok += p_tok

        mean_out = output_token_means.get(cond_key) if output_token_means else None
        est_out_total = int(round(mean_out * remaining_calls)) if mean_out is not None else None
        est[cond_key] = {
            "repeats": reps,
            "target_questions": len(active_qs),
            "runnable_questions": runnable_q,
            "not_runnable_questions": not_runnable_q,
            "remaining_calls": remaining_calls,
            "skipped_resume_calls": skipped_resume,
            "est_input_tokens_total": rem_input_tok,
            "mean_output_tokens_per_q": round(mean_out, 1) if mean_out is not None else None,
            "est_output_tokens_total": est_out_total,
        }
    return est


def format_dry_run_report(
    questions: list[dict[str, Any]],
    skips: list[dict[str, str]],
    bundles: dict[str, StreamBundle],
    enc: tiktoken.Encoding,
    context_limit: int,
    *,
    raw_questions: list[dict[str, Any]] | None = None,
    scope_label: str = "full key",
    prompt_variant: str = "strict_decline",
    results_out: Path | None = None,
    selected_conditions: list[tuple[str, str]] | None = None,
    repeats_c2_to_8: int = 3,
    existing_records: dict[str, list[dict[str, Any]]] | None = None,
    output_token_means: dict[str, float] | None = None,
    output_means_source: Path | None = None,
) -> str:
    lines: list[str] = []
    cond_list = selected_conditions if selected_conditions is not None else list(CONDITIONS)
    counts = {t: sum(1 for q in questions if q["template"] == t) for t in TEMPLATE_ORDER}
    skip_counts = {t: sum(1 for s in skips if s["template"] == t) for t in TEMPLATE_ORDER}
    system_prompt = SYSTEM_PROMPTS[prompt_variant]

    lines.append(
        f"### Locked Templated Answer Key Summary ({len(questions)} questions across ALL {len(bundles)} REAL NAB holdout streams; prompt_variant=`{prompt_variant}`)"
    )
    lines.append("")
    lines.append("| Template | Questions | Skipped | Majority-Answer Rate | Majority Label / Value | Description |")
    lines.append("| :--- | :---: | :---: | :---: | :--- | :--- |")
    desc = {
        "T1": "Extreme timing (unique highest & lowest value dates)",
        "T2": "Labelled event extremum (max/min per NAB window, ±5%)",
        "T3": "End state (median last 10% vs median first 20%, ±10% band)",
        "T4": "Net change (signed median diff; tol=max(15%|truth|, 5% IQR)) [uninformative]",
        "T5": "Ordinary period (3rd full calendar week mean, no overlap, ±10%) [thin]",
        "T6": "Absence (longest inter-window gap middle third vs 99.9th pct, yes/no)",
        "T7": "Banded crossings above 99th pct [uninformative; dominated by 99th-pct construction]",
        "T8": "Cross-stream (groups of 4 per real NAB folder: largest max/median) [thin]",
    }
    maj = compute_majority_guess_by_template(questions)
    for t in TEMPLATE_ORDER:
        m = maj[t]
        if m["rate_pct"] is not None:
            maj_rate = f"{m['rate_pct']:.1f}% ({m['majority_count']}/{m['count']})"
            maj_lbl = f"`{m['majority_value']}`"
        else:
            maj_rate = "n/a"
            maj_lbl = "n/a"
        lines.append(f"| **{_table_a_col_header(t)}** | {counts[t]} | {skip_counts[t]} | {maj_rate} | {maj_lbl} | {desc[t]} |")
    lines.append(f"| **TOTAL** | **{len(questions)}** | **{len(skips)}** | — | — | Locked at `{DEFAULT_ANSWER_KEY_PATH}` |")
    lines.append("")

    # Table A preview with 0. Majority guess (baseline) row & selected conditions
    lines.append("### Table A Preview (Strict Accuracy: Truncated & Declined = Wrong; API Errors Excluded)")
    lines.append("")
    tbl_a_lines, _ = _format_table_a_header_and_majority_row(questions, scope_label=scope_label)
    lines.extend(tbl_a_lines)
    for _, clbl in cond_list:
        lines.append(f"| **{clbl}** | " + " | ".join("*(dry-run)*" for _ in TEMPLATE_ORDER) + " |")
    lines.append("")
    lines.append(_table_a_footnote(questions))
    lines.append("")

    # Table B header preview showing Declined, Truncated, Strict Accuracy, and separate Input/Output token columns
    lines.append("### Table B Header Preview")
    lines.append("")
    lines.append(
        "| Condition | Runnable Qs | Truncated | Declined | Strict Accuracy | Mean Input Tok / Q | Mean Output Tok / Q | Mean Total Tok / Q | Tokens / Correct Answer |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, clbl in cond_list:
        lines.append(f"| **{clbl}** | *(dry-run)* | — | — | — | — | — | — | — |")
    lines.append("")

    # Token parity across Conditions 2, 4, 5, 6, 8 on all real holdout streams
    c1_t = [b.raw_tokens for b in bundles.values()]
    c2_t = [b.packet_tokens for b in bundles.values()]
    c4_t = [b.downsampled_tokens for b in bundles.values()]
    c5_t = [b.bucketed_tokens for b in bundles.values()]
    c6_t = [b.drift_plus_ds_tokens for b in bundles.values()]
    c8_t = [b.hybrid_tokens for b in bundles.values()]

    def _parity_stats(other: list[int]) -> tuple[float, float, int]:
        diffs = [o - p for o, p in zip(other, c2_t)]
        return statistics.mean(other), statistics.mean(diffs), max(abs(d) for d in diffs)

    m4, d4, mx4 = _parity_stats(c4_t)
    m5, d5, mx5 = _parity_stats(c5_t)
    m6, d6, mx6 = _parity_stats(c6_t)
    m8, d8, mx8 = _parity_stats(c8_t)

    lines.append(f"### Exact Token Parity Across All {len(bundles)} Real Holdout Streams (`tiktoken:{enc.name}`)")
    lines.append("")
    lines.append("| Condition | Mean Tokens / Stream | Mean Diff vs C2 | Max |Diff| vs C2 |")
    lines.append("| :--- | :---: | :---: | :---: |")
    lines.append(f"| **1. Raw CSV** | {statistics.mean(c1_t):,.1f} | — | — |")
    lines.append(f"| **2. Compact packet only** | {statistics.mean(c2_t):,.1f} | 0.0 | 0 |")
    lines.append(f"| **4. Uniformly downsampled CSV** | {m4:,.1f} | {d4:+.1f} | {mx4} |")
    lines.append(f"| **5. Bucketed aggregates (min/mean/max)** | {m5:,.1f} | {d5:+.1f} | {mx5} |")
    lines.append(f"| **6. STREAM+DRIFT + downsampled** | {m6:,.1f} | {d6:+.1f} | {mx6} |")
    lines.append(f"| **8. Hybrid: DRIFT+WIN+buckets (post-hoc design)** | {m8:,.1f} | {d8:+.1f} | {mx8} |")
    lines.append("")

    est = estimate_input_tokens_per_condition(
        questions,
        bundles,
        enc,
        repeats_c2_to_6=repeats_c2_to_8,
        context_limit=context_limit,
        raw_questions=raw_questions,
        system_prompt=system_prompt,
        selected_conditions=cond_list,
        existing_records=existing_records,
        output_token_means=output_token_means,
    )
    raw_cap_note = (
        f"; C1 `--raw-limit={len(raw_questions)}`"
        if (raw_questions is not None and len(raw_questions) < len(questions))
        else ""
    )
    out_src_note = (
        f"; output means from `{output_means_source.name}`"
        if output_means_source is not None
        else "; no prior results file for output estimate"
    )
    lines.append(
        f"### Estimated Live Run Tokens ({len(questions)} active questions{raw_cap_note}; C1×1, C2-8×{repeats_c2_to_8}; context limit={context_limit:,}{out_src_note})"
    )
    lines.append("")
    lines.append(
        "| Condition | Repeats | Target Qs | Runnable Qs | Remaining Calls | Est. Input Tokens | Est. Output Tokens |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    tot_in = 0
    tot_out = 0
    any_out = False
    for ck, clbl in cond_list:
        e = est[ck]
        tot_in += e["est_input_tokens_total"]
        note = " (+tool round trips)" if ck in TOOL_CONDITION_KEYS else ""
        if e["est_output_tokens_total"] is not None:
            any_out = True
            tot_out += e["est_output_tokens_total"]
            out_str = f"{e['est_output_tokens_total']:,} ({e['mean_output_tokens_per_q']:,.1f}/Q)"
        else:
            out_str = "n/a"
        rem_str = (
            f"{e['remaining_calls']} (skip {e['skipped_resume_calls']})"
            if e["skipped_resume_calls"] > 0
            else f"{e['remaining_calls']}"
        )
        run_str = (
            f"{e['runnable_questions']} ({e['not_runnable_questions']} nr)"
            if e["not_runnable_questions"] > 0
            else f"{e['runnable_questions']}"
        )
        lines.append(
            f"| {clbl} | {e['repeats']} | {e['target_questions']} | {run_str} | {rem_str} | "
            f"{e['est_input_tokens_total']:,}{note} | {out_str} |"
        )
    tot_out_str = f"{tot_out:,}" if any_out else "n/a"
    lines.append(f"| **TOTAL** | — | — | — | — | **{tot_in:,}** | **{tot_out_str}** |")
    lines.append("")
    lines.append("### Conditions 9, 10 & 11 Tool Schema (`exact_aggregate`; budget: 6 calls/question)")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(EXACT_AGG_TOOL_OPENAI, indent=2))
    lines.append("```")
    lines.append("")
    if results_out is not None:
        lines.append(f"Default live output path: `{results_out}`")
    lines.append(
        "Grader & contract self-test: PASSED (all locked GTs, decline `{\"answer\": null}` = wrong, "
        "C3/C7 3-call/4k-token budget, C7 time-range-only no-window_id contract, C8 hybrid parity, "
        "C9/C10/C11 exact_aggregate 9 ops + 6-call budget + argument-error classifier + C11 metadata-only prompt, stratified `--limit`)."
    )
    lines.append("No LLM API key configured (or `--dry-run` requested): no accuracy numbers reported.")
    return "\n".join(lines)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.mean(vals), statistics.stdev(vals)


def _summarize_condition_records(
    records: list[dict[str, Any]],
    *,
    label: str,
    reps: int,
    target_per_repeat: int,
    allowed_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Compute STRICT accuracy (truncated & declined = wrong; API errors & not_runnable excluded)."""
    filtered = [r for r in records if allowed_ids is None or r["id"] in allowed_ids]
    rep_overall_accs: list[float] = []
    rep_headline_accs: list[float] = []
    rep_tpl_accs: dict[str, list[float]] = {t: [] for t in TEMPLATE_ORDER}

    total_input_tokens = 0
    total_output_tokens = 0
    total_correct = 0
    total_runnable = 0
    total_truncated = 0
    total_declined = 0
    total_not_runnable = 0
    total_api_errors = 0

    for rep in range(1, reps + 1):
        rep_recs = [r for r in filtered if r["repeat"] == rep]
        runnable_n = 0
        correct_n = 0
        head_runnable = 0
        head_correct = 0
        tpl_runnable: dict[str, int] = defaultdict(int)
        tpl_correct: dict[str, int] = defaultdict(int)

        for rec in rep_recs:
            if rec.get("not_runnable"):
                total_not_runnable += 1
                continue
            if _is_record_api_error(rec):
                total_api_errors += 1
                continue  # Never count API errors as wrong answers
            runnable_n += 1
            total_runnable += 1
            total_input_tokens += int(rec["prompt_tokens"])
            total_output_tokens += int(rec["completion_tokens"])
            tpl_runnable[rec["template"]] += 1
            if rec["template"] in HEADLINE_TEMPLATES:
                head_runnable += 1
            if rec.get("truncated"):
                total_truncated += 1
                continue  # Strict accuracy: stays in denominator, counts as wrong
            if rec.get("declined"):
                total_declined += 1
                continue  # Strict accuracy: stays in denominator, counts as wrong
            if rec["correct"]:
                correct_n += 1
                total_correct += 1
                tpl_correct[rec["template"]] += 1
                if rec["template"] in HEADLINE_TEMPLATES:
                    head_correct += 1

        if runnable_n > 0:
            rep_overall_accs.append(100.0 * correct_n / runnable_n)
        if head_runnable > 0:
            rep_headline_accs.append(100.0 * head_correct / head_runnable)
        for t in TEMPLATE_ORDER:
            if tpl_runnable[t] > 0:
                rep_tpl_accs[t].append(100.0 * tpl_correct[t] / tpl_runnable[t])

    ov_mean, ov_std = _mean_std(rep_overall_accs)
    hd_mean, hd_std = _mean_std(rep_headline_accs)
    total_tokens = total_input_tokens + total_output_tokens
    mean_in = (total_input_tokens / total_runnable) if total_runnable > 0 else 0.0
    mean_out = (total_output_tokens / total_runnable) if total_runnable > 0 else 0.0
    mean_tot = mean_in + mean_out
    tok_per_correct = (total_tokens / total_correct) if total_correct > 0 else float("inf")
    trunc_pct = (100.0 * total_truncated / total_runnable) if total_runnable > 0 else 0.0
    decl_pct = (100.0 * total_declined / total_runnable) if total_runnable > 0 else 0.0

    tpl_summary: dict[str, dict[str, float | None]] = {}
    for t in TEMPLATE_ORDER:
        if rep_tpl_accs[t]:
            tm, ts_ = _mean_std(rep_tpl_accs[t])
            tpl_summary[t] = {"mean": round(tm, 2), "std": round(ts_, 2)}
        else:
            tpl_summary[t] = {"mean": None, "std": None}

    return {
        "label": label,
        "repeats": reps,
        "target_per_repeat": target_per_repeat,
        "runnable_per_repeat": total_runnable // reps if reps else 0,
        "evaluated_total": total_runnable,
        "not_runnable_per_repeat": total_not_runnable // reps if reps else 0,
        "api_errors_total": total_api_errors,
        "truncated_total": total_truncated,
        "truncated_pct": round(trunc_pct, 2),
        "declined_total": total_declined,
        "declined_pct": round(decl_pct, 2),
        "overall_mean_acc": round(ov_mean, 2),
        "overall_std_acc": round(ov_std, 2),
        "headline_mean_acc": round(hd_mean, 2),
        "headline_std_acc": round(hd_std, 2),
        "by_template": tpl_summary,
        "mean_input_tokens_per_q": round(mean_in, 1),
        "mean_output_tokens_per_q": round(mean_out, 1),
        "mean_total_tokens_per_q": round(mean_tot, 1),
        "tokens_per_correct_answer": round(tok_per_correct, 1) if math.isfinite(tok_per_correct) else None,
    }


def _compute_tool_usage_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Strict accuracy split with vs. without `inspect_window` call (API errors excluded)."""
    runnable = [r for r in records if not r.get("not_runnable") and not _is_record_api_error(r)]
    called = [r for r in runnable if len(r.get("tool_calls") or []) > 0]
    not_called = [r for r in runnable if len(r.get("tool_calls") or []) == 0]
    call_share = (100.0 * len(called) / len(runnable)) if runnable else 0.0
    acc_called = (
        (100.0 * sum(1 for r in called if r["correct"] and not r["truncated"] and not r.get("declined")) / len(called))
        if called
        else None
    )
    acc_not_called = (
        (
            100.0
            * sum(1 for r in not_called if r["correct"] and not r["truncated"] and not r.get("declined"))
            / len(not_called)
        )
        if not_called
        else None
    )
    return {
        "total_evals": len(runnable),
        "called_count": len(called),
        "call_share_pct": round(call_share, 2),
        "acc_when_called_pct": round(acc_called, 2) if acc_called is not None else None,
        "acc_when_not_called_pct": round(acc_not_called, 2) if acc_not_called is not None else None,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


VERDICT_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("c3_vs_c7", "packet_plus_inspect", "bucketed_plus_inspect"),
    ("c2_vs_c5", "compact_packet", "bucketed_aggregates"),
    ("c2_vs_c6", "compact_packet", "drift_plus_downsample"),
    ("c3_vs_c6", "packet_plus_inspect", "drift_plus_downsample"),
)
TOOL_CEILING_VERDICT_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("c9_vs_c10", "bucketed_exact_aggregate", "packet_exact_aggregate"),
    ("c10_vs_c3", "packet_exact_aggregate", "packet_plus_inspect"),
    ("c10_vs_c11", "packet_exact_aggregate", "metadata_exact_aggregate"),
    ("c9_vs_c11", "bucketed_exact_aggregate", "metadata_exact_aggregate"),
)
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0


def _mcnemar_exact_pvalue(n10: int, n01: int) -> float:
    """Exact two-sided binomial McNemar p-value (overflow-safe via lgamma)."""
    m = n10 + n01
    if m == 0:
        return 1.0
    k = min(n10, n01)
    log2 = math.log(2.0)
    lg_m1 = math.lgamma(m + 1)
    tail = sum(
        math.exp(lg_m1 - math.lgamma(i + 1) - math.lgamma(m - i + 1) - m * log2)
        for i in range(k + 1)
    )
    return min(1.0, 2.0 * tail)


def _format_pvalue(p: float) -> str:
    if p < 0.0001:
        return "p<0.0001"
    return f"p={p:.4f}"


def compute_paired_verdict_stats(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    *,
    templates: tuple[str, ...] = HEADLINE_TEMPLATES,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Per-question paired bootstrap 95% CI on strict accuracy diff (pp) + exact McNemar's test."""
    tpl_set = set(templates)

    def _per_question_scores(recs: list[dict[str, Any]]) -> dict[str, list[float]]:
        by_q: dict[str, list[float]] = defaultdict(list)
        for r in recs:
            if r.get("template") not in tpl_set:
                continue
            if r.get("not_runnable") or _is_record_api_error(r):
                continue
            ok = bool(r.get("correct")) and (not bool(r.get("truncated"))) and (not bool(r.get("declined")))
            by_q[str(r["id"])].append(1.0 if ok else 0.0)
        return by_q

    sa = _per_question_scores(records_a)
    sb = _per_question_scores(records_b)
    paired_ids = sorted(set(sa.keys()) & set(sb.keys()))
    n_paired = len(paired_ids)
    if n_paired == 0:
        return {
            "n_paired": 0,
            "mean_diff_pp": 0.0,
            "ci_low_pp": 0.0,
            "ci_high_pp": 0.0,
            "includes_zero": True,
            "n_resamples": n_resamples,
            "seed": seed,
            "mcnemar_n10": 0,
            "mcnemar_n01": 0,
            "mcnemar_chi2": 0.0,
            "mcnemar_p": 1.0,
        }

    means_a = [statistics.mean(sa[qid]) for qid in paired_ids]
    means_b = [statistics.mean(sb[qid]) for qid in paired_ids]
    diffs = np.array([(a - b) * 100.0 for a, b in zip(means_a, means_b)], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_paired, size=(n_resamples, n_paired))
    boot_means = diffs[idx].mean(axis=1)
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    includes_zero = bool(ci_low <= 0.0 <= ci_high)

    # Exact McNemar's test on per-question binary outcomes (majority across repeats avoids repeat pseudo-replication)
    n10 = 0
    n01 = 0
    for a_m, b_m in zip(means_a, means_b):
        a_pass = a_m > 0.5
        b_pass = b_m > 0.5
        if a_pass and not b_pass:
            n10 += 1
        elif b_pass and not a_pass:
            n01 += 1
    m = n10 + n01
    chi2 = ((abs(n10 - n01) - 1.0) ** 2 / m) if (m > 0 and abs(n10 - n01) > 1) else 0.0
    p_val = _mcnemar_exact_pvalue(n10, n01)

    return {
        "n_paired": n_paired,
        "mean_diff_pp": round(float(diffs.mean()), 2),
        "ci_low_pp": round(ci_low, 2),
        "ci_high_pp": round(ci_high, 2),
        "includes_zero": includes_zero,
        "n_resamples": n_resamples,
        "seed": seed,
        "mcnemar_n10": n10,
        "mcnemar_n01": n01,
        "mcnemar_chi2": round(chi2, 4),
        "mcnemar_p": round(p_val, 6),
    }


def _compute_argument_error_stats(
    records: list[dict[str, Any]],
    meta_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Separate wrong answers caused by wrong exact_aggregate args (range/op/threshold) from other wrong answers."""
    evaluated = [r for r in records if not r.get("not_runnable") and not _is_record_api_error(r)]
    wrong_recs = [
        r
        for r in evaluated
        if not (bool(r.get("correct")) and not bool(r.get("truncated")) and not bool(r.get("declined")))
    ]
    arg_err_count = 0
    other_wrong_count = 0
    reason_counts = {"range": 0, "op": 0, "threshold": 0}
    arg_error_ids: list[str] = []

    for r in wrong_recs:
        qid = str(r.get("id", ""))
        m = r.get("meta") if isinstance(r.get("meta"), dict) and r.get("meta") else (meta_by_id or {}).get(qid, {})
        cls = classify_exact_aggregate_argument_error(r, meta=m)
        if cls["is_arg_error"]:
            arg_err_count += 1
            arg_error_ids.append(qid)
            for reason in cls["reasons"]:
                if reason in reason_counts:
                    reason_counts[reason] += 1
        else:
            other_wrong_count += 1

    return {
        "evaluated_total": len(evaluated),
        "total_wrong": len(wrong_recs),
        "argument_errors": arg_err_count,
        "other_wrong": other_wrong_count,
        "by_reason": reason_counts,
        "argument_error_ids": arg_error_ids,
    }


def _compute_all_report_summaries(
    all_records: dict[str, list[dict[str, Any]]],
    *,
    question_count: int,
    raw_question_count: int,
    repeats_c2_to_8: int,
    include_verdict_stats: bool = True,
    meta_by_id: dict[str, dict[str, Any]] | None = None,
) -> tuple[
    list[tuple[str, str]],
    dict[str, dict[str, Any]],
    set[str],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any] | None],
    dict[str, dict[str, Any]],
]:
    present_conditions = [(ck, clbl) for ck, clbl in CONDITIONS if ck in all_records and len(all_records[ck]) > 0]
    c_stats: dict[str, dict[str, Any]] = {}
    for ck, clbl in present_conditions:
        recs = all_records[ck]
        if ck == "raw_csv":
            eff_reps = 1
            eff_target = len({r["id"] for r in recs}) or raw_question_count
        else:
            eff_reps = max((int(r.get("repeat", 1)) for r in recs), default=repeats_c2_to_8)
            eff_target = len({r["id"] for r in recs}) or question_count
        c_stats[ck] = _summarize_condition_records(
            recs,
            label=clbl,
            reps=eff_reps,
            target_per_repeat=eff_target,
        )

    matched_ids: set[str] = {
        r["id"]
        for r in all_records.get("raw_csv", [])
        if (not r.get("not_runnable")) and (not r.get("truncated")) and (not _is_record_api_error(r))
    }
    m_n = len(matched_ids)
    m_stats: dict[str, dict[str, Any]] = {}
    if m_n > 0:
        for ck, clbl in present_conditions:
            eff_reps = 1 if ck == "raw_csv" else c_stats[ck]["repeats"]
            m_stats[ck] = _summarize_condition_records(
                all_records[ck],
                label=f"{clbl} [matched n={m_n}]",
                reps=eff_reps,
                target_per_repeat=m_n,
                allowed_ids=matched_ids,
            )

    tc_stats: dict[str, dict[str, Any]] = {}
    for ck in TOOL_CONDITION_KEYS:
        if ck in c_stats:
            tc_stats[ck] = _compute_tool_usage_stats(all_records[ck])

    arg_err_stats: dict[str, dict[str, Any]] = {}
    for ck in EXACT_AGG_CONDITION_KEYS:
        if ck in c_stats:
            arg_err_stats[ck] = _compute_argument_error_stats(all_records[ck], meta_by_id=meta_by_id)

    verdict_stats: dict[str, dict[str, Any] | None] = {}
    if include_verdict_stats:
        for pair_key, ck_a, ck_b in VERDICT_PAIRS:
            if ck_a in c_stats and ck_b in c_stats:
                verdict_stats[pair_key] = compute_paired_verdict_stats(
                    all_records[ck_a],
                    all_records[ck_b],
                    templates=HEADLINE_TEMPLATES,
                    n_resamples=BOOTSTRAP_RESAMPLES,
                    seed=BOOTSTRAP_SEED,
                )
            else:
                verdict_stats[pair_key] = None
        for pair_key, ck_a, ck_b in TOOL_CEILING_VERDICT_PAIRS:
            if ck_a in c_stats and ck_b in c_stats:
                verdict_stats[pair_key] = compute_paired_verdict_stats(
                    all_records[ck_a],
                    all_records[ck_b],
                    templates=HEADLINE_TEMPLATES,
                    n_resamples=BOOTSTRAP_RESAMPLES,
                    seed=BOOTSTRAP_SEED,
                )
                verdict_stats[f"{pair_key}__overall"] = compute_paired_verdict_stats(
                    all_records[ck_a],
                    all_records[ck_b],
                    templates=TEMPLATE_ORDER,
                    n_resamples=BOOTSTRAP_RESAMPLES,
                    seed=BOOTSTRAP_SEED,
                )
            else:
                verdict_stats[pair_key] = None
                verdict_stats[f"{pair_key}__overall"] = None

    return present_conditions, c_stats, matched_ids, m_stats, tc_stats, verdict_stats, arg_err_stats


def _format_benchmark_report(
    *,
    questions: list[dict[str, Any]],
    present_conditions: list[tuple[str, str]],
    cond_stats: dict[str, dict[str, Any]],
    matched_c1_ids: set[str],
    matched_subset_stats: dict[str, dict[str, Any]],
    table_c_stats: dict[str, dict[str, Any]],
    verdict_stats: dict[str, dict[str, Any] | None],
    arg_err_stats: dict[str, dict[str, Any]] | None = None,
    model: str,
    provider: str,
    prompt_variant: str,
    repeats_c2_to_8: int,
    temperature: float,
    max_output_tokens: int,
    raw_subset_n: int | None,
    scope_label: str,
    results_out: Path,
    report_only: bool = False,
) -> str:
    """Render Tables A, B, C and strict-accuracy verdicts with paired bootstrap 95% CIs, McNemar's test, and truncation caveats."""
    lines: list[str] = []
    raw_subset_active = ("raw_csv" in cond_stats) and raw_subset_n is not None and raw_subset_n < len(questions)
    raw_hdr_note = f", C1 raw_limit={raw_subset_n}" if raw_subset_active else ""
    cond_ids_str = ",".join(
        str(idx) for idx, (ck, _) in enumerate(CONDITIONS, start=1) if ck in cond_stats
    )
    mode_tag = " [rebuilt via --report-only]" if report_only else ""
    lines.append(
        f"## QA Benchmark Report{mode_tag} — `{model}` ({provider}, variant=`{prompt_variant}`, conditions={cond_ids_str}, "
        f"{len(questions)} questions{raw_hdr_note}, C1×1 / C2-8×{repeats_c2_to_8}, temp={temperature}, max_out={max_output_tokens})"
    )
    lines.append("")

    # Table A: Majority-guess baseline row at top + Condition × Template STRICT accuracy
    lines.append("### Table A: Strict Accuracy (Mean ± Std %; Truncated & Declined = Wrong; API Errors Excluded) by Condition × Template")
    lines.append("")
    tbl_a_lines, _ = _format_table_a_header_and_majority_row(questions, scope_label=scope_label)
    lines.extend(tbl_a_lines)
    for ck, _ in present_conditions:
        s = cond_stats[ck]
        cells: list[str] = []
        for t in TEMPLATE_ORDER:
            ts_entry = s["by_template"][t]
            if ts_entry["mean"] is None:
                cells.append("n/r")
            elif s["repeats"] == 1:
                cells.append(f"{ts_entry['mean']:.1f}%")
            else:
                cells.append(f"{ts_entry['mean']:.1f}±{ts_entry['std']:.1f}%")
        row_lbl = (
            f"{s['label']} ({raw_subset_n}-Q subset)"
            if (ck == "raw_csv" and raw_subset_active)
            else s["label"]
        )
        lines.append(f"| **{row_lbl}** | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(_table_a_footnote(questions))
    lines.append("")

    # Table B: Strict accuracy, Truncated, Declined, separate Input & Output tokens/Q, tokens/correct + matched C1 subset
    def _format_table_b_row(s: dict[str, Any]) -> str:
        acc_str = (
            f"{s['overall_mean_acc']:.1f}%"
            if s["repeats"] == 1
            else f"{s['overall_mean_acc']:.1f}% ± {s['overall_std_acc']:.1f}%"
        )
        tpc = f"{s['tokens_per_correct_answer']:,.1f}" if s["tokens_per_correct_answer"] is not None else "∞"
        tgt = s["target_per_repeat"]
        notes: list[str] = []
        if s["not_runnable_per_repeat"] > 0:
            notes.append(f"{s['not_runnable_per_repeat']} not runnable")
        if s.get("api_errors_total", 0) > 0:
            notes.append(f"{s['api_errors_total']} api err excl.")
        run_str = f"{s['runnable_per_repeat']}/{tgt}" + (f" ({', '.join(notes)})" if notes else "")
        trunc_str = f"{s['truncated_total']} ({s['truncated_pct']:.1f}%)"
        decl_str = f"{s['declined_total']} ({s['declined_pct']:.1f}%)"
        return (
            f"| **{s['label']}** | {run_str} | {trunc_str} | {decl_str} | {acc_str} | "
            f"{s['mean_input_tokens_per_q']:,.1f} | {s['mean_output_tokens_per_q']:,.1f} | "
            f"{s['mean_total_tokens_per_q']:,.1f} | {tpc} |"
        )

    matched_n = len(matched_c1_ids)
    lines.append("### Table B: Strict Accuracy, Truncation, Declines & Token Efficiency")
    lines.append("")
    lines.append(
        "| Condition | Runnable Qs | Truncated | Declined | Strict Accuracy | Mean Input Tok / Q | Mean Output Tok / Q | Mean Total Tok / Q | Tokens / Correct Answer |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ck, _ in present_conditions:
        lines.append(_format_table_b_row(cond_stats[ck]))
    if matched_n > 0:
        lines.append(
            f"| *— Matched subset: questions where C1 was runnable AND not truncated (exact n={matched_n}) —* | — | — | — | — | — | — | — | — |"
        )
        for ck, _ in present_conditions:
            lines.append(_format_table_b_row(matched_subset_stats[ck]))
    lines.append("")

    # Table C: tool usage & strict accuracy split (C3/C7 inspect_window + C9/C10/C11 exact_aggregate)
    if table_c_stats:
        lines.append("### Table C: Tool Usage & Strict Accuracy Split")
        lines.append("")
        lines.append("| Condition | Called Tool | Strict Acc WITH Call | Strict Acc WITHOUT Call |")
        lines.append("| :--- | :---: | :---: | :---: |")
        for ck in TOOL_CONDITION_KEYS:
            if ck not in table_c_stats:
                continue
            tc = table_c_stats[ck]
            lbl = CONDITION_KEY_TO_LABEL[ck]
            acc_c = f"{tc['acc_when_called_pct']:.1f}%" if tc["acc_when_called_pct"] is not None else "n/a"
            acc_nc = f"{tc['acc_when_not_called_pct']:.1f}%" if tc["acc_when_not_called_pct"] is not None else "n/a"
            lines.append(
                f"| **{lbl}** | {tc['called_count']}/{tc['total_evals']} ({tc['call_share_pct']:.1f}%) | {acc_c} | {acc_nc} |"
            )
        lines.append("")

    # Argument Errors breakdown for Conditions 9, 10 & 11 (separately from other wrong answers)
    if arg_err_stats:
        lines.append("### Argument Errors (Conditions 9, 10 & 11: `exact_aggregate`)")
        lines.append("")
        lines.append(
            "| Condition | Total Wrong | Argument Errors (wrong range/op/threshold) | Other Wrong | By Reason (range / op / threshold) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for ck in EXACT_AGG_CONDITION_KEYS:
            if ck not in arg_err_stats:
                continue
            ae = arg_err_stats[ck]
            br = ae["by_reason"]
            lbl = CONDITION_KEY_TO_LABEL[ck]
            lines.append(
                f"| **{lbl}** | {ae['total_wrong']} | {ae['argument_errors']} | {ae['other_wrong']} | "
                f"{br['range']} / {br['op']} / {br['threshold']} |"
            )
        lines.append("")

    def _beats_templates(cand_key: str, ref_key: str) -> list[str]:
        out: list[str] = []
        for t in HEADLINE_TEMPLATES:
            cm = cond_stats[cand_key]["by_template"][t]["mean"]
            rm = cond_stats[ref_key]["by_template"][t]["mean"]
            if cm is not None and rm is not None and cm > rm:
                out.append(_table_a_col_header(t))
        return out

    def _loses_templates(cand_key: str, ref_key: str) -> list[str]:
        out: list[str] = []
        for t in HEADLINE_TEMPLATES:
            cm = cond_stats[cand_key]["by_template"][t]["mean"]
            rm = cond_stats[ref_key]["by_template"][t]["mean"]
            if cm is not None and rm is not None and cm < rm:
                out.append(_table_a_col_header(t))
        return out

    any_high_trunc = [
        f"{cond_stats[ck]['label']}: {cond_stats[ck]['truncated_pct']:.1f}%"
        for ck, _ in present_conditions
        if cond_stats[ck]["truncated_pct"] > TRUNCATION_WARN_PCT
    ]
    if any_high_trunc:
        lines.append(
            f"> **TRUNCATION CAVEAT:** Conditions exceeding {TRUNCATION_WARN_PCT:.0f}% truncation: {', '.join(any_high_trunc)}. "
            f"Verdicts are still reported on strict accuracy with truncation rates shown beside each comparison."
        )
        lines.append("")

    def _format_pair_verdict(
        *,
        title: str,
        pair_key: str,
        ck_a: str,
        short_a: str,
        desc_a: str,
        ck_b: str,
        short_b: str,
        desc_b: str,
        show_template_splits: bool = True,
    ) -> str:
        missing = [CONDITION_KEY_TO_LABEL[ck] for ck in (ck_a, ck_b) if ck not in cond_stats]
        if missing:
            return f"- **{title}:** SKIPPED (not run: {', '.join(missing)})"

        a_acc = cond_stats[ck_a]["headline_mean_acc"]
        b_acc = cond_stats[ck_b]["headline_mean_acc"]
        ta = cond_stats[ck_a]["truncated_pct"]
        tb = cond_stats[ck_b]["truncated_pct"]
        caveat_lbl = (
            "caveat: >10% truncation"
            if (ta > TRUNCATION_WARN_PCT or tb > TRUNCATION_WARN_PCT)
            else "truncation"
        )
        trunc_str = f"{caveat_lbl}: {short_a}={ta:.1f}%, {short_b}={tb:.1f}%"

        st = verdict_stats.get(pair_key)
        if st is None or st["n_paired"] == 0:
            diff = a_acc - b_acc
            return (
                f"- **{title}:** {short_a} ({desc_a} = {a_acc:.1f}%) vs {short_b} ({desc_b} = {b_acc:.1f}%): "
                f"no paired headline questions ({diff:+.1f} pp; {trunc_str})."
            )

        diff = st["mean_diff_pp"]
        ci_lo = st["ci_low_pp"]
        ci_hi = st["ci_high_pp"]
        p_str = _format_pvalue(st["mcnemar_p"])
        stat_str = (
            f"95% paired bootstrap CI [{ci_lo:+.1f}, {ci_hi:+.1f}] pp "
            f"(n={st['n_paired']}, {st['n_resamples']:,} resamples, seed={st['seed']}); "
            f"McNemar n10={st['mcnemar_n10']}/n01={st['mcnemar_n01']}, chi2={st['mcnemar_chi2']:.2f}, {p_str}"
        )
        tpl_suffix = ""
        if show_template_splits:
            tpl_suffix = (
                f"; {short_a} ahead on: {_beats_templates(ck_a, ck_b) or 'none'}; "
                f"{short_b} ahead on: {_loses_templates(ck_a, ck_b) or 'none'}"
            )
        if st["includes_zero"]:
            return (
                f"- **{title}:** **no significant difference** between {short_a} ({desc_a} = {a_acc:.1f}%) "
                f"and {short_b} ({desc_b} = {b_acc:.1f}%) "
                f"(diff {diff:+.1f} pp; {stat_str}; {trunc_str}{tpl_suffix})."
            )
        relation = "BEATS" if diff > 0 else "LOSES TO"
        return (
            f"- **{title}:** {short_a} ({desc_a} = {a_acc:.1f}%) **{relation}** "
            f"{short_b} ({desc_b} = {b_acc:.1f}%) by {diff:+.1f} pp "
            f"({stat_str}; {trunc_str}{tpl_suffix})."
        )

    lines.append(
        f"### Plain Verdicts (Strict Headline Accuracy on `{', '.join(HEADLINE_TEMPLATES)}`; Excludes Uninformative T4/T7 & Thin T5/T8)"
    )
    lines.append(
        _format_pair_verdict(
            title="With tool (C3 vs C7)",
            pair_key="c3_vs_c7",
            ck_a="packet_plus_inspect",
            short_a="C3",
            desc_a="Compact packet + `inspect_window`",
            ck_b="bucketed_plus_inspect",
            short_b="C7",
            desc_b="Bucketed aggregates + `inspect_window`, time-range only",
        )
    )
    lines.append(
        _format_pair_verdict(
            title="Without tool (C2 vs C5)",
            pair_key="c2_vs_c5",
            ck_a="compact_packet",
            short_a="C2",
            desc_a="Compact packet",
            ck_b="bucketed_aggregates",
            short_b="C5",
            desc_b="Bucketed aggregates",
        )
    )
    lines.append(
        _format_pair_verdict(
            title="Packet vs C6 (C2 vs C6)",
            pair_key="c2_vs_c6",
            ck_a="compact_packet",
            short_a="C2",
            desc_a="Compact packet",
            ck_b="drift_plus_downsample",
            short_b="C6",
            desc_b="`STREAM+DRIFT + downsample`",
        )
    )
    lines.append(
        _format_pair_verdict(
            title="Packet+tool vs C6 (C3 vs C6)",
            pair_key="c3_vs_c6",
            ck_a="packet_plus_inspect",
            short_a="C3",
            desc_a="Compact packet + `inspect_window`",
            ck_b="drift_plus_downsample",
            short_b="C6",
            desc_b="`STREAM+DRIFT + downsample`",
        )
    )

    # Tool-ceiling & no-map control paired verdicts (headline T1,T2,T3,T6 + overall all-Q paired diff)
    def _format_overall_suffix(pair_key: str, ck_a: str, short_a: str, ck_b: str, short_b: str) -> str:
        ov = verdict_stats.get(f"{pair_key}__overall")
        if not ov or ov["n_paired"] == 0:
            return ""
        oa = cond_stats[ck_a]["overall_mean_acc"]
        ob = cond_stats[ck_b]["overall_mean_acc"]
        p_s = _format_pvalue(ov["mcnemar_p"])
        sig_lbl = "no significant difference" if ov["includes_zero"] else ("BEATS" if ov["mean_diff_pp"] > 0 else "LOSES TO")
        return (
            f"\n  - *Overall ({ov['n_paired']}-Q all templates):* "
            f"{short_a}={oa:.1f}% vs {short_b}={ob:.1f}% ({sig_lbl}; diff {ov['mean_diff_pp']:+.1f} pp; "
            f"95% paired bootstrap CI [{ov['ci_low_pp']:+.1f}, {ov['ci_high_pp']:+.1f}] pp "
            f"[10,000 resamples, seed=0]; McNemar n10={ov['mcnemar_n10']}/n01={ov['mcnemar_n01']}, "
            f"chi2={ov['mcnemar_chi2']:.2f}, {p_s})."
        )

    tc_verdict_specs = (
        (
            "c9_vs_c10",
            "Tool ceiling: Bucketed vs Packet (C9 vs C10)",
            "bucketed_exact_aggregate",
            "C9",
            "Map + `exact_aggregate`",
            "packet_exact_aggregate",
            "C10",
            "Packet + `exact_aggregate`",
            False,
        ),
        (
            "c10_vs_c3",
            "Tool ceiling vs inspect_window (C10 vs C3)",
            "packet_exact_aggregate",
            "C10",
            "Packet + `exact_aggregate`",
            "packet_plus_inspect",
            "C3",
            "Compact packet + `inspect_window`",
            False,
        ),
        (
            "c10_vs_c11",
            "Packet map vs No-map control (C10 vs C11)",
            "packet_exact_aggregate",
            "C10",
            "Packet + `exact_aggregate`",
            "metadata_exact_aggregate",
            "C11",
            "Metadata only + `exact_aggregate`",
            True,
        ),
        (
            "c9_vs_c11",
            "Bucketed map vs No-map control (C9 vs C11)",
            "bucketed_exact_aggregate",
            "C9",
            "Map + `exact_aggregate`",
            "metadata_exact_aggregate",
            "C11",
            "Metadata only + `exact_aggregate`",
            True,
        ),
    )
    tc_lines: list[str] = []
    for pk, title, ck_a, sa, da, ck_b, sb, db, only_if_c11 in tc_verdict_specs:
        if only_if_c11 and "metadata_exact_aggregate" not in cond_stats:
            continue
        if ck_a not in cond_stats and ck_b not in cond_stats:
            continue
        line = _format_pair_verdict(
            title=title,
            pair_key=pk,
            ck_a=ck_a,
            short_a=sa,
            desc_a=da,
            ck_b=ck_b,
            short_b=sb,
            desc_b=db,
        )
        if ck_a in cond_stats and ck_b in cond_stats:
            line += _format_overall_suffix(pk, ck_a, sa, ck_b, sb)
        tc_lines.append(line)

    if tc_lines:
        lines.append("")
        lines.append(
            f"### Tool-Ceiling & No-Map Control Verdicts (Headline `{', '.join(HEADLINE_TEMPLATES)}` + Overall All-Q Paired Diff)"
        )
        lines.extend(tc_lines)

    lines.append(
        f"- *Reminder:* Strict accuracy counts truncated and declined (`{{\"answer\": null}}`) as wrong and excludes API errors. "
        f"`T4*` and `T7*` (uninformative) plus `T5†` and `T8†` (thin) are excluded from headline verdicts; "
        f"C8 (post-hoc design), C9/C10 (tool ceiling; not compression baselines), and C11 (no-map control) are kept in Tables A & B for reference."
    )

    lines.append("")
    if report_only:
        lines.append(f"Report rebuilt from `{results_out}` without calling any LLM API.")
    else:
        lines.append(f"Full prompts, replies, grades, and tool traces saved to `{results_out}`.")
    return "\n".join(lines)


def rebuild_report_from_results_file(
    results_path: Path,
    *,
    conditions_filter: list[tuple[str, str]] | None = None,
) -> str:
    """Rebuild the full Markdown report from an existing results JSON file without calling any API."""
    if not results_path.exists():
        raise FileNotFoundError(
            f"Results file not found: {results_path}. "
            f"Pass --results-out <path> or --model <id> [--prompt-variant ...] pointing to an existing results JSON."
        )
    data = json.loads(results_path.read_text(encoding="utf-8"))
    raw_records = data.get("records")
    if not isinstance(raw_records, dict) or not raw_records:
        raise ValueError(f"Results file {results_path} does not contain a non-empty 'records' mapping.")

    all_records: dict[str, list[dict[str, Any]]] = {}
    allowed_keys = {ck for ck, _ in conditions_filter} if conditions_filter is not None else None
    for ck, lst in raw_records.items():
        if allowed_keys is not None and ck not in allowed_keys:
            continue
        if isinstance(lst, list) and lst:
            all_records[str(ck)] = [r for r in lst if isinstance(r, dict)]
    if not all_records:
        raise ValueError(
            f"No matching condition records found in {results_path}"
            + (f" for --conditions filter {sorted(allowed_keys)}." if allowed_keys else ".")
        )

    # Reconstruct evaluated question list from saved records (non-C1 preferred for full set, then union with C1)
    q_by_id: dict[str, dict[str, Any]] = {}
    ordered_c_keys = [ck for ck, _ in CONDITIONS if ck != "raw_csv" and ck in all_records]
    if "raw_csv" in all_records:
        ordered_c_keys.append("raw_csv")
    for ck in ordered_c_keys:
        for r in all_records[ck]:
            qid = str(r.get("id", ""))
            if qid and qid not in q_by_id:
                q_by_id[qid] = {
                    "id": qid,
                    "template": str(r.get("template", "")),
                    "ground_truth": r.get("ground_truth"),
                }
    questions = list(q_by_id.values())

    q_count = int(data.get("question_count") or len(questions))
    raw_limit_val = data.get("raw_limit")
    c1_ids = {str(r.get("id", "")) for r in all_records.get("raw_csv", []) if r.get("id")}
    raw_q_count = int(raw_limit_val) if isinstance(raw_limit_val, int) else (len(c1_ids) or len(questions))
    repeats_c2_to_8 = int(
        data.get("repeats_c2_to_8")
        or data.get("repeats_c2_to_6")
        or max(
            (int(r.get("repeat", 1)) for ck, lst in all_records.items() if ck != "raw_csv" for r in lst),
            default=3,
        )
    )

    meta_by_id: dict[str, dict[str, Any]] = {}
    if DEFAULT_ANSWER_KEY_PATH.exists():
        try:
            ak = json.loads(DEFAULT_ANSWER_KEY_PATH.read_text(encoding="utf-8"))
            for ak_q in ak.get("questions") or []:
                if isinstance(ak_q, dict) and ak_q.get("id"):
                    meta_by_id[str(ak_q["id"])] = ak_q.get("meta") or {}
        except Exception:
            pass

    present_conditions, cond_stats, matched_c1_ids, matched_subset_stats, table_c_stats, verdict_stats, arg_err_stats = (
        _compute_all_report_summaries(
            all_records,
            question_count=q_count,
            raw_question_count=raw_q_count,
            repeats_c2_to_8=repeats_c2_to_8,
            include_verdict_stats=True,
            meta_by_id=meta_by_id,
        )
    )
    scope_label = f"{len(questions)}-Q evaluated set"
    return _format_benchmark_report(
        questions=questions,
        present_conditions=present_conditions,
        cond_stats=cond_stats,
        matched_c1_ids=matched_c1_ids,
        matched_subset_stats=matched_subset_stats,
        table_c_stats=table_c_stats,
        verdict_stats=verdict_stats,
        arg_err_stats=arg_err_stats,
        model=str(data.get("model") or "unknown"),
        provider=str(data.get("provider") or "unknown"),
        prompt_variant=str(data.get("prompt_variant") or "strict_decline"),
        repeats_c2_to_8=repeats_c2_to_8,
        temperature=float(data.get("temperature", 0.0)),
        max_output_tokens=int(data.get("max_output_tokens", 16000)),
        raw_subset_n=(raw_q_count if raw_q_count < len(questions) else None),
        scope_label=scope_label,
        results_out=results_path,
        report_only=True,
    )


def run_live_benchmark(
    *,
    questions: list[dict[str, Any]],
    raw_questions: list[dict[str, Any]],
    bundles: dict[str, StreamBundle],
    provider: str,
    api_key: str,
    base_url: str,
    model: str,
    enc: tiktoken.Encoding,
    repeats_c2_to_8: int,
    temperature: float,
    max_output_tokens: int,
    context_limit: int,
    concurrency: int,
    prompt_variant: str,
    scope_label: str,
    results_out: Path,
    selected_conditions: list[tuple[str, str]] | None = None,
    resume: bool = False,
) -> str:
    """Execute live benchmark concurrently across selected conditions with per-record checkpointing & resume."""
    cond_run_list = selected_conditions if selected_conditions is not None else list(CONDITIONS)
    workers = max(1, int(concurrency))
    system_prompt = SYSTEM_PROMPTS[prompt_variant]
    sys_tok = count_tokens(system_prompt, enc)
    raw_subset_active = len(raw_questions) < len(questions)
    majority_baseline = compute_majority_guess_by_template(questions)
    q_order = {q["id"]: idx for idx, q in enumerate(questions)}
    meta_by_id = {q["id"]: (q.get("meta") or {}) for q in questions}

    # Seed from existing results when --resume is passed (preserves other conditions & skips completed records)
    all_records: dict[str, list[dict[str, Any]]] = {}
    records_by_key: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}
    if resume and results_out.exists():
        loaded = load_existing_results_records(results_out)
        for ck, lst in loaded.items():
            idx_map: dict[tuple[int, str], dict[str, Any]] = {}
            for rec in lst:
                key = (int(rec.get("repeat", 0)), str(rec.get("id", "")))
                # Prefer a completed record if duplicates exist
                if key not in idx_map or _is_record_completed(rec):
                    idx_map[key] = rec
            records_by_key[ck] = idx_map
            all_records[ck] = sorted(
                idx_map.values(),
                key=lambda r: (int(r.get("repeat", 0)), q_order.get(str(r.get("id", "")), 10**9), str(r.get("id", ""))),
            )

    def _save_checkpoint(status: str, *, include_verdict_stats: bool = False) -> tuple[
        list[tuple[str, str]],
        dict[str, dict[str, Any]],
        set[str],
        dict[str, dict[str, Any]],
        dict[str, dict[str, Any]],
        dict[str, dict[str, Any] | None],
        dict[str, dict[str, Any]],
    ]:
        present_conds, c_stats, matched_ids, m_stats, tc_stats, v_stats, arg_err_stats = _compute_all_report_summaries(
            all_records,
            question_count=len(questions),
            raw_question_count=len(raw_questions),
            repeats_c2_to_8=repeats_c2_to_8,
            include_verdict_stats=include_verdict_stats,
            meta_by_id=meta_by_id,
        )
        payload = {
            "task": "lookup",
            "status": status,
            "provider": provider,
            "model": model,
            "prompt_variant": prompt_variant,
            "conditions_requested": [ck for ck, _ in cond_run_list],
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "context_limit": context_limit,
            "question_count": len(questions),
            "raw_limit": len(raw_questions) if raw_subset_active else None,
            "matched_c1_runnable_not_truncated_n": len(matched_ids),
            "matched_c1_ids": sorted(matched_ids),
            "repeats_c1": 1,
            "repeats_c2_to_8": repeats_c2_to_8,
            "headline_templates": list(HEADLINE_TEMPLATES),
            "strict_accuracy_rule": "truncated and declined both count as wrong; API errors excluded",
            "verdict_stats": v_stats,
            "argument_error_breakdown": arg_err_stats,
            "majority_guess_baseline": majority_baseline,
            "summary": c_stats,
            "matched_subset_summary": m_stats,
            "tool_usage_breakdown": tc_stats,
            "records": all_records,
        }
        _atomic_write_json(results_out, payload)
        return present_conds, c_stats, matched_ids, m_stats, tc_stats, v_stats, arg_err_stats

    error_logger = _FirstErrorLogger()
    stop_event = threading.Event()
    quota_exhausted = False
    fatal_error_msg: str | None = None

    for cond_key, cond_label in cond_run_list:
        if quota_exhausted or fatal_error_msg is not None or stop_event.is_set():
            break

        reps = 1 if cond_key == "raw_csv" else repeats_c2_to_8
        if cond_key == "packet_plus_inspect":
            tool_mode: str | None = "full"
        elif cond_key == "bucketed_plus_inspect":
            tool_mode = "time_range"
        elif cond_key in EXACT_AGG_CONDITION_KEYS:
            tool_mode = "exact_aggregate"
        else:
            tool_mode = None
        cond_questions = raw_questions if cond_key == "raw_csv" else questions

        precomputed: list[tuple[dict[str, Any], str, int]] = []
        for q in cond_questions:
            prompt = build_condition_prompt(cond_key, q, bundles)
            precomputed.append((q, prompt, sys_tok + count_tokens(prompt, enc)))

        if cond_key not in records_by_key:
            records_by_key[cond_key] = {}
        if cond_key not in all_records:
            all_records[cond_key] = []

        def _eval_one(rep: int, q: dict[str, Any], prompt: str, est_p_tok: int) -> dict[str, Any]:
            if stop_event.is_set():
                return {
                    "repeat": rep,
                    "id": q["id"],
                    "template": q["template"],
                    "streams": q["streams"],
                    "aborted": True,
                    "api_error": True,
                    "not_runnable": False,
                    "error": "Aborted after fatal/quota stop",
                }
            if cond_key == "raw_csv" and (est_p_tok + 512 > context_limit):
                return {
                    "repeat": rep,
                    "id": q["id"],
                    "template": q["template"],
                    "streams": q["streams"],
                    "meta": q.get("meta") or {},
                    "prompt": prompt,
                    "reply": "",
                    "ground_truth": q["ground_truth"],
                    "parsed": None,
                    "correct": False,
                    "declined": False,
                    "truncated": False,
                    "not_runnable": True,
                    "api_error": False,
                    "quota_exhausted": False,
                    "fatal_error": False,
                    "finish_reason": None,
                    "error": f"Prompt ({est_p_tok} tok) exceeds context limit ({context_limit})",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "tool_calls": [],
                }

            allowed_b = {rel: bundles[rel] for rel in q["streams"]}
            call = _call_llm_single_question(
                provider=provider,
                api_key=api_key,
                base_url=base_url,
                model=model,
                user_prompt=prompt,
                allowed_bundles=allowed_b,
                tool_mode=tool_mode,
                enc=enc,
                temperature=temperature,
                system_prompt=system_prompt,
                max_output_tokens=max_output_tokens,
                error_logger=error_logger,
                stop_event=stop_event,
            )

            if call.get("quota_exhausted") or call.get("fatal_error") or call.get("aborted"):
                return {
                    "repeat": rep,
                    "id": q["id"],
                    "template": q["template"],
                    "streams": q["streams"],
                    "quota_exhausted": bool(call.get("quota_exhausted")),
                    "fatal_error": bool(call.get("fatal_error")),
                    "aborted": bool(call.get("aborted")),
                    "api_error": True,
                    "not_runnable": False,
                    "error": call["error"],
                }

            if call["not_runnable"] and cond_key == "raw_csv":
                return {
                    "repeat": rep,
                    "id": q["id"],
                    "template": q["template"],
                    "streams": q["streams"],
                    "meta": q.get("meta") or {},
                    "prompt": prompt,
                    "reply": "",
                    "ground_truth": q["ground_truth"],
                    "parsed": None,
                    "correct": False,
                    "declined": False,
                    "truncated": False,
                    "not_runnable": True,
                    "api_error": False,
                    "quota_exhausted": False,
                    "fatal_error": False,
                    "finish_reason": None,
                    "error": call["error"],
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "tool_calls": [],
                }

            is_api_err = bool(call.get("api_error") or call["error"])
            is_trunc = False if is_api_err else bool(call.get("truncated", False))
            if is_trunc or is_api_err:
                grade = {"correct": False, "declined": False, "parsed": None}
            else:
                grade = grade_answer(q, call["reply"])

            return {
                "repeat": rep,
                "id": q["id"],
                "template": q["template"],
                "streams": q["streams"],
                "meta": q.get("meta") or {},
                "prompt": prompt,
                "reply": call["reply"],
                "ground_truth": q["ground_truth"],
                "parsed": grade.get("parsed"),
                "correct": (False if (is_trunc or is_api_err) else bool(grade["correct"])),
                "declined": (False if (is_trunc or is_api_err) else bool(grade.get("declined", False))),
                "truncated": is_trunc,
                "not_runnable": False,
                "api_error": is_api_err,
                "quota_exhausted": False,
                "fatal_error": False,
                "finish_reason": call.get("finish_reason"),
                "error": call["error"],
                "prompt_tokens": int(call["prompt_tokens"]),
                "completion_tokens": int(call["completion_tokens"]),
                "tool_calls": call["tool_calls"],
            }

        n_q = len(precomputed)
        log_step = 1 if n_q <= 20 else 10

        for rep in range(1, reps + 1):
            if quota_exhausted or fatal_error_msg is not None or stop_event.is_set():
                break

            t_rep0 = time.monotonic()
            done_cnt = 0
            err_cnt = 0
            nr_cnt = 0
            trunc_cnt = 0
            decl_cnt = 0
            ok_cnt = 0
            tc_cnt = 0
            skipped_cnt = 0

            pending: list[tuple[int, dict[str, Any], str, int]] = []
            for idx, (q, prompt, est_p_tok) in enumerate(precomputed):
                existing = records_by_key[cond_key].get((rep, q["id"]))
                if resume and existing is not None and _is_record_completed(existing):
                    skipped_cnt += 1
                    done_cnt += 1
                    if existing.get("not_runnable"):
                        nr_cnt += 1
                    else:
                        if existing.get("truncated"):
                            trunc_cnt += 1
                        elif existing.get("declined"):
                            decl_cnt += 1
                        elif existing.get("correct"):
                            ok_cnt += 1
                        tc_cnt += len(existing.get("tool_calls") or [])
                else:
                    pending.append((idx, q, prompt, est_p_tok))

            if skipped_cnt > 0:
                print(
                    f"[{cond_label}] rep {rep}/{reps}: skipping {skipped_cnt}/{n_q} already-completed records (--resume)",
                    file=sys.stderr,
                    flush=True,
                )
            if not pending:
                continue

            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_to_idx = {
                    pool.submit(_eval_one, rep, q, prompt, est_p_tok): idx
                    for idx, q, prompt, est_p_tok in pending
                }
                for fut in as_completed(future_to_idx):
                    if fut.cancelled():
                        continue
                    rec = fut.result()
                    if rec.get("quota_exhausted"):
                        quota_exhausted = True
                        stop_event.set()
                        for other_f in future_to_idx:
                            other_f.cancel()
                        continue
                    if rec.get("fatal_error"):
                        if fatal_error_msg is None:
                            fatal_error_msg = str(rec.get("error") or "Fatal HTTP error")
                        stop_event.set()
                        for other_f in future_to_idx:
                            other_f.cancel()
                        continue
                    if rec.get("aborted"):
                        continue

                    # Checkpoint completed/error record immediately on the main thread
                    records_by_key[cond_key][(rep, rec["id"])] = rec
                    all_records[cond_key] = sorted(
                        records_by_key[cond_key].values(),
                        key=lambda r: (
                            int(r.get("repeat", 0)),
                            q_order.get(str(r.get("id", "")), 10**9),
                            str(r.get("id", "")),
                        ),
                    )
                    _save_checkpoint("in_progress", include_verdict_stats=False)

                    done_cnt += 1
                    if rec["not_runnable"]:
                        nr_cnt += 1
                    elif _is_record_api_error(rec):
                        err_cnt += 1
                    else:
                        if rec["truncated"]:
                            trunc_cnt += 1
                        elif rec["declined"]:
                            decl_cnt += 1
                        elif rec["correct"]:
                            ok_cnt += 1
                        tc_cnt += len(rec["tool_calls"])
                    if done_cnt % log_step == 0 or done_cnt == n_q:
                        eval_so_far = done_cnt - nr_cnt - err_cnt
                        acc_so_far = (100.0 * ok_cnt / eval_so_far) if eval_so_far > 0 else 0.0
                        elapsed = time.monotonic() - t_rep0
                        print(
                            f"[{cond_label}] rep {rep}/{reps}: {done_cnt}/{n_q} "
                            f"(strict_acc={acc_so_far:5.1f}%, trunc={trunc_cnt}, decl={decl_cnt}, api_err={err_cnt}, nr={nr_cnt}, tools={tc_cnt}, {elapsed:5.1f}s)",
                            file=sys.stderr,
                            flush=True,
                        )

            if quota_exhausted or fatal_error_msg is not None:
                break

    if quota_exhausted:
        _save_checkpoint("quota_exhausted", include_verdict_stats=False)
        return f"Saved completed progress to `{results_out}`.\n{QUOTA_EXHAUSTED_MSG}"

    if fatal_error_msg is not None:
        _save_checkpoint("fatal_error", include_verdict_stats=False)
        return f"FATAL API ERROR ({fatal_error_msg}). Stopped immediately; saved completed progress to `{results_out}`."

    present_conditions, cond_stats, matched_c1_ids, matched_subset_stats, table_c_stats, verdict_stats, arg_err_stats = (
        _save_checkpoint("completed", include_verdict_stats=True)
    )
    return _format_benchmark_report(
        questions=questions,
        present_conditions=present_conditions,
        cond_stats=cond_stats,
        matched_c1_ids=matched_c1_ids,
        matched_subset_stats=matched_subset_stats,
        table_c_stats=table_c_stats,
        verdict_stats=verdict_stats,
        arg_err_stats=arg_err_stats,
        model=model,
        provider=provider,
        prompt_variant=prompt_variant,
        repeats_c2_to_8=repeats_c2_to_8,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        raw_subset_n=(len(raw_questions) if raw_subset_active else None),
        scope_label=scope_label,
        results_out=results_out,
        report_only=False,
    )


# ---------------------------------------------------------------------------
# 8. Discovery Task (--task discovery; separate from the 239 lookup questions)
# ---------------------------------------------------------------------------

DISCOVERY_VERDICT_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("c2_vs_c5", "compact_packet", "bucketed_aggregates"),
    ("c3_vs_c7", "packet_plus_inspect", "bucketed_plus_inspect"),
)


def build_discovery_questions(bundles: dict[str, StreamBundle]) -> list[dict[str, Any]]:
    """Build 1 discovery question per real holdout stream (sorted), separate from qa_answer_key.json."""
    questions: list[dict[str, Any]] = []
    for idx, rel in enumerate(sorted(bundles.keys()), start=1):
        st = bundles[rel].stream
        windows_iso = [
            {"t_start": w0.strftime(TS_FMT), "t_end": w1.strftime(TS_FMT)}
            for (w0, w1) in st.windows
        ]
        questions.append(
            {
                "id": f"D{idx:03d}",
                "stream": rel,
                "streams": [rel],
                "question": (
                    f"In telemetry stream '{rel}', list up to 5 time ranges in this stream that are most unusual. "
                    f"Return JSON {{\"regions\":[{{\"t_start\":\"YYYY-MM-DD HH:MM:SS\",\"t_end\":\"YYYY-MM-DD HH:MM:SS\"}}, ...]}}."
                ),
                "labelled_windows": windows_iso,
            }
        )
    return questions


def extract_discovery_regions(raw_reply: str) -> tuple[list[dict[str, str]], bool]:
    """Extract `regions` list from JSON reply. Returns (regions_list, found_json)."""
    s = (raw_reply or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()

    def _from_obj(obj: Any) -> list[dict[str, str]] | None:
        if isinstance(obj, dict) and isinstance(obj.get("regions"), list):
            out: list[dict[str, str]] = []
            for item in obj["regions"]:
                if isinstance(item, dict):
                    t0 = item.get("t_start") or item.get("start") or ""
                    t1 = item.get("t_end") or item.get("end") or ""
                    out.append({"t_start": str(t0), "t_end": str(t1)})
                else:
                    out.append({"t_start": "", "t_end": ""})
            return out
        return None

    try:
        parsed = json.loads(s)
        res = _from_obj(parsed)
        if res is not None:
            return res, True
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost JSON object containing "regions"
    for m in re.finditer(r"\{", s):
        start = m.start()
        depth = 0
        for pos in range(start, len(s)):
            ch = s[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    cand = s[start : pos + 1]
                    if '"regions"' in cand:
                        try:
                            parsed = json.loads(cand)
                            res = _from_obj(parsed)
                            if res is not None:
                                return res, True
                        except json.JSONDecodeError:
                            pass
                    break
    return [], False


def score_discovery_regions(
    predicted_regions: list[dict[str, Any]],
    labelled_windows: list[dict[str, str]] | list[tuple[datetime, datetime]],
    *,
    max_regions: int = 5,
) -> dict[str, Any]:
    """Fixed discovery scoring:
    - Regions beyond `max_regions` (5) are ignored.
    - A region is a hit iff its midpoint falls inside a NAB labelled window [w0, w1].
    - At most one hit per labelled window.
    """
    win_dts: list[tuple[datetime, datetime]] = []
    for w in labelled_windows:
        if isinstance(w, dict):
            w0 = _parse_flexible_ts(str(w["t_start"]), is_end=False)
            w1 = _parse_flexible_ts(str(w["t_end"]), is_end=True)
        else:
            w0, w1 = w[0], w[1]
        if w0 > w1:
            w0, w1 = w1, w0
        win_dts.append((w0, w1))

    capped = list(predicted_regions)[:max_regions]
    matched_win_idxs: set[int] = set()
    region_hits: list[bool] = []

    for reg in capped:
        t0_s = str((reg or {}).get("t_start") or "").strip()
        t1_s = str((reg or {}).get("t_end") or "").strip()
        if not t0_s or not t1_s:
            region_hits.append(False)
            continue
        try:
            dt0 = _parse_flexible_ts(t0_s, is_end=False)
            dt1 = _parse_flexible_ts(t1_s, is_end=True)
        except ValueError:
            region_hits.append(False)
            continue
        if dt0 > dt1:
            dt0, dt1 = dt1, dt0
        mid = dt0 + (dt1 - dt0) / 2
        hit_here = False
        for wi, (w0, w1) in enumerate(win_dts):
            if wi in matched_win_idxs:
                continue
            if w0 <= mid <= w1:
                matched_win_idxs.add(wi)
                hit_here = True
                break
        region_hits.append(hit_here)

    hits = len(matched_win_idxs)
    n_pred = len(capped)
    n_win = len(win_dts)
    prec = (hits / n_pred) if n_pred > 0 else 0.0
    rec = (hits / n_win) if n_win > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "hits": hits,
        "n_pred": n_pred,
        "n_windows": n_win,
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
        "region_hits": region_hits,
    }


def compute_wg_discovery_baseline(
    discovery_questions: list[dict[str, Any]],
    bundles: dict[str, StreamBundle],
) -> dict[str, Any]:
    """Score the Windowed Gaussian detector's own top-5 windows by |z| (no LLM)."""
    tot_hits = 0
    tot_pred = 0
    tot_win = 0
    per_stream: dict[str, dict[str, Any]] = {}
    for q in discovery_questions:
        rel = q["stream"]
        b = bundles[rel]
        top5 = sorted(b.windows_by_id.values(), key=lambda w: w["abs_z"], reverse=True)[:5]
        regs = [{"t_start": w["t0"], "t_end": w["t1"]} for w in top5]
        sc = score_discovery_regions(regs, q["labelled_windows"], max_regions=5)
        tot_hits += sc["hits"]
        tot_pred += sc["n_pred"]
        tot_win += sc["n_windows"]
        per_stream[rel] = sc
    p = (tot_hits / tot_pred) if tot_pred > 0 else 0.0
    r = (tot_hits / tot_win) if tot_win > 0 else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {
        "label": "0. Windowed Gaussian top-5 by |z| (no-LLM baseline)",
        "streams": len(discovery_questions),
        "hits": tot_hits,
        "predicted": tot_pred,
        "labelled_windows": tot_win,
        "precision_at_5_pct": round(100.0 * p, 2),
        "recall_at_5_pct": round(100.0 * r, 2),
        "f1_pct": round(100.0 * f1, 2),
        "per_stream": per_stream,
    }


def _summarize_discovery_records(
    records: list[dict[str, Any]],
    *,
    label: str,
    reps: int,
    target_per_repeat: int,
) -> dict[str, Any]:
    """Aggregate precision@5, recall@5, F1, truncation, and tokens across repeats (API errors excluded)."""
    rep_p: list[float] = []
    rep_r: list[float] = []
    rep_f1: list[float] = []
    total_in = 0
    total_out = 0
    total_eval = 0
    total_trunc = 0
    total_api_err = 0
    total_hits = 0
    total_pred = 0
    total_win = 0

    for rep in range(1, reps + 1):
        rep_recs = [r for r in records if int(r.get("repeat", 0)) == rep]
        hits_r = 0
        pred_r = 0
        win_r = 0
        eval_r = 0
        for rec in rep_recs:
            if rec.get("not_runnable"):
                continue
            if _is_record_api_error(rec):
                total_api_err += 1
                continue
            eval_r += 1
            total_eval += 1
            total_in += int(rec.get("prompt_tokens", 0))
            total_out += int(rec.get("completion_tokens", 0))
            win_n = int(rec.get("n_windows", 0))
            win_r += win_n
            total_win += win_n
            if rec.get("truncated"):
                total_trunc += 1
                continue  # Strict: truncated yields 0 hits, 0 predicted (stays in recall denominator)
            h = int(rec.get("hits", 0))
            p = int(rec.get("n_pred", 0))
            hits_r += h
            pred_r += p
            total_hits += h
            total_pred += p
        if eval_r > 0:
            prec = (hits_r / pred_r) if pred_r > 0 else 0.0
            rec_v = (hits_r / win_r) if win_r > 0 else 0.0
            f1_v = (2.0 * prec * rec_v / (prec + rec_v)) if (prec + rec_v) > 0 else 0.0
            rep_p.append(100.0 * prec)
            rep_r.append(100.0 * rec_v)
            rep_f1.append(100.0 * f1_v)

    pm, ps = _mean_std(rep_p)
    rm, rs = _mean_std(rep_r)
    fm, fs = _mean_std(rep_f1)
    mean_in = (total_in / total_eval) if total_eval > 0 else 0.0
    mean_out = (total_out / total_eval) if total_eval > 0 else 0.0
    trunc_pct = (100.0 * total_trunc / total_eval) if total_eval > 0 else 0.0

    return {
        "label": label,
        "repeats": reps,
        "target_per_repeat": target_per_repeat,
        "runnable_per_repeat": total_eval // reps if reps else 0,
        "evaluated_total": total_eval,
        "api_errors_total": total_api_err,
        "truncated_total": total_trunc,
        "truncated_pct": round(trunc_pct, 2),
        "hits_total": total_hits,
        "predicted_total": total_pred,
        "windows_total": total_win,
        "precision_mean_pct": round(pm, 2),
        "precision_std_pct": round(ps, 2),
        "recall_mean_pct": round(rm, 2),
        "recall_std_pct": round(rs, 2),
        "f1_mean_pct": round(fm, 2),
        "f1_std_pct": round(fs, 2),
        "mean_input_tokens_per_q": round(mean_in, 1),
        "mean_output_tokens_per_q": round(mean_out, 1),
        "mean_total_tokens_per_q": round(mean_in + mean_out, 1),
    }


def compute_discovery_f1_bootstrap(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Per-stream paired bootstrap 95% CI on micro-F1 difference (pp), 10,000 resamples, seed 0."""

    def _by_stream(recs: list[dict[str, Any]]) -> dict[str, tuple[float, float, float]]:
        grouped: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
        for r in recs:
            if r.get("not_runnable") or _is_record_api_error(r):
                continue
            sid = str(r.get("id") or r.get("stream") or "")
            w = float(r.get("n_windows", 0))
            if r.get("truncated"):
                grouped[sid].append((0.0, 0.0, w))
            else:
                grouped[sid].append((float(r.get("hits", 0)), float(r.get("n_pred", 0)), w))
        return {
            sid: (
                statistics.mean(x[0] for x in vals),
                statistics.mean(x[1] for x in vals),
                statistics.mean(x[2] for x in vals),
            )
            for sid, vals in grouped.items()
        }

    sa = _by_stream(records_a)
    sb = _by_stream(records_b)
    paired_ids = sorted(set(sa.keys()) & set(sb.keys()))
    n_paired = len(paired_ids)
    if n_paired == 0:
        return {
            "n_paired": 0,
            "f1_diff_pp": 0.0,
            "ci_low_pp": 0.0,
            "ci_high_pp": 0.0,
            "includes_zero": True,
            "n_resamples": n_resamples,
            "seed": seed,
        }

    ha = np.array([sa[k][0] for k in paired_ids], dtype=np.float64)
    pa = np.array([sa[k][1] for k in paired_ids], dtype=np.float64)
    wa = np.array([sa[k][2] for k in paired_ids], dtype=np.float64)
    hb = np.array([sb[k][0] for k in paired_ids], dtype=np.float64)
    pb = np.array([sb[k][1] for k in paired_ids], dtype=np.float64)
    wb = np.array([sb[k][2] for k in paired_ids], dtype=np.float64)

    def _f1_vec(h_sum: np.ndarray, p_sum: np.ndarray, w_sum: np.ndarray) -> np.ndarray:
        prec = np.where(p_sum > 0, h_sum / np.where(p_sum > 0, p_sum, 1.0), 0.0)
        rec = np.where(w_sum > 0, h_sum / np.where(w_sum > 0, w_sum, 1.0), 0.0)
        denom = prec + rec
        return np.where(denom > 0, 2.0 * prec * rec / np.where(denom > 0, denom, 1.0), 0.0) * 100.0

    obs_f1_a = float(_f1_vec(np.array([ha.sum()]), np.array([pa.sum()]), np.array([wa.sum()]))[0])
    obs_f1_b = float(_f1_vec(np.array([hb.sum()]), np.array([pb.sum()]), np.array([wb.sum()]))[0])
    obs_diff = obs_f1_a - obs_f1_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_paired, size=(n_resamples, n_paired))
    boot_f1_a = _f1_vec(ha[idx].sum(axis=1), pa[idx].sum(axis=1), wa[idx].sum(axis=1))
    boot_f1_b = _f1_vec(hb[idx].sum(axis=1), pb[idx].sum(axis=1), wb[idx].sum(axis=1))
    boot_diffs = boot_f1_a - boot_f1_b

    ci_low = float(np.percentile(boot_diffs, 2.5))
    ci_high = float(np.percentile(boot_diffs, 97.5))
    return {
        "n_paired": n_paired,
        "f1_diff_pp": round(obs_diff, 2),
        "ci_low_pp": round(ci_low, 2),
        "ci_high_pp": round(ci_high, 2),
        "includes_zero": bool(ci_low <= 0.0 <= ci_high),
        "n_resamples": n_resamples,
        "seed": seed,
    }


def run_discovery_self_test() -> str:
    """Self-test fixed discovery scoring rules (midpoint in window = 1 hit; 2 regions in 1 window = 1 hit; >5 ignored)."""
    win1 = [{"t_start": "2015-01-05 00:00:00", "t_end": "2015-01-06 00:00:00"}]
    win2 = [
        {"t_start": "2015-01-05 00:00:00", "t_end": "2015-01-06 00:00:00"},
        {"t_start": "2015-01-10 00:00:00", "t_end": "2015-01-11 00:00:00"},
    ]
    # 1) Region midpoint inside window -> 1 hit
    s1 = score_discovery_regions(
        [{"t_start": "2015-01-05 06:00:00", "t_end": "2015-01-05 18:00:00"}], win1
    )
    assert s1["hits"] == 1 and s1["n_pred"] == 1 and s1["f1"] == 1.0, s1

    # 2) Two regions inside ONE window -> 1 hit (at most one hit per window)
    s2 = score_discovery_regions(
        [
            {"t_start": "2015-01-05 02:00:00", "t_end": "2015-01-05 06:00:00"},
            {"t_start": "2015-01-05 14:00:00", "t_end": "2015-01-05 18:00:00"},
        ],
        win1,
    )
    assert s2["hits"] == 1 and s2["n_pred"] == 2 and s2["precision"] == 0.5 and s2["recall"] == 1.0, s2

    # 3) Regions beyond 5 ignored
    six_regs = [
        {"t_start": f"2015-01-0{d} 00:00:00", "t_end": f"2015-01-0{d} 06:00:00"}
        for d in range(1, 5)
    ] + [
        {"t_start": "2015-01-05 06:00:00", "t_end": "2015-01-05 12:00:00"},  # 5th -> hits win1
        {"t_start": "2015-01-10 06:00:00", "t_end": "2015-01-10 12:00:00"},  # 6th -> MUST be ignored
    ]
    s3 = score_discovery_regions(six_regs, win2)
    assert s3["n_pred"] == 5 and s3["hits"] == 1, s3

    # 4) Region outside window -> 0 hits
    s4 = score_discovery_regions(
        [{"t_start": "2015-01-01 00:00:00", "t_end": "2015-01-02 00:00:00"}], win1
    )
    assert s4["hits"] == 0 and s4["f1"] == 0.0, s4

    # 5) JSON extraction sanity check
    regs_ex, found = extract_discovery_regions(
        '```json\n{"regions": [{"t_start": "2015-01-05 06:00:00", "t_end": "2015-01-05 12:00:00"}]}\n```'
    )
    assert found and len(regs_ex) == 1

    # 6) Paired F1 bootstrap sanity check
    rec_a = [{"id": f"D{i:03d}", "hits": 1, "n_pred": 1, "n_windows": 1, "truncated": False} for i in range(10)]
    rec_b = [{"id": f"D{i:03d}", "hits": 0, "n_pred": 1, "n_windows": 1, "truncated": False} for i in range(10)]
    bt_same = compute_discovery_f1_bootstrap(rec_a, rec_a)
    bt_diff = compute_discovery_f1_bootstrap(rec_a, rec_b)
    assert bt_same["includes_zero"] is True and bt_diff["includes_zero"] is False
    return (
        "PASSED (region inside window => 1 hit; two regions in one window => 1 hit [P@5=0.5, R@5=1.0]; "
        "regions beyond 5 ignored [6th window hit excluded]; outside window => 0 hits; paired F1 bootstrap verified)"
    )


def format_discovery_dry_run_report(
    discovery_questions: list[dict[str, Any]],
    bundles: dict[str, StreamBundle],
    enc: tiktoken.Encoding,
    *,
    selected_conditions: list[tuple[str, str]],
    repeats_c2_to_10: int,
    context_limit: int,
    results_out: Path,
    existing_records: dict[str, list[dict[str, Any]]] | None = None,
    output_token_means: dict[str, float] | None = None,
    output_means_source: Path | None = None,
    scoring_selftest_msg: str = "",
) -> str:
    wg_base = compute_wg_discovery_baseline(discovery_questions, bundles)
    tot_wins = sum(len(q["labelled_windows"]) for q in discovery_questions)
    lines: list[str] = [
        f"### Discovery Task Dry-Run Summary ({len(discovery_questions)} real holdout streams, {tot_wins} NAB labelled windows)",
        "",
        "### Discovery Scoreboard Preview (Fixed Scoring: midpoint in window, max 1 hit/window, top-5 cap)",
        "",
        "| Condition | Precision@5 | Recall@5 | F1 | Truncated | Mean Input Tok / Q | Mean Output Tok / Q | Mean Total Tok / Q |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| **{wg_base['label']}** | {wg_base['precision_at_5_pct']:.1f}% ({wg_base['hits']}/{wg_base['predicted']}) | "
            f"{wg_base['recall_at_5_pct']:.1f}% ({wg_base['hits']}/{wg_base['labelled_windows']}) | "
            f"{wg_base['f1_pct']:.1f}% | 0 (0.0%) | 0.0 | 0.0 | 0.0 |"
        ),
    ]
    for _, clbl in selected_conditions:
        lines.append(f"| **{clbl}** | *(dry-run)* | *(dry-run)* | *(dry-run)* | — | — | — | — |")
    lines.append("")

    est = estimate_input_tokens_per_condition(
        discovery_questions,
        bundles,
        enc,
        repeats_c2_to_6=repeats_c2_to_10,
        context_limit=context_limit,
        system_prompt=DISCOVERY_SYSTEM_PROMPT,
        selected_conditions=selected_conditions,
        existing_records=existing_records,
        output_token_means=output_token_means,
    )
    out_src_note = (
        f"; output means from `{output_means_source.name}`"
        if output_means_source is not None
        else "; no prior results file for output estimate"
    )
    lines.append(
        f"### Estimated Discovery Live Run Tokens ({len(discovery_questions)} streams; repeats={repeats_c2_to_10}{out_src_note})"
    )
    lines.append("")
    lines.append("| Condition | Repeats | Remaining Calls | Est. Input Tokens | Est. Output Tokens |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    tot_in = 0
    tot_out = 0
    any_out = False
    for ck, clbl in selected_conditions:
        e = est[ck]
        tot_in += e["est_input_tokens_total"]
        note = " (+tool round trips)" if ck in TOOL_CONDITION_KEYS else ""
        if e["est_output_tokens_total"] is not None:
            any_out = True
            tot_out += e["est_output_tokens_total"]
            out_str = f"{e['est_output_tokens_total']:,} ({e['mean_output_tokens_per_q']:,.1f}/Q)"
        else:
            out_str = "n/a"
        rem_str = (
            f"{e['remaining_calls']} (skip {e['skipped_resume_calls']})"
            if e["skipped_resume_calls"] > 0
            else f"{e['remaining_calls']}"
        )
        lines.append(
            f"| {clbl} | {e['repeats']} | {rem_str} | {e['est_input_tokens_total']:,}{note} | {out_str} |"
        )
    lines.append(f"| **TOTAL** | — | — | **{tot_in:,}** | **{(f'{tot_out:,}' if any_out else 'n/a')}** |")
    lines.append("")
    lines.append("### Conditions 9, 10 & 11 Tool Schema (`exact_aggregate`; budget: 6 calls/question)")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(EXACT_AGG_TOOL_OPENAI, indent=2))
    lines.append("```")
    lines.append("")
    lines.append(f"Discovery questions count: {len(discovery_questions)} (1 per real holdout stream; {tot_wins} labelled windows)")
    lines.append(f"Discovery scoring self-test: {scoring_selftest_msg}")
    lines.append(f"Default discovery output path: `{results_out}`")
    lines.append("No LLM API key configured (or `--dry-run` requested): no LLM discovery scores reported.")
    return "\n".join(lines)


def compute_pooled_discovery_f1_bootstrap(
    model_runs: list[dict[str, Any]],
    cond_a: str,
    cond_b: str,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Pooled multi-model cluster bootstrap 95% CI on F1 difference (pp).

    Resamples STREAMS (e.g. N=31 units), keeping ALL models' results for a given stream
    locked together in every resample (never treating N*M stream-model pairs as independent).
    """

    def _per_stream_agg(recs: list[dict[str, Any]]) -> dict[str, tuple[float, float, float]]:
        grouped: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
        for r in recs:
            if r.get("not_runnable") or _is_record_api_error(r):
                continue
            sid = str(r.get("stream") or r.get("id") or "")
            w = float(r.get("n_windows", 0))
            if r.get("truncated"):
                grouped[sid].append((0.0, 0.0, w))
            else:
                grouped[sid].append((float(r.get("hits", 0)), float(r.get("n_pred", 0)), w))
        return {
            sid: (
                statistics.mean(x[0] for x in vals),
                statistics.mean(x[1] for x in vals),
                statistics.mean(x[2] for x in vals),
            )
            for sid, vals in grouped.items()
        }

    per_model_maps: list[tuple[str, dict[str, tuple[float, float, float]], dict[str, tuple[float, float, float]]]] = []
    common_streams: set[str] | None = None
    for run in model_runs:
        recs = run.get("records") or {}
        if cond_a not in recs or cond_b not in recs:
            continue
        ma = _per_stream_agg(recs[cond_a])
        mb = _per_stream_agg(recs[cond_b])
        both = set(ma.keys()) & set(mb.keys())
        if not both:
            continue
        per_model_maps.append((str(run.get("model") or "unknown"), ma, mb))
        common_streams = both if common_streams is None else (common_streams & both)

    paired_streams = sorted(common_streams or set())
    n_streams = len(paired_streams)
    n_models = len(per_model_maps)
    if n_streams == 0 or n_models < 2:
        return {
            "n_models": n_models,
            "models": [m for m, _, _ in per_model_maps],
            "n_streams": n_streams,
            "f1_a_pooled_pct": 0.0,
            "f1_b_pooled_pct": 0.0,
            "f1_diff_pp": 0.0,
            "ci_low_pp": 0.0,
            "ci_high_pp": 0.0,
            "includes_zero": True,
            "n_resamples": n_resamples,
            "seed": seed,
            "per_model_f1": {},
        }

    def _f1_vec(h_sum: np.ndarray, p_sum: np.ndarray, w_sum: np.ndarray) -> np.ndarray:
        prec = np.where(p_sum > 0, h_sum / np.where(p_sum > 0, p_sum, 1.0), 0.0)
        rec = np.where(w_sum > 0, h_sum / np.where(w_sum > 0, w_sum, 1.0), 0.0)
        denom = prec + rec
        return np.where(denom > 0, 2.0 * prec * rec / np.where(denom > 0, denom, 1.0), 0.0) * 100.0

    # Cluster totals per stream (summing across models for stream i keeps both models together when stream i is drawn)
    ha = np.zeros(n_streams, dtype=np.float64)
    pa = np.zeros(n_streams, dtype=np.float64)
    wa = np.zeros(n_streams, dtype=np.float64)
    hb = np.zeros(n_streams, dtype=np.float64)
    pb = np.zeros(n_streams, dtype=np.float64)
    wb = np.zeros(n_streams, dtype=np.float64)
    per_model_f1: dict[str, dict[str, float]] = {}

    for m_name, ma, mb in per_model_maps:
        m_ha = np.array([ma[s][0] for s in paired_streams], dtype=np.float64)
        m_pa = np.array([ma[s][1] for s in paired_streams], dtype=np.float64)
        m_wa = np.array([ma[s][2] for s in paired_streams], dtype=np.float64)
        m_hb = np.array([mb[s][0] for s in paired_streams], dtype=np.float64)
        m_pb = np.array([mb[s][1] for s in paired_streams], dtype=np.float64)
        m_wb = np.array([mb[s][2] for s in paired_streams], dtype=np.float64)
        ha += m_ha
        pa += m_pa
        wa += m_wa
        hb += m_hb
        pb += m_pb
        wb += m_wb
        fa_m = float(_f1_vec(np.array([m_ha.sum()]), np.array([m_pa.sum()]), np.array([m_wa.sum()]))[0])
        fb_m = float(_f1_vec(np.array([m_hb.sum()]), np.array([m_pb.sum()]), np.array([m_wb.sum()]))[0])
        per_model_f1[m_name] = {
            "f1_a_pct": round(fa_m, 2),
            "f1_b_pct": round(fb_m, 2),
            "diff_pp": round(fa_m - fb_m, 2),
        }

    obs_f1_a = float(_f1_vec(np.array([ha.sum()]), np.array([pa.sum()]), np.array([wa.sum()]))[0])
    obs_f1_b = float(_f1_vec(np.array([hb.sum()]), np.array([pb.sum()]), np.array([wb.sum()]))[0])
    obs_diff = obs_f1_a - obs_f1_b

    # Resample strictly over the N stream clusters (keeping all models' results for a stream together)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_streams, size=(n_resamples, n_streams))
    boot_f1_a = _f1_vec(ha[idx].sum(axis=1), pa[idx].sum(axis=1), wa[idx].sum(axis=1))
    boot_f1_b = _f1_vec(hb[idx].sum(axis=1), pb[idx].sum(axis=1), wb[idx].sum(axis=1))
    boot_diffs = boot_f1_a - boot_f1_b

    ci_low = float(np.percentile(boot_diffs, 2.5))
    ci_high = float(np.percentile(boot_diffs, 97.5))
    return {
        "n_models": n_models,
        "models": [m for m, _, _ in per_model_maps],
        "n_streams": n_streams,
        "f1_a_pooled_pct": round(obs_f1_a, 2),
        "f1_b_pooled_pct": round(obs_f1_b, 2),
        "f1_diff_pp": round(obs_diff, 2),
        "ci_low_pp": round(ci_low, 2),
        "ci_high_pp": round(ci_high, 2),
        "includes_zero": bool(ci_low <= 0.0 <= ci_high),
        "n_resamples": n_resamples,
        "seed": seed,
        "per_model_f1": per_model_f1,
    }


def format_pooled_discovery_comparison(paths: list[Path]) -> str:
    """Format pooled multi-model cluster-bootstrap discovery verdicts across 2+ qa_discovery_*.json files."""
    loaded_runs: list[dict[str, Any]] = []
    for p in paths:
        if not p.exists():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d, dict) and isinstance(d.get("records"), dict):
            loaded_runs.append(d)
    if len(loaded_runs) < 2:
        return ""

    pair_specs = (
        ("Without tool (C2 vs C5)", "compact_packet", "C2", "bucketed_aggregates", "C5"),
        ("With tool (C3 vs C7)", "packet_plus_inspect", "C3", "bucketed_plus_inspect", "C7"),
    )
    bullet_lines: list[str] = []
    for title, ck_a, sa, ck_b, sb in pair_specs:
        res = compute_pooled_discovery_f1_bootstrap(
            loaded_runs, ck_a, ck_b, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
        )
        if res["n_models"] < 2 or res["n_streams"] == 0:
            continue
        models_txt = ", ".join(
            f"`{m.split('/')[-1]}` ({sa}={v['f1_a_pct']:.1f}%, {sb}={v['f1_b_pct']:.1f}%, {v['diff_pp']:+.1f} pp)"
            for m, v in res["per_model_f1"].items()
        )
        ci_txt = (
            f"95% stream-cluster paired bootstrap CI [{res['ci_low_pp']:+.1f}, {res['ci_high_pp']:+.1f}] pp "
            f"({res['n_streams']} stream clusters × {res['n_models']} models kept together per resample, "
            f"{res['n_resamples']:,} resamples, seed={res['seed']})"
        )
        if res["includes_zero"]:
            verdict_head = (
                f"**no significant difference** in pooled F1 between {sa} ({res['f1_a_pooled_pct']:.1f}%) "
                f"and {sb} ({res['f1_b_pooled_pct']:.1f}%) (diff {res['f1_diff_pp']:+.1f} pp)"
            )
        else:
            rel_txt = "BEATS" if res["f1_diff_pp"] > 0 else "LOSES TO"
            verdict_head = (
                f"{sa} ({res['f1_a_pooled_pct']:.1f}%) **{rel_txt}** {sb} ({res['f1_b_pooled_pct']:.1f}%) "
                f"in pooled F1 by {res['f1_diff_pp']:+.1f} pp"
            )
        bullet_lines.append(f"- **Pooled {title}:** {verdict_head} — {ci_txt}. Per-model: {models_txt}.")

    if not bullet_lines:
        return ""
    file_names = ", ".join(f"`{p.name}`" for p in paths if p.exists())
    header = [
        f"### Pooled Multi-Model Discovery Verdicts (Cluster Bootstrap over Streams; files: {file_names})",
        "",
    ]
    return "\n".join(header + bullet_lines)


def _format_discovery_report(
    *,
    wg_baseline: dict[str, Any] | None,
    present_conditions: list[tuple[str, str]],
    cond_stats: dict[str, dict[str, Any]],
    verdict_stats: dict[str, dict[str, Any] | None],
    model: str,
    provider: str,
    stream_count: int,
    repeats: int,
    temperature: float,
    max_output_tokens: int,
    results_out: Path,
    report_only: bool = False,
    pooled_comparison_md: str = "",
) -> str:
    mode_tag = " [rebuilt via --report-only]" if report_only else ""
    cond_ids_str = ",".join(
        str(idx) for idx, (ck, _) in enumerate(CONDITIONS, start=1) if ck in cond_stats
    )
    lines: list[str] = [
        f"## Discovery Benchmark Report{mode_tag} — `{model}` ({provider}, conditions={cond_ids_str}, "
        f"{stream_count} streams, repeats={repeats}, temp={temperature}, max_out={max_output_tokens})",
        "",
        "### Discovery Scoreboard (Midpoint in NAB Labelled Window, Max 1 Hit/Window, Top-5 Cap; API Errors Excluded)",
        "",
        "| Condition | Runnable | Truncated | Precision@5 | Recall@5 | F1 | Mean Input Tok / Q | Mean Output Tok / Q | Mean Total Tok / Q |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    if wg_baseline is not None:
        lines.append(
            f"| **{wg_baseline['label']}** | {wg_baseline['streams']}/{wg_baseline['streams']} | 0 (0.0%) | "
            f"{wg_baseline['precision_at_5_pct']:.1f}% | {wg_baseline['recall_at_5_pct']:.1f}% | "
            f"{wg_baseline['f1_pct']:.1f}% | 0.0 | 0.0 | 0.0 |"
        )
    for ck, _ in present_conditions:
        s = cond_stats[ck]
        if s["repeats"] == 1:
            p_s = f"{s['precision_mean_pct']:.1f}%"
            r_s = f"{s['recall_mean_pct']:.1f}%"
            f_s = f"{s['f1_mean_pct']:.1f}%"
        else:
            p_s = f"{s['precision_mean_pct']:.1f}±{s['precision_std_pct']:.1f}%"
            r_s = f"{s['recall_mean_pct']:.1f}±{s['recall_std_pct']:.1f}%"
            f_s = f"{s['f1_mean_pct']:.1f}±{s['f1_std_pct']:.1f}%"
        err_note = f" ({s['api_errors_total']} api err excl.)" if s.get("api_errors_total", 0) > 0 else ""
        lines.append(
            f"| **{s['label']}** | {s['runnable_per_repeat']}/{s['target_per_repeat']}{err_note} | "
            f"{s['truncated_total']} ({s['truncated_pct']:.1f}%) | {p_s} | {r_s} | {f_s} | "
            f"{s['mean_input_tokens_per_q']:,.1f} | {s['mean_output_tokens_per_q']:,.1f} | "
            f"{s['mean_total_tokens_per_q']:,.1f} |"
        )
    lines.append("")

    any_high_trunc = [
        f"{cond_stats[ck]['label']}: {cond_stats[ck]['truncated_pct']:.1f}%"
        for ck, _ in present_conditions
        if cond_stats[ck]["truncated_pct"] > TRUNCATION_WARN_PCT
    ]
    if any_high_trunc:
        lines.append(
            f"> **TRUNCATION CAVEAT:** Conditions exceeding {TRUNCATION_WARN_PCT:.0f}% truncation: {', '.join(any_high_trunc)}. "
            f"Verdicts are still reported with truncation rates shown beside each comparison."
        )
        lines.append("")

    lines.append("### Discovery Verdicts (Paired Bootstrap 95% CI on F1 Difference; 10,000 Resamples, Seed 0)")
    pair_specs = (
        ("c2_vs_c5", "Without tool (C2 vs C5)", "compact_packet", "C2", "bucketed_aggregates", "C5"),
        ("c3_vs_c7", "With tool (C3 vs C7)", "packet_plus_inspect", "C3", "bucketed_plus_inspect", "C7"),
    )
    for pair_key, title, ck_a, sa, ck_b, sb in pair_specs:
        missing = [CONDITION_KEY_TO_LABEL[ck] for ck in (ck_a, ck_b) if ck not in cond_stats]
        if missing:
            lines.append(f"- **{title}:** SKIPPED (not run: {', '.join(missing)})")
            continue
        fa = cond_stats[ck_a]["f1_mean_pct"]
        fb = cond_stats[ck_b]["f1_mean_pct"]
        ta = cond_stats[ck_a]["truncated_pct"]
        tb = cond_stats[ck_b]["truncated_pct"]
        cav_lbl = "caveat: >10% truncation" if (ta > TRUNCATION_WARN_PCT or tb > TRUNCATION_WARN_PCT) else "truncation"
        trunc_str = f"{cav_lbl}: {sa}={ta:.1f}%, {sb}={tb:.1f}%"
        st = verdict_stats.get(pair_key)
        if not st or st["n_paired"] == 0:
            lines.append(f"- **{title}:** no paired streams ({sa}={fa:.1f}% vs {sb}={fb:.1f}%; {trunc_str}).")
            continue
        diff = st["f1_diff_pp"]
        ci_str = f"95% paired bootstrap CI [{st['ci_low_pp']:+.1f}, {st['ci_high_pp']:+.1f}] pp (n={st['n_paired']}, {st['n_resamples']:,} resamples, seed={st['seed']})"
        if st["includes_zero"]:
            lines.append(
                f"- **{title}:** **no significant difference** in F1 between {sa} ({fa:.1f}%) and {sb} ({fb:.1f}%) "
                f"(diff {diff:+.1f} pp; {ci_str}; {trunc_str})."
            )
        else:
            rel_txt = "BEATS" if diff > 0 else "LOSES TO"
            lines.append(
                f"- **{title}:** {sa} ({fa:.1f}%) **{rel_txt}** {sb} ({fb:.1f}%) in F1 by {diff:+.1f} pp "
                f"({ci_str}; {trunc_str})."
            )
    if pooled_comparison_md:
        lines.append("")
        lines.append(pooled_comparison_md)
    lines.append("")
    if report_only:
        lines.append(f"Discovery report rebuilt from `{results_out}` without calling any LLM API.")
    else:
        lines.append(f"Discovery prompts, predicted regions, scores, and tool traces saved to `{results_out}`.")
    return "\n".join(lines)


def rebuild_discovery_report_from_results_file(
    results_path: Path,
    *,
    conditions_filter: list[tuple[str, str]] | None = None,
    compare_paths: list[Path] | None = None,
) -> str:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    raw_records = data.get("records")
    if not isinstance(raw_records, dict) or not raw_records:
        raise ValueError(f"Discovery results file {results_path} has no 'records'.")
    allowed_keys = {ck for ck, _ in conditions_filter} if conditions_filter is not None else None
    all_records = {
        str(ck): [r for r in lst if isinstance(r, dict)]
        for ck, lst in raw_records.items()
        if isinstance(lst, list) and lst and (allowed_keys is None or ck in allowed_keys)
    }
    present_conditions = [(ck, clbl) for ck, clbl in CONDITIONS if ck in all_records]
    reps_def = int(data.get("repeats") or 1)
    stream_cnt = int(data.get("stream_count") or max((len({r.get("id") for r in v}) for v in all_records.values()), default=0))
    cond_stats: dict[str, dict[str, Any]] = {}
    for ck, clbl in present_conditions:
        recs = all_records[ck]
        eff_reps = max((int(r.get("repeat", 1)) for r in recs), default=reps_def)
        eff_tgt = len({r.get("id") for r in recs}) or stream_cnt
        cond_stats[ck] = _summarize_discovery_records(recs, label=clbl, reps=eff_reps, target_per_repeat=eff_tgt)
    v_stats: dict[str, dict[str, Any] | None] = {}
    for pk, ck_a, ck_b in DISCOVERY_VERDICT_PAIRS:
        v_stats[pk] = (
            compute_discovery_f1_bootstrap(all_records[ck_a], all_records[ck_b])
            if (ck_a in cond_stats and ck_b in cond_stats)
            else None
        )

    # Automatic detection of sibling qa_discovery_*.json files (or explicit compare_paths) for pooled C2 vs C5 bootstrap
    if compare_paths is not None:
        pool_files = compare_paths
    else:
        pool_files = sorted(results_path.parent.glob("qa_discovery_*.json"))
    pooled_md = format_pooled_discovery_comparison(pool_files) if len(pool_files) >= 2 else ""

    return _format_discovery_report(
        wg_baseline=data.get("wg_baseline"),
        present_conditions=present_conditions,
        cond_stats=cond_stats,
        verdict_stats=v_stats,
        model=str(data.get("model") or "unknown"),
        provider=str(data.get("provider") or "unknown"),
        stream_count=stream_cnt,
        repeats=reps_def,
        temperature=float(data.get("temperature", 0.0)),
        max_output_tokens=int(data.get("max_output_tokens", 16000)),
        results_out=results_path,
        report_only=True,
        pooled_comparison_md=pooled_md,
    )


def run_live_discovery(
    *,
    discovery_questions: list[dict[str, Any]],
    bundles: dict[str, StreamBundle],
    provider: str,
    api_key: str,
    base_url: str,
    model: str,
    enc: tiktoken.Encoding,
    repeats: int,
    temperature: float,
    max_output_tokens: int,
    concurrency: int,
    results_out: Path,
    selected_conditions: list[tuple[str, str]],
    resume: bool = False,
) -> str:
    """Execute live discovery task with per-record checkpointing, --resume, and fatal/quota stops."""
    workers = max(1, int(concurrency))
    wg_baseline = compute_wg_discovery_baseline(discovery_questions, bundles)
    q_order = {q["id"]: idx for idx, q in enumerate(discovery_questions)}

    all_records: dict[str, list[dict[str, Any]]] = {}
    records_by_key: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}
    if resume and results_out.exists():
        loaded = load_existing_results_records(results_out)
        for ck, lst in loaded.items():
            idx_map: dict[tuple[int, str], dict[str, Any]] = {}
            for rec in lst:
                key = (int(rec.get("repeat", 0)), str(rec.get("id", "")))
                if key not in idx_map or _is_record_completed(rec):
                    idx_map[key] = rec
            records_by_key[ck] = idx_map
            all_records[ck] = sorted(
                idx_map.values(),
                key=lambda r: (int(r.get("repeat", 0)), q_order.get(str(r.get("id", "")), 10**9), str(r.get("id", ""))),
            )

    def _save_disc_checkpoint(status: str, *, include_bootstrap: bool = False) -> tuple[
        list[tuple[str, str]],
        dict[str, dict[str, Any]],
        dict[str, dict[str, Any] | None],
    ]:
        present_conds = [(ck, clbl) for ck, clbl in CONDITIONS if ck in all_records and len(all_records[ck]) > 0]
        c_stats: dict[str, dict[str, Any]] = {}
        for ck, clbl in present_conds:
            recs = all_records[ck]
            eff_reps = max((int(r.get("repeat", 1)) for r in recs), default=repeats)
            eff_tgt = len({r.get("id") for r in recs}) or len(discovery_questions)
            c_stats[ck] = _summarize_discovery_records(recs, label=clbl, reps=eff_reps, target_per_repeat=eff_tgt)
        v_stats: dict[str, dict[str, Any] | None] = {}
        if include_bootstrap:
            for pk, ck_a, ck_b in DISCOVERY_VERDICT_PAIRS:
                v_stats[pk] = (
                    compute_discovery_f1_bootstrap(all_records[ck_a], all_records[ck_b])
                    if (ck_a in c_stats and ck_b in c_stats)
                    else None
                )
        payload = {
            "task": "discovery",
            "status": status,
            "provider": provider,
            "model": model,
            "conditions_requested": [ck for ck, _ in selected_conditions],
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "stream_count": len(discovery_questions),
            "repeats": repeats,
            "wg_baseline": {k: v for k, v in wg_baseline.items() if k != "per_stream"},
            "verdict_stats": v_stats,
            "summary": c_stats,
            "records": all_records,
        }
        _atomic_write_json(results_out, payload)
        return present_conds, c_stats, v_stats

    error_logger = _FirstErrorLogger()
    stop_event = threading.Event()
    quota_exhausted = False
    fatal_error_msg: str | None = None

    for cond_key, cond_label in selected_conditions:
        if quota_exhausted or fatal_error_msg is not None or stop_event.is_set():
            break

        if cond_key == "packet_plus_inspect":
            tool_mode: str | None = "full"
        elif cond_key == "bucketed_plus_inspect":
            tool_mode = "time_range"
        elif cond_key in EXACT_AGG_CONDITION_KEYS:
            tool_mode = "exact_aggregate"
        else:
            tool_mode = None

        precomputed = [(q, build_condition_prompt(cond_key, q, bundles)) for q in discovery_questions]
        records_by_key.setdefault(cond_key, {})
        all_records.setdefault(cond_key, [])

        def _eval_disc_one(rep: int, q: dict[str, Any], prompt: str) -> dict[str, Any]:
            if stop_event.is_set():
                return {"repeat": rep, "id": q["id"], "stream": q["stream"], "aborted": True, "api_error": True}
            allowed_b = {q["stream"]: bundles[q["stream"]]}
            call = _call_llm_single_question(
                provider=provider,
                api_key=api_key,
                base_url=base_url,
                model=model,
                user_prompt=prompt,
                allowed_bundles=allowed_b,
                tool_mode=tool_mode,
                enc=enc,
                temperature=temperature,
                system_prompt=DISCOVERY_SYSTEM_PROMPT,
                max_output_tokens=max_output_tokens,
                error_logger=error_logger,
                stop_event=stop_event,
            )
            if call.get("quota_exhausted") or call.get("fatal_error") or call.get("aborted"):
                return {
                    "repeat": rep,
                    "id": q["id"],
                    "stream": q["stream"],
                    "quota_exhausted": bool(call.get("quota_exhausted")),
                    "fatal_error": bool(call.get("fatal_error")),
                    "aborted": bool(call.get("aborted")),
                    "api_error": True,
                    "error": call["error"],
                }
            is_api_err = bool(call.get("api_error") or call["error"])
            is_trunc = False if is_api_err else bool(call.get("truncated", False))
            if is_api_err or is_trunc:
                regions, found_json = [], False
                sc = {"hits": 0, "n_pred": 0, "n_windows": len(q["labelled_windows"]), "precision": 0.0, "recall": 0.0, "f1": 0.0, "region_hits": []}
            else:
                regions, found_json = extract_discovery_regions(call["reply"])
                sc = score_discovery_regions(regions, q["labelled_windows"], max_regions=5)
            return {
                "repeat": rep,
                "id": q["id"],
                "stream": q["stream"],
                "prompt": prompt,
                "reply": call["reply"],
                "labelled_windows": q["labelled_windows"],
                "predicted_regions": regions[:5],
                "found_json": found_json,
                "hits": sc["hits"],
                "n_pred": sc["n_pred"],
                "n_windows": sc["n_windows"],
                "precision": sc["precision"],
                "recall": sc["recall"],
                "f1": sc["f1"],
                "truncated": is_trunc,
                "not_runnable": False,
                "api_error": is_api_err,
                "quota_exhausted": False,
                "fatal_error": False,
                "finish_reason": call.get("finish_reason"),
                "error": call["error"],
                "prompt_tokens": int(call["prompt_tokens"]),
                "completion_tokens": int(call["completion_tokens"]),
                "tool_calls": call["tool_calls"],
            }

        n_q = len(precomputed)
        for rep in range(1, repeats + 1):
            if quota_exhausted or fatal_error_msg is not None or stop_event.is_set():
                break
            t0 = time.monotonic()
            pending: list[tuple[dict[str, Any], str]] = []
            skipped = 0
            for q, prompt in precomputed:
                existing = records_by_key[cond_key].get((rep, q["id"]))
                if resume and existing is not None and _is_record_completed(existing):
                    skipped += 1
                else:
                    pending.append((q, prompt))
            if skipped > 0:
                print(
                    f"[Discovery | {cond_label}] rep {rep}/{repeats}: skipping {skipped}/{n_q} completed records (--resume)",
                    file=sys.stderr,
                    flush=True,
                )
            if not pending:
                continue

            done = skipped
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_eval_disc_one, rep, q, prompt) for q, prompt in pending]
                for fut in as_completed(futs):
                    if fut.cancelled():
                        continue
                    rec = fut.result()
                    if rec.get("quota_exhausted"):
                        quota_exhausted = True
                        stop_event.set()
                        for other in futs:
                            other.cancel()
                        continue
                    if rec.get("fatal_error"):
                        if fatal_error_msg is None:
                            fatal_error_msg = str(rec.get("error") or "Fatal HTTP error")
                        stop_event.set()
                        for other in futs:
                            other.cancel()
                        continue
                    if rec.get("aborted"):
                        continue

                    records_by_key[cond_key][(rep, rec["id"])] = rec
                    all_records[cond_key] = sorted(
                        records_by_key[cond_key].values(),
                        key=lambda r: (int(r.get("repeat", 0)), q_order.get(str(r.get("id", "")), 10**9)),
                    )
                    _save_disc_checkpoint("in_progress", include_bootstrap=False)
                    done += 1
                    if done % 5 == 0 or done == n_q:
                        print(
                            f"[Discovery | {cond_label}] rep {rep}/{repeats}: {done}/{n_q} ({time.monotonic() - t0:5.1f}s)",
                            file=sys.stderr,
                            flush=True,
                        )
            if quota_exhausted or fatal_error_msg is not None:
                break

    if quota_exhausted:
        _save_disc_checkpoint("quota_exhausted", include_bootstrap=False)
        return f"Saved completed discovery progress to `{results_out}`.\n{QUOTA_EXHAUSTED_MSG}"
    if fatal_error_msg is not None:
        _save_disc_checkpoint("fatal_error", include_bootstrap=False)
        return f"FATAL API ERROR ({fatal_error_msg}). Stopped immediately; saved completed discovery progress to `{results_out}`."

    present_conds, c_stats, v_stats = _save_disc_checkpoint("completed", include_bootstrap=True)
    return _format_discovery_report(
        wg_baseline=wg_baseline,
        present_conditions=present_conds,
        cond_stats=c_stats,
        verdict_stats=v_stats,
        model=model,
        provider=provider,
        stream_count=len(discovery_questions),
        repeats=repeats,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        results_out=results_out,
        report_only=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Templated 10-condition lookup & anomaly-discovery benchmark on ALL real NAB holdout streams."
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=("lookup", "discovery"),
        default="lookup",
        help="Benchmark task: 'lookup' (239 templated QA questions) or 'discovery' (31 real streams top-5 unusual regions).",
    )
    parser.add_argument("--nab-dir", type=Path, default=Path("/tmp/NAB"), help="Path to local numenta/NAB clone.")
    parser.add_argument("--answer-key", type=Path, default=DEFAULT_ANSWER_KEY_PATH, help="Locked answer key JSON path.")
    parser.add_argument(
        "--results-out",
        type=Path,
        default=None,
        help="Output JSON path (default: qa_results_<model>.json for lookup, qa_discovery_<model>.json for discovery).",
    )
    parser.add_argument(
        "--conditions",
        type=str,
        default=None,
        help="Comma-separated condition numbers/keys to run in order, e.g. '2,3,5,7' (default: 1-10 for lookup; 2,3,5,7,9,10 for discovery).",
    )
    parser.add_argument("--repeats", type=int, default=3, help="Repeats for Conditions 2-10 (Condition 1 always runs once; default: 3).")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0).")
    parser.add_argument("--max-output-tokens", type=int, default=16000, help="Max output tokens per turn including reasoning tokens (default: 16000).")
    parser.add_argument("--concurrency", type=int, default=8, help="Parallel worker threads per condition/repeat (default: 8).")
    parser.add_argument(
        "--prompt-variant",
        type=str,
        choices=("strict_decline", "estimate_ok"),
        default="strict_decline",
        help="System prompt variant for lookup task: 'strict_decline' or 'estimate_ok'.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing --results-out file: skip completed records and merge new conditions into the same file.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild and print the Markdown report from an existing results JSON without calling any API.",
    )
    parser.add_argument(
        "--compare-discovery",
        nargs="*",
        type=Path,
        default=None,
        help="Run pooled multi-model stream-cluster bootstrap comparison across 2+ qa_discovery_*.json files (defaults to all qa_discovery_*.json in adaptive_lab/benchmarks/).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Draw a deterministic stratified sample (seed 0) of N questions (lookup) or first N streams (discovery).")
    parser.add_argument("--raw-limit", type=int, default=None, help="Cap Condition 1 (Raw CSV) to a stratified sample of N questions from the active set (seed 0).")
    parser.add_argument("--max-context-tokens", type=int, default=None, help="Override model context limit for Condition 1 not-runnable check.")
    parser.add_argument("--provider", type=str, default=None, help="Optional override: 'openai' or 'anthropic'.")
    parser.add_argument("--model", type=str, default=None, help="LLM model ID.")
    parser.add_argument("--base-url", type=str, default=None, help="Optional base URL override.")
    parser.add_argument("--dry-run", action="store_true", help="Verify schemas, token parity, and self-tests without LLM calls.")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation prompt before live LLM calls.")
    args = parser.parse_args()

    if args.conditions is not None:
        selected_conditions = parse_conditions_arg(args.conditions)
    elif args.task == "discovery":
        selected_conditions = [(ck, CONDITION_KEY_TO_LABEL[ck]) for ck in DISCOVERY_DEFAULT_CONDITION_KEYS]
    else:
        selected_conditions = list(CONDITIONS)

    provider, api_key, base_url, model = resolve_llm_config(
        provider_arg=args.provider,
        model_arg=args.model,
        base_url_arg=args.base_url,
    )
    prompt_variant = args.prompt_variant
    system_prompt = SYSTEM_PROMPTS[prompt_variant]
    results_out = (
        args.results_out
        if args.results_out is not None
        else default_results_path_for_model(model, prompt_variant, task=args.task)
    )

    if args.compare_discovery is not None and not args.report_only:
        cmp_paths = (
            list(args.compare_discovery)
            if len(args.compare_discovery) > 0
            else sorted(Path(__file__).resolve().parent.glob("qa_discovery_*.json"))
        )
        out_md = format_pooled_discovery_comparison(cmp_paths)
        if not out_md:
            print(f"Need at least 2 discovery JSON files with overlapping conditions (checked: {[str(p) for p in cmp_paths]}).")
        else:
            print(out_md)
        return

    if args.report_only:
        cond_filter = selected_conditions if args.conditions is not None else None
        is_disc = args.task == "discovery"
        if not is_disc and results_out.exists():
            try:
                peek = json.loads(results_out.read_text(encoding="utf-8"))
                is_disc = peek.get("task") == "discovery"
            except Exception:
                pass
        if is_disc:
            cmp_paths = (
                list(args.compare_discovery)
                if (args.compare_discovery is not None and len(args.compare_discovery) > 0)
                else None
            )
            print(
                rebuild_discovery_report_from_results_file(
                    results_out,
                    conditions_filter=cond_filter,
                    compare_paths=cmp_paths,
                )
            )
        else:
            print(rebuild_report_from_results_file(results_out, conditions_filter=cond_filter))
        return

    enc = get_tokenizer(model if api_key else None)
    context_limit = infer_context_limit(model, args.max_context_tokens)
    bundles = build_stream_bundles(args.nab_dir, enc)
    existing_records = load_existing_results_records(results_out) if args.resume else None
    output_token_means, output_means_source = load_last_output_token_means(results_out)

    # --- Discovery Task Branch ---
    if args.task == "discovery":
        disc_selftest_msg = run_discovery_self_test()
        all_disc_qs = build_discovery_questions(bundles)
        run_disc_qs = (
            all_disc_qs[: args.limit]
            if (args.limit is not None and 0 < args.limit < len(all_disc_qs))
            else all_disc_qs
        )
        if args.dry_run or not api_key:
            if not args.dry_run and not api_key:
                print("NOTE: No LLM API key set in environment; running --dry-run only (no LLM scores reported).\n")
            print(
                format_discovery_dry_run_report(
                    run_disc_qs,
                    bundles,
                    enc,
                    selected_conditions=selected_conditions,
                    repeats_c2_to_10=max(1, args.repeats),
                    context_limit=context_limit,
                    results_out=results_out,
                    existing_records=existing_records,
                    output_token_means=output_token_means,
                    output_means_source=output_means_source,
                    scoring_selftest_msg=disc_selftest_msg,
                )
            )
            return

        est = estimate_input_tokens_per_condition(
            run_disc_qs,
            bundles,
            enc,
            repeats_c2_to_6=max(1, args.repeats),
            context_limit=context_limit,
            system_prompt=DISCOVERY_SYSTEM_PROMPT,
            selected_conditions=selected_conditions,
            existing_records=existing_records,
            output_token_means=output_token_means,
        )
        resume_str = ", resume=ON" if args.resume else ""
        out_src_str = f", output_means={output_means_source.name}" if output_means_source is not None else ""
        print(
            f"Pre-flight token estimate [DISCOVERY] for `{model}` ({provider}, "
            f"{len(run_disc_qs)} streams{resume_str}{out_src_str}, out={results_out.name}):"
        )
        grand_in = 0
        grand_out = 0
        any_out = False
        for ck, clbl in selected_conditions:
            e = est[ck]
            grand_in += e["est_input_tokens_total"]
            note = " (+tool round trips)" if ck in TOOL_CONDITION_KEYS else ""
            if e["est_output_tokens_total"] is not None:
                any_out = True
                grand_out += e["est_output_tokens_total"]
                out_col = f"{e['est_output_tokens_total']:>10,} ({e['mean_output_tokens_per_q']:,.1f}/Q)"
            else:
                out_col = "       n/a"
            skip_col = f" (skip {e['skipped_resume_calls']})" if e["skipped_resume_calls"] > 0 else ""
            print(
                f"  {clbl:68s} | reps={e['repeats']} | rem={e['remaining_calls']:4d}{skip_col:11s} "
                f"| est_in={e['est_input_tokens_total']:>10,}{note:20s} | est_out={out_col}"
            )
        out_tot_str = f"{grand_out:>10,}" if any_out else "       n/a"
        print(f"  {'TOTAL ESTIMATED TOKENS':68s} | est_in={grand_in:>10,} | est_out={out_tot_str}\n")

        if not args.yes:
            if not sys.stdin.isatty():
                print("Aborted: non-interactive stdin without --yes. Re-run with --yes to execute live LLM calls.")
                return
            ans = input("Proceed with live LLM API calls? [y/N]: ").strip().lower()
            if ans not in ("y", "yes"):
                print("Aborted by user.")
                return

        report = run_live_discovery(
            discovery_questions=run_disc_qs,
            bundles=bundles,
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            enc=enc,
            repeats=max(1, args.repeats),
            temperature=args.temperature,
            max_output_tokens=max(64, args.max_output_tokens),
            concurrency=max(1, args.concurrency),
            results_out=results_out,
            selected_conditions=selected_conditions,
            resume=args.resume,
        )
        print(report)
        return

    # --- Lookup Task Branch (existing 239 templated QA questions untouched) ---
    all_questions, skips = build_locked_answer_key(args.nab_dir, args.answer_key)
    run_grader_self_test(all_questions, bundles, enc)

    if args.limit is not None and 0 < args.limit < len(all_questions):
        run_questions = stratified_sample_questions(all_questions, args.limit, seed=0)
        scope_label = f"sampled {len(run_questions)}-Q subset"
    else:
        run_questions = all_questions
        scope_label = f"full {len(run_questions)}-Q key"

    if args.raw_limit is not None and 0 < args.raw_limit < len(run_questions):
        raw_questions = stratified_sample_questions(run_questions, args.raw_limit, seed=0)
    else:
        raw_questions = run_questions

    # Strict no-fallback rule: if no API key is set (or --dry-run), run dry-run ONLY and never report accuracy
    if args.dry_run or not api_key:
        if not args.dry_run and not api_key:
            print("NOTE: No LLM API key set in environment; running --dry-run only (no accuracy numbers reported).\n")
        print(
            format_dry_run_report(
                run_questions,
                skips,
                bundles,
                enc,
                context_limit,
                raw_questions=raw_questions,
                scope_label=scope_label,
                prompt_variant=prompt_variant,
                results_out=results_out,
                selected_conditions=selected_conditions,
                repeats_c2_to_8=max(1, args.repeats),
                existing_records=existing_records,
                output_token_means=output_token_means,
                output_means_source=output_means_source,
            )
        )
        return

    # Step 3: Print estimated total input & output tokens per condition and stop for confirmation unless --yes
    est = estimate_input_tokens_per_condition(
        run_questions,
        bundles,
        enc,
        repeats_c2_to_6=max(1, args.repeats),
        context_limit=context_limit,
        raw_questions=raw_questions,
        system_prompt=system_prompt,
        selected_conditions=selected_conditions,
        existing_records=existing_records,
        output_token_means=output_token_means,
    )
    raw_cap_str = f", raw_limit={len(raw_questions)}" if len(raw_questions) < len(run_questions) else ""
    resume_str = ", resume=ON" if args.resume else ""
    out_src_str = f", output_means={output_means_source.name}" if output_means_source is not None else ""
    print(
        f"Pre-flight token estimate for `{model}` ({provider}, variant=`{prompt_variant}`, "
        f"{len(run_questions)} questions{raw_cap_str}{resume_str}{out_src_str}, "
        f"context_limit={context_limit:,}, out={results_out.name}):"
    )
    grand_in = 0
    grand_out = 0
    any_out = False
    for ck, clbl in selected_conditions:
        e = est[ck]
        grand_in += e["est_input_tokens_total"]
        note = (
            " (+tool round trips)"
            if ck in ("packet_plus_inspect", "bucketed_plus_inspect", "bucketed_exact_aggregate", "packet_exact_aggregate")
            else ""
        )
        if e["est_output_tokens_total"] is not None:
            any_out = True
            grand_out += e["est_output_tokens_total"]
            out_col = f"{e['est_output_tokens_total']:>10,} ({e['mean_output_tokens_per_q']:,.1f}/Q)"
        else:
            out_col = "       n/a"
        skip_col = f" (skip {e['skipped_resume_calls']})" if e["skipped_resume_calls"] > 0 else ""
        print(
            f"  {clbl:68s} | reps={e['repeats']} | rem={e['remaining_calls']:4d}{skip_col:11s} "
            f"| est_in={e['est_input_tokens_total']:>10,}{note:20s} | est_out={out_col}"
        )
    out_tot_str = f"{grand_out:>10,}" if any_out else "       n/a"
    print(f"  {'TOTAL ESTIMATED TOKENS':68s} | est_in={grand_in:>10,} | est_out={out_tot_str}\n")

    if not args.yes:
        if not sys.stdin.isatty():
            print("Aborted: non-interactive stdin without --yes. Re-run with --yes to execute live LLM calls.")
            return
        ans = input("Proceed with live LLM API calls? [y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("Aborted by user.")
            return

    report = run_live_benchmark(
        questions=run_questions,
        raw_questions=raw_questions,
        bundles=bundles,
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model=model,
        enc=enc,
        repeats_c2_to_8=max(1, args.repeats),
        temperature=args.temperature,
        max_output_tokens=max(64, args.max_output_tokens),
        context_limit=context_limit,
        concurrency=max(1, args.concurrency),
        prompt_variant=prompt_variant,
        scope_label=scope_label,
        results_out=results_out,
        selected_conditions=selected_conditions,
        resume=args.resume,
    )
    print(report)


if __name__ == "__main__":
    main()
