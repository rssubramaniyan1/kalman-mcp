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
)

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


def default_results_path_for_model(model: str, prompt_variant: str = "strict_decline") -> Path:
    """Derive `qa_results_<model>.json` (or `qa_results_<model>_<variant>.json` for non-default variant)."""
    base = (model or "unknown").strip().split("/")[-1]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("_") or "unknown"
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


def _post_with_retry(
    client: httpx.Client,
    url: str,
    *,
    headers: dict[str, str],
    body: dict[str, Any],
    max_retries: int = 4,
) -> tuple[httpx.Response | None, str | None]:
    """POST with exponential backoff on HTTP 429/5xx or transient transport/timeout errors."""
    last_err: str | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.post(url, headers=headers, json=body)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                retry_after = resp.headers.get("retry-after")
                delay = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else (1.5 * (2**attempt))
                time.sleep(min(delay, 30.0))
                continue
            return resp, None
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(min(1.5 * (2**attempt), 20.0))
                continue
            return None, last_err
    return None, last_err or "Unknown transport error"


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
) -> dict[str, Any]:
    total_prompt_tok = 0
    total_completion_tok = 0
    tool_calls_log: list[dict[str, Any]] = []
    last_finish_reason: str | None = None
    budget_state = {"calls": 0, "returned_tokens": 0}
    allow_inspect = tool_mode in ("full", "time_range")
    allow_window_id = tool_mode == "full"
    anthropic_tool = INSPECT_TOOL_ANTHROPIC if allow_window_id else INSPECT_TOOL_TIMERANGE_ANTHROPIC
    openai_tool = INSPECT_TOOL_OPENAI if allow_window_id else INSPECT_TOOL_TIMERANGE_OPENAI

    with httpx.Client(timeout=240.0) as client:
        if provider == "anthropic":
            headers = {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
            final_text = ""

            for _ in range(max_tool_turns + 1):
                body: dict[str, Any] = {
                    "model": model,
                    "max_tokens": max_output_tokens,
                    "temperature": temperature,
                    "system": system_prompt,
                    "messages": messages,
                }
                if allow_inspect:
                    body["tools"] = [anthropic_tool]
                resp, net_err = _post_with_retry(
                    client, f"{base_url}/v1/messages", headers=headers, body=body
                )
                if net_err is not None or resp is None:
                    return {
                        "reply": "",
                        "error": net_err or "Transport error",
                        "not_runnable": False,
                        "truncated": False,
                        "finish_reason": None,
                        "prompt_tokens": total_prompt_tok,
                        "completion_tokens": total_completion_tok,
                        "tool_calls": tool_calls_log,
                    }
                if resp.status_code >= 400:
                    return {
                        "reply": "",
                        "error": f"HTTP {resp.status_code}: {resp.text[:240]}",
                        "not_runnable": _is_context_overflow_error(resp.status_code, resp.text),
                        "truncated": False,
                        "finish_reason": None,
                        "prompt_tokens": total_prompt_tok,
                        "completion_tokens": total_completion_tok,
                        "tool_calls": tool_calls_log,
                    }
                data = resp.json()
                last_finish_reason = data.get("stop_reason")
                usage = data.get("usage") or {}
                total_prompt_tok += int(usage.get("input_tokens", 0))
                total_completion_tok += int(usage.get("output_tokens", 0))

                blocks = data.get("content") or []
                tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
                text_parts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
                final_text = "\n".join(text_parts).strip()

                if last_finish_reason == "max_tokens" or not tool_uses or not allow_inspect:
                    break

                messages.append({"role": "assistant", "content": blocks})
                tool_results: list[dict[str, Any]] = []
                for tu in tool_uses:
                    inp = tu.get("input") or {}
                    out_str = _execute_inspect_with_budget(
                        allowed_bundles, inp, enc, budget_state, allow_window_id=allow_window_id
                    )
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
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        final_text = ""

        for _ in range(max_tool_turns + 1):
            body = {
                "model": model,
                "max_tokens": max_output_tokens,
                "messages": messages,
            }
            if not re.match(r"^o[134](-|$)", model.strip().lower()):
                body["temperature"] = temperature
            if allow_inspect:
                body["tools"] = [openai_tool]
                body["tool_choice"] = "auto"
            resp, net_err = _post_with_retry(
                client, f"{base_url}/chat/completions", headers=headers, body=body
            )
            if net_err is not None or resp is None:
                return {
                    "reply": "",
                    "error": net_err or "Transport error",
                    "not_runnable": False,
                    "truncated": False,
                    "finish_reason": None,
                    "prompt_tokens": total_prompt_tok,
                    "completion_tokens": total_completion_tok,
                    "tool_calls": tool_calls_log,
                }
            if resp.status_code >= 400:
                return {
                    "reply": "",
                    "error": f"HTTP {resp.status_code}: {resp.text[:240]}",
                    "not_runnable": _is_context_overflow_error(resp.status_code, resp.text),
                    "truncated": False,
                    "finish_reason": None,
                    "prompt_tokens": total_prompt_tok,
                    "completion_tokens": total_completion_tok,
                    "tool_calls": tool_calls_log,
                }
            data = resp.json()
            usage = data.get("usage") or {}
            total_prompt_tok += int(usage.get("prompt_tokens", 0))
            total_completion_tok += int(usage.get("completion_tokens", 0))

            choice0 = (data.get("choices") or [{}])[0]
            last_finish_reason = choice0.get("finish_reason")
            msg = choice0.get("message") or {}
            final_text = (msg.get("content") or "").strip()
            tcs = msg.get("tool_calls") or []
            if last_finish_reason == "length" or not tcs or not allow_inspect:
                break

            messages.append(msg)
            for tc in tcs:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                out_str = _execute_inspect_with_budget(
                    allowed_bundles, args, enc, budget_state, allow_window_id=allow_window_id
                )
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


def estimate_input_tokens_per_condition(
    questions: list[dict[str, Any]],
    bundles: dict[str, StreamBundle],
    enc: tiktoken.Encoding,
    *,
    repeats_c2_to_6: int,
    context_limit: int,
    raw_questions: list[dict[str, Any]] | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> dict[str, dict[str, int]]:
    sys_tok = count_tokens(system_prompt, enc)
    est: dict[str, dict[str, int]] = {}
    for cond_key, _ in CONDITIONS:
        reps = 1 if cond_key == "raw_csv" else repeats_c2_to_6
        active_qs = raw_questions if (cond_key == "raw_csv" and raw_questions is not None) else questions
        runnable_q = 0
        not_runnable_q = 0
        single_pass_tok = 0
        for q in active_qs:
            prompt = build_condition_prompt(cond_key, q, bundles)
            p_tok = sys_tok + count_tokens(prompt, enc)
            if cond_key == "raw_csv" and (p_tok + 512 > context_limit):
                not_runnable_q += 1
            else:
                runnable_q += 1
                single_pass_tok += p_tok
        est[cond_key] = {
            "repeats": reps,
            "target_questions": len(active_qs),
            "runnable_questions": runnable_q,
            "not_runnable_questions": not_runnable_q,
            "est_input_tokens_total": single_pass_tok * reps,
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
) -> str:
    lines: list[str] = []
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

    # Table A preview with 0. Majority guess (baseline) row & all 8 conditions
    lines.append("### Table A Preview (Strict Accuracy: Truncated & Declined = Wrong)")
    lines.append("")
    tbl_a_lines, _ = _format_table_a_header_and_majority_row(questions, scope_label=scope_label)
    lines.extend(tbl_a_lines)
    for _, clbl in CONDITIONS:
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
    for _, clbl in CONDITIONS:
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
        repeats_c2_to_6=3,
        context_limit=context_limit,
        raw_questions=raw_questions,
        system_prompt=system_prompt,
    )
    raw_cap_note = (
        f"; C1 `--raw-limit={len(raw_questions)}`"
        if (raw_questions is not None and len(raw_questions) < len(questions))
        else ""
    )
    lines.append(
        f"### Estimated Live Run Input Tokens ({len(questions)} active questions{raw_cap_note}; C1×1, C2-8×3; context limit={context_limit:,})"
    )
    lines.append("")
    lines.append("| Condition | Repeats | Target Qs | Runnable Qs | Not Runnable | Est. Total Input Tokens |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for ck, clbl in CONDITIONS:
        e = est[ck]
        note = " (+tool round trips)" if ck in ("packet_plus_inspect", "bucketed_plus_inspect") else ""
        lines.append(
            f"| {clbl} | {e['repeats']} | {e['target_questions']} | {e['runnable_questions']} | {e['not_runnable_questions']} | "
            f"{e['est_input_tokens_total']:,}{note} |"
        )
    lines.append("")
    if results_out is not None:
        lines.append(f"Default live output path: `{results_out}`")
    lines.append(
        "Grader & contract self-test: PASSED (all locked GTs, decline `{\"answer\": null}` = wrong, "
        "C3/C7 3-call/4k-token budget, C7 time-range-only no-window_id contract, C8 hybrid parity, stratified `--limit`)."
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
    """Compute STRICT accuracy (truncated & declined count as wrong), truncation, decline, and token stats."""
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

    for rep in range(1, reps + 1):
        rep_recs = [r for r in filtered if r["repeat"] == rep]
        runnable_n = 0
        correct_n = 0
        head_runnable = 0
        head_correct = 0
        tpl_runnable: dict[str, int] = defaultdict(int)
        tpl_correct: dict[str, int] = defaultdict(int)

        for rec in rep_recs:
            if rec["not_runnable"]:
                total_not_runnable += 1
                continue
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
        "not_runnable_per_repeat": total_not_runnable // reps if reps else 0,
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
    """Strict accuracy split with vs. without `inspect_window` call (truncated & declined = wrong)."""
    runnable = [r for r in records if not r["not_runnable"]]
    called = [r for r in runnable if len(r["tool_calls"]) > 0]
    not_called = [r for r in runnable if len(r["tool_calls"]) == 0]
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
) -> str:
    """Execute live benchmark concurrently across all 8 conditions and produce Tables A, B, C + verdicts."""
    all_records: dict[str, list[dict[str, Any]]] = {}
    cond_stats: dict[str, dict[str, Any]] = {}
    workers = max(1, int(concurrency))
    system_prompt = SYSTEM_PROMPTS[prompt_variant]
    sys_tok = count_tokens(system_prompt, enc)
    raw_subset_active = len(raw_questions) < len(questions)

    for cond_key, cond_label in CONDITIONS:
        reps = 1 if cond_key == "raw_csv" else repeats_c2_to_8
        if cond_key == "packet_plus_inspect":
            tool_mode: str | None = "full"
        elif cond_key == "bucketed_plus_inspect":
            tool_mode = "time_range"
        else:
            tool_mode = None
        cond_questions = raw_questions if cond_key == "raw_csv" else questions

        precomputed: list[tuple[dict[str, Any], str, int]] = []
        for q in cond_questions:
            prompt = build_condition_prompt(cond_key, q, bundles)
            precomputed.append((q, prompt, sys_tok + count_tokens(prompt, enc)))

        records: list[dict[str, Any]] = []

        def _eval_one(rep: int, q: dict[str, Any], prompt: str, est_p_tok: int) -> dict[str, Any]:
            if cond_key == "raw_csv" and (est_p_tok + 512 > context_limit):
                return {
                    "repeat": rep,
                    "id": q["id"],
                    "template": q["template"],
                    "streams": q["streams"],
                    "prompt": prompt,
                    "reply": "",
                    "ground_truth": q["ground_truth"],
                    "parsed": None,
                    "correct": False,
                    "declined": False,
                    "truncated": False,
                    "not_runnable": True,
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
            )

            if call["not_runnable"] and cond_key == "raw_csv":
                return {
                    "repeat": rep,
                    "id": q["id"],
                    "template": q["template"],
                    "streams": q["streams"],
                    "prompt": prompt,
                    "reply": "",
                    "ground_truth": q["ground_truth"],
                    "parsed": None,
                    "correct": False,
                    "declined": False,
                    "truncated": False,
                    "not_runnable": True,
                    "finish_reason": None,
                    "error": call["error"],
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "tool_calls": [],
                }

            is_trunc = bool(call.get("truncated", False))
            if is_trunc or call["error"]:
                grade = {"correct": False, "declined": False, "parsed": None}
            else:
                grade = grade_answer(q, call["reply"])

            return {
                "repeat": rep,
                "id": q["id"],
                "template": q["template"],
                "streams": q["streams"],
                "prompt": prompt,
                "reply": call["reply"],
                "ground_truth": q["ground_truth"],
                "parsed": grade.get("parsed"),
                "correct": (False if is_trunc else bool(grade["correct"])),
                "declined": (False if is_trunc else bool(grade.get("declined", False))),
                "truncated": is_trunc,
                "not_runnable": False,
                "finish_reason": call.get("finish_reason"),
                "error": call["error"],
                "prompt_tokens": int(call["prompt_tokens"]),
                "completion_tokens": int(call["completion_tokens"]),
                "tool_calls": call["tool_calls"],
            }

        n_q = len(precomputed)
        log_step = 1 if n_q <= 20 else 10

        for rep in range(1, reps + 1):
            t_rep0 = time.monotonic()
            rep_records: list[dict[str, Any] | None] = [None] * n_q
            done_cnt = 0
            err_cnt = 0
            nr_cnt = 0
            trunc_cnt = 0
            decl_cnt = 0
            ok_cnt = 0
            tc_cnt = 0

            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_to_idx = {
                    pool.submit(_eval_one, rep, q, prompt, est_p_tok): idx
                    for idx, (q, prompt, est_p_tok) in enumerate(precomputed)
                }
                for fut in as_completed(future_to_idx):
                    idx = future_to_idx[fut]
                    rec = fut.result()
                    rep_records[idx] = rec
                    done_cnt += 1
                    if rec["not_runnable"]:
                        nr_cnt += 1
                    else:
                        if rec["truncated"]:
                            trunc_cnt += 1
                        elif rec["declined"]:
                            decl_cnt += 1
                        elif rec["correct"]:
                            ok_cnt += 1
                        if rec["error"]:
                            err_cnt += 1
                        tc_cnt += len(rec["tool_calls"])
                    if done_cnt % log_step == 0 or done_cnt == n_q:
                        run_so_far = done_cnt - nr_cnt
                        acc_so_far = (100.0 * ok_cnt / run_so_far) if run_so_far > 0 else 0.0
                        elapsed = time.monotonic() - t_rep0
                        print(
                            f"[{cond_label}] rep {rep}/{reps}: {done_cnt}/{n_q} "
                            f"(strict_acc={acc_so_far:5.1f}%, trunc={trunc_cnt}, decl={decl_cnt}, err={err_cnt}, nr={nr_cnt}, tools={tc_cnt}, {elapsed:5.1f}s)",
                            file=sys.stderr,
                            flush=True,
                        )

            for rec in rep_records:
                assert rec is not None
                records.append(rec)

        all_records[cond_key] = records
        cond_stats[cond_key] = _summarize_condition_records(
            records,
            label=cond_label,
            reps=reps,
            target_per_repeat=len(cond_questions),
        )

    # Matched subset = ONLY questions where Condition 1 was runnable AND NOT truncated
    matched_c1_ids = {
        r["id"]
        for r in all_records["raw_csv"]
        if (not r["not_runnable"]) and (not r["truncated"])
    }
    matched_n = len(matched_c1_ids)
    matched_subset_stats: dict[str, dict[str, Any]] = {}
    if matched_n > 0:
        for cond_key, cond_label in CONDITIONS:
            reps = 1 if cond_key == "raw_csv" else repeats_c2_to_8
            matched_subset_stats[cond_key] = _summarize_condition_records(
                all_records[cond_key],
                label=f"{cond_label} [matched n={matched_n}]",
                reps=reps,
                target_per_repeat=matched_n,
                allowed_ids=matched_c1_ids,
            )

    # Table C: inspect_window usage & strict accuracy split for C3 and C7
    table_c_stats = {
        "packet_plus_inspect": _compute_tool_usage_stats(all_records["packet_plus_inspect"]),
        "bucketed_plus_inspect": _compute_tool_usage_stats(all_records["bucketed_plus_inspect"]),
    }

    def _trunc_suppression_reason(cond_keys: tuple[str, ...]) -> str | None:
        bad = [
            f"{cond_stats[ck]['label']}: {cond_stats[ck]['truncated_pct']:.1f}%"
            for ck in cond_keys
            if cond_stats[ck]["truncated_pct"] > TRUNCATION_WARN_PCT
        ]
        if not bad:
            return None
        return f"SUPPRESSED (>{TRUNCATION_WARN_PCT:.0f}% truncated in {', '.join(bad)})"

    verdict_suppressions = {
        "c3_vs_c7": _trunc_suppression_reason(("packet_plus_inspect", "bucketed_plus_inspect")),
        "c2_vs_c5": _trunc_suppression_reason(("compact_packet", "bucketed_aggregates")),
        "c2_vs_c6": _trunc_suppression_reason(("compact_packet", "drift_plus_downsample")),
        "c3_vs_c6": _trunc_suppression_reason(("packet_plus_inspect", "drift_plus_downsample")),
    }
    majority_baseline = compute_majority_guess_by_template(questions)

    results_out.parent.mkdir(parents=True, exist_ok=True)
    results_out.write_text(
        json.dumps(
            {
                "provider": provider,
                "model": model,
                "prompt_variant": prompt_variant,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
                "context_limit": context_limit,
                "question_count": len(questions),
                "raw_limit": len(raw_questions) if raw_subset_active else None,
                "matched_c1_runnable_not_truncated_n": matched_n,
                "matched_c1_ids": sorted(matched_c1_ids),
                "repeats_c1": 1,
                "repeats_c2_to_8": repeats_c2_to_8,
                "headline_templates": list(HEADLINE_TEMPLATES),
                "strict_accuracy_rule": "truncated and declined both count as wrong",
                "verdict_suppressions": verdict_suppressions,
                "majority_guess_baseline": majority_baseline,
                "summary": cond_stats,
                "matched_subset_summary": matched_subset_stats,
                "tool_usage_breakdown": table_c_stats,
                "records": all_records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # --- Format Markdown Report: Tables A, B, C + Per-Verdict Truncation-Guarded Verdicts ---
    lines: list[str] = []
    raw_hdr_note = f", C1 raw_limit={len(raw_questions)}" if raw_subset_active else ""
    lines.append(
        f"## QA Benchmark Report — `{model}` ({provider}, variant=`{prompt_variant}`, {len(questions)} questions{raw_hdr_note}, C1×1 / C2-8×{repeats_c2_to_8}, temp={temperature}, max_out={max_output_tokens})"
    )
    lines.append("")

    # Table A: Majority-guess baseline row at top + Condition × Template STRICT accuracy
    lines.append("### Table A: Strict Accuracy (Mean ± Std %; Truncated & Declined = Wrong) by Condition × Template")
    lines.append("")
    tbl_a_lines, _ = _format_table_a_header_and_majority_row(questions, scope_label=scope_label)
    lines.extend(tbl_a_lines)
    for ck, _ in CONDITIONS:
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
            f"{s['label']} ({len(raw_questions)}-Q subset)"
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
        run_str = (
            f"{s['runnable_per_repeat']}/{tgt} ({s['not_runnable_per_repeat']} not runnable)"
            if s["not_runnable_per_repeat"] > 0
            else f"{s['runnable_per_repeat']}/{tgt}"
        )
        trunc_str = f"{s['truncated_total']} ({s['truncated_pct']:.1f}%)"
        decl_str = f"{s['declined_total']} ({s['declined_pct']:.1f}%)"
        return (
            f"| **{s['label']}** | {run_str} | {trunc_str} | {decl_str} | {acc_str} | "
            f"{s['mean_input_tokens_per_q']:,.1f} | {s['mean_output_tokens_per_q']:,.1f} | "
            f"{s['mean_total_tokens_per_q']:,.1f} | {tpc} |"
        )

    lines.append("### Table B: Strict Accuracy, Truncation, Declines & Token Efficiency")
    lines.append("")
    lines.append(
        "| Condition | Runnable Qs | Truncated | Declined | Strict Accuracy | Mean Input Tok / Q | Mean Output Tok / Q | Mean Total Tok / Q | Tokens / Correct Answer |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ck, _ in CONDITIONS:
        lines.append(_format_table_b_row(cond_stats[ck]))
    if matched_n > 0:
        lines.append(
            f"| *— Matched subset: questions where C1 was runnable AND not truncated (exact n={matched_n}) —* | — | — | — | — | — | — | — | — |"
        )
        for ck, _ in CONDITIONS:
            lines.append(_format_table_b_row(matched_subset_stats[ck]))
    lines.append("")

    # Table C: inspect_window usage & strict accuracy split for C3 and C7
    lines.append("### Table C: `inspect_window` Usage & Strict Accuracy Split (C3 vs C7)")
    lines.append("")
    lines.append("| Condition | Called `inspect_window` | Strict Acc WITH Call | Strict Acc WITHOUT Call |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for ck in ("packet_plus_inspect", "bucketed_plus_inspect"):
        tc = table_c_stats[ck]
        lbl = dict(CONDITIONS)[ck]
        acc_c = f"{tc['acc_when_called_pct']:.1f}%" if tc["acc_when_called_pct"] is not None else "n/a"
        acc_nc = f"{tc['acc_when_not_called_pct']:.1f}%" if tc["acc_when_not_called_pct"] is not None else "n/a"
        lines.append(
            f"| **{lbl}** | {tc['called_count']}/{tc['total_evals']} ({tc['call_share_pct']:.1f}%) | {acc_c} | {acc_nc} |"
        )
    lines.append("")

    # Strict headline accuracy (excludes uninformative T4/T7 & thin T5/T8; C8 kept in tables, dropped from verdicts)
    a2 = cond_stats["compact_packet"]["headline_mean_acc"]
    a3 = cond_stats["packet_plus_inspect"]["headline_mean_acc"]
    a5 = cond_stats["bucketed_aggregates"]["headline_mean_acc"]
    a6 = cond_stats["drift_plus_downsample"]["headline_mean_acc"]
    a7 = cond_stats["bucketed_plus_inspect"]["headline_mean_acc"]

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
        for ck, _ in CONDITIONS
        if cond_stats[ck]["truncated_pct"] > TRUNCATION_WARN_PCT
    ]
    if any_high_trunc:
        lines.append(
            f"> **TRUNCATION WARNING:** Conditions exceeding {TRUNCATION_WARN_PCT:.0f}% truncation: {', '.join(any_high_trunc)}. "
            f"Only verdicts comparing an affected condition are suppressed."
        )
        lines.append("")

    lines.append(
        f"### Plain Verdicts (Strict Headline Accuracy on `{', '.join(HEADLINE_TEMPLATES)}`; Excludes Uninformative T4/T7 & Thin T5/T8)"
    )

    # Verdict 1: With tool (C3 vs C7)
    if verdict_suppressions["c3_vs_c7"]:
        lines.append(f"- **With tool (C3 vs C7):** {verdict_suppressions['c3_vs_c7']}")
    else:
        lines.append(
            f"- **With tool (C3 vs C7):** "
            f"C3 (Compact packet + `inspect_window` = {a3:.1f}%) "
            f"{'BEATS' if a3 > a7 else ('TIES' if a3 == a7 else 'LOSES TO')} "
            f"C7 (Bucketed aggregates + `inspect_window`, time-range only = {a7:.1f}%) by {a3 - a7:+.1f} pp "
            f"(C3 wins on: {_beats_templates('packet_plus_inspect', 'bucketed_plus_inspect') or 'none'}; "
            f"C7 wins on: {_loses_templates('packet_plus_inspect', 'bucketed_plus_inspect') or 'none'})."
        )

    # Verdict 2: Without tool (C2 vs C5; C8 kept in tables, dropped from verdicts)
    if verdict_suppressions["c2_vs_c5"]:
        lines.append(f"- **Without tool (C2 vs C5):** {verdict_suppressions['c2_vs_c5']}")
    else:
        lines.append(
            f"- **Without tool (C2 vs C5):** "
            f"C2 (Compact packet = {a2:.1f}%) "
            f"{'BEATS' if a2 > a5 else ('TIES' if a2 == a5 else 'LOSES TO')} "
            f"C5 (Bucketed aggregates = {a5:.1f}%) by {a2 - a5:+.1f} pp "
            f"(C2 wins on: {_beats_templates('compact_packet', 'bucketed_aggregates') or 'none'}; "
            f"C5 wins on: {_loses_templates('compact_packet', 'bucketed_aggregates') or 'none'})."
        )

    # Verdict 3: Packet vs C6 (per-pair truncation guard)
    c2_c6_txt = (
        f"C2 vs C6: {verdict_suppressions['c2_vs_c6']}"
        if verdict_suppressions["c2_vs_c6"]
        else f"C2 ({a2:.1f}%) {'BEATS' if a2 > a6 else 'DOES NOT BEAT'} C6 ({a2 - a6:+.1f} pp)"
    )
    c3_c6_txt = (
        f"C3 vs C6: {verdict_suppressions['c3_vs_c6']}"
        if verdict_suppressions["c3_vs_c6"]
        else f"C3 ({a3:.1f}%) {'BEATS' if a3 > a6 else 'DOES NOT BEAT'} C6 ({a3 - a6:+.1f} pp)"
    )
    lines.append(f"- **Packet vs C6 (`STREAM+DRIFT + downsample` = {a6:.1f}%):** {c2_c6_txt}; {c3_c6_txt}.")
    lines.append(
        f"- *Reminder:* Strict accuracy counts truncated and declined (`{{\"answer\": null}}`) as wrong. "
        f"`T4*` and `T7*` (uninformative) plus `T5†` and `T8†` (thin) are excluded from headline verdicts; "
        f"C8 (post-hoc design) is kept in Tables A & B for reference and excluded from verdicts."
    )

    lines.append("")
    lines.append(f"Full prompts, replies, grades, and tool traces saved to `{results_out}`.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Templated 8-condition QA fidelity & token-efficiency benchmark on ALL real NAB holdout streams."
    )
    parser.add_argument("--nab-dir", type=Path, default=Path("/tmp/NAB"), help="Path to local numenta/NAB clone.")
    parser.add_argument("--answer-key", type=Path, default=DEFAULT_ANSWER_KEY_PATH, help="Locked answer key JSON path.")
    parser.add_argument("--results-out", type=Path, default=None, help="Output JSON path (default: qa_results_<model>.json).")
    parser.add_argument("--repeats", type=int, default=3, help="Repeats for Conditions 2-8 (Condition 1 always runs once; default: 3).")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0).")
    parser.add_argument("--max-output-tokens", type=int, default=16000, help="Max output tokens per turn including reasoning tokens (default: 16000).")
    parser.add_argument("--concurrency", type=int, default=8, help="Parallel worker threads per condition/repeat (default: 8).")
    parser.add_argument(
        "--prompt-variant",
        type=str,
        choices=("strict_decline", "estimate_ok"),
        default="strict_decline",
        help="System prompt variant: 'strict_decline' (decline if unsure) or 'estimate_ok' (best estimate from summaries/samples).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Draw a deterministic stratified sample (seed 0) of N questions across templates and streams.")
    parser.add_argument("--raw-limit", type=int, default=None, help="Cap Condition 1 (Raw CSV) to a stratified sample of N questions from the active set (seed 0); Conditions 2-8 stay on the full active set.")
    parser.add_argument("--max-context-tokens", type=int, default=None, help="Override model context limit for Condition 1 not-runnable check.")
    parser.add_argument("--provider", type=str, default=None, help="Optional override: 'openai' or 'anthropic'.")
    parser.add_argument("--model", type=str, default=None, help="LLM model ID (writes to qa_results_<model>.json unless --results-out is set).")
    parser.add_argument("--base-url", type=str, default=None, help="Optional base URL override.")
    parser.add_argument("--dry-run", action="store_true", help="Lock answer key, verify token parity & grader self-test without LLM calls.")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation prompt before live LLM calls.")
    args = parser.parse_args()

    # Step 1: Always generate & lock the full templated answer key FIRST strictly from real NAB raw CSVs + windows
    all_questions, skips = build_locked_answer_key(args.nab_dir, args.answer_key)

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
        else default_results_path_for_model(model, prompt_variant)
    )
    enc = get_tokenizer(model if api_key else None)
    context_limit = infer_context_limit(model, args.max_context_tokens)

    # Step 2: Build all 8 condition representations across all real holdout streams
    bundles = build_stream_bundles(args.nab_dir, enc)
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
            )
        )
        return

    # Step 3: Print estimated total input tokens per condition and stop for confirmation unless --yes
    est = estimate_input_tokens_per_condition(
        run_questions,
        bundles,
        enc,
        repeats_c2_to_6=max(1, args.repeats),
        context_limit=context_limit,
        raw_questions=raw_questions,
        system_prompt=system_prompt,
    )
    raw_cap_str = f", raw_limit={len(raw_questions)}" if len(raw_questions) < len(run_questions) else ""
    print(f"Pre-flight token estimate for `{model}` ({provider}, variant=`{prompt_variant}`, {len(run_questions)} questions{raw_cap_str}, context_limit={context_limit:,}, out={results_out.name}):")
    grand_total = 0
    for ck, clbl in CONDITIONS:
        e = est[ck]
        grand_total += e["est_input_tokens_total"]
        note = " (+tool round trips)" if ck in ("packet_plus_inspect", "bucketed_plus_inspect") else ""
        print(
            f"  {clbl:48s} | reps={e['repeats']} | target={e['target_questions']:3d} | runnable={e['runnable_questions']:3d} "
            f"| not_runnable={e['not_runnable_questions']:3d} | est_input_tokens={e['est_input_tokens_total']:>11,}{note}"
        )
    print(f"  {'TOTAL ESTIMATED INPUT TOKENS':48s} | {grand_total:>11,}\n")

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
    )
    print(report)


if __name__ == "__main__":
    main()
