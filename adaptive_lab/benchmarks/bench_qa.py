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
from collections import defaultdict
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

CONDITIONS: tuple[tuple[str, str], ...] = (
    ("raw_csv", "1. Raw CSV"),
    ("compact_packet", "2. Compact packet only"),
    ("packet_plus_inspect", "3. Compact packet + inspect_window"),
    ("downsampled_matched", "4. Uniformly downsampled CSV"),
    ("bucketed_aggregates", "5. Bucketed aggregates (min/mean/max)"),
    ("drift_plus_downsample", "6. STREAM+DRIFT + downsampled"),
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


def build_locked_answer_key(
    nab_dir: Path,
    out_path: Path = DEFAULT_ANSWER_KEY_PATH,
    *,
    cap_per_stream_template: int = 4,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Generate templated questions T1-T8 across ALL 38 sorted holdout streams strictly from raw CSV + NAB windows.

    Does not inspect detector output or packet contents. Logs every skipped template application.
    """
    streams, _, _, _ = bench_nab.load_nab_corpus(nab_dir)
    _, holdout = bench_nab.split_train_holdout(streams)
    holdout = sorted(holdout, key=lambda s: s.rel_path)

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

    # --- Per-stream templates T1..T7 across ALL 38 sorted holdout streams ---
    for st in holdout:
        rel = st.rel_path
        ts = st.timestamps
        vals = st.values
        n = len(vals)
        is_constant = float(np.min(vals)) == float(np.max(vals))

        # T1: Extreme timing (highest & lowest value dates, exact date, earliest if tied)
        if is_constant:
            _log_skip("T1", rel, "constant_stream_min_equals_max")
        else:
            hi_idx = int(np.argmax(vals))
            lo_idx = int(np.argmin(vals))
            hi_date = ts[hi_idx].strftime("%Y-%m-%d")
            lo_date = ts[lo_idx].strftime("%Y-%m-%d")
            _add_capped(
                "T1",
                rel,
                [
                    {
                        "streams": [rel],
                        "answer_type": "exact_date",
                        "question": (
                            f"In telemetry stream '{rel}', on what date (YYYY-MM-DD) does the single "
                            f"highest value occur? (If tied, give the earliest date.) "
                            f"Return JSON {{\"answer\": \"YYYY-MM-DD\"}}."
                        ),
                        "ground_truth": hi_date,
                        "meta": {"extremum": "max", "value": float(vals[hi_idx]), "timestamp": ts[hi_idx].strftime(TS_FMT)},
                    },
                    {
                        "streams": [rel],
                        "answer_type": "exact_date",
                        "question": (
                            f"In telemetry stream '{rel}', on what date (YYYY-MM-DD) does the single "
                            f"lowest value occur? (If tied, give the earliest date.) "
                            f"Return JSON {{\"answer\": \"YYYY-MM-DD\"}}."
                        ),
                        "ground_truth": lo_date,
                        "meta": {"extremum": "min", "value": float(vals[lo_idx]), "timestamp": ts[lo_idx].strftime(TS_FMT)},
                    },
                ],
            )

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

        # T4: Net change — signed median(last 10%) - median(first 20%), ±15%
        net_diff = m_last - m_first
        _add_capped(
            "T4",
            rel,
            [
                {
                    "streams": [rel],
                    "answer_type": "number",
                    "rel_tol": 0.15,
                    "signed": True,
                    "question": (
                        f"In telemetry stream '{rel}', by how much does the median of the last 10% of readings "
                        f"(last {n_last} rows) differ from the median of the first 20% of readings (first {n_first} rows), "
                        f"computed as `median(last 10%) - median(first 20%)` (signed number)? "
                        f"Return JSON {{\"answer\": <number>}}."
                    ),
                    "ground_truth": round(net_diff, 6),
                    "meta": {"median_first_20pct": round(m_first, 6), "median_last_10pct": round(m_last, 6)},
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

        # T6: Absence — longest gap between labelled windows, middle third; does any reading exceed 99.9th pct?
        if len(st.windows) < 2:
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
                x_999 = float(np.percentile(vals, 99.9))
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

        # T7: Count — upward crossings strictly above 99th percentile after being strictly below it
        if is_constant:
            _log_skip("T7", rel, "constant_stream_min_equals_max")
        else:
            x_99 = float(np.percentile(vals, 99.0))
            x_99_fmt = _fmt_val(x_99)
            crossings = _count_upward_crossings(vals, x_99)
            _add_capped(
                "T7",
                rel,
                [
                    {
                        "streams": [rel],
                        "answer_type": "crossing_count",
                        "question": (
                            f"In telemetry stream '{rel}', how many separate times does the value cross strictly "
                            f"above {x_99_fmt} after previously being strictly below {x_99_fmt} (remaining above for "
                            f"consecutive readings counts as one crossing)? Return JSON {{\"answer\": <integer>}}."
                        ),
                        "ground_truth": crossings,
                        "meta": {"p99": round(x_99, 6)},
                    }
                ],
            )

    # --- T8: Cross-stream groups of 4 consecutive sorted streams per NAB folder ---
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
        "schema_version": 2,
        "generated_from": "ALL 38 sorted NAB holdout streams (raw CSVs + labels/combined_windows.json; zero detector peeking)",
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


def build_stream_bundles(
    nab_dir: Path,
    enc: tiktoken.Encoding,
) -> dict[str, StreamBundle]:
    """Build all 6 condition payloads for ALL 38 sorted holdout streams."""
    streams, _, _, _ = bench_nab.load_nab_corpus(nab_dir)
    _, holdout = bench_nab.split_train_holdout(streams)
    holdout = sorted(holdout, key=lambda s: s.rel_path)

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


# ---------------------------------------------------------------------------
# 5. Deterministic Grader Against Locked Answer Key
# ---------------------------------------------------------------------------


def _extract_json_answer(text: str) -> Any:
    s = (text or "").strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and "answer" in obj:
            return obj["answer"]
    except json.JSONDecodeError:
        pass
    matches = re.findall(r"\{[^{}]*\"answer\"[^{}]*\}", s, flags=re.DOTALL)
    for m in reversed(matches):
        try:
            obj = json.loads(m)
            if isinstance(obj, dict) and "answer" in obj:
                return obj["answer"]
        except json.JSONDecodeError:
            continue
    return s


def grade_answer(q: dict[str, Any], raw_reply: str) -> dict[str, Any]:
    """Deterministically grade a reply; returns {correct, tol1_correct (for T7), parsed}."""
    parsed = _extract_json_answer(raw_reply)
    atype = q["answer_type"]
    gt = q["ground_truth"]

    if atype == "exact_date":
        m = re.search(r"\d{4}-\d{2}-\d{2}", str(parsed).strip())
        if not m:
            return {"correct": False, "parsed": parsed}
        date_str = m.group(0)
        return {"correct": (date_str == gt), "parsed": date_str}

    if atype == "end_state_t3":
        s = str(parsed).strip().lower().replace(" ", "_").replace("-", "_")
        if s in ("within_10%", "within10pct", "within_10_pct", "within", "same"):
            s = "within_10pct"
        elif s in ("above", "up", "elevated"):
            s = "higher"
        elif s in ("below", "down", "depressed"):
            s = "lower"
        return {"correct": (s == gt), "parsed": s}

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
        return {"correct": (norm == gt), "parsed": norm}

    if atype == "crossing_count":
        try:
            val = int(round(float(str(parsed).replace(",", "").strip())))
        except ValueError:
            m = re.search(r"-?\d+", str(parsed).replace(",", ""))
            if not m:
                return {"correct": False, "tol1_correct": False, "parsed": parsed}
            val = int(m.group(0))
        gt_i = int(gt)
        return {
            "correct": (val == gt_i),
            "tol1_correct": (abs(val - gt_i) <= 1),
            "parsed": val,
        }

    if atype == "number":
        try:
            val = float(str(parsed).replace(",", "").strip())
        except ValueError:
            m = re.search(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", str(parsed).replace(",", ""))
            if not m:
                return {"correct": False, "parsed": parsed}
            val = float(m.group(0))
        gt_f = float(gt)
        rel_tol = float(q.get("rel_tol", 0.05))
        tol = rel_tol * abs(gt_f) if gt_f != 0.0 else 1e-6
        ok = abs(val - gt_f) <= tol
        return {"correct": ok, "parsed": val}

    if atype == "stream_choice":
        s = str(parsed).strip().strip("'\"")
        ok = (s == gt) or (Path(s).name == Path(gt).name and s != "")
        return {"correct": ok, "parsed": s}

    return {"correct": (str(parsed).strip() == str(gt).strip()), "parsed": parsed}


def run_grader_self_test(questions: list[dict[str, Any]], bundles: dict[str, StreamBundle]) -> None:
    """Verify deterministic grader accepts all locked ground truths, rejects wrong values, and inspect_window works."""
    for q in questions:
        gt = q["ground_truth"]
        res_ok = grade_answer(q, json.dumps({"answer": gt}))
        assert res_ok["correct"] is True, f"Grader rejected exact GT for {q['id']} ({q['template']})"

        atype = q["answer_type"]
        if atype == "exact_date":
            assert grade_answer(q, '{"answer": "1999-01-01"}')["correct"] is False
        elif atype == "end_state_t3":
            wrong = "lower" if gt != "lower" else "higher"
            assert grade_answer(q, json.dumps({"answer": wrong}))["correct"] is False
        elif atype == "yes_no":
            wrong = "no" if gt == "yes" else "yes"
            assert grade_answer(q, json.dumps({"answer": wrong}))["correct"] is False
        elif atype == "crossing_count":
            g_off1 = grade_answer(q, json.dumps({"answer": int(gt) + 1}))
            assert g_off1["correct"] is False and g_off1["tol1_correct"] is True
            g_off2 = grade_answer(q, json.dumps({"answer": int(gt) + 3}))
            assert g_off2["correct"] is False and g_off2["tol1_correct"] is False
        elif atype == "number":
            gt_f = float(gt)
            far_val = (gt_f * 2.0 + 10.0) if gt_f != 0.0 else 10.0
            assert grade_answer(q, json.dumps({"answer": far_val}))["correct"] is False
        elif atype == "stream_choice":
            other = next(s for s in q["streams"] if s != gt)
            assert grade_answer(q, json.dumps({"answer": other}))["correct"] is False

    # Smoke-check inspect_window on single-stream and cross-stream contexts
    sample_rel = next(k for k, b in bundles.items() if b.windows_by_id)
    out_w = execute_inspect_window({sample_rel: bundles[sample_rel]}, window_id="W1")
    assert "INSPECT stream=" in out_w and "timestamp,value" in out_w
    t8_q = next((q for q in questions if q["template"] == "T8"), None)
    if t8_q:
        multi = {s: bundles[s] for s in t8_q["streams"]}
        first_s = t8_q["streams"][0]
        t_start = bundles[first_s].stream.timestamps[0].strftime("%Y-%m-%d")
        out_m = execute_inspect_window(multi, stream=first_s, t_start=t_start, t_end=t_start)
        assert f"INSPECT stream={first_s}" in out_m


# ---------------------------------------------------------------------------
# 6. Prompt Builder & Live Multi-Provider LLM Runner
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a precise telemetry analyst. Answer the question using ONLY the provided data "
    "(and the `inspect_window` tool if available). Return ONLY a single valid JSON object "
    "of the form {\"answer\": ...} with no extra prose."
)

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
    allow_inspect: bool,
    temperature: float,
    max_tokens: int = 2048,
    max_tool_turns: int = 4,
) -> dict[str, Any]:
    total_prompt_tok = 0
    total_completion_tok = 0
    tool_calls_log: list[dict[str, Any]] = []
    last_finish_reason: str | None = None

    with httpx.Client(timeout=180.0) as client:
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
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "system": SYSTEM_PROMPT,
                    "messages": messages,
                }
                if allow_inspect:
                    body["tools"] = [INSPECT_TOOL_ANTHROPIC]
                resp, net_err = _post_with_retry(
                    client, f"{base_url}/v1/messages", headers=headers, body=body
                )
                if net_err is not None or resp is None:
                    return {
                        "reply": "",
                        "error": net_err or "Transport error",
                        "not_runnable": False,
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

                if not tool_uses or not allow_inspect:
                    break

                messages.append({"role": "assistant", "content": blocks})
                tool_results: list[dict[str, Any]] = []
                for tu in tool_uses:
                    inp = tu.get("input") or {}
                    out_str = execute_inspect_window(
                        allowed_bundles,
                        stream=inp.get("stream"),
                        window_id=inp.get("window_id"),
                        t_start=inp.get("t_start"),
                        t_end=inp.get("t_end"),
                        pad_points=int(inp.get("pad_points", 8)),
                    )
                    tool_calls_log.append({"tool": tu.get("name"), "args": inp, "result_preview": out_str[:300]})
                    tool_results.append(
                        {"type": "tool_result", "tool_use_id": tu["id"], "content": out_str}
                    )
                messages.append({"role": "user", "content": tool_results})

            return {
                "reply": final_text,
                "error": None,
                "not_runnable": False,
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
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        final_text = ""

        for _ in range(max_tool_turns + 1):
            body = {
                "model": model,
                "max_tokens": max_tokens,
                "messages": messages,
            }
            # Reasoning models (o1/o3/o4) disallow temperature=0; send temperature when supported
            if not re.match(r"^o[134](-|$)", model.strip().lower()):
                body["temperature"] = temperature
            if allow_inspect:
                body["tools"] = [INSPECT_TOOL_OPENAI]
                body["tool_choice"] = "auto"
            resp, net_err = _post_with_retry(
                client, f"{base_url}/chat/completions", headers=headers, body=body
            )
            if net_err is not None or resp is None:
                return {
                    "reply": "",
                    "error": net_err or "Transport error",
                    "not_runnable": False,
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
            if not tcs or not allow_inspect:
                break

            messages.append(msg)
            for tc in tcs:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                out_str = execute_inspect_window(
                    allowed_bundles,
                    stream=args.get("stream"),
                    window_id=args.get("window_id"),
                    t_start=args.get("t_start"),
                    t_end=args.get("t_end"),
                    pad_points=int(args.get("pad_points", 8)),
                )
                tool_calls_log.append({"tool": fn.get("name"), "args": args, "result_preview": out_str[:300]})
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
            "finish_reason": last_finish_reason,
            "prompt_tokens": total_prompt_tok,
            "completion_tokens": total_completion_tok,
            "tool_calls": tool_calls_log,
        }


# ---------------------------------------------------------------------------
# 7. Dry-Run Audit, Pre-Flight Cost Estimate & Live Report (Tables A, B, C + Verdicts)
# ---------------------------------------------------------------------------


def estimate_input_tokens_per_condition(
    questions: list[dict[str, Any]],
    bundles: dict[str, StreamBundle],
    enc: tiktoken.Encoding,
    *,
    repeats_c2_to_6: int,
    context_limit: int,
) -> dict[str, dict[str, int]]:
    sys_tok = count_tokens(SYSTEM_PROMPT, enc)
    est: dict[str, dict[str, int]] = {}
    for cond_key, _ in CONDITIONS:
        reps = 1 if cond_key == "raw_csv" else repeats_c2_to_6
        runnable_q = 0
        not_runnable_q = 0
        single_pass_tok = 0
        for q in questions:
            prompt = build_condition_prompt(cond_key, q, bundles)
            p_tok = sys_tok + count_tokens(prompt, enc)
            if cond_key == "raw_csv" and (p_tok + 512 > context_limit):
                not_runnable_q += 1
            else:
                runnable_q += 1
                single_pass_tok += p_tok
        est[cond_key] = {
            "repeats": reps,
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
) -> str:
    lines: list[str] = []
    counts = {t: sum(1 for q in questions if q["template"] == t) for t in TEMPLATE_ORDER}
    skip_counts = {t: sum(1 for s in skips if s["template"] == t) for t in TEMPLATE_ORDER}

    lines.append(
        f"### Locked Templated Answer Key Summary ({len(questions)} questions across ALL {len(bundles)} NAB holdout streams)"
    )
    lines.append("")
    lines.append("| Template | Questions | Skipped | Description |")
    lines.append("| :--- | :---: | :---: | :--- |")
    desc = {
        "T1": "Extreme timing (exact highest & lowest value dates)",
        "T2": "Labelled event extremum (max/min per NAB window, ±5%)",
        "T3": "End state (median last 10% vs median first 20%, ±10% band)",
        "T4": "Net change (signed median last 10% - median first 20%, ±15%)",
        "T5": "Ordinary period (3rd full calendar week mean, no window overlap, ±10%)",
        "T6": "Absence (longest inter-window gap middle third vs 99.9th pct, yes/no)",
        "T7": "Count (upward crossings above 99th pct; exact & ±1 reported separately)",
        "T8": "Cross-stream (groups of 4 per NAB folder: largest max/median ratio)",
    }
    for t in TEMPLATE_ORDER:
        lines.append(f"| **{t}** | {counts[t]} | {skip_counts[t]} | {desc[t]} |")
    lines.append(f"| **TOTAL** | **{len(questions)}** | **{len(skips)}** | Locked at `{DEFAULT_ANSWER_KEY_PATH}` |")
    lines.append("")

    # Token parity across Conditions 2, 4, 5, 6 on all 38 holdout streams
    c1_t = [b.raw_tokens for b in bundles.values()]
    c2_t = [b.packet_tokens for b in bundles.values()]
    c4_t = [b.downsampled_tokens for b in bundles.values()]
    c5_t = [b.bucketed_tokens for b in bundles.values()]
    c6_t = [b.drift_plus_ds_tokens for b in bundles.values()]

    def _parity_stats(other: list[int]) -> tuple[float, float, int]:
        diffs = [o - p for o, p in zip(other, c2_t)]
        return statistics.mean(other), statistics.mean(diffs), max(abs(d) for d in diffs)

    m4, d4, mx4 = _parity_stats(c4_t)
    m5, d5, mx5 = _parity_stats(c5_t)
    m6, d6, mx6 = _parity_stats(c6_t)

    lines.append(f"### Exact Token Parity Across All {len(bundles)} Holdout Streams (`tiktoken:{enc.name}`)")
    lines.append("")
    lines.append("| Condition | Mean Tokens / Stream | Mean Diff vs C2 | Max |Diff| vs C2 |")
    lines.append("| :--- | :---: | :---: | :---: |")
    lines.append(f"| **1. Raw CSV** | {statistics.mean(c1_t):,.1f} | — | — |")
    lines.append(f"| **2. Compact packet only** | {statistics.mean(c2_t):,.1f} | 0.0 | 0 |")
    lines.append(f"| **4. Uniformly downsampled CSV** | {m4:,.1f} | {d4:+.1f} | {mx4} |")
    lines.append(f"| **5. Bucketed aggregates (min/mean/max)** | {m5:,.1f} | {d5:+.1f} | {mx5} |")
    lines.append(f"| **6. STREAM+DRIFT + downsampled** | {m6:,.1f} | {d6:+.1f} | {mx6} |")
    lines.append("")

    est = estimate_input_tokens_per_condition(
        questions, bundles, enc, repeats_c2_to_6=3, context_limit=context_limit
    )
    lines.append(
        f"### Estimated Live Run Input Tokens ({len(questions)} questions; C1×1, C2-6×3; context limit={context_limit:,})"
    )
    lines.append("")
    lines.append("| Condition | Repeats | Runnable Qs | Not Runnable | Est. Total Input Tokens |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for ck, clbl in CONDITIONS:
        e = est[ck]
        note = " (+tool round trips)" if ck == "packet_plus_inspect" else ""
        lines.append(
            f"| {clbl} | {e['repeats']} | {e['runnable_questions']} | {e['not_runnable_questions']} | "
            f"{e['est_input_tokens_total']:,}{note} |"
        )
    lines.append("")
    lines.append("Grader self-test: PASSED on all locked questions + negative checks + `inspect_window` smoke test.")
    lines.append("No LLM API key configured (or `--dry-run` requested): no accuracy numbers reported.")
    return "\n".join(lines)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.mean(vals), statistics.stdev(vals)


def run_live_benchmark(
    *,
    questions: list[dict[str, Any]],
    bundles: dict[str, StreamBundle],
    provider: str,
    api_key: str,
    base_url: str,
    model: str,
    enc: tiktoken.Encoding,
    repeats_c2_to_6: int,
    temperature: float,
    max_tokens: int,
    context_limit: int,
    concurrency: int,
    results_out: Path,
) -> str:
    """Execute live benchmark concurrently across all 6 conditions and produce Tables A, B, C + plain verdicts."""
    all_records: dict[str, list[dict[str, Any]]] = {}
    cond_stats: dict[str, dict[str, Any]] = {}
    workers = max(1, int(concurrency))
    sys_tok = count_tokens(SYSTEM_PROMPT, enc)

    for cond_key, cond_label in CONDITIONS:
        reps = 1 if cond_key == "raw_csv" else repeats_c2_to_6
        allow_inspect = cond_key == "packet_plus_inspect"

        # Precompute prompts and prompt token counts once per condition
        precomputed: list[tuple[dict[str, Any], str, int]] = []
        for q in questions:
            prompt = build_condition_prompt(cond_key, q, bundles)
            precomputed.append((q, prompt, sys_tok + count_tokens(prompt, enc)))

        records: list[dict[str, Any]] = []
        rep_overall_accs: list[float] = []
        rep_tpl_accs: dict[str, list[float]] = {t: [] for t in TEMPLATE_ORDER}
        rep_t7_tol1_accs: list[float] = []

        total_tokens_all = 0
        total_correct_all = 0
        total_runnable_all = 0
        total_not_runnable_all = 0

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
                allow_inspect=allow_inspect,
                temperature=temperature,
                max_tokens=max_tokens,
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
                    "not_runnable": True,
                    "finish_reason": None,
                    "error": call["error"],
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "tool_calls": [],
                }

            grade = (
                {"correct": False, "tol1_correct": False, "parsed": None}
                if call["error"]
                else grade_answer(q, call["reply"])
            )
            rec: dict[str, Any] = {
                "repeat": rep,
                "id": q["id"],
                "template": q["template"],
                "streams": q["streams"],
                "prompt": prompt,
                "reply": call["reply"],
                "ground_truth": q["ground_truth"],
                "parsed": grade.get("parsed"),
                "correct": bool(grade["correct"]),
                "not_runnable": False,
                "finish_reason": call.get("finish_reason"),
                "error": call["error"],
                "prompt_tokens": int(call["prompt_tokens"]),
                "completion_tokens": int(call["completion_tokens"]),
                "tool_calls": call["tool_calls"],
            }
            if q["template"] == "T7":
                rec["tol1_correct"] = bool(grade.get("tol1_correct", rec["correct"]))
            return rec

        n_q = len(precomputed)
        log_step = 1 if n_q <= 20 else 10

        for rep in range(1, reps + 1):
            t_rep0 = time.monotonic()
            rep_records: list[dict[str, Any] | None] = [None] * n_q
            done_cnt = 0
            err_cnt = 0
            nr_cnt = 0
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
                        if rec["correct"]:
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
                            f"(acc={acc_so_far:5.1f}%, err={err_cnt}, nr={nr_cnt}, tools={tc_cnt}, {elapsed:5.1f}s)",
                            file=sys.stderr,
                            flush=True,
                        )

            runnable_n = 0
            correct_n = 0
            tpl_runnable: dict[str, int] = defaultdict(int)
            tpl_correct: dict[str, int] = defaultdict(int)
            t7_tol1_correct = 0

            for rec in rep_records:
                assert rec is not None
                records.append(rec)
                if rec["not_runnable"]:
                    total_not_runnable_all += 1
                    continue
                runnable_n += 1
                total_runnable_all += 1
                tpl_runnable[rec["template"]] += 1
                total_tokens_all += int(rec["prompt_tokens"]) + int(rec["completion_tokens"])
                if rec["correct"]:
                    correct_n += 1
                    total_correct_all += 1
                    tpl_correct[rec["template"]] += 1
                if rec["template"] == "T7" and rec.get("tol1_correct"):
                    t7_tol1_correct += 1

            if runnable_n > 0:
                rep_overall_accs.append(100.0 * correct_n / runnable_n)
            for t in TEMPLATE_ORDER:
                if tpl_runnable[t] > 0:
                    rep_tpl_accs[t].append(100.0 * tpl_correct[t] / tpl_runnable[t])
            if tpl_runnable["T7"] > 0:
                rep_t7_tol1_accs.append(100.0 * t7_tol1_correct / tpl_runnable["T7"])

        all_records[cond_key] = records
        ov_mean, ov_std = _mean_std(rep_overall_accs)
        mean_tok_per_q = (total_tokens_all / total_runnable_all) if total_runnable_all > 0 else 0.0
        tok_per_correct = (total_tokens_all / total_correct_all) if total_correct_all > 0 else float("inf")

        tpl_summary: dict[str, dict[str, float | None]] = {}
        for t in TEMPLATE_ORDER:
            if rep_tpl_accs[t]:
                tm, ts_ = _mean_std(rep_tpl_accs[t])
                tpl_summary[t] = {"mean": round(tm, 2), "std": round(ts_, 2)}
            else:
                tpl_summary[t] = {"mean": None, "std": None}
        t7_tol1_m, t7_tol1_s = _mean_std(rep_t7_tol1_accs) if rep_t7_tol1_accs else (None, None)

        cond_stats[cond_key] = {
            "label": cond_label,
            "repeats": reps,
            "runnable_per_repeat": total_runnable_all // reps if reps else 0,
            "not_runnable_per_repeat": total_not_runnable_all // reps if reps else 0,
            "overall_mean_acc": round(ov_mean, 2),
            "overall_std_acc": round(ov_std, 2),
            "by_template": tpl_summary,
            "t7_tol1_mean_acc": round(t7_tol1_m, 2) if t7_tol1_m is not None else None,
            "t7_tol1_std_acc": round(t7_tol1_s, 2) if t7_tol1_s is not None else None,
            "mean_total_tokens_per_q": round(mean_tok_per_q, 1),
            "tokens_per_correct_answer": round(tok_per_correct, 1) if math.isfinite(tok_per_correct) else None,
        }

    # Condition 3 inspect_window breakdown (Table C)
    c3_recs = [r for r in all_records["packet_plus_inspect"] if not r["not_runnable"]]
    c3_called = [r for r in c3_recs if len(r["tool_calls"]) > 0]
    c3_not_called = [r for r in c3_recs if len(r["tool_calls"]) == 0]
    c3_call_share = (100.0 * len(c3_called) / len(c3_recs)) if c3_recs else 0.0
    c3_acc_called = (100.0 * sum(1 for r in c3_called if r["correct"]) / len(c3_called)) if c3_called else None
    c3_acc_not_called = (
        (100.0 * sum(1 for r in c3_not_called if r["correct"]) / len(c3_not_called)) if c3_not_called else None
    )
    table_c_stats = {
        "total_evals": len(c3_recs),
        "called_count": len(c3_called),
        "call_share_pct": round(c3_call_share, 2),
        "acc_when_called_pct": round(c3_acc_called, 2) if c3_acc_called is not None else None,
        "acc_when_not_called_pct": round(c3_acc_not_called, 2) if c3_acc_not_called is not None else None,
    }

    # Save every prompt, reply, grade, tool call, and token count to qa_results.json
    results_out.parent.mkdir(parents=True, exist_ok=True)
    results_out.write_text(
        json.dumps(
            {
                "provider": provider,
                "model": model,
                "temperature": temperature,
                "context_limit": context_limit,
                "question_count": len(questions),
                "repeats_c1": 1,
                "repeats_c2_to_6": repeats_c2_to_6,
                "summary": cond_stats,
                "condition3_inspect_breakdown": table_c_stats,
                "records": all_records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # --- Format Markdown Report: Tables A, B, C + Plain Verdicts ---
    lines: list[str] = []
    lines.append(
        f"## QA Benchmark Report — `{model}` ({provider}, {len(questions)} questions, C1×1 / C2-6×{repeats_c2_to_6}, temp={temperature})"
    )
    lines.append("")

    # Table A: Accuracy (mean ± std) by condition × template
    lines.append("### Table A: Accuracy (Mean ± Std %) by Condition × Template")
    lines.append("")
    cols = list(TEMPLATE_ORDER) + ["T7 (±1)"]
    lines.append("| Condition | " + " | ".join(cols) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in cols) + " |")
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
        if s["t7_tol1_mean_acc"] is None:
            cells.append("n/r")
        elif s["repeats"] == 1:
            cells.append(f"{s['t7_tol1_mean_acc']:.1f}%")
        else:
            cells.append(f"{s['t7_tol1_mean_acc']:.1f}±{s['t7_tol1_std_acc']:.1f}%")
        lines.append(f"| **{s['label']}** | " + " | ".join(cells) + " |")
    lines.append("")

    # Table B: Overall accuracy, mean total tokens/Q, tokens per correct answer
    lines.append("### Table B: Overall Accuracy & Token Efficiency")
    lines.append("")
    lines.append("| Condition | Runnable Qs | Overall Accuracy | Mean Total Tokens / Q | Tokens / Correct Answer |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for ck, _ in CONDITIONS:
        s = cond_stats[ck]
        acc_str = (
            f"{s['overall_mean_acc']:.1f}%"
            if s["repeats"] == 1
            else f"{s['overall_mean_acc']:.1f}% ± {s['overall_std_acc']:.1f}%"
        )
        tpc = f"{s['tokens_per_correct_answer']:,.1f}" if s["tokens_per_correct_answer"] is not None else "∞"
        run_str = (
            f"{s['runnable_per_repeat']}/{len(questions)} ({s['not_runnable_per_repeat']} not runnable)"
            if s["not_runnable_per_repeat"] > 0
            else f"{s['runnable_per_repeat']}/{len(questions)}"
        )
        lines.append(
            f"| **{s['label']}** | {run_str} | {acc_str} | {s['mean_total_tokens_per_q']:,.1f} | {tpc} |"
        )
    lines.append("")

    # Table C: Condition 3 inspect_window call share & accuracy split
    lines.append("### Table C: Condition 3 (`inspect_window`) Usage & Accuracy Split")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| :--- | :---: |")
    lines.append(
        f"| Questions where `inspect_window` was called | {table_c_stats['called_count']}/{table_c_stats['total_evals']} ({table_c_stats['call_share_pct']:.1f}%) |"
    )
    acc_c = f"{table_c_stats['acc_when_called_pct']:.1f}%" if table_c_stats["acc_when_called_pct"] is not None else "n/a"
    acc_nc = (
        f"{table_c_stats['acc_when_not_called_pct']:.1f}%"
        if table_c_stats["acc_when_not_called_pct"] is not None
        else "n/a"
    )
    lines.append(f"| Accuracy WITH `inspect_window` call | {acc_c} |")
    lines.append(f"| Accuracy WITHOUT `inspect_window` call | {acc_nc} |")
    lines.append("")

    # Plain Verdicts (a, b, c)
    a2 = cond_stats["compact_packet"]["overall_mean_acc"]
    a3 = cond_stats["packet_plus_inspect"]["overall_mean_acc"]
    a4 = cond_stats["downsampled_matched"]["overall_mean_acc"]
    a5 = cond_stats["bucketed_aggregates"]["overall_mean_acc"]
    a6 = cond_stats["drift_plus_downsample"]["overall_mean_acc"]

    def _beats_templates(cand_key: str, ref_key: str) -> list[str]:
        out: list[str] = []
        for t in TEMPLATE_ORDER:
            cm = cond_stats[cand_key]["by_template"][t]["mean"]
            rm = cond_stats[ref_key]["by_template"][t]["mean"]
            if cm is not None and rm is not None and cm > rm:
                out.append(t)
        return out

    def _loses_templates(cand_key: str, ref_key: str) -> list[str]:
        out: list[str] = []
        for t in TEMPLATE_ORDER:
            cm = cond_stats[cand_key]["by_template"][t]["mean"]
            rm = cond_stats[ref_key]["by_template"][t]["mean"]
            if cm is not None and rm is not None and cm < rm:
                out.append(t)
        return out

    lines.append("### Plain Verdicts")
    lines.append(
        f"- **a) Packet (2 or 3) vs. Bucketed Aggregates (5 = {a5:.1f}%):** "
        f"C2 ({a2:.1f}%) {'BEATS' if a2 > a5 else 'DOES NOT BEAT'} C5 overall (beats on: {_beats_templates('compact_packet', 'bucketed_aggregates') or 'none'}); "
        f"C3 ({a3:.1f}%) {'BEATS' if a3 > a5 else 'DOES NOT BEAT'} C5 overall (beats on: {_beats_templates('packet_plus_inspect', 'bucketed_aggregates') or 'none'})."
    )
    lines.append(
        f"- **b) Packet (2 or 3) vs. STREAM+DRIFT + Downsample (6 = {a6:.1f}%):** "
        f"C2 ({a2:.1f}%) {'BEATS' if a2 > a6 else 'DOES NOT BEAT'} C6 ({a2 - a6:+.1f} pp); "
        f"C3 ({a3:.1f}%) {'BEATS' if a3 > a6 else 'DOES NOT BEAT'} C6 ({a3 - a6:+.1f} pp)."
    )
    lines.append(
        f"- **c) Templates where Packet LOSES to 4, 5, or 6:** "
        f"C2 loses to C4 on {_loses_templates('compact_packet', 'downsampled_matched') or 'none'}, "
        f"to C5 on {_loses_templates('compact_packet', 'bucketed_aggregates') or 'none'}, "
        f"to C6 on {_loses_templates('compact_packet', 'drift_plus_downsample') or 'none'}; "
        f"C3 loses to C4 on {_loses_templates('packet_plus_inspect', 'downsampled_matched') or 'none'}, "
        f"to C5 on {_loses_templates('packet_plus_inspect', 'bucketed_aggregates') or 'none'}, "
        f"to C6 on {_loses_templates('packet_plus_inspect', 'drift_plus_downsample') or 'none'}."
    )
    lines.append("")
    lines.append(f"Full prompts, replies, grades, and tool traces saved to `{results_out}`.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Templated 6-condition QA fidelity & token-efficiency benchmark on ALL 38 NAB holdout streams."
    )
    parser.add_argument("--nab-dir", type=Path, default=Path("/tmp/NAB"), help="Path to local numenta/NAB clone.")
    parser.add_argument("--answer-key", type=Path, default=DEFAULT_ANSWER_KEY_PATH, help="Locked answer key JSON path.")
    parser.add_argument("--results-out", type=Path, default=DEFAULT_RESULTS_PATH, help="Full run results JSON path.")
    parser.add_argument("--repeats", type=int, default=3, help="Repeats for Conditions 2-6 (Condition 1 always runs once; default: 3).")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0).")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max completion tokens per turn, including reasoning tokens (default: 2048).")
    parser.add_argument("--concurrency", type=int, default=8, help="Parallel worker threads per condition/repeat (default: 8).")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N questions for a cheap smoke test.")
    parser.add_argument("--max-context-tokens", type=int, default=None, help="Override model context limit for Condition 1 not-runnable check.")
    parser.add_argument("--provider", type=str, default=None, help="Optional override: 'openai' or 'anthropic'.")
    parser.add_argument("--model", type=str, default=None, help="Optional LLM model override.")
    parser.add_argument("--base-url", type=str, default=None, help="Optional base URL override.")
    parser.add_argument("--dry-run", action="store_true", help="Lock answer key, verify token parity & grader self-test without LLM calls.")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation prompt before live LLM calls.")
    args = parser.parse_args()

    # Step 1: Always generate & lock the full templated answer key FIRST strictly from raw CSV + NAB windows
    all_questions, skips = build_locked_answer_key(args.nab_dir, args.answer_key)

    provider, api_key, base_url, model = resolve_llm_config(
        provider_arg=args.provider,
        model_arg=args.model,
        base_url_arg=args.base_url,
    )
    enc = get_tokenizer(model if api_key else None)
    context_limit = infer_context_limit(model, args.max_context_tokens)

    # Step 2: Build all 6 condition representations across all 38 holdout streams
    bundles = build_stream_bundles(args.nab_dir, enc)
    run_grader_self_test(all_questions, bundles)

    run_questions = all_questions[: args.limit] if (args.limit is not None and args.limit > 0) else all_questions

    # Strict no-fallback rule: if no API key is set (or --dry-run), run dry-run ONLY and never report accuracy
    if args.dry_run or not api_key:
        if not args.dry_run and not api_key:
            print("NOTE: No LLM API key set in environment; running --dry-run only (no accuracy numbers reported).\n")
        print(format_dry_run_report(run_questions, skips, bundles, enc, context_limit))
        return

    # Step 3: Print estimated total input tokens per condition and stop for confirmation unless --yes
    est = estimate_input_tokens_per_condition(
        run_questions,
        bundles,
        enc,
        repeats_c2_to_6=max(1, args.repeats),
        context_limit=context_limit,
    )
    print(f"Pre-flight token estimate for `{model}` ({provider}, {len(run_questions)} questions, context_limit={context_limit:,}):")
    grand_total = 0
    for ck, clbl in CONDITIONS:
        e = est[ck]
        grand_total += e["est_input_tokens_total"]
        note = " (+tool round trips)" if ck == "packet_plus_inspect" else ""
        print(
            f"  {clbl:38s} | reps={e['repeats']} | runnable={e['runnable_questions']:3d} "
            f"| not_runnable={e['not_runnable_questions']:3d} | est_input_tokens={e['est_input_tokens_total']:>11,}{note}"
        )
    print(f"  {'TOTAL ESTIMATED INPUT TOKENS':38s} | {grand_total:>11,}\n")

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
        bundles=bundles,
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model=model,
        enc=enc,
        repeats_c2_to_6=max(1, args.repeats),
        temperature=args.temperature,
        max_tokens=max(64, args.max_tokens),
        context_limit=context_limit,
        concurrency=max(1, args.concurrency),
        results_out=args.results_out,
    )
    print(report)


if __name__ == "__main__":
    main()
