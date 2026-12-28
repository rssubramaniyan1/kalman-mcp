"""QA Fidelity & Token-Efficiency Benchmark for Compact Semantic Packets on Real NAB Holdout Streams.

Tests whether a Windowed-Gaussian compact semantic packet (`DRIFT / WIN / OVERFLOW`) preserves
analytical QA accuracy versus:
  1. Raw CSV (full stream)
  2. Compact semantic packet only
  3. Compact semantic packet + `inspect_window` pull-on-demand tool
  4. Token-matched plain downsampled table (uniformly strided raw rows matching Condition 2's exact token count)

Prerequisites
-------------
1. Local clone of numenta/NAB:
       git clone --depth 1 https://github.com/numenta/NAB.git /tmp/NAB
2. `tiktoken` installed in `.venv` (for exact tokenization; NEVER `chars / 4`).
3. To run live LLM evaluation, export an API key (one of):
       export OPENAI_API_KEY=...        # defaults to gpt-4o-mini
       export ANTHROPIC_API_KEY=...     # defaults to claude-sonnet-4-20250514
       export GEMINI_API_KEY=...        # defaults to gemini-2.5-flash
       # or LLM_API_KEY + LLM_MODEL + optional LLM_BASE_URL / LLM_PROVIDER

Run
---
Lock answer key & inspect exact token parity (no API key required):
    .venv/bin/python adaptive_lab/benchmarks/bench_qa.py --nab-dir /tmp/NAB --dry-run

Run full 4-condition x 20-question x 3-repeat live LLM benchmark:
    .venv/bin/python adaptive_lab/benchmarks/bench_qa.py --nab-dir /tmp/NAB --repeats 3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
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

# Fixed deterministic subset of 12 real NAB streams drawn strictly from the 38-stream holdout split
# Spans taxi, temperature, EC2 (CPU/disk/network), ad clicks (CPC/CPM), and traffic.
SELECTED_HOLDOUT_STREAMS: tuple[str, ...] = (
    "realKnownCause/nyc_taxi.csv",
    "realKnownCause/ambient_temperature_system_failure.csv",
    "realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv",
    "realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv",
    "realAWSCloudwatch/ec2_cpu_utilization_ac20cd.csv",
    "realAWSCloudwatch/ec2_disk_write_bytes_c0d644.csv",
    "realAWSCloudwatch/ec2_network_in_5abac7.csv",
    "realAWSCloudwatch/iio_us-east-1_i-a2eb1cd9_NetworkIn.csv",
    "realAdExchange/exchange-2_cpc_results.csv",
    "realAdExchange/exchange-2_cpm_results.csv",
    "realAdExchange/exchange-4_cpc_results.csv",
    "realTraffic/speed_7578.csv",
)

CONDITIONS: tuple[tuple[str, str], ...] = (
    ("raw_csv", "1. Raw CSV (full stream)"),
    ("compact_packet", "2. Compact semantic packet only"),
    ("packet_plus_inspect", "3. Compact packet + inspect_window"),
    ("downsampled_matched", "4. Token-matched plain downsampled"),
)

TS_FMT = "%Y-%m-%d %H:%M:%S"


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
# 3. Locked Ground-Truth Answer Key (Computed STRICTLY from Raw CSV + NAB Windows)
# ---------------------------------------------------------------------------


def _window_stats(stream: bench_nab.NABStream, win_idx: int) -> dict[str, Any]:
    w0, w1 = stream.windows[win_idx]
    v = stream.values
    prob = bench_nab._probation_len(len(v))
    base_mean = float(np.mean(v[:prob]))
    idxs = [i for i, t in enumerate(stream.timestamps) if w0 <= t <= w1]
    wv = v[idxs]
    pre_start = max(0, idxs[0] - 24)
    pre_mean = float(np.mean(v[pre_start : idxs[0]])) if idxs[0] > 0 else base_mean
    pk_rel = int(np.argmax(np.abs(wv - base_mean)))
    pk_i = idxs[pk_rel]
    pk_val = float(v[pk_i])
    return {
        "w0": w0.strftime(TS_FMT),
        "w1": w1.strftime(TS_FMT),
        "w0_date": w0.strftime("%Y-%m-%d"),
        "w1_date": w1.strftime("%Y-%m-%d"),
        "pre_mean": pre_mean,
        "min_val": float(np.min(wv)),
        "max_val": float(np.max(wv)),
        "peak_val": pk_val,
        "peak_ts": stream.timestamps[pk_i].strftime(TS_FMT),
        "peak_date": stream.timestamps[pk_i].strftime("%Y-%m-%d"),
        "peak_abs_dev": abs(pk_val - base_mean),
        "direction": "up" if pk_val >= pre_mean else "down",
        "shift_mag_peak": abs(pk_val - pre_mean),
    }


def _end_state_label(stream: bench_nab.NABStream) -> tuple[str, float, float, float]:
    v = stream.values
    prob = bench_nab._probation_len(len(v))
    base_mean = float(np.mean(v[:prob]))
    base_std = max(float(np.std(v[:prob])), 1e-9)
    end_mean = float(np.mean(v[-max(20, len(v) // 20) :]))
    z_end = (end_mean - base_mean) / base_std
    if z_end > 0.5:
        lbl = "elevated"
    elif z_end < -0.5:
        lbl = "depressed"
    else:
        lbl = "near_baseline"
    return lbl, base_mean, end_mean, z_end


def build_locked_answer_key(
    nab_dir: Path,
    out_path: Path = DEFAULT_ANSWER_KEY_PATH,
) -> list[dict[str, Any]]:
    """Deterministically compute & lock 20 exact ground-truth QA answers strictly from raw CSVs + combined_windows.json.

    Must run BEFORE any detector packet is built so questions cannot drift toward packet contents.
    """
    streams, _, _, _ = bench_nab.load_nab_corpus(nab_dir)
    _, holdout = bench_nab.split_train_holdout(streams)
    holdout_set = {s.rel_path for s in holdout}
    for rel in SELECTED_HOLDOUT_STREAMS:
        if rel not in holdout_set:
            raise ValueError(f"Stream '{rel}' is not in the 38-stream NAB holdout split.")
    smap = {s.rel_path: s for s in holdout}

    def largest_win(rel: str) -> dict[str, Any]:
        st = smap[rel]
        wstats = [_window_stats(st, i) for i in range(len(st.windows))]
        return max(wstats, key=lambda w: w["peak_abs_dev"])

    questions: list[dict[str, Any]] = []

    # --- Group A: Timing of largest anomaly (5 questions) ---
    for q_idx, rel in enumerate(
        (
            "realKnownCause/nyc_taxi.csv",
            "realKnownCause/ambient_temperature_system_failure.csv",
            "realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv",
            "realAdExchange/exchange-4_cpc_results.csv",
            "realAWSCloudwatch/ec2_network_in_5abac7.csv",
        ),
        start=1,
    ):
        lw = largest_win(rel)
        questions.append(
            {
                "id": f"Q{q_idx:02d}",
                "stream": rel,
                "category": "largest_anomaly_date",
                "answer_type": "date_in_window",
                "question": (
                    f"In telemetry stream '{rel}', on what date (YYYY-MM-DD) does the single largest "
                    f"anomaly peak occur? Return JSON {{\"answer\": \"YYYY-MM-DD\"}}."
                ),
                "ground_truth": lw["peak_date"],
                "valid_window": [lw["w0"], lw["w1"]],
                "meta": {"peak_ts": lw["peak_ts"], "peak_val": round(lw["peak_val"], 4)},
            }
        )

    # --- Group B: Direction and magnitude of shift (5 questions) ---
    st_ac = smap["realAWSCloudwatch/ec2_cpu_utilization_ac20cd.csv"]
    w_ac = _window_stats(st_ac, 0)
    _, bm_ac, em_ac, _ = _end_state_label(st_ac)
    questions.append(
        {
            "id": "Q06",
            "stream": st_ac.rel_path,
            "category": "shift_direction",
            "answer_type": "direction",
            "question": (
                f"In '{st_ac.rel_path}', does the main regime shift move the metric 'up' or 'down' "
                f"relative to its baseline? Return JSON {{\"answer\": \"up\"}} or {{\"answer\": \"down\"}}."
            ),
            "ground_truth": w_ac["direction"],
        }
    )
    questions.append(
        {
            "id": "Q07",
            "stream": st_ac.rel_path,
            "category": "shift_magnitude",
            "answer_type": "number",
            "rel_tol": 0.15,
            "abs_tol": 3.0,
            "question": (
                f"In '{st_ac.rel_path}', approximately how large (positive numeric magnitude) is the net "
                f"level shift from the initial baseline mean to the end-of-stream mean? "
                f"Return JSON {{\"answer\": <number>}}."
            ),
            "ground_truth": round(abs(em_ac - bm_ac), 3),
            "meta": {"base_mean": round(bm_ac, 3), "end_mean": round(em_ac, 3)},
        }
    )

    lw_spd = largest_win("realTraffic/speed_7578.csv")
    questions.append(
        {
            "id": "Q08",
            "stream": "realTraffic/speed_7578.csv",
            "category": "shift_direction",
            "answer_type": "direction",
            "question": (
                "In 'realTraffic/speed_7578.csv', does the largest anomaly spike move traffic speed 'up' or 'down' "
                "relative to surrounding normal readings? Return JSON {\"answer\": \"up\"} or {\"answer\": \"down\"}."
            ),
            "ground_truth": lw_spd["direction"],
        }
    )

    lw_cpm = largest_win("realAdExchange/exchange-2_cpm_results.csv")
    questions.append(
        {
            "id": "Q09",
            "stream": "realAdExchange/exchange-2_cpm_results.csv",
            "category": "shift_direction",
            "answer_type": "direction",
            "question": (
                "In 'realAdExchange/exchange-2_cpm_results.csv', does the largest anomaly peak move CPM 'up' or 'down' "
                "relative to the pre-incident level? Return JSON {\"answer\": \"up\"} or {\"answer\": \"down\"}."
            ),
            "ground_truth": lw_cpm["direction"],
        }
    )

    lw_5f = largest_win("realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv")
    questions.append(
        {
            "id": "Q10",
            "stream": "realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv",
            "category": "shift_magnitude",
            "answer_type": "number",
            "rel_tol": 0.15,
            "abs_tol": 2.0,
            "question": (
                "In 'realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv', approximately how large (positive numeric "
                "magnitude) is the jump from the pre-incident level to the peak value during the largest anomaly? "
                "Return JSON {\"answer\": <number>}."
            ),
            "ground_truth": round(lw_5f["shift_mag_peak"], 3),
            "meta": {"pre_mean": round(lw_5f["pre_mean"], 3), "peak_val": round(lw_5f["peak_val"], 3)},
        }
    )

    # --- Group C: End-of-stream state vs baseline (4 questions) ---
    for q_idx, rel in enumerate(
        (
            "realAWSCloudwatch/ec2_cpu_utilization_ac20cd.csv",
            "realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv",
            "realKnownCause/nyc_taxi.csv",
            "realAdExchange/exchange-4_cpc_results.csv",
        ),
        start=11,
    ):
        lbl, bm, em, z_end = _end_state_label(smap[rel])
        questions.append(
            {
                "id": f"Q{q_idx:02d}",
                "stream": rel,
                "category": "end_state",
                "answer_type": "end_state",
                "question": (
                    f"In '{rel}', is the stream at the end (final ~5% of readings) 'elevated' (>+0.5 baseline std), "
                    f"'depressed' (<-0.5 baseline std), or 'near_baseline' relative to its initial baseline? "
                    f"Return JSON {{\"answer\": \"elevated\"|\"depressed\"|\"near_baseline\"}}."
                ),
                "ground_truth": lbl,
                "meta": {"base_mean": round(bm, 4), "end_mean": round(em, 4), "z_end": round(z_end, 3)},
            }
        )

    # --- Group D: Exact max/min around named incidents (4 questions — exercises inspect_window!) ---
    w_temp1 = _window_stats(smap["realKnownCause/ambient_temperature_system_failure.csv"], 1)
    questions.append(
        {
            "id": "Q15",
            "stream": "realKnownCause/ambient_temperature_system_failure.csv",
            "category": "incident_extremum",
            "answer_type": "number",
            "rel_tol": 0.05,
            "abs_tol": 1.0,
            "question": (
                f"In 'realKnownCause/ambient_temperature_system_failure.csv', what is the minimum temperature value "
                f"recorded during the incident between {w_temp1['w0_date']} and {w_temp1['w1_date']}? "
                f"Return JSON {{\"answer\": <number>}}."
            ),
            "ground_truth": round(w_temp1["min_val"], 4),
        }
    )

    w_disk1 = _window_stats(smap["realAWSCloudwatch/ec2_disk_write_bytes_c0d644.csv"], 1)
    questions.append(
        {
            "id": "Q16",
            "stream": "realAWSCloudwatch/ec2_disk_write_bytes_c0d644.csv",
            "category": "incident_extremum",
            "answer_type": "number",
            "rel_tol": 0.05,
            "abs_tol": 1e6,
            "question": (
                f"In 'realAWSCloudwatch/ec2_disk_write_bytes_c0d644.csv', what is the maximum disk write bytes value "
                f"recorded during the incident on {w_disk1['w0_date']}? Return JSON {{\"answer\": <number>}}."
            ),
            "ground_truth": round(w_disk1["max_val"], 2),
        }
    )

    w_cpm0 = _window_stats(smap["realAdExchange/exchange-2_cpm_results.csv"], 0)
    questions.append(
        {
            "id": "Q17",
            "stream": "realAdExchange/exchange-2_cpm_results.csv",
            "category": "incident_extremum",
            "answer_type": "number",
            "rel_tol": 0.05,
            "abs_tol": 0.02,
            "question": (
                f"In 'realAdExchange/exchange-2_cpm_results.csv', what is the minimum CPM value recorded during "
                f"the incident between {w_cpm0['w0_date']} and {w_cpm0['w1_date']}? Return JSON {{\"answer\": <number>}}."
            ),
            "ground_truth": round(w_cpm0["min_val"], 5),
        }
    )

    w_spd3 = _window_stats(smap["realTraffic/speed_7578.csv"], 3)
    questions.append(
        {
            "id": "Q18",
            "stream": "realTraffic/speed_7578.csv",
            "category": "incident_extremum",
            "answer_type": "number",
            "rel_tol": 0.05,
            "abs_tol": 1.5,
            "question": (
                f"In 'realTraffic/speed_7578.csv', what is the minimum speed value recorded during the "
                f"incident between {w_spd3['w0']} and {w_spd3['w1']}? Return JSON {{\"answer\": <number>}}."
            ),
            "ground_truth": round(w_spd3["min_val"], 3),
        }
    )

    # --- Group E: Number of distinct anomaly incidents (2 questions) ---
    for q_idx, rel in enumerate(
        (
            "realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv",
            "realAWSCloudwatch/ec2_cpu_utilization_ac20cd.csv",
        ),
        start=19,
    ):
        st = smap[rel]
        questions.append(
            {
                "id": f"Q{q_idx:02d}",
                "stream": rel,
                "category": "anomaly_count",
                "answer_type": "integer",
                "question": (
                    f"In '{rel}', how many distinct major anomaly incidents occur after the initial baseline? "
                    f"Return JSON {{\"answer\": <integer>}}."
                ),
                "ground_truth": len(st.windows),
            }
        )

    assert len(questions) == 20
    payload = {
        "schema_version": 1,
        "generated_from": "raw NAB CSVs + labels/combined_windows.json (locked before packet generation)",
        "holdout_streams": list(SELECTED_HOLDOUT_STREAMS),
        "question_count": len(questions),
        "questions": questions,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return questions


# ---------------------------------------------------------------------------
# 4. Four Context Conditions (Exact Tokenizer Matching)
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


def _fmt_val(v: float) -> str:
    if abs(v) >= 1e5 or (abs(v) > 0 and abs(v) < 1e-3):
        return f"{v:.4g}"
    return f"{v:.4f}".rstrip("0").rstrip(".")


def build_windowed_gaussian_packet(
    stream: bench_nab.NABStream,
    *,
    z_threshold: float = 3.0,
    merge_gap: int = 6,
    max_events: int = 8,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Build a compact semantic packet (`DRIFT / WIN / OVERFLOW`) strictly from Windowed Gaussian detections."""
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

    # Assign stable window IDs W1..Wk in rank order (by |z| desc)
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


def build_token_matched_downsampled_table(
    stream: bench_nab.NABStream,
    target_tokens: int,
    enc: tiktoken.Encoding,
) -> tuple[str, int, int]:
    """Uniformly stride raw CSV rows so exact tokenizer count matches `target_tokens` as closely as possible."""
    ts = stream.timestamps
    vals = stream.values
    n = len(vals)

    def render(m: int) -> str:
        m = max(2, min(n, m))
        idxs = sorted({int(round(i * (n - 1) / (m - 1))) for i in range(m)})
        rows = [f"timestamp,value"] + [
            f"{ts[idx].strftime(TS_FMT)},{_fmt_val(float(vals[idx]))}" for idx in idxs
        ]
        return "\n".join(rows)

    lo, hi = 2, n
    best_text = render(2)
    best_tok = count_tokens(best_text, enc)
    best_m = 2

    while lo <= hi:
        mid = (lo + hi) // 2
        txt = render(mid)
        tok = count_tokens(txt, enc)
        if abs(tok - target_tokens) < abs(best_tok - target_tokens):
            best_text, best_tok, best_m = txt, tok, mid
        if tok < target_tokens:
            lo = mid + 1
        elif tok > target_tokens:
            hi = mid - 1
        else:
            break

    # Fine local search around best_m to hit closest exact token count
    for cand in range(max(2, best_m - 2), min(n, best_m + 3)):
        txt = render(cand)
        tok = count_tokens(txt, enc)
        if abs(tok - target_tokens) < abs(best_tok - target_tokens):
            best_text, best_tok, best_m = txt, tok, cand

    return best_text, best_tok, best_m


def build_stream_bundles(
    nab_dir: Path,
    enc: tiktoken.Encoding,
) -> dict[str, StreamBundle]:
    streams, _, _, _ = bench_nab.load_nab_corpus(nab_dir)
    smap = {s.rel_path: s for s in streams}
    bundles: dict[str, StreamBundle] = {}

    for rel in SELECTED_HOLDOUT_STREAMS:
        st = smap[rel]
        raw_csv = "timestamp,value\n" + "\n".join(
            f"{t.strftime(TS_FMT)},{_fmt_val(float(v))}" for t, v in zip(st.timestamps, st.values)
        )
        raw_tok = count_tokens(raw_csv, enc)
        pkt, wins_by_id = build_windowed_gaussian_packet(st)
        pkt_tok = count_tokens(pkt, enc)
        ds_csv, ds_tok, ds_rows = build_token_matched_downsampled_table(st, pkt_tok, enc)
        bundles[rel] = StreamBundle(
            stream=st,
            raw_csv=raw_csv,
            raw_tokens=raw_tok,
            compact_packet=pkt,
            packet_tokens=pkt_tok,
            windows_by_id=wins_by_id,
            downsampled_csv=ds_csv,
            downsampled_tokens=ds_tok,
            downsampled_rows=ds_rows,
        )
    return bundles


def execute_inspect_window(
    bundle: StreamBundle,
    *,
    window_id: str | None = None,
    t_start: str | None = None,
    t_end: str | None = None,
    pad_points: int = 8,
    max_rows: int = 120,
) -> str:
    """Pull-on-demand raw telemetry rows for Condition 3 (`inspect_window` tool)."""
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
                f"ERROR: Unknown window_id '{window_id}'. "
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

    # If slice is long, preserve exact min/max/endpoints + uniformly sampled rows up to max_rows
    if len(idxs) > max_rows:
        stride_pos = {int(round(i * (len(idxs) - 1) / (max_rows - 1))) for i in range(max_rows)}
        shown = sorted({idxs[p] for p in stride_pos} | {idxs[0], idxs[-1], min_i, max_i})
        trunc_note = f" (showing {len(shown)} of {len(idxs)} rows, guaranteed to include exact min/max)"
    else:
        shown = idxs
        trunc_note = ""

    header = (
        f"INSPECT range={ts[idxs[0]].strftime(TS_FMT)}..{ts[idxs[-1]].strftime(TS_FMT)} "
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
    """Extract `answer` from JSON response (handles fenced code blocks and prose wrappers)."""
    s = (text or "").strip()
    # Try direct JSON parse first
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and "answer" in obj:
            return obj["answer"]
    except json.JSONDecodeError:
        pass
    # Search for last JSON object containing "answer"
    matches = re.findall(r"\{[^{}]*\"answer\"[^{}]*\}", s, flags=re.DOTALL)
    for m in reversed(matches):
        try:
            obj = json.loads(m)
            if isinstance(obj, dict) and "answer" in obj:
                return obj["answer"]
        except json.JSONDecodeError:
            continue
    return s


def grade_answer(q: dict[str, Any], raw_reply: str) -> tuple[bool, Any]:
    """Deterministically grade an LLM reply against the locked ground-truth entry."""
    parsed = _extract_json_answer(raw_reply)
    atype = q["answer_type"]
    gt = q["ground_truth"]

    if atype == "date_in_window":
        s = str(parsed).strip()
        m = re.search(r"\d{4}-\d{2}-\d{2}", s)
        if not m:
            return False, parsed
        date_str = m.group(0)
        if date_str == gt:
            return True, date_str
        # Also accept any date inside the official NAB labeled anomaly window
        w0, w1 = q["valid_window"]
        d0, d1 = w0[:10], w1[:10]
        return (d0 <= date_str <= d1), date_str

    if atype == "direction":
        s = str(parsed).strip().lower()
        if s in ("up", "increase", "higher", "positive", "spike"):
            norm = "up"
        elif s in ("down", "decrease", "lower", "negative", "drop"):
            norm = "down"
        else:
            norm = s
        return (norm == gt), norm

    if atype == "end_state":
        s = str(parsed).strip().lower().replace(" ", "_").replace("-", "_")
        return (s == gt), s

    if atype == "integer":
        try:
            val = int(round(float(str(parsed).strip())))
        except ValueError:
            m = re.search(r"-?\d+", str(parsed))
            if not m:
                return False, parsed
            val = int(m.group(0))
        return (val == int(gt)), val

    if atype == "number":
        try:
            val = float(str(parsed).replace(",", "").strip())
        except ValueError:
            m = re.search(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", str(parsed).replace(",", ""))
            if not m:
                return False, parsed
            val = float(m.group(0))
        gt_f = float(gt)
        rel_tol = float(q.get("rel_tol", 0.05))
        abs_tol = float(q.get("abs_tol", 0.0))
        ok = abs(val - gt_f) <= max(abs_tol, rel_tol * abs(gt_f))
        return ok, val

    return (str(parsed).strip() == str(gt).strip()), parsed


# ---------------------------------------------------------------------------
# 6. Live Multi-Provider LLM Runner (OpenAI-compatible + Anthropic)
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


def resolve_llm_config(
    *,
    provider_arg: str | None = None,
    model_arg: str | None = None,
    base_url_arg: str | None = None,
) -> tuple[str, str, str, str]:
    """Resolve (provider, api_key, base_url, model) from CLI flags or environment variables."""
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


def _call_llm_single_question(
    *,
    provider: str,
    api_key: str,
    base_url: str,
    model: str,
    user_prompt: str,
    bundle: StreamBundle,
    allow_inspect: bool,
    enc: tiktoken.Encoding,
    temperature: float,
    max_tool_turns: int = 3,
) -> dict[str, Any]:
    """Execute one QA turn (or multi-turn tool loop for Condition 3) and return exact token counts."""
    total_prompt_tok = 0
    total_completion_tok = 0
    tool_calls_made = 0

    with httpx.Client(timeout=120.0) as client:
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
                    "max_tokens": 256,
                    "temperature": temperature,
                    "system": SYSTEM_PROMPT,
                    "messages": messages,
                }
                if allow_inspect:
                    body["tools"] = [INSPECT_TOOL_ANTHROPIC]
                resp = client.post(f"{base_url}/v1/messages", headers=headers, json=body)
                if resp.status_code >= 400:
                    return {
                        "reply": "",
                        "error": f"HTTP {resp.status_code}: {resp.text[:240]}",
                        "prompt_tokens": total_prompt_tok or count_tokens(SYSTEM_PROMPT + "\n" + user_prompt, enc),
                        "completion_tokens": total_completion_tok,
                        "tool_calls": tool_calls_made,
                    }
                data = resp.json()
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
                    tool_calls_made += 1
                    inp = tu.get("input") or {}
                    out_str = execute_inspect_window(
                        bundle,
                        window_id=inp.get("window_id"),
                        t_start=inp.get("t_start"),
                        t_end=inp.get("t_end"),
                        pad_points=int(inp.get("pad_points", 8)),
                    )
                    tool_results.append(
                        {"type": "tool_result", "tool_use_id": tu["id"], "content": out_str}
                    )
                messages.append({"role": "user", "content": tool_results})

            return {
                "reply": final_text,
                "error": None,
                "prompt_tokens": total_prompt_tok,
                "completion_tokens": total_completion_tok,
                "tool_calls": tool_calls_made,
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
                "temperature": temperature,
                "max_tokens": 256,
                "messages": messages,
            }
            if allow_inspect:
                body["tools"] = [INSPECT_TOOL_OPENAI]
                body["tool_choice"] = "auto"
            resp = client.post(f"{base_url}/chat/completions", headers=headers, json=body)
            if resp.status_code >= 400:
                return {
                    "reply": "",
                    "error": f"HTTP {resp.status_code}: {resp.text[:240]}",
                    "prompt_tokens": total_prompt_tok or count_tokens(SYSTEM_PROMPT + "\n" + user_prompt, enc),
                    "completion_tokens": total_completion_tok,
                    "tool_calls": tool_calls_made,
                }
            data = resp.json()
            usage = data.get("usage") or {}
            total_prompt_tok += int(usage.get("prompt_tokens", 0))
            total_completion_tok += int(usage.get("completion_tokens", 0))

            msg = (data.get("choices") or [{}])[0].get("message") or {}
            final_text = (msg.get("content") or "").strip()
            tcs = msg.get("tool_calls") or []
            if not tcs or not allow_inspect:
                break

            messages.append(msg)
            for tc in tcs:
                tool_calls_made += 1
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                out_str = execute_inspect_window(
                    bundle,
                    window_id=args.get("window_id"),
                    t_start=args.get("t_start"),
                    t_end=args.get("t_end"),
                    pad_points=int(args.get("pad_points", 8)),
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
            "prompt_tokens": total_prompt_tok,
            "completion_tokens": total_completion_tok,
            "tool_calls": tool_calls_made,
        }


def build_condition_prompt(condition_key: str, q: dict[str, Any], bundle: StreamBundle) -> str:
    if condition_key == "raw_csv":
        return f"Question:\n{q['question']}\n\nRaw Telemetry CSV:\n{bundle.raw_csv}"
    if condition_key == "compact_packet":
        return f"Question:\n{q['question']}\n\nCompact Semantic Packet (Windowed Gaussian):\n{bundle.compact_packet}"
    if condition_key == "packet_plus_inspect":
        return (
            f"Question:\n{q['question']}\n\n"
            f"Compact Semantic Packet (Windowed Gaussian — you may call `inspect_window` by window_id "
            f"or t_start/t_end if you need exact raw values):\n{bundle.compact_packet}"
        )
    if condition_key == "downsampled_matched":
        return (
            f"Question:\n{q['question']}\n\n"
            f"Uniformly Downsampled Telemetry CSV ({bundle.downsampled_rows} evenly spaced rows):\n"
            f"{bundle.downsampled_csv}"
        )
    raise ValueError(f"Unknown condition: {condition_key}")


# ---------------------------------------------------------------------------
# 7. Reporting (Dry-Run Token Audit + Live Multi-Repeat Scoreboard)
# ---------------------------------------------------------------------------


def format_dry_run_report(
    questions: list[dict[str, Any]],
    bundles: dict[str, StreamBundle],
    enc_name: str,
) -> str:
    lines: list[str] = []
    lines.append(
        f"### QA Benchmark Setup & Exact Token Audit (`tiktoken:{enc_name}`, 20 locked questions, 12 real NAB holdout streams)"
    )
    lines.append("")
    lines.append(
        "| Stream (Holdout) | Rows | Raw CSV Tokens | Compact Packet Tokens | Downsampled Matched Tokens | Diff (C4 - C2) | Compression vs Raw |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    raw_tot, pkt_tot, ds_tot = [], [], []
    for rel in SELECTED_HOLDOUT_STREAMS:
        b = bundles[rel]
        raw_tot.append(b.raw_tokens)
        pkt_tot.append(b.packet_tokens)
        ds_tot.append(b.downsampled_tokens)
        saved = (1.0 - b.packet_tokens / b.raw_tokens) * 100.0
        lines.append(
            f"| `{rel}` | {len(b.stream.values):,} | {b.raw_tokens:,} | {b.packet_tokens:,} | "
            f"{b.downsampled_tokens:,} ({b.downsampled_rows} rows) | {b.downsampled_tokens - b.packet_tokens:+d} | {saved:.2f}% |"
        )

    mean_raw = statistics.mean(raw_tot)
    mean_pkt = statistics.mean(pkt_tot)
    mean_ds = statistics.mean(ds_tot)
    mean_saved = (1.0 - mean_pkt / mean_raw) * 100.0
    lines.append(
        f"| **Mean (12 streams)** | — | **{mean_raw:,.1f}** | **{mean_pkt:,.1f}** | "
        f"**{mean_ds:,.1f}** | **{mean_ds - mean_pkt:+.1f}** | **{mean_saved:.2f}%** |"
    )
    lines.append("")
    lines.append(
        f"Locked answer key written to `{DEFAULT_ANSWER_KEY_PATH}` ({len(questions)} questions across "
        f"5 categories: largest_anomaly_date, shift_direction/magnitude, end_state, incident_extremum, anomaly_count)."
    )
    lines.append("")
    lines.append(
        "To run the live 4-condition multi-repeat LLM evaluation, export an API key and run:"
    )
    lines.append("```bash")
    lines.append(
        "export OPENAI_API_KEY=...  # or ANTHROPIC_API_KEY / GEMINI_API_KEY / LLM_API_KEY+LLM_MODEL"
    )
    lines.append(
        ".venv/bin/python adaptive_lab/benchmarks/bench_qa.py --nab-dir /tmp/NAB --repeats 3"
    )
    lines.append("```")
    return "\n".join(lines)


def run_live_benchmark(
    *,
    questions: list[dict[str, Any]],
    bundles: dict[str, StreamBundle],
    provider: str,
    api_key: str,
    base_url: str,
    model: str,
    enc: tiktoken.Encoding,
    repeats: int,
    temperature: float,
    results_out: Path,
) -> str:
    """Run all 4 conditions x 20 questions x `repeats` repeats and format the Markdown scoreboard."""
    per_cond: dict[str, dict[str, Any]] = {}

    for cond_key, cond_label in CONDITIONS:
        allow_inspect = cond_key == "packet_plus_inspect"
        repeat_accs: list[float] = []
        repeat_tokens: list[int] = []
        repeat_corrects: list[int] = []
        repeat_prompt_toks: list[int] = []
        repeat_comp_toks: list[int] = []
        repeat_tool_calls: list[int] = []
        records: list[dict[str, Any]] = []

        for rep in range(1, repeats + 1):
            correct_n = 0
            p_tok_sum = 0
            c_tok_sum = 0
            tc_sum = 0
            for q in questions:
                bundle = bundles[q["stream"]]
                prompt = build_condition_prompt(cond_key, q, bundle)
                call = _call_llm_single_question(
                    provider=provider,
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    user_prompt=prompt,
                    bundle=bundle,
                    allow_inspect=allow_inspect,
                    enc=enc,
                    temperature=temperature,
                )
                ok, parsed = (False, None) if call["error"] else grade_answer(q, call["reply"])
                if ok:
                    correct_n += 1
                p_tok = int(call["prompt_tokens"])
                c_tok = int(call["completion_tokens"])
                p_tok_sum += p_tok
                c_tok_sum += c_tok
                tc_sum += int(call["tool_calls"])
                records.append(
                    {
                        "repeat": rep,
                        "id": q["id"],
                        "stream": q["stream"],
                        "category": q["category"],
                        "correct": ok,
                        "parsed": parsed,
                        "ground_truth": q["ground_truth"],
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "tool_calls": int(call["tool_calls"]),
                        "error": call["error"],
                    }
                )
            repeat_accs.append(100.0 * correct_n / len(questions))
            repeat_corrects.append(correct_n)
            repeat_prompt_toks.append(p_tok_sum)
            repeat_comp_toks.append(c_tok_sum)
            repeat_tokens.append(p_tok_sum + c_tok_sum)
            repeat_tool_calls.append(tc_sum)

        mean_acc = statistics.mean(repeat_accs)
        std_acc = statistics.stdev(repeat_accs) if len(repeat_accs) > 1 else 0.0
        mean_prompt_per_q = statistics.mean(repeat_prompt_toks) / len(questions)
        mean_comp_per_q = statistics.mean(repeat_comp_toks) / len(questions)
        mean_total_per_q = mean_prompt_per_q + mean_comp_per_q
        total_tok_all = sum(repeat_tokens)
        total_correct_all = sum(repeat_corrects)
        tok_per_correct = (total_tok_all / total_correct_all) if total_correct_all > 0 else float("inf")

        per_cond[cond_key] = {
            "label": cond_label,
            "mean_accuracy_pct": round(mean_acc, 2),
            "std_accuracy_pct": round(std_acc, 2),
            "repeat_accuracies_pct": [round(x, 2) for x in repeat_accs],
            "mean_prompt_tokens_per_q": round(mean_prompt_per_q, 1),
            "mean_completion_tokens_per_q": round(mean_comp_per_q, 1),
            "mean_total_tokens_per_q": round(mean_total_per_q, 1),
            "tokens_per_correct_answer": round(tok_per_correct, 1) if math.isfinite(tok_per_correct) else None,
            "mean_tool_calls_per_q": round(statistics.mean(repeat_tool_calls) / len(questions), 2),
            "records": records,
        }

    results_out.write_text(
        json.dumps(
            {
                "provider": provider,
                "model": model,
                "repeats": repeats,
                "temperature": temperature,
                "question_count": len(questions),
                "summary": {k: {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in per_cond.items()},
                "records": {k: v["records"] for k, v in per_cond.items()},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    lines: list[str] = []
    lines.append(
        f"### QA Fidelity Scoreboard — `{model}` ({provider}, {len(questions)} locked questions × {repeats} repeats)"
    )
    lines.append("")
    lines.append(
        "| Condition | Mean Accuracy % (± std) | Mean Prompt Tok / Q | Mean Completion Tok / Q | Mean Total Tok / Q | Tokens / Correct Answer |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

    for cond_key, _ in CONDITIONS:
        s = per_cond[cond_key]
        tpc = f"{s['tokens_per_correct_answer']:,.1f}" if s["tokens_per_correct_answer"] is not None else "∞"
        lines.append(
            f"| **{s['label']}** | {s['mean_accuracy_pct']:.1f}% ± {s['std_accuracy_pct']:.1f}% | "
            f"{s['mean_prompt_tokens_per_q']:,.1f} | {s['mean_completion_tokens_per_q']:,.1f} | "
            f"{s['mean_total_tokens_per_q']:,.1f} | {tpc} |"
        )

    c2 = per_cond["compact_packet"]["mean_accuracy_pct"]
    c3 = per_cond["packet_plus_inspect"]["mean_accuracy_pct"]
    c4 = per_cond["downsampled_matched"]["mean_accuracy_pct"]
    lines.append("")
    verdict_c2 = "BEATS" if c2 > c4 else ("TIES" if c2 == c4 else "DOES NOT BEAT")
    verdict_c3 = "BEATS" if c3 > c4 else ("TIES" if c3 == c4 else "DOES NOT BEAT")
    lines.append(
        f"**Plain Verdict vs. Token-Matched Downsampled Table (Condition 4 = {c4:.1f}%):** "
        f"Condition 2 (Compact packet only = {c2:.1f}%) **{verdict_c2}** Condition 4 ({c2 - c4:+.1f} pp); "
        f"Condition 3 (Compact packet + `inspect_window` = {c3:.1f}%) **{verdict_c3}** Condition 4 ({c3 - c4:+.1f} pp)."
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark QA accuracy & exact token efficiency across Raw CSV, Compact Packet, Packet+inspect_window, and Token-Matched Downsampled Table."
    )
    parser.add_argument("--nab-dir", type=Path, default=Path("/tmp/NAB"), help="Path to local numenta/NAB clone.")
    parser.add_argument("--answer-key", type=Path, default=DEFAULT_ANSWER_KEY_PATH, help="Path to locked QA answer key JSON.")
    parser.add_argument("--results-out", type=Path, default=DEFAULT_RESULTS_PATH, help="Path to write full run results JSON.")
    parser.add_argument("--repeats", type=int, default=3, help="Number of repeats per condition (default: 3).")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature for repeat variance measurement (default: 0.2).")
    parser.add_argument("--provider", type=str, default=None, help="Optional override: 'openai' or 'anthropic'.")
    parser.add_argument("--model", type=str, default=None, help="Optional LLM model override.")
    parser.add_argument("--base-url", type=str, default=None, help="Optional OpenAI-compatible/Anthropic base URL.")
    parser.add_argument("--dry-run", action="store_true", help="Lock answer key and print exact token audit without calling an LLM.")
    args = parser.parse_args()

    # Step 1: Always lock/compute the ground-truth answer key FIRST from raw CSVs + combined_windows.json
    questions = build_locked_answer_key(args.nab_dir, args.answer_key)

    provider, api_key, base_url, model = resolve_llm_config(
        provider_arg=args.provider,
        model_arg=args.model,
        base_url_arg=args.base_url,
    )
    enc = get_tokenizer(model if api_key else None)

    # Step 2: Build Windowed Gaussian compact packets + exact token-matched downsampled tables
    bundles = build_stream_bundles(args.nab_dir, enc)

    if args.dry_run or not api_key:
        if not args.dry_run and not api_key:
            print("NOTE: No LLM API key detected in environment; running locked answer-key & exact token audit (--dry-run).\n")
        print(format_dry_run_report(questions, bundles, enc.name))
        return

    report = run_live_benchmark(
        questions=questions,
        bundles=bundles,
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model=model,
        enc=enc,
        repeats=max(1, args.repeats),
        temperature=args.temperature,
        results_out=args.results_out,
    )
    print(report)


if __name__ == "__main__":
    main()
