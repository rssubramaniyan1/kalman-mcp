"""Honest NAB (Numenta Anomaly Benchmark) evaluation for ClassifierKF, 2-tick KF, and CUSUM.

Prerequisites
-------------
Clone the official NAB repository locally (outside this git repo to keep working tree clean):

    git clone --depth 1 https://github.com/numenta/NAB.git /tmp/NAB

Run
---
    .venv/bin/python adaptive_lab/benchmarks/bench_nab.py --nab-dir /tmp/NAB

Design & Anti-Leakage Guarantees
--------------------------------
1. Official NAB scoring: Imports `nab.sweeper.Sweeper` directly from `--nab-dir`, reading
   `labels/combined_windows.json`, `config/profiles.json`, `config/thresholds.json`, and
   `results/final_results.json`.
2. First-15% self-calibration: For every stream, `r` and `base_q` (and CUSUM `mu`/`sigma`)
   are estimated strictly from NAB's probationary prefix `min(floor(0.15 * N), 750)` via
   robust MAD of first differences (never hardcoded `base_q=0.05, r=1.0`).
3. Continuous `[0.0, 1.0)` anomaly scores: Maps NIS / CUSUM statistics smoothly into
   `[0.0, 1.0)` (no binary 0/1 outputs) so NAB's `Sweeper` can optimize thresholds cleanly
   for `Standard`, `Reward Low FP`, and `Reward Low FN`.
4. Strict deterministic Train (~1/3, 20 streams) / Holdout (~2/3, 38 streams) split:
   Every hyperparameter and per-profile threshold for our detectors is tuned strictly on
   the 20 train streams and then frozen before scoring the 38 holdout streams (and the
   full 58 streams for reference against published NAB scores).
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

# Allow running both as `python adaptive_lab/benchmarks/bench_nab.py` and `-m adaptive_lab.benchmarks.bench_nab`
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from adaptive_lab.kalman_adaptive import ClassifierKF, _adaptive_kf_tick  # noqa: E402

PROFILES = ("standard", "reward_low_FP_rate", "reward_low_FN_rate")
PROBATION_PERCENT = 0.15
PROBATION_MAX_ROWS = int(PROBATION_PERCENT * 5000)  # Exact NAB spec: 750 rows
NAB_DIR_ENV_VAR = "NAB_DIR"
DEFAULT_NAB_DIR = Path("/tmp/NAB")
DEFAULT_NAB_STREAM = "realTraffic/occupancy_t4013.csv"

# Published NAB reference detectors to display (Windowed Gaussian covers 3-sigma baseline)
NAB_PUBLISHED_REFS = [
    ("HTM (numenta)", "numenta"),
    ("Random Cut Forest", "randomCutForest"),
    ("Windowed Gaussian", "windowedGaussian"),
    ("Null", "null"),
]


@dataclass(frozen=True)
class NABStream:
    rel_path: str
    timestamps: list[datetime]
    values: np.ndarray
    windows: list[tuple[datetime, datetime]]


def _parse_dt(raw: str) -> datetime:
    return datetime.fromisoformat(raw.strip())


def _probation_len(n_rows: int) -> int:
    return min(math.floor(PROBATION_PERCENT * n_rows), PROBATION_MAX_ROWS)


def resolve_nab_dir(nab_dir: Path | str | None = None) -> Path:
    """Resolve the local NAB repository path from an explicit argument, `NAB_DIR`, or `/tmp/NAB`."""
    if nab_dir is not None:
        return Path(nab_dir)
    env_val = os.environ.get(NAB_DIR_ENV_VAR, "").strip()
    if env_val:
        return Path(env_val)
    return DEFAULT_NAB_DIR


def list_nab_stream_names(nab_dir: Path | str | None = None) -> tuple[str, ...]:
    """Return sorted NAB stream relative paths from `labels/combined_windows.json`, or `()` if NAB is absent."""
    root = resolve_nab_dir(nab_dir)
    labels_path = root / "labels" / "combined_windows.json"
    if not labels_path.exists():
        return ()
    try:
        windows_map: dict[str, Any] = json.loads(labels_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ()
    if not isinstance(windows_map, dict):
        return ()
    return tuple(sorted(str(k) for k in windows_map.keys()))


def list_nab_streams_metadata(nab_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Return sorted metadata (`stream`, `rows`, `t_start`, `t_end`) for every NAB stream."""
    root = resolve_nab_dir(nab_dir)
    labels_path = root / "labels" / "combined_windows.json"
    if not labels_path.exists():
        raise FileNotFoundError(
            f"Missing NAB labels file '{labels_path}'. Set {NAB_DIR_ENV_VAR} to an existing "
            f"numenta/NAB checkout or clone it to '{root}':\n"
            f"  git clone --depth 1 https://github.com/numenta/NAB.git {root}"
        )
    windows_map: dict[str, Any] = json.loads(labels_path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    for rel_path in sorted(windows_map.keys()):
        csv_path = root / "data" / rel_path
        if not csv_path.exists():
            continue
        first_ts: str | None = None
        last_ts: str | None = None
        row_count = 0
        with csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ts_raw = (row.get("timestamp") or "").strip()
                if first_ts is None:
                    first_ts = ts_raw
                last_ts = ts_raw
                row_count += 1
        items.append(
            {
                "stream": rel_path,
                "rows": row_count,
                "t_start": first_ts,
                "t_end": last_ts,
            }
        )
    return items


def suggest_similar_streams(
    query: str,
    valid_streams: Sequence[str],
    *,
    limit: int = 10,
) -> list[str]:
    """Return up to `limit` closest valid stream names using substring + SequenceMatcher similarity."""
    if not valid_streams or limit <= 0:
        return []
    q = str(query or "").strip().lower()
    if not q:
        return list(valid_streams[:limit])
    q_base = q.rsplit("/", 1)[-1]

    def _score(name: str) -> tuple[int, float, str]:
        nl = name.lower()
        nb = nl.rsplit("/", 1)[-1]
        sub_hit = 1 if (q in nl or (q_base and q_base in nb)) else 0
        sim_full = difflib.SequenceMatcher(None, q, nl).ratio()
        sim_base = difflib.SequenceMatcher(None, q_base, nb).ratio() if q_base else 0.0
        return (sub_hit, max(sim_full, sim_base), nl)

    ranked = sorted(valid_streams, key=_score, reverse=True)
    return ranked[:limit]


def build_missing_nab_error(
    stream: str,
    exc: FileNotFoundError | None = None,
    *,
    nab_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Return canonical structured error: `NAB_DATA_NOT_FOUND` if NAB is absent, or `UNKNOWN_STREAM` with suggestions."""
    nab_root = resolve_nab_dir(nab_dir)
    clean_stream = str(stream or "").strip()
    expected_labels = nab_root / "labels" / "combined_windows.json"
    expected_csv = nab_root / "data" / clean_stream.lstrip("/") if clean_stream else nab_root / "data"

    if not expected_labels.exists():
        how_to_set = (
            f"Clone numenta/NAB (`git clone --depth 1 https://github.com/numenta/NAB.git {nab_root}`) "
            f"or set the {NAB_DIR_ENV_VAR} environment variable to an existing NAB checkout."
        )
        msg = (
            str(exc)
            if exc is not None
            else f"NAB data not found at '{expected_labels}'."
        )
        return {
            "error": "NAB_DATA_NOT_FOUND",
            "stream": clean_stream,
            "expected_location": str(expected_labels),
            "env_var": NAB_DIR_ENV_VAR,
            "how_to_set": how_to_set,
            "next_step": how_to_set,
            "message": msg,
        }

    valid_names = list_nab_stream_names(nab_root)
    suggestions = suggest_similar_streams(clean_stream, valid_names, limit=10)
    next_step = (
        "Call list_streams to see all available stream paths, or retry with one of the suggested streams."
    )
    msg = (
        str(exc)
        if exc is not None
        else f"Unknown stream '{clean_stream}' (not found at '{expected_csv}')."
    )
    return {
        "error": "UNKNOWN_STREAM",
        "stream": clean_stream,
        "expected_location": str(expected_csv),
        "suggestions": suggestions,
        "next_step": next_step,
        "message": msg,
    }


def load_nab_stream(rel_path: str, nab_dir: Path | str | None = None) -> NABStream:
    """Load a single NAB stream by relative path (e.g. `realTraffic/occupancy_t4013.csv`).

    Uses the same `labels/combined_windows.json` and `data/<rel_path>` layout as
    `load_nab_corpus`, raising `FileNotFoundError` with the expected path and setup
    instructions if the NAB checkout or requested stream file is missing.
    """
    root = resolve_nab_dir(nab_dir)
    labels_path = root / "labels" / "combined_windows.json"
    if not labels_path.exists():
        raise FileNotFoundError(
            f"Missing NAB labels file '{labels_path}'. Set {NAB_DIR_ENV_VAR} to an existing "
            f"numenta/NAB checkout or clone it to '{root}':\n"
            f"  git clone --depth 1 https://github.com/numenta/NAB.git {root}"
        )

    windows_map: dict[str, list[list[str]]] = json.loads(labels_path.read_text(encoding="utf-8"))
    clean_rel = str(rel_path).strip().lstrip("/")
    csv_path = root / "data" / clean_rel
    if clean_rel not in windows_map or not csv_path.exists():
        raise FileNotFoundError(
            f"NAB stream '{clean_rel}' not found at '{csv_path}' (NAB root: '{root}'). "
            f"Verify the stream path or set {NAB_DIR_ENV_VAR}."
        )

    ts: list[datetime] = []
    vals: list[float] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            ts.append(_parse_dt(row["timestamp"]))
            vals.append(float(row["value"]))
    win_dt = [(_parse_dt(a), _parse_dt(b)) for a, b in windows_map[clean_rel]]
    return NABStream(
        rel_path=clean_rel,
        timestamps=ts,
        values=np.asarray(vals, dtype=np.float64),
        windows=win_dt,
    )


def load_nab_corpus(nab_dir: Path) -> tuple[list[NABStream], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load all 58 NAB streams, anomaly windows, scoring profiles, and published results."""
    labels_path = nab_dir / "labels" / "combined_windows.json"
    profiles_path = nab_dir / "config" / "profiles.json"
    thresholds_path = nab_dir / "config" / "thresholds.json"
    final_results_path = nab_dir / "results" / "final_results.json"

    for req in (labels_path, profiles_path, thresholds_path, final_results_path):
        if not req.exists():
            raise FileNotFoundError(
                f"Missing NAB file '{req}'. Clone numenta/NAB first:\n"
                f"  git clone --depth 1 https://github.com/numenta/NAB.git {nab_dir}"
            )

    windows_map: dict[str, list[list[str]]] = json.loads(labels_path.read_text(encoding="utf-8"))
    profiles: dict[str, Any] = json.loads(profiles_path.read_text(encoding="utf-8"))
    thresholds: dict[str, Any] = json.loads(thresholds_path.read_text(encoding="utf-8"))
    final_results: dict[str, Any] = json.loads(final_results_path.read_text(encoding="utf-8"))

    streams: list[NABStream] = []
    for rel_path in sorted(windows_map.keys()):
        csv_path = nab_dir / "data" / rel_path
        ts: list[datetime] = []
        vals: list[float] = []
        with csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ts.append(_parse_dt(row["timestamp"]))
                vals.append(float(row["value"]))
        win_dt = [(_parse_dt(a), _parse_dt(b)) for a, b in windows_map[rel_path]]
        streams.append(
            NABStream(
                rel_path=rel_path,
                timestamps=ts,
                values=np.asarray(vals, dtype=np.float64),
                windows=win_dt,
            )
        )
    return streams, profiles, thresholds, final_results


def split_train_holdout(streams: list[NABStream]) -> tuple[list[NABStream], list[NABStream]]:
    """Deterministic ~1/3 train (20 streams) / ~2/3 holdout (38 streams) stratified by sorted directory order."""
    train: list[NABStream] = []
    holdout: list[NABStream] = []
    for idx, st in enumerate(streams):
        if idx % 3 == 0:
            train.append(st)
        else:
            holdout.append(st)
    return train, holdout


def calibrate_qr_from_probation(values: np.ndarray, q_ratio: float = 0.05) -> tuple[float, float]:
    """Estimate (base_q, r) strictly from NAB's first-15% probationary period.

    Combines robust MAD of first differences with winsorized (1%-99%) diff std and a floor
    proportional to probationary level std so bursty/quantized streams (e.g. EC2 idle-floor
    metrics where median |diff| ≈ 0 despite large normal bursts) do not collapse `r` to ~0.
    """
    n_prob = max(10, _probation_len(len(values)))
    prob = values[:n_prob]
    diffs = np.diff(prob)
    sigma_level = float(np.std(prob))

    if len(diffs) > 0:
        med_d = float(np.median(diffs))
        mad_d = float(np.median(np.abs(diffs - med_d)))
        sigma_mad = 1.4826 * mad_d
        lo, hi = float(np.percentile(diffs, 1.0)), float(np.percentile(diffs, 99.0))
        sigma_trim = float(np.std(np.clip(diffs, lo, hi)))
        sigma_diff = max(sigma_mad, sigma_trim)
    else:
        sigma_diff = 0.0

    # For white measurement noise with variance r, Var(x_t - x_{t-1}) = 2r
    sigma_r = max(sigma_diff / math.sqrt(2.0), 0.1 * sigma_level)
    if sigma_r <= 1e-9:
        sigma_r = 1.0

    r = max(1e-6, sigma_r * sigma_r)
    base_q = max(1e-8, r * q_ratio)
    return base_q, r


def _nis_to_continuous_score(nis: float, scale: float = 10.0) -> float:
    """Strictly monotonic mapping of NIS >= 0 into [0.0, 1.0) without float64 saturation at high NIS."""
    val = max(0.0, float(nis))
    return val / (val + scale)


def score_stream_classifier_causal(
    values: np.ndarray,
    *,
    q_ratio: float = 0.05,
    score_scale: float = 10.0,
) -> list[float]:
    """Causal (0-tick lag) ClassifierKF emitting continuous [0.0, 1.0) scores from causal NIS."""
    base_q, r = calibrate_qr_from_probation(values, q_ratio=q_ratio)
    clf = ClassifierKF(base_q=base_q, r=r, thr=6.63)
    scores: list[float] = []
    for v in values:
        clf.step(float(v))
        scores.append(_nis_to_continuous_score(clf.last_nis, scale=score_scale))
    return scores


def score_stream_classifier_lag1(
    values: np.ndarray,
    *,
    q_ratio: float = 0.05,
    score_scale: float = 10.0,
) -> list[float]:
    """Confirmed 1-tick delayed ClassifierKF: emits resolved score for tick k-1 on tick k (honest 1-tick latency)."""
    base_q, r = calibrate_qr_from_probation(values, q_ratio=q_ratio)
    clf = ClassifierKF(base_q=base_q, r=r, thr=6.63)
    scores: list[float] = [0.0] * len(values)
    prev_nis = 0.0
    for k, v in enumerate(values):
        _, lbl, _ = clf.step(float(v))
        cur_nis = clf.last_nis
        if k > 0:
            # At tick k we know whether tick k-1's pending spike resolved to shift, glitch, or storm
            if lbl == "shift":
                confirmed_stat = max(prev_nis, cur_nis) * 1.5
            elif lbl == "glitch":
                confirmed_stat = prev_nis * 0.5
            elif lbl in ("storm", "storm+drift"):
                confirmed_stat = cur_nis
            else:
                confirmed_stat = cur_nis
            scores[k] = _nis_to_continuous_score(confirmed_stat, scale=score_scale)
        prev_nis = cur_nis
    return scores


def score_stream_two_tick_kf(
    values: np.ndarray,
    *,
    q_ratio: float = 0.05,
    score_scale: float = 10.0,
) -> list[float]:
    """2-tick NIS persistence KF from adaptive_lab/kalman_adaptive.py emitting continuous [0.0, 1.0) scores."""
    base_q, r = calibrate_qr_from_probation(values, q_ratio=q_ratio)
    x = float(values[0])
    p = r
    q_scale = 1.0
    nis_window: list[float] = []
    consec_high = 0
    scores: list[float] = [0.0]
    for k in range(1, len(values)):
        x, p, _, nis_k, q_scale, nis_window, consec_high, _ = _adaptive_kf_tick(
            x=x,
            p=p,
            raw=float(values[k]),
            base_q=base_q,
            r=r,
            q_scale=q_scale,
            nis_window=nis_window,
            consecutive_high_nis=consec_high,
            nis_threshold=6.63,
        )
        scores.append(_nis_to_continuous_score(nis_k, scale=score_scale))
    return scores


def score_stream_cusum(
    values: np.ndarray,
    *,
    k_drift: float = 0.5,
    decay: float = 0.95,
    score_scale: float = 10.0,
) -> list[float]:
    """10-line leaky two-sided CUSUM baseline calibrated strictly from NAB's first-15% probationary period."""
    prob = values[: max(10, _probation_len(len(values)))]
    mu = float(np.mean(prob))
    sigma = max(float(np.std(prob)), 1e-6)
    s_pos, s_neg, scores = 0.0, 0.0, []
    for v in values:
        z = (float(v) - mu) / sigma
        s_pos = max(0.0, decay * s_pos + z - k_drift)
        s_neg = max(0.0, decay * s_neg - z - k_drift)
        stat = max(s_pos, s_neg)
        scores.append(stat / (stat + score_scale))
    return scores


def _import_nab_sweeper(nab_dir: Path) -> Any:
    nab_str = str(nab_dir.resolve())
    if nab_str not in sys.path:
        sys.path.insert(0, nab_str)
    from nab.sweeper import Sweeper  # type: ignore[import-not-found]

    return Sweeper


def _eval_threshold_on_sweeps(sweeper: Any, all_points: list[Any], threshold: float) -> float:
    """Evaluate a fixed threshold on precomputed NAB AnomalyPoint lists using Sweeper.calcScoreByThreshold."""
    scores_by_thr = sweeper.calcScoreByThreshold(all_points)
    prev_row = scores_by_thr[0]
    for row in scores_by_thr:
        if row.threshold == threshold:
            return float(row.score)
        if row.threshold < threshold:
            return float(prev_row.score)
        prev_row = row
    return float(scores_by_thr[-1].score)


def _normalize_nab_score(raw_score: float, streams: list[NABStream], cost_matrix: dict[str, float]) -> float:
    """Exact NAB normalization: 100 * (score - null_score) / (perfect_score - null_score)."""
    tp_count = sum(len(s.windows) for s in streams)
    if tp_count == 0:
        return 0.0
    null_score = -float(tp_count) * float(cost_matrix["fnWeight"])
    perfect_score = float(tp_count) * float(cost_matrix["tpWeight"])
    return 100.0 * (raw_score - null_score) / (perfect_score - null_score)


def optimize_and_evaluate(
    *,
    sweeper_cls: Any,
    profiles: dict[str, Any],
    train_streams: list[NABStream],
    holdout_streams: list[NABStream],
    all_streams: list[NABStream],
    scorer_fn: Callable[..., list[float]],
    param_grid: list[dict[str, Any]],
) -> dict[str, Any]:
    """Tune hyperparameters & per-profile thresholds strictly on train_streams, then freeze for holdout & full 58."""
    # Step 1: Pick best hyperparameter tuple on train_streams using the 'standard' NAB profile
    std_cm = profiles["standard"]["CostMatrix"]
    std_sw = sweeper_cls(probationPercent=PROBATION_PERCENT, costMatrix=std_cm)

    best_params = param_grid[0]
    best_train_std = -1e9
    best_train_scores: dict[str, list[float]] = {}

    for params in param_grid:
        score_map = {st.rel_path: scorer_fn(st.values, **params) for st in train_streams}
        pts: list[Any] = []
        for st in train_streams:
            pts.extend(std_sw.calcSweepScore(st.timestamps, score_map[st.rel_path], st.windows, st.rel_path))
        best_row = max(std_sw.calcScoreByThreshold(pts), key=lambda r: r.score)
        norm_std = _normalize_nab_score(best_row.score, train_streams, std_cm)
        if norm_std > best_train_std:
            best_train_std = norm_std
            best_params = params
            best_train_scores = score_map

    # Step 2: Optimize per-profile thresholds strictly on train_streams with frozen best_params
    frozen_thresholds: dict[str, float] = {}
    train_norm: dict[str, float] = {}
    for pname in PROFILES:
        cm = profiles[pname]["CostMatrix"]
        sw = sweeper_cls(probationPercent=PROBATION_PERCENT, costMatrix=cm)
        pts = []
        for st in train_streams:
            pts.extend(sw.calcSweepScore(st.timestamps, best_train_scores[st.rel_path], st.windows, st.rel_path))
        best_row = max(sw.calcScoreByThreshold(pts), key=lambda r: r.score)
        frozen_thresholds[pname] = float(best_row.threshold)
        train_norm[pname] = _normalize_nab_score(best_row.score, train_streams, cm)

    # Step 3: Score holdout_streams and full 58 streams using ONLY the frozen train-tuned params & thresholds
    holdout_scores_map = {st.rel_path: scorer_fn(st.values, **best_params) for st in holdout_streams}
    all_scores_map = {**best_train_scores, **holdout_scores_map}

    holdout_norm: dict[str, float] = {}
    full_norm: dict[str, float] = {}
    for pname in PROFILES:
        cm = profiles[pname]["CostMatrix"]
        sw = sweeper_cls(probationPercent=PROBATION_PERCENT, costMatrix=cm)
        thr = frozen_thresholds[pname]

        h_pts: list[Any] = []
        for st in holdout_streams:
            h_pts.extend(sw.calcSweepScore(st.timestamps, holdout_scores_map[st.rel_path], st.windows, st.rel_path))
        h_raw = _eval_threshold_on_sweeps(sw, h_pts, thr)
        holdout_norm[pname] = _normalize_nab_score(h_raw, holdout_streams, cm)

        f_pts: list[Any] = []
        for st in all_streams:
            f_pts.extend(sw.calcSweepScore(st.timestamps, all_scores_map[st.rel_path], st.windows, st.rel_path))
        f_raw = _eval_threshold_on_sweeps(sw, f_pts, thr)
        full_norm[pname] = _normalize_nab_score(f_raw, all_streams, cm)

    return {
        "best_params": best_params,
        "thresholds": frozen_thresholds,
        "train": train_norm,
        "holdout": holdout_norm,
        "full58": full_norm,
    }


def score_published_nab_on_subset(
    *,
    nab_dir: Path,
    sweeper_cls: Any,
    profiles: dict[str, Any],
    thresholds_map: dict[str, Any],
    detector_key: str,
    subset_streams: list[NABStream],
) -> dict[str, float]:
    """Score an official NAB reference detector's saved CSVs on the exact holdout subset."""
    if detector_key == "null":
        return {p: 0.0 for p in PROFILES}

    score_map: dict[str, list[float]] = {}
    for st in subset_streams:
        d_dir, fname = st.rel_path.split("/")
        res_path = nab_dir / "results" / detector_key / d_dir / f"{detector_key}_{fname}"
        vals: list[float] = []
        with res_path.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                vals.append(float(row["anomaly_score"]))
        score_map[st.rel_path] = vals

    out: dict[str, float] = {}
    for pname in PROFILES:
        cm = profiles[pname]["CostMatrix"]
        sw = sweeper_cls(probationPercent=PROBATION_PERCENT, costMatrix=cm)
        thr = float(thresholds_map[detector_key][pname]["threshold"])
        pts: list[Any] = []
        for st in subset_streams:
            pts.extend(sw.calcSweepScore(st.timestamps, score_map[st.rel_path], st.windows, st.rel_path))
        raw = _eval_threshold_on_sweeps(sw, pts, thr)
        out[pname] = _normalize_nab_score(raw, subset_streams, cm)
    return out


def format_scoreboard_markdown(
    *,
    train_count: int,
    holdout_count: int,
    our_results: dict[str, dict[str, Any]],
    pub_holdout: dict[str, dict[str, float]],
    pub_full58: dict[str, dict[str, float]],
) -> str:
    """Format a clean Markdown scoreboard comparing holdout (~2/3) and full-58 reference scores."""
    lines: list[str] = []
    lines.append(
        f"### NAB Benchmark — Strict Holdout Split ({holdout_count} unseen streams; tuned on {train_count} train streams)"
    )
    lines.append("")
    lines.append(
        "| Detector | Split / Protocol | Standard | Reward Low FP | Reward Low FN | Train-Tuned Params |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :--- |")

    for name, res in our_results.items():
        h = res["holdout"]
        p_str = ", ".join(f"{k}={v}" for k, v in res["best_params"].items())
        lines.append(
            f"| **{name}** | Holdout ({holdout_count}, train-frozen) | "
            f"{h['standard']:.2f} | {h['reward_low_FP_rate']:.2f} | {h['reward_low_FN_rate']:.2f} | `{p_str}` |"
        )

    for label, key in NAB_PUBLISHED_REFS:
        ph = pub_holdout[key]
        lines.append(
            f"| {label} *(NAB ref)* | Holdout ({holdout_count}, NAB thr*) | "
            f"{ph['standard']:.2f} | {ph['reward_low_FP_rate']:.2f} | {ph['reward_low_FN_rate']:.2f} | *official NAB* |"
        )

    lines.append("")
    lines.append(
        "### NAB Benchmark — Full 58-Stream Reference (Our detectors use train-frozen thresholds; NAB refs from `final_results.json`)"
    )
    lines.append("")
    lines.append("| Detector | Protocol | Standard | Reward Low FP | Reward Low FN |")
    lines.append("| :--- | :--- | :---: | :---: | :---: |")

    for name, res in our_results.items():
        f58 = res["full58"]
        lines.append(
            f"| **{name}** | Full 58 (train-frozen thr) | "
            f"{f58['standard']:.2f} | {f58['reward_low_FP_rate']:.2f} | {f58['reward_low_FN_rate']:.2f} |"
        )

    for label, key in NAB_PUBLISHED_REFS:
        pf = pub_full58[key]
        lines.append(
            f"| {label} *(NAB published)* | Full 58 (`final_results.json`) | "
            f"{pf['standard']:.2f} | {pf['reward_low_FP_rate']:.2f} | {pf['reward_low_FN_rate']:.2f} |"
        )

    lines.append("")
    lines.append(
        "> *Note:* Official NAB reference thresholds in `config/thresholds.json` were optimized across all 58 streams by NAB's runner; "
        "all four local detectors above were self-calibrated per stream strictly on the first 15% probationary period (`min(floor(0.15*N), 750)`) "
        "and had hyperparameters + profile thresholds frozen strictly on the 20-stream training split."
    )
    return "\n".join(lines)


def run_benchmark(nab_dir: Path) -> str:
    sweeper_cls = _import_nab_sweeper(nab_dir)
    streams, profiles, thresholds_map, final_results = load_nab_corpus(nab_dir)
    train_streams, holdout_streams = split_train_holdout(streams)

    kf_grid = [
        {"q_ratio": q_r, "score_scale": sc}
        for q_r in (0.01, 0.05, 0.2)
        for sc in (4.0, 10.0, 25.0)
    ]
    cusum_grid = [
        {"k_drift": kd, "decay": dec, "score_scale": sc}
        for kd in (0.25, 0.5, 1.0)
        for dec in (0.90, 0.95)
        for sc in (5.0, 15.0)
    ]

    detectors: list[tuple[str, Callable[..., list[float]], list[dict[str, Any]]]] = [
        ("ClassifierKF (causal)", score_stream_classifier_causal, kf_grid),
        ("ClassifierKF (lag-1)", score_stream_classifier_lag1, kf_grid),
        ("2-tick KF", score_stream_two_tick_kf, kf_grid),
        ("CUSUM", score_stream_cusum, cusum_grid),
    ]

    our_results: dict[str, dict[str, Any]] = {}
    for det_name, fn, grid in detectors:
        our_results[det_name] = optimize_and_evaluate(
            sweeper_cls=sweeper_cls,
            profiles=profiles,
            train_streams=train_streams,
            holdout_streams=holdout_streams,
            all_streams=streams,
            scorer_fn=fn,
            param_grid=grid,
        )

    pub_holdout: dict[str, dict[str, float]] = {}
    pub_full58: dict[str, dict[str, float]] = {}
    for _, key in NAB_PUBLISHED_REFS:
        pub_holdout[key] = score_published_nab_on_subset(
            nab_dir=nab_dir,
            sweeper_cls=sweeper_cls,
            profiles=profiles,
            thresholds_map=thresholds_map,
            detector_key=key,
            subset_streams=holdout_streams,
        )
        pub_full58[key] = {p: float(final_results[key][p]) for p in PROFILES}

    return format_scoreboard_markdown(
        train_count=len(train_streams),
        holdout_count=len(holdout_streams),
        our_results=our_results,
        pub_holdout=pub_holdout,
        pub_full58=pub_full58,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark ClassifierKF, 2-tick KF, and CUSUM on the 58-stream Numenta Anomaly Benchmark (NAB)."
    )
    parser.add_argument(
        "--nab-dir",
        type=Path,
        default=resolve_nab_dir(),
        help="Path to a local clone of https://github.com/numenta/NAB (default: $NAB_DIR or /tmp/NAB).",
    )
    args = parser.parse_args()
    markdown = run_benchmark(args.nab_dir)
    print(markdown)


if __name__ == "__main__":
    main()
