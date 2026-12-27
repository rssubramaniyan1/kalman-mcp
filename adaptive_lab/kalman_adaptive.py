"""Pure-Python/NumPy Vanilla vs. NIS-Adaptive 1D Kalman Filter & Two-Stage Token Compression."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

# 1-DOF chi-squared thresholds for Normalized Innovation Squared (NIS = nu^2 / S)
CHI2_ROLLING_THRESH = 2.21  # 95% threshold for mean of 5 independent chi2(1) variables (11.07 / 5)
CHI2_SINGLE_SPIKE_THRESH = 6.63  # 99% threshold for a single chi2(1) sample
DEFAULT_NIS_THRESHOLD = 3.84  # ~95% confidence for chi2(1); use 6.63 for stricter ~99% filtering
NIS_WINDOW_SIZE = 5
MAX_Q_SCALE = 80.0
Q_DECAY_RATE = 0.72
EPOCH_ORIGIN_THRESHOLD = 1e7

# 95% chi-squared critical values by dimension d (for Mahalanobis D^2 = nu^T S^-1 nu)
_CHI2_95_BY_DIM: dict[int, float] = {
    1: 3.84,
    2: 5.99,
    3: 7.81,
    4: 9.49,
    5: 11.07,
    6: 12.59,
    7: 14.07,
    8: 15.51,
}


def _chi2_95_threshold(dim: int) -> float:
    if dim in _CHI2_95_BY_DIM:
        return _CHI2_95_BY_DIM[dim]
    z95 = 1.64485
    term = 1.0 - 2.0 / (9.0 * dim) + z95 * math.sqrt(2.0 / (9.0 * dim))
    return round(dim * (term**3), 2)


def _fmt_ts(val: float, t_origin: float = 0.0, use_relative: bool = False) -> str:
    """Format timestamps without scientific notation (or as exact +offset seconds for epoch streams)."""
    num = (float(val) - t_origin) if use_relative else float(val)
    if abs(num - round(num)) < 1e-6:
        rendered = str(int(round(num)))
    else:
        rendered = f"{num:.3f}".rstrip("0").rstrip(".")
    return f"+{rendered}" if use_relative else rendered


def _adaptive_kf_tick(
    *,
    x: float,
    p: float,
    raw: float,
    base_q: float,
    r: float,
    q_scale: float,
    nis_window: list[float],
    consecutive_high_nis: int,
    nis_threshold: float,
) -> tuple[float, float, float, float, float, list[float], int, bool]:
    """Shared single-tick NIS-Adaptive KF step used by BOTH batch and StreamingAdaptiveKF.

    Includes a 2-tick persistence guard: a 1-tick outlier glitch is still flagged (`gate_open=True`)
    for anomaly reporting, but `q_scale` only inflates once high NIS persists (>=2 consecutive ticks
    or >=2 high-NIS ticks inside the recent 3-tick window), preventing 80x Q chasing on 1-tick glitches.
    """
    x_pred = x
    p_pred_check = p + base_q * q_scale
    nu = raw - x_pred
    s_check = p_pred_check + r
    nis = (nu * nu) / max(s_check, 1e-12)

    new_window = (nis_window + [nis])[-NIS_WINDOW_SIZE:]
    rolling_nis = sum(new_window) / len(new_window)

    gate_open = nis > nis_threshold
    new_consec = (consecutive_high_nis + 1) if gate_open else 0
    recent_high_hits = sum(1 for v in new_window[-3:] if v > nis_threshold)

    # Persistence guard: confirm sustained shift/storm before inflating Q; ignore isolated 1-tick glitches
    confirmed_shift = new_consec >= 2 or (recent_high_hits >= 2 and rolling_nis > CHI2_ROLLING_THRESH)

    if confirmed_shift:
        ratio = max(rolling_nis / CHI2_ROLLING_THRESH, nis / max(nis_threshold, 1e-6))
        target_scale = min(MAX_Q_SCALE, max(q_scale * 1.8, ratio * 4.5))
        new_q_scale = min(MAX_Q_SCALE, max(1.0, target_scale))
    else:
        new_q_scale = 1.0 + (q_scale - 1.0) * Q_DECAY_RATE
        if new_q_scale < 1.02:
            new_q_scale = 1.0

    # Kalman update using adapted Q = base_q * new_q_scale
    p_pred = p + base_q * new_q_scale
    s = p_pred + r
    gain = p_pred / s
    new_x = x_pred + gain * nu
    new_p = (1.0 - gain) * p_pred

    return new_x, new_p, x_pred, nis, new_q_scale, new_window, new_consec, gate_open


def _build_overflow_bucket(overflow_windows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Summarize all non-top-K debounced surprise windows so zero events are silently lost."""
    if not overflow_windows:
        return None
    n_ov = len(overflow_windows)
    return {
        "count": n_ov,
        "t_start": min(float(w["t_start"]) for w in overflow_windows),
        "t_end": max(float(w["t_end"]) for w in overflow_windows),
        "mean_nis": round(sum(float(w["peak_nis"]) for w in overflow_windows) / n_ov, 3),
        "max_nis": round(max(float(w["peak_nis"]) for w in overflow_windows), 3),
        "total_duration_points": sum(int(w["duration_points"]) for w in overflow_windows),
    }


def format_compact_packet(
    stream_summary: dict[str, Any],
    surprise_windows: list[dict[str, Any]],
    overflow_bucket: dict[str, Any] | None = None,
) -> str:
    """Stage-2 compact tuple/CSV codec with lossless epoch-offset formatting (never scientific notation)."""
    start_est = float(stream_summary.get("start_estimate", 0.0))
    cur_est = float(stream_summary.get("current_estimate", 0.0))
    net_drift = float(stream_summary.get("net_drift", cur_est - start_est))
    status = str(stream_summary.get("regime_status", "calm_stable"))
    kept = int(stream_summary.get("returned_surprises", len(surprise_windows)))
    total = int(stream_summary.get("total_surprises", kept))

    # Detect large epoch timestamps and anchor them cleanly via t_origin so offsets stay exact & compact
    start_t_raw = stream_summary.get("start_t")
    if start_t_raw is not None:
        t_origin = float(start_t_raw)
    elif surprise_windows:
        t_origin = min(float(w["t_start"]) for w in surprise_windows)
    else:
        t_origin = 0.0
    use_relative = abs(t_origin) >= EPOCH_ORIGIN_THRESHOLD

    origin_tag = f" t_origin={_fmt_ts(t_origin, 0.0, False)}" if use_relative else ""
    lines = [
        f"DRIFT start={start_est:.2f} end={cur_est:.2f} net={net_drift:+.2f} status={status}{origin_tag} | KEPT={kept}/{total}",
        "WIN t0,t1,tp,raw,exp,nis,q,dur",
    ]
    for w in surprise_windows:
        t0_s = _fmt_ts(float(w["t_start"]), t_origin, use_relative)
        t1_s = _fmt_ts(float(w["t_end"]), t_origin, use_relative)
        tp_s = _fmt_ts(float(w["t_peak"]), t_origin, use_relative)
        lines.append(
            f"{t0_s},{t1_s},{tp_s},"
            f"{float(w['raw_peak']):.2f},{float(w['expected_at_peak']):.2f},"
            f"{float(w['peak_nis']):.1f},{float(w['peak_q_scale']):.1f},{int(w['duration_points'])}"
        )
    if overflow_bucket and int(overflow_bucket.get("count", 0)) > 0:
        ov_t0 = _fmt_ts(float(overflow_bucket["t_start"]), t_origin, use_relative)
        ov_t1 = _fmt_ts(float(overflow_bucket["t_end"]), t_origin, use_relative)
        lines.append(
            f"OVERFLOW count={int(overflow_bucket['count'])} "
            f"t0={ov_t0} t1={ov_t1} "
            f"mean_nis={float(overflow_bucket['mean_nis']):.1f} "
            f"max_nis={float(overflow_bucket['max_nis']):.1f}"
        )
    return "\n".join(lines)


def generate_regime_shift_demo(seed: int = 42) -> list[dict[str, float]]:
    """Generate a deterministic 180-step 1D telemetry stream with regime shifts and a spike.

    Phases:
      - t =   0..49 : calm baseline around 20.0 (sigma = 0.8)
      - t =  50..89 : sudden step jump to 36.0 + steady trend ramp up to 46.0
      - t =  90..119: sudden drop to 28.0 + isolated +14.0 transient spike at t = 105
      - t = 120..179: calm settled plateau at 28.0 so adaptive Q decays back to 1.0x
    """
    rng = np.random.default_rng(seed)
    series: list[dict[str, float]] = []
    for t in range(180):
        if t < 50:
            truth = 20.0
        elif t < 90:
            truth = 36.0 + (t - 50) * 0.25
        else:
            truth = 28.0

        noise = float(rng.normal(0.0, 0.8))
        value = truth + noise
        if t == 105:
            value += 14.0  # Single high-innovation sensor glitch / congestion spike

        series.append(
            {
                "t": float(t),
                "value": round(value, 4),
                "truth": round(truth, 4),
            }
        )
    return series


def _debounce_surprise_windows(
    ts: np.ndarray,
    vals: np.ndarray,
    preds: np.ndarray,
    nis_series: np.ndarray,
    q_scales: np.ndarray,
    nis_threshold: float,
) -> list[dict[str, Any]]:
    """Collapse consecutive high-NIS timestamps (`nis > nis_threshold`) into debounced window summaries."""
    n = len(ts)
    flagged = [k for k in range(1, n) if float(nis_series[k]) > nis_threshold]
    if not flagged:
        return []

    groups: list[list[int]] = []
    for k in flagged:
        if groups and k == groups[-1][-1] + 1:
            groups[-1].append(k)
        else:
            groups.append([k])

    windows: list[dict[str, Any]] = []
    for grp in groups:
        k_peak = max(grp, key=lambda idx: float(nis_series[idx]))
        windows.append(
            {
                "t_start": round(float(ts[grp[0]]), 3),
                "t_end": round(float(ts[grp[-1]]), 3),
                "t_peak": round(float(ts[k_peak]), 3),
                "raw_peak": round(float(vals[k_peak]), 3),
                "expected_at_peak": round(float(preds[k_peak]), 3),
                "peak_nis": round(float(nis_series[k_peak]), 3),
                "peak_q_scale": round(float(np.max(q_scales[grp])), 2),
                "duration_points": len(grp),
            }
        )
    return windows


def _classify_regime_status(
    *,
    final_q_scale: float,
    total_surprises: int,
    net_drift: float,
    r: float,
) -> str:
    """Summarize overall stream dynamics, including slow drift when zero NIS spikes fire."""
    if final_q_scale > 1.5:
        return "active_regime_shift"
    if total_surprises == 0:
        if abs(net_drift) >= max(2.0, 2.0 * math.sqrt(r)):
            return "gradual_drift"
        return "calm_stable"
    return "settled_after_shift"


def run_adaptive_benchmark(
    series: list[dict[str, Any]],
    *,
    base_q: float = 0.05,
    r: float = 1.0,
    max_events: int = 8,
    nis_threshold: float = DEFAULT_NIS_THRESHOLD,
    token_budget: int | None = None,
    include_compact_packet: bool = True,
    source_url: str = "custom",
) -> dict[str, Any]:
    """Run Vanilla KF and NIS-Adaptive KF side-by-side and compute two-stage lossless-summary compression.

    Uses the exact same `_adaptive_kf_tick` step function as `StreamingAdaptiveKF` for 1:1 batch/stream parity,
    enforces a persistence guard against 1-tick glitches, folds overflowed windows into `overflow_bucket`
    without silent loss under `token_budget`, and reports honest token savings vs. both JSON and compact CSV.
    """
    if not series or len(series) < 5:
        raise ValueError("Time series must contain at least 5 numeric points.")
    if not (math.isfinite(base_q) and base_q > 0 and math.isfinite(r) and r > 0):
        raise ValueError("base_q and r must be finite numbers > 0.")
    if not (math.isfinite(nis_threshold) and nis_threshold > 0):
        raise ValueError("nis_threshold must be a finite number > 0.")
    if max_events < 1:
        raise ValueError("max_events must be >= 1.")
    if token_budget is not None and token_budget < 1:
        raise ValueError("token_budget must be >= 1 when provided.")

    n = len(series)
    ts = np.array([float(p["t"]) for p in series], dtype=np.float64)
    vals = np.array([float(p["value"]) for p in series], dtype=np.float64)
    has_truth = all("truth" in p and p["truth"] is not None for p in series)
    truths = np.array([float(p["truth"]) for p in series], dtype=np.float64) if has_truth else None

    if not (np.all(np.isfinite(ts)) and np.all(np.isfinite(vals))):
        raise ValueError("Time series contains non-finite values.")

    # --- Filter 1: Vanilla 1D Kalman Filter (static base_q, r) ---
    v_x = float(vals[0])
    v_p = float(r)
    v_est = np.zeros(n, dtype=np.float64)
    v_pred = np.zeros(n, dtype=np.float64)
    v_est[0] = v_x
    v_pred[0] = v_x

    for k in range(1, n):
        x_pred = v_x
        p_pred = v_p + base_q
        v_pred[k] = x_pred
        nu = float(vals[k]) - x_pred
        s = p_pred + r
        gain = p_pred / s
        v_x = x_pred + gain * nu
        v_p = (1.0 - gain) * p_pred
        v_est[k] = v_x

    # --- Filter 2: NIS-Adaptive 1D Kalman Filter (shared single-tick helper) ---
    a_x = float(vals[0])
    a_p = float(r)
    q_scale = 1.0
    nis_window: list[float] = []
    consec_high = 0

    a_est = np.zeros(n, dtype=np.float64)
    a_pred = np.zeros(n, dtype=np.float64)
    q_scales = np.ones(n, dtype=np.float64)
    nis_series = np.zeros(n, dtype=np.float64)
    a_est[0] = a_x
    a_pred[0] = a_x

    for k in range(1, n):
        a_x, a_p, x_pred_k, nis_k, q_scale, nis_window, consec_high, _ = _adaptive_kf_tick(
            x=a_x,
            p=a_p,
            raw=float(vals[k]),
            base_q=base_q,
            r=r,
            q_scale=q_scale,
            nis_window=nis_window,
            consecutive_high_nis=consec_high,
            nis_threshold=nis_threshold,
        )
        a_pred[k] = x_pred_k
        nis_series[k] = nis_k
        q_scales[k] = q_scale
        a_est[k] = a_x

    # --- Accuracy Comparison ---
    if has_truth and truths is not None:
        vanilla_rmse = float(np.sqrt(np.mean((v_est - truths) ** 2)))
        adaptive_rmse = float(np.sqrt(np.mean((a_est - truths) ** 2)))
        error_metric = "ground_truth_rmse"
    else:
        vanilla_rmse = float(np.sqrt(np.mean((v_pred[1:] - vals[1:]) ** 2)))
        adaptive_rmse = float(np.sqrt(np.mean((a_pred[1:] - vals[1:]) ** 2)))
        error_metric = "one_step_prediction_rmse"

    rmse_improvement_pct = (
        round(((vanilla_rmse - adaptive_rmse) / vanilla_rmse) * 100.0, 2)
        if vanilla_rmse > 1e-12
        else 0.0
    )

    timeline: list[dict[str, float]] = [
        {
            "t": round(float(ts[k]), 3),
            "raw": round(float(vals[k]), 3),
            "vanilla": round(float(v_est[k]), 3),
            "adaptive": round(float(a_est[k]), 3),
            "nis": round(float(nis_series[k]), 3),
            "q_scale": round(float(q_scales[k]), 2),
        }
        for k in range(n)
    ]

    # --- Detect ALL baseline surprise windows FIRST (guarantees zero silent loss under token_budget) ---
    all_baseline_wins = _debounce_surprise_windows(ts, vals, a_pred, nis_series, q_scales, nis_threshold)
    ranked_all = sorted(all_baseline_wins, key=lambda ev: ev["peak_nis"], reverse=True)
    total_surprises = len(ranked_all)

    start_estimate = round(float(a_est[0]), 4)
    current_estimate = round(float(a_est[-1]), 4)
    net_drift = round(current_estimate - start_estimate, 4)
    peak_q_scale = round(float(np.max(q_scales)), 2)
    final_q_scale = round(float(q_scales[-1]), 2)
    regime_status = _classify_regime_status(
        final_q_scale=final_q_scale,
        total_surprises=total_surprises,
        net_drift=net_drift,
        r=r,
    )

    # Raw baselines: verbose JSON AND compact CSV for honest compression reporting
    raw_payload = [{"t": p["t"], "value": p["value"]} for p in series]
    raw_tokens_est = max(1, len(json.dumps(raw_payload)) // 4)
    csv_raw_str = "t,value\n" + "\n".join(f"{p['t']},{p['value']}" for p in series)
    csv_raw_tokens_est = max(1, len(csv_raw_str) // 4)

    def _package_for_cap(eff_cap: int, is_budgeted: bool) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None, str, dict[str, Any]]:
        kept_wins = ranked_all[:eff_cap]
        overflow_wins = ranked_all[eff_cap:]
        overflow = _build_overflow_bucket(overflow_wins)
        if is_budgeted and overflow_wins:
            # Effective cutoff separating kept top-K from folded overflow windows
            eff_thresh = round(max(float(nis_threshold), float(overflow_wins[0]["peak_nis"])), 3)
        else:
            eff_thresh = float(nis_threshold)

        summary_dict: dict[str, Any] = {
            "source_url": source_url,
            "points": n,
            "start_t": timeline[0]["t"],
            "end_t": timeline[-1]["t"],
            "start_estimate": start_estimate,
            "current_estimate": current_estimate,
            "net_drift": net_drift,
            "regime_status": regime_status,
            "nis_threshold": float(nis_threshold),
            "effective_nis_threshold": eff_thresh,
            "budget_applied": is_budgeted,
            "total_surprises": total_surprises,
            "returned_surprises": len(kept_wins),
            "vanilla_rmse": round(vanilla_rmse, 4),
            "adaptive_rmse": round(adaptive_rmse, 4),
            "rmse_improvement_pct": rmse_improvement_pct,
            "peak_q_scale": peak_q_scale,
            "final_q_scale": final_q_scale,
        }
        packet_json: dict[str, Any] = {
            "stream_summary": summary_dict,
            "surprise_events": kept_wins,
        }
        if overflow is not None:
            packet_json["overflow_bucket"] = overflow
        compact_str = format_compact_packet(summary_dict, kept_wins, overflow)
        return summary_dict, kept_wins, overflow, compact_str, packet_json

    eff_cap = min(int(max_events), total_surprises)
    budget_applied = False
    stream_summary, surprise_events, overflow_bucket, compact_packet, compressed_packet = _package_for_cap(
        eff_cap, False
    )
    compact_tokens_est = max(1, len(compact_packet) // 4)

    # Under token_budget, fold lower-ranked windows into overflow_bucket (zero silent loss!)
    if token_budget is not None and compact_tokens_est > token_budget:
        budget_applied = True
        while compact_tokens_est > token_budget and eff_cap > 0:
            eff_cap -= 1
            stream_summary, surprise_events, overflow_bucket, compact_packet, compressed_packet = _package_for_cap(
                eff_cap, True
            )
            compact_tokens_est = max(1, len(compact_packet) // 4)
        # Re-stamp budget_applied even if eff_cap was already 0
        stream_summary["budget_applied"] = True

    budget_met = True if token_budget is None else (compact_tokens_est <= token_budget)
    stream_summary["budget_met"] = budget_met
    effective_nis_threshold = stream_summary["effective_nis_threshold"]
    returned_surprises = stream_summary["returned_surprises"]

    compressed_tokens_est = max(1, len(json.dumps(compressed_packet)) // 4)
    tokens_saved_pct = round((1.0 - (compressed_tokens_est / raw_tokens_est)) * 100.0, 2)
    compact_tokens_saved_pct = round((1.0 - (compact_tokens_est / raw_tokens_est)) * 100.0, 2)
    tokens_saved_vs_csv_pct = round((1.0 - (compact_tokens_est / csv_raw_tokens_est)) * 100.0, 2)
    codec_extra_savings_pct = round(
        ((compressed_tokens_est - compact_tokens_est) / max(1, compressed_tokens_est)) * 100.0, 2
    )

    token_compression = {
        "raw_tokens_est": raw_tokens_est,
        "csv_raw_tokens_est": csv_raw_tokens_est,
        "compressed_tokens_est": compressed_tokens_est,
        "compact_tokens_est": compact_tokens_est,
        "tokens_saved_pct": tokens_saved_pct,
        "compact_tokens_saved_pct": compact_tokens_saved_pct,
        "tokens_saved_vs_csv_pct": tokens_saved_vs_csv_pct,
        "codec_extra_savings_pct": codec_extra_savings_pct,
    }

    output: dict[str, Any] = {
        "source_url": source_url,
        "points": n,
        "base_q": float(base_q),
        "r": float(r),
        "max_events": int(max_events),
        "nis_threshold": float(nis_threshold),
        "effective_nis_threshold": effective_nis_threshold,
        "budget_applied": budget_applied,
        "budget_met": budget_met,
        "error_metric": error_metric,
        "vanilla_rmse": round(vanilla_rmse, 4),
        "adaptive_rmse": round(adaptive_rmse, 4),
        "rmse_improvement_pct": rmse_improvement_pct,
        "peak_q_scale": peak_q_scale,
        "final_q_scale": final_q_scale,
        "stream_summary": stream_summary,
        "token_compression": token_compression,
        "raw_tokens": raw_tokens_est,
        "compressed_tokens": compressed_tokens_est,
        "tokens_saved_pct": tokens_saved_pct,
        "total_surprises": total_surprises,
        "returned_surprises": returned_surprises,
        "surprise_events": surprise_events,
        "overflow_bucket": overflow_bucket,
        "compressed_packet": compressed_packet,
        "timeline": timeline,
    }
    if include_compact_packet:
        output["compact_packet"] = compact_packet
    return output


def run_multivariate_gate(
    channels: dict[str, list[float]],
    base_q: float = 0.05,
    r: float = 1.0,
    nis_threshold: float | None = None,
    max_events: int = 8,
) -> dict[str, Any]:
    """Multivariate Mahalanobis innovation gate (D^2 = nu^T S^-1 nu) across d synchronized channels."""
    if not channels:
        raise ValueError("channels dict cannot be empty.")
    ch_names = list(channels.keys())
    d = len(ch_names)
    lengths = {len(vals) for vals in channels.values()}
    if len(lengths) != 1:
        raise ValueError("All synchronized channels must have equal length.")
    n = next(iter(lengths))
    if n < 5:
        raise ValueError("Each channel must contain at least 5 numeric points.")
    if not (math.isfinite(base_q) and base_q > 0 and math.isfinite(r) and r > 0):
        raise ValueError("base_q and r must be finite numbers > 0.")

    Z = np.column_stack([np.asarray(channels[name], dtype=np.float64) for name in ch_names])
    if not np.all(np.isfinite(Z)):
        raise ValueError("channels contain non-finite values.")

    thresh = float(nis_threshold) if nis_threshold is not None else _chi2_95_threshold(d)
    if not (math.isfinite(thresh) and thresh > 0):
        raise ValueError("nis_threshold must be a finite number > 0.")

    I_d = np.eye(d, dtype=np.float64)
    x = Z[0].copy()
    P = r * I_d.copy()
    q_scale = 1.0
    d2_window: list[float] = []
    consec_high = 0

    d2_series = np.zeros(n, dtype=np.float64)
    q_scales = np.ones(n, dtype=np.float64)
    preds = np.zeros((n, d), dtype=np.float64)
    ests = np.zeros((n, d), dtype=np.float64)
    preds[0] = x
    ests[0] = x

    for k in range(1, n):
        x_pred = x
        preds[k] = x_pred
        P_pred_check = P + (base_q * q_scale) * I_d
        nu = Z[k] - x_pred
        S_check = P_pred_check + r * I_d
        d2 = float(nu @ np.linalg.solve(S_check, nu))
        d2_series[k] = d2

        d2_window.append(d2)
        if len(d2_window) > NIS_WINDOW_SIZE:
            d2_window.pop(0)
        rolling_d2 = sum(d2_window) / len(d2_window)
        consec_high = (consec_high + 1) if d2 > thresh else 0

        if consec_high >= 2 or (sum(1 for v in d2_window[-3:] if v > thresh) >= 2 and rolling_d2 > 0.65 * thresh):
            ratio = max(d2 / thresh, rolling_d2 / max(0.65 * thresh, 1e-6))
            q_scale = min(MAX_Q_SCALE, max(q_scale * 1.8, ratio * 4.5))
        else:
            q_scale = 1.0 + (q_scale - 1.0) * Q_DECAY_RATE
            if q_scale < 1.02:
                q_scale = 1.0

        q_scales[k] = q_scale
        P_pred = P + (base_q * q_scale) * I_d
        S = P_pred + r * I_d
        K = P_pred @ np.linalg.inv(S)
        x = x_pred + K @ nu
        P = (I_d - K) @ P_pred
        ests[k] = x

    flagged = [k for k in range(1, n) if float(d2_series[k]) > thresh]
    groups: list[list[int]] = []
    for k in flagged:
        if groups and k == groups[-1][-1] + 1:
            groups[-1].append(k)
        else:
            groups.append([k])

    joint_windows: list[dict[str, Any]] = []
    for grp in groups:
        k_peak = max(grp, key=lambda idx: float(d2_series[idx]))
        nu_peak = Z[k_peak] - preds[k_peak]
        deltas = {ch_names[ci]: round(float(nu_peak[ci]), 3) for ci in range(d)}
        dom_ch = max(ch_names, key=lambda name: abs(deltas[name]))
        joint_windows.append(
            {
                "t_start": float(grp[0]),
                "t_end": float(grp[-1]),
                "t_peak": float(k_peak),
                "peak_d2": round(float(d2_series[k_peak]), 3),
                "peak_nis": round(float(d2_series[k_peak]), 3),
                "peak_q_scale": round(float(np.max(q_scales[grp])), 2),
                "duration_points": len(grp),
                "dominant_channel": dom_ch,
                "channel_deltas_at_peak": deltas,
            }
        )

    ranked = sorted(joint_windows, key=lambda w: w["peak_d2"], reverse=True)
    kept = ranked[:max_events]
    overflow = _build_overflow_bucket(ranked[max_events:])

    naive_alerts = 0
    for name in ch_names:
        uni_series = [{"t": float(i), "value": float(v)} for i, v in enumerate(channels[name])]
        uni = run_adaptive_benchmark(uni_series, base_q=base_q, r=r, nis_threshold=DEFAULT_NIS_THRESHOLD)
        naive_alerts += int(uni["total_surprises"])

    return {
        "channels": ch_names,
        "dimensions": d,
        "points": n,
        "nis_threshold": round(thresh, 3),
        "total_joint_surprises": len(joint_windows),
        "returned_surprises": len(kept),
        "naive_per_channel_alerts": naive_alerts,
        "peak_d2": round(float(np.max(d2_series)), 3),
        "peak_q_scale": round(float(np.max(q_scales)), 2),
        "final_q_scale": round(float(q_scales[-1]), 2),
        "surprise_windows": kept,
        "overflow_bucket": overflow,
    }


def export_remotion_trace(
    source_url: str = "preset:boss_fight_demo",
    out_path: str = "adaptive_lab/remotion_trace.json",
    *,
    base_q: float = 0.05,
    r: float = 1.0,
    max_events: int = 8,
    nis_threshold: float = DEFAULT_NIS_THRESHOLD,
) -> dict[str, Any]:
    """Run the benchmark + token compression pipeline and export a frame-ready JSON trace for Remotion."""
    try:
        from .data_loaders import load_time_series
    except ImportError:
        from data_loaders import load_time_series

    series, source_meta = load_time_series(source_url=source_url)
    bench = run_adaptive_benchmark(
        series,
        base_q=base_q,
        r=r,
        max_events=max_events,
        nis_threshold=nis_threshold,
        source_url=source_url,
    )

    surprise_events = bench["surprise_events"]
    kept_ranges = [(float(ev["t_start"]), float(ev["t_end"])) for ev in surprise_events]

    points = [
        {
            "t": row["t"],
            "raw": row["raw"],
            "vanilla": row["vanilla"],
            "adaptive": row["adaptive"],
            "nis": row["nis"],
            "q_scale": row["q_scale"],
            "kept": any(lo <= float(row["t"]) <= hi for lo, hi in kept_ranges),
        }
        for row in bench["timeline"]
    ]

    windows = [
        {
            "t_start": ev["t_start"],
            "t_end": ev["t_end"],
            "t_peak": ev["t_peak"],
            "peak_nis": ev["peak_nis"],
            "duration_points": ev["duration_points"],
            "raw_peak": ev["raw_peak"],
            "expected_at_peak": ev["expected_at_peak"],
            "peak_q_scale": ev["peak_q_scale"],
        }
        for ev in surprise_events
    ]

    summary = bench["stream_summary"]
    tc = bench["token_compression"]
    payload: dict[str, Any] = {
        "meta": {
            "source_url": source_url,
            "source_meta": source_meta,
            "raw_tokens_est": tc["raw_tokens_est"],
            "csv_raw_tokens_est": tc["csv_raw_tokens_est"],
            "compressed_tokens_est": tc["compressed_tokens_est"],
            "compact_tokens_est": tc["compact_tokens_est"],
            "tokens_saved_pct": tc["tokens_saved_pct"],
            "compact_tokens_saved_pct": tc["compact_tokens_saved_pct"],
            "tokens_saved_vs_csv_pct": tc["tokens_saved_vs_csv_pct"],
            "net_drift": summary["net_drift"],
            "nis_threshold": summary["nis_threshold"],
            "vanilla_rmse": summary["vanilla_rmse"],
            "adaptive_rmse": summary["adaptive_rmse"],
            "rmse_improvement_pct": summary["rmse_improvement_pct"],
            "peak_q_scale": summary["peak_q_scale"],
            "final_q_scale": summary["final_q_scale"],
            "regime_status": summary["regime_status"],
            "total_surprises": summary["total_surprises"],
            "returned_surprises": summary["returned_surprises"],
        },
        "points": points,
        "windows": windows,
    }

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


class StreamingAdaptiveKF:
    """Stateful O(1) tick-by-tick NIS-Adaptive 1D Kalman Filter sharing `_adaptive_kf_tick` with batch."""

    def __init__(
        self,
        *,
        base_q: float = 0.05,
        r: float = 1.0,
        nis_threshold: float = DEFAULT_NIS_THRESHOLD,
        x: float | None = None,
        p: float | None = None,
        q_scale: float = 1.0,
        t_index: int = 0,
        start_estimate: float | None = None,
        nis_window: list[float] | None = None,
        consecutive_high_nis: int = 0,
        active_window: dict[str, Any] | None = None,
    ) -> None:
        if not (math.isfinite(base_q) and base_q > 0 and math.isfinite(r) and r > 0):
            raise ValueError("base_q and r must be finite numbers > 0.")
        if not (math.isfinite(nis_threshold) and nis_threshold > 0):
            raise ValueError("nis_threshold must be a finite number > 0.")

        self.x: float | None = float(x) if x is not None else None
        self.p: float = float(p) if p is not None else float(r)
        self.base_q: float = float(base_q)
        self.r: float = float(r)
        self.nis_threshold: float = float(nis_threshold)
        self.q_scale: float = max(1.0, float(q_scale))
        self.t_index: int = int(t_index)
        self.start_estimate: float | None = float(start_estimate) if start_estimate is not None else None
        self.nis_window: list[float] = [float(v) for v in (nis_window or [])][-NIS_WINDOW_SIZE:]
        self.consecutive_high_nis: int = int(consecutive_high_nis)
        self.active_window: dict[str, Any] | None = dict(active_window) if active_window else None

    def to_dict(self) -> dict[str, Any]:
        """Serialize full filter & debounce state to a JSON-safe dict."""
        return {
            "x": self.x,
            "p": self.p,
            "base_q": self.base_q,
            "r": self.r,
            "nis_threshold": self.nis_threshold,
            "q_scale": self.q_scale,
            "t_index": self.t_index,
            "start_estimate": self.start_estimate,
            "nis_window": list(self.nis_window),
            "consecutive_high_nis": self.consecutive_high_nis,
            "active_window": dict(self.active_window) if self.active_window else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StreamingAdaptiveKF":
        """Restore a StreamingAdaptiveKF from a serialized state dict."""
        return cls(
            base_q=float(data.get("base_q", 0.05)),
            r=float(data.get("r", 1.0)),
            nis_threshold=float(data.get("nis_threshold", DEFAULT_NIS_THRESHOLD)),
            x=data.get("x"),
            p=data.get("p"),
            q_scale=float(data.get("q_scale", 1.0)),
            t_index=int(data.get("t_index", 0)),
            start_estimate=data.get("start_estimate"),
            nis_window=list(data.get("nis_window") or []),
            consecutive_high_nis=int(data.get("consecutive_high_nis", 0)),
            active_window=data.get("active_window"),
        )

    def step(self, raw_value: float, t: float | None = None) -> dict[str, Any]:
        """Process one incoming sample in O(1) time via `_adaptive_kf_tick` (exact batch parity)."""
        val = float(raw_value)
        if not math.isfinite(val):
            raise ValueError("raw_value must be a finite number.")

        t_val = float(self.t_index) if t is None else float(t)

        if self.x is None:
            self.x = val
            self.p = self.r
            self.start_estimate = val
            self.q_scale = 1.0
            self.consecutive_high_nis = 0
            self.t_index += 1
            return {
                "t": round(t_val, 3),
                "raw": round(val, 3),
                "estimate": round(self.x, 3),
                "nis": 0.0,
                "q_scale": 1.0,
                "gate_open": False,
                "closed_window": None,
                "net_drift": 0.0,
            }

        (
            self.x,
            self.p,
            x_pred,
            nis,
            self.q_scale,
            self.nis_window,
            self.consecutive_high_nis,
            gate_open,
        ) = _adaptive_kf_tick(
            x=self.x,
            p=self.p,
            raw=val,
            base_q=self.base_q,
            r=self.r,
            q_scale=self.q_scale,
            nis_window=self.nis_window,
            consecutive_high_nis=self.consecutive_high_nis,
            nis_threshold=self.nis_threshold,
        )

        t_r = round(t_val, 3)
        raw_r = round(val, 3)
        pred_r = round(x_pred, 3)
        nis_r = round(nis, 3)
        qs_r = round(self.q_scale, 2)
        closed_window: dict[str, Any] | None = None

        if gate_open:
            if self.active_window is None:
                self.active_window = {
                    "t_start": t_r,
                    "t_end": t_r,
                    "t_peak": t_r,
                    "raw_peak": raw_r,
                    "expected_at_peak": pred_r,
                    "peak_nis": nis_r,
                    "peak_q_scale": qs_r,
                    "duration_points": 1,
                }
            else:
                self.active_window["t_end"] = t_r
                self.active_window["duration_points"] = int(self.active_window["duration_points"]) + 1
                self.active_window["peak_q_scale"] = max(float(self.active_window["peak_q_scale"]), qs_r)
                if nis_r > float(self.active_window["peak_nis"]):
                    self.active_window["t_peak"] = t_r
                    self.active_window["raw_peak"] = raw_r
                    self.active_window["expected_at_peak"] = pred_r
                    self.active_window["peak_nis"] = nis_r
        elif self.active_window is not None:
            closed_window = dict(self.active_window)
            self.active_window = None

        self.t_index += 1
        start_est = self.start_estimate if self.start_estimate is not None else self.x
        net_drift = round(self.x - start_est, 4)

        return {
            "t": t_r,
            "raw": raw_r,
            "estimate": round(self.x, 3),
            "nis": nis_r,
            "q_scale": qs_r,
            "gate_open": gate_open,
            "closed_window": closed_window,
            "net_drift": net_drift,
        }
