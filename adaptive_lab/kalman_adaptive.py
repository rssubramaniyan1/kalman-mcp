"""Pure-Python/NumPy Vanilla vs. Adaptive 1D Kalman Filters (ClassifierKF & 2-Tick) + Two-Stage Compression."""

from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any, Literal

import numpy as np

FilterMode = Literal["classifier", "two_tick"]

# 1-DOF chi-squared thresholds for Normalized Innovation Squared (NIS = nu^2 / S)
CHI2_ROLLING_THRESH = 2.21  # 95% threshold for mean of 5 independent chi2(1) variables (11.07 / 5)
CHI2_SINGLE_SPIKE_THRESH = 6.63  # 99% threshold for a single chi2(1) sample
DEFAULT_NIS_THRESHOLD = 3.84  # ~95% confidence for chi2(1); use 6.63 for stricter ~99% filtering
DEFAULT_CLASSIFIER_THR = 6.63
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

_LABEL_PRIORITY = ("storm+drift", "shift", "glitch", "storm", "ramp")
_SURPRISE_LABELS = {"pending", "glitch", "shift", "storm", "storm+drift", "ramp"}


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


def _pick_window_semantic_label(labels: list[str]) -> str:
    """Resolve the canonical uppercase semantic label for a debounced surprise window."""
    lset = {lbl.lower() for lbl in labels if lbl}
    for cand in _LABEL_PRIORITY:
        if cand in lset:
            return cand.upper()
    return "SURPRISE"


class ClassifierKF:
    """Causal surprise classifier (glitch / shift / storm / ramp / storm+drift) for 1D adaptive KF.

    Ported faithfully from `surprise_classifier_prototype.py` (preserving all thresholds and
    `storm` exit logic). Exposes `step(v) -> (estimate_now, label, revised_previous_or_None)`,
    causal prediction diagnostics (`last_pred`, `last_nis`), and JSON `to_dict()` / `from_dict()`.
    """

    def __init__(self, base_q: float = 0.05, r: float = 1.0, thr: float = DEFAULT_CLASSIFIER_THR, win: int = 8) -> None:
        self.q0 = float(base_q)
        self.r0 = float(r)
        self.thr = float(thr)
        self.win = int(win)
        self.x: float | None = None
        self.p: float = float(r)
        self.q_scale: float = 1.0
        self.r_scale: float = 1.0
        self.pending: tuple[float, float, float] | None = None
        self.probation: tuple[int, float, float, float] | None = None
        self.z_hist: deque[float] = deque(maxlen=5)
        self.nu_hist: deque[float] = deque(maxlen=self.win)
        self.storm: bool = False
        # Strictly causal pre-step telemetry captured without altering filter state transitions
        self.last_pred: float = 0.0
        self.last_nis: float = 0.0

    def _upd(self, v: float, r_eff: float) -> None:
        assert self.x is not None
        p_pred = self.p + self.q0 * self.q_scale
        g = p_pred / (p_pred + r_eff)
        self.x += g * (v - self.x)
        self.p = (1.0 - g) * p_pred

    def _decay_q(self) -> None:
        self.q_scale = 1.0 + (self.q_scale - 1.0) * 0.72
        if self.q_scale < 1.02:
            self.q_scale = 1.0

    def _enter_storm(self, seeds: list[float]) -> None:
        self.storm = True
        self.probation = None
        self.pending = None
        for n in seeds:
            self.nu_hist.append(n)

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_q": self.q0,
            "r": self.r0,
            "thr": self.thr,
            "win": self.win,
            "x": self.x,
            "p": self.p,
            "q_scale": self.q_scale,
            "r_scale": self.r_scale,
            "pending": list(self.pending) if self.pending is not None else None,
            "probation": list(self.probation) if self.probation is not None else None,
            "z_hist": list(self.z_hist),
            "nu_hist": list(self.nu_hist),
            "storm": self.storm,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ClassifierKF":
        obj = cls(
            base_q=float(data.get("base_q", 0.05)),
            r=float(data.get("r", 1.0)),
            thr=float(data.get("thr", DEFAULT_CLASSIFIER_THR)),
            win=int(data.get("win", 8)),
        )
        obj.x = float(data["x"]) if data.get("x") is not None else None
        obj.p = float(data.get("p", obj.r0))
        obj.q_scale = float(data.get("q_scale", 1.0))
        obj.r_scale = float(data.get("r_scale", 1.0))
        pend = data.get("pending")
        obj.pending = (float(pend[0]), float(pend[1]), float(pend[2])) if pend is not None else None
        prob = data.get("probation")
        obj.probation = (
            (int(prob[0]), float(prob[1]), float(prob[2]), float(prob[3])) if prob is not None else None
        )
        obj.z_hist = deque([float(v) for v in (data.get("z_hist") or [])], maxlen=5)
        obj.nu_hist = deque([float(v) for v in (data.get("nu_hist") or [])], maxlen=obj.win)
        obj.storm = bool(data.get("storm", False))
        return obj

    def step(self, v: float) -> tuple[float, str, float | None]:
        """Returns (estimate_now, label, revised_previous_estimate_or_None)."""
        v = float(v)
        if self.x is None:
            self.x = v
            self.p = self.r0
            self.last_pred = v
            self.last_nis = 0.0
            return self.x, "init", None

        # Record strictly causal 1-step-ahead prediction & NIS before state transitions
        r_eff = self.r0 * self.r_scale
        self.last_pred = self.x
        s_causal = self.p + self.q0 * self.q_scale + r_eff
        self.last_nis = ((v - self.x) ** 2) / max(s_causal, 1e-12)

        revised: float | None = None
        sd_r = math.sqrt(r_eff)

        # --- a snap is on probation: a contradicting reading means it was noise, not a shift
        if self.probation is not None:
            left, sx, sp, level = self.probation
            if abs(v - level) > 3.0 * sd_r:
                self.x, self.p = sx, sp + self.q0 * 3
                self._enter_storm([level - sx, v - sx])
            else:
                self.probation = (left - 1, sx, sp, level) if left > 1 else None

        # --- resolve a pending large innovation
        if self.pending is not None and not self.storm:
            pv, sx, sp = self.pending
            self.pending = None
            s_old = sp + self.q0 * self.q_scale * 2 + r_eff
            nis_old = (v - sx) ** 2 / s_old
            same_side = (v - sx) * (pv - sx) > 0
            close = abs(v - pv) <= 3.0 * math.sqrt(2) * sd_r
            if nis_old > self.thr and same_side and close:
                level = 0.5 * (v + pv)
                self.x, self.p = level, r_eff / 2
                self.q_scale = max(self.q_scale, 3.0)
                self.z_hist.clear()
                self.nu_hist.clear()
                self.probation = (2, sx, sp, level)
                return self.x, "shift", pv  # hindsight: previous tick was already at the new level
            if nis_old <= self.thr:
                self.x, self.p = sx, sp + self.q0 * self.q_scale  # undo the provisional update
                revised = sx
                self._upd(v, r_eff)
                self._decay_q()
                self.z_hist.append((v - sx) / math.sqrt(s_old))
                self.nu_hist.append(v - sx)
                return self.x, "glitch", revised
            self.x, self.p = sx, sp + self.q0 * self.q_scale
            revised = sx
            self._enter_storm([pv - sx, v - sx])

        p_pred = self.p + self.q0 * self.q_scale
        nu = v - self.x
        s = p_pred + r_eff
        z = nu / math.sqrt(s)

        if not self.storm and z * z > self.thr:
            # first large innovation: provisional ordinary update, classify next tick
            self.pending = (v, self.x, self.p)
            self._upd(v, r_eff)
            return self.x, "pending", revised

        self.nu_hist.append(nu)
        self.z_hist.append(z)
        m2 = sum(n * n for n in self.nu_hist) / len(self.nu_hist)
        mean_nu = sum(self.nu_hist) / len(self.nu_hist)

        # variance-triggered storm entry: innovations much larger than expected with no net direction
        if (
            not self.storm
            and len(self.nu_hist) >= 5
            and m2 > 3.0 * s
            and abs(mean_nu) < 2.0 * math.sqrt(m2 / len(self.nu_hist))
        ):
            self.storm = True

        if self.storm:
            r_hat = max(self.r0, m2 - p_pred)
            self.r_scale = r_hat / self.r0
            label = "storm"
            var_nu = max(1e-12, m2 - mean_nu * mean_nu)
            if len(self.nu_hist) == self.nu_hist.maxlen and self.r_scale < 2.0:
                self.storm = False
                self.r_scale = 1.0
                label = "calm"
            elif len(self.nu_hist) >= 6 and abs(mean_nu) > 3.0 * math.sqrt(var_nu / len(self.nu_hist)):
                self.q_scale = max(self.q_scale, 8.0)
                label = "storm+drift"
            self._upd(v, self.r0 * self.r_scale)
            self._decay_q()
            return self.x, label, revised

        label = "calm"
        if len(self.z_hist) == 5:
            mz = sum(self.z_hist) / 5
            if abs(mz) > 1.1:
                self.q_scale = min(40.0, max(self.q_scale * 1.5, 4.0 * abs(mz)))
                label = "ramp"
            else:
                self._decay_q()
        self._upd(v, r_eff)
        return self.x, label, revised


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
    """Shared single-tick 2-tick persistence NIS-Adaptive KF step (`filter_mode='two_tick'`)."""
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

    confirmed_shift = new_consec >= 2 or (recent_high_hits >= 2 and rolling_nis > CHI2_ROLLING_THRESH)

    if confirmed_shift:
        ratio = max(rolling_nis / CHI2_ROLLING_THRESH, nis / max(nis_threshold, 1e-6))
        target_scale = min(MAX_Q_SCALE, max(q_scale * 1.8, ratio * 4.5))
        new_q_scale = min(MAX_Q_SCALE, max(1.0, target_scale))
    else:
        new_q_scale = 1.0 + (q_scale - 1.0) * Q_DECAY_RATE
        if new_q_scale < 1.02:
            new_q_scale = 1.0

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
    """Stage-2 compact tuple/CSV codec with lossless epoch-offset formatting and semantic labels."""
    start_est = float(stream_summary.get("start_estimate", 0.0))
    cur_est = float(stream_summary.get("current_estimate", 0.0))
    net_drift = float(stream_summary.get("net_drift", cur_est - start_est))
    status = str(stream_summary.get("regime_status", "calm_stable"))
    kept = int(stream_summary.get("returned_surprises", len(surprise_windows)))
    total = int(stream_summary.get("total_surprises", kept))

    start_t_raw = stream_summary.get("start_t")
    if start_t_raw is not None:
        t_origin = float(start_t_raw)
    elif surprise_windows:
        t_origin = min(float(w["t_start"]) for w in surprise_windows)
    else:
        t_origin = 0.0
    use_relative = abs(t_origin) >= EPOCH_ORIGIN_THRESHOLD

    has_labels = any(bool(w.get("label")) for w in surprise_windows)
    origin_tag = f" t_origin={_fmt_ts(t_origin, 0.0, False)}" if use_relative else ""
    win_header = "WIN t0,t1,tp,raw,exp,nis,q,dur,lbl" if has_labels else "WIN t0,t1,tp,raw,exp,nis,q,dur"

    lines = [
        f"DRIFT start={start_est:.2f} end={cur_est:.2f} net={net_drift:+.2f} status={status}{origin_tag} | KEPT={kept}/{total}",
        win_header,
    ]
    for w in surprise_windows:
        t0_s = _fmt_ts(float(w["t_start"]), t_origin, use_relative)
        t1_s = _fmt_ts(float(w["t_end"]), t_origin, use_relative)
        tp_s = _fmt_ts(float(w["t_peak"]), t_origin, use_relative)
        row_str = (
            f"{t0_s},{t1_s},{tp_s},"
            f"{float(w['raw_peak']):.2f},{float(w['expected_at_peak']):.2f},"
            f"{float(w['peak_nis']):.1f},{float(w['peak_q_scale']):.1f},{int(w['duration_points'])}"
        )
        if has_labels:
            row_str += f",{str(w.get('label', 'SURPRISE')).upper()}"
        lines.append(row_str)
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
    """Generate a deterministic 180-step 1D telemetry stream with regime shifts and a spike."""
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
            value += 14.0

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
    *,
    labels: list[str] | None = None,
    use_semantic_labels: bool = False,
) -> list[dict[str, Any]]:
    """Collapse consecutive surprise timestamps into debounced window summaries."""
    n = len(ts)
    if use_semantic_labels and labels is not None:
        flagged = [
            k
            for k in range(1, n)
            if (float(nis_series[k]) > nis_threshold) or (labels[k] in _SURPRISE_LABELS)
        ]
    else:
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
        win: dict[str, Any] = {
            "t_start": round(float(ts[grp[0]]), 3),
            "t_end": round(float(ts[grp[-1]]), 3),
            "t_peak": round(float(ts[k_peak]), 3),
            "raw_peak": round(float(vals[k_peak]), 3),
            "expected_at_peak": round(float(preds[k_peak]), 3),
            "peak_nis": round(float(nis_series[k_peak]), 3),
            "peak_q_scale": round(float(np.max(q_scales[grp])), 2),
            "duration_points": len(grp),
        }
        if use_semantic_labels and labels is not None:
            win["label"] = _pick_window_semantic_label([labels[idx] for idx in grp])
        windows.append(win)
    return windows


def _classify_regime_status(
    *,
    final_q_scale: float,
    final_r_scale: float,
    final_label: str,
    total_surprises: int,
    net_drift: float,
    r: float,
) -> str:
    """Summarize overall stream dynamics, including slow drift when zero NIS spikes fire."""
    if final_label in ("storm", "storm+drift") or final_r_scale >= 2.0:
        return "active_storm"
    if final_q_scale > 1.5 or final_label == "ramp":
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
    filter_mode: FilterMode = "classifier",
    classifier_thr: float = DEFAULT_CLASSIFIER_THR,
    token_budget: int | None = None,
    include_compact_packet: bool = True,
    source_url: str = "custom",
) -> dict[str, Any]:
    """Run Vanilla KF vs. Adaptive KF (`filter_mode='classifier'` or `'two_tick'`) + two-stage compression.

    Returns both causal (0-tick lag) and confirmed (`lag1`, 1-tick delayed) estimates/RMSEs so
    callers can report both honestly.
    """
    if filter_mode not in ("classifier", "two_tick"):
        raise ValueError(f"Unsupported filter_mode '{filter_mode}'. Choose 'classifier' or 'two_tick'.")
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

    # --- Filter 2: Adaptive KF (`classifier` or `two_tick`) ---
    a_est = np.zeros(n, dtype=np.float64)
    a_lag1 = np.zeros(n, dtype=np.float64)
    a_pred = np.zeros(n, dtype=np.float64)
    q_scales = np.ones(n, dtype=np.float64)
    r_scales = np.ones(n, dtype=np.float64)
    nis_series = np.zeros(n, dtype=np.float64)
    labels: list[str] = ["init"] * n
    revised_prevs: list[float | None] = [None] * n

    if filter_mode == "classifier":
        clf = ClassifierKF(base_q=base_q, r=r, thr=classifier_thr)
        for k in range(n):
            est_k, lbl_k, rev_k = clf.step(float(vals[k]))
            a_est[k] = est_k
            a_lag1[k] = est_k
            if rev_k is not None and k > 0:
                a_lag1[k - 1] = rev_k
            a_pred[k] = clf.last_pred
            nis_series[k] = clf.last_nis
            q_scales[k] = clf.q_scale
            r_scales[k] = clf.r_scale
            labels[k] = lbl_k
            revised_prevs[k] = rev_k
    else:
        a_x = float(vals[0])
        a_p = float(r)
        q_scale = 1.0
        nis_window: list[float] = []
        consec_high = 0
        a_est[0] = a_x
        a_lag1[0] = a_x
        a_pred[0] = a_x
        labels[0] = "init"

        for k in range(1, n):
            a_x, a_p, x_pred_k, nis_k, q_scale, nis_window, consec_high, gate_k = _adaptive_kf_tick(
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
            a_lag1[k] = a_x
            labels[k] = "surprise" if gate_k else "calm"

    # --- Accuracy Comparison (Causal 0-tick lag AND Confirmed lag-1) ---
    if has_truth and truths is not None:
        vanilla_rmse = float(np.sqrt(np.mean((v_est - truths) ** 2)))
        adaptive_rmse = float(np.sqrt(np.mean((a_est - truths) ** 2)))
        adaptive_lag1_rmse = float(np.sqrt(np.mean((a_lag1 - truths) ** 2)))
        error_metric = "ground_truth_rmse"
    else:
        vanilla_rmse = float(np.sqrt(np.mean((v_pred[1:] - vals[1:]) ** 2)))
        adaptive_rmse = float(np.sqrt(np.mean((a_pred[1:] - vals[1:]) ** 2)))
        # For lag-1 without ground truth, evaluate 1-step-ahead prediction from confirmed lag-1 state
        adaptive_lag1_rmse = float(np.sqrt(np.mean((a_lag1[:-1] - vals[1:]) ** 2)))
        error_metric = "one_step_prediction_rmse"

    rmse_improvement_pct = (
        round(((vanilla_rmse - adaptive_rmse) / vanilla_rmse) * 100.0, 2)
        if vanilla_rmse > 1e-12
        else 0.0
    )
    lag1_rmse_improvement_pct = (
        round(((vanilla_rmse - adaptive_lag1_rmse) / vanilla_rmse) * 100.0, 2)
        if vanilla_rmse > 1e-12
        else 0.0
    )

    timeline: list[dict[str, Any]] = [
        {
            "t": round(float(ts[k]), 3),
            "raw": round(float(vals[k]), 3),
            "vanilla": round(float(v_est[k]), 3),
            "adaptive": round(float(a_est[k]), 3),
            "adaptive_lag1": round(float(a_lag1[k]), 3),
            "nis": round(float(nis_series[k]), 3),
            "q_scale": round(float(q_scales[k]), 2),
            "r_scale": round(float(r_scales[k]), 2),
            "label": labels[k],
        }
        for k in range(n)
    ]

    # --- Label counts & Baseline Surprise Windows (zero silent loss under token_budget) ---
    label_counts: dict[str, int] = {}
    for lbl in labels:
        label_counts[lbl] = label_counts.get(lbl, 0) + 1

    all_baseline_wins = _debounce_surprise_windows(
        ts,
        vals,
        a_pred,
        nis_series,
        q_scales,
        nis_threshold,
        labels=labels,
        use_semantic_labels=(filter_mode == "classifier"),
    )
    ranked_all = sorted(all_baseline_wins, key=lambda ev: ev["peak_nis"], reverse=True)
    total_surprises = len(ranked_all)

    start_estimate = round(float(a_est[0]), 4)
    current_estimate = round(float(a_est[-1]), 4)
    net_drift = round(current_estimate - start_estimate, 4)
    peak_q_scale = round(float(np.max(q_scales)), 2)
    final_q_scale = round(float(q_scales[-1]), 2)
    peak_r_scale = round(float(np.max(r_scales)), 2)
    final_r_scale = round(float(r_scales[-1]), 2)
    regime_status = _classify_regime_status(
        final_q_scale=final_q_scale,
        final_r_scale=final_r_scale,
        final_label=labels[-1],
        total_surprises=total_surprises,
        net_drift=net_drift,
        r=r,
    )

    raw_payload = [{"t": p["t"], "value": p["value"]} for p in series]
    raw_tokens_est = max(1, len(json.dumps(raw_payload)) // 4)
    csv_raw_str = "t,value\n" + "\n".join(f"{p['t']},{p['value']}" for p in series)
    csv_raw_tokens_est = max(1, len(csv_raw_str) // 4)

    def _package_for_cap(
        eff_cap: int, is_budgeted: bool
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None, str, dict[str, Any]]:
        kept_wins = ranked_all[:eff_cap]
        overflow_wins = ranked_all[eff_cap:]
        overflow = _build_overflow_bucket(overflow_wins)
        if is_budgeted and overflow_wins:
            eff_thresh = round(max(float(nis_threshold), float(overflow_wins[0]["peak_nis"])), 3)
        else:
            eff_thresh = float(nis_threshold)

        summary_dict: dict[str, Any] = {
            "source_url": source_url,
            "filter_mode": filter_mode,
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
            "adaptive_lag1_rmse": round(adaptive_lag1_rmse, 4),
            "rmse_improvement_pct": rmse_improvement_pct,
            "lag1_rmse_improvement_pct": lag1_rmse_improvement_pct,
            "peak_q_scale": peak_q_scale,
            "final_q_scale": final_q_scale,
            "peak_r_scale": peak_r_scale,
            "final_r_scale": final_r_scale,
            "label_counts": label_counts,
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

    if token_budget is not None and compact_tokens_est > token_budget:
        budget_applied = True
        while compact_tokens_est > token_budget and eff_cap > 0:
            eff_cap -= 1
            stream_summary, surprise_events, overflow_bucket, compact_packet, compressed_packet = _package_for_cap(
                eff_cap, True
            )
            compact_tokens_est = max(1, len(compact_packet) // 4)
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
        "filter_mode": filter_mode,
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
        "adaptive_lag1_rmse": round(adaptive_lag1_rmse, 4),
        "rmse_improvement_pct": rmse_improvement_pct,
        "lag1_rmse_improvement_pct": lag1_rmse_improvement_pct,
        "peak_q_scale": peak_q_scale,
        "final_q_scale": final_q_scale,
        "peak_r_scale": peak_r_scale,
        "final_r_scale": final_r_scale,
        "label_counts": label_counts,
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
        uni = run_adaptive_benchmark(
            uni_series,
            base_q=base_q,
            r=r,
            nis_threshold=DEFAULT_NIS_THRESHOLD,
            filter_mode="two_tick",
        )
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
    filter_mode: FilterMode = "two_tick",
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
        filter_mode=filter_mode,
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
            "adaptive_lag1": row["adaptive_lag1"],
            "nis": row["nis"],
            "q_scale": row["q_scale"],
            "label": row["label"],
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
            **({"label": ev["label"]} if "label" in ev else {}),
        }
        for ev in surprise_events
    ]

    summary = bench["stream_summary"]
    tc = bench["token_compression"]
    payload: dict[str, Any] = {
        "meta": {
            "source_url": source_url,
            "filter_mode": filter_mode,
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
            "adaptive_lag1_rmse": summary["adaptive_lag1_rmse"],
            "rmse_improvement_pct": summary["rmse_improvement_pct"],
            "lag1_rmse_improvement_pct": summary["lag1_rmse_improvement_pct"],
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
    """Stateful O(1) tick-by-tick Adaptive KF supporting both `classifier` and `two_tick` modes."""

    def __init__(
        self,
        *,
        base_q: float = 0.05,
        r: float = 1.0,
        nis_threshold: float = DEFAULT_NIS_THRESHOLD,
        filter_mode: FilterMode = "classifier",
        classifier_thr: float = DEFAULT_CLASSIFIER_THR,
        x: float | None = None,
        p: float | None = None,
        q_scale: float = 1.0,
        r_scale: float = 1.0,
        t_index: int = 0,
        start_estimate: float | None = None,
        nis_window: list[float] | None = None,
        consecutive_high_nis: int = 0,
        active_window: dict[str, Any] | None = None,
        classifier_state: dict[str, Any] | None = None,
    ) -> None:
        if filter_mode not in ("classifier", "two_tick"):
            raise ValueError(f"Unsupported filter_mode '{filter_mode}'. Choose 'classifier' or 'two_tick'.")
        if not (math.isfinite(base_q) and base_q > 0 and math.isfinite(r) and r > 0):
            raise ValueError("base_q and r must be finite numbers > 0.")
        if not (math.isfinite(nis_threshold) and nis_threshold > 0):
            raise ValueError("nis_threshold must be a finite number > 0.")

        self.filter_mode: FilterMode = filter_mode
        self.base_q: float = float(base_q)
        self.r: float = float(r)
        self.nis_threshold: float = float(nis_threshold)
        self.classifier_thr: float = float(classifier_thr)
        self.t_index: int = int(t_index)
        self.start_estimate: float | None = float(start_estimate) if start_estimate is not None else None
        self.active_window: dict[str, Any] | None = dict(active_window) if active_window else None

        if self.filter_mode == "classifier":
            if classifier_state is not None:
                self._clf = ClassifierKF.from_dict(classifier_state)
            else:
                self._clf = ClassifierKF(base_q=self.base_q, r=self.r, thr=self.classifier_thr)
                if x is not None:
                    self._clf.x = float(x)
                if p is not None:
                    self._clf.p = float(p)
                self._clf.q_scale = max(1.0, float(q_scale))
                self._clf.r_scale = max(1.0, float(r_scale))
            self.x: float | None = self._clf.x
            self.p: float = self._clf.p
            self.q_scale: float = self._clf.q_scale
            self.r_scale: float = self._clf.r_scale
            self.nis_window: list[float] = []
            self.consecutive_high_nis: int = 0
        else:
            self._clf = None
            self.x = float(x) if x is not None else None
            self.p = float(p) if p is not None else float(r)
            self.q_scale = max(1.0, float(q_scale))
            self.r_scale = 1.0
            self.nis_window = [float(v) for v in (nis_window or [])][-NIS_WINDOW_SIZE:]
            self.consecutive_high_nis = int(consecutive_high_nis)

    def to_dict(self) -> dict[str, Any]:
        """Serialize full filter & debounce state to a JSON-safe dict."""
        return {
            "filter_mode": self.filter_mode,
            "x": self._clf.x if self._clf is not None else self.x,
            "p": self._clf.p if self._clf is not None else self.p,
            "base_q": self.base_q,
            "r": self.r,
            "nis_threshold": self.nis_threshold,
            "classifier_thr": self.classifier_thr,
            "q_scale": self._clf.q_scale if self._clf is not None else self.q_scale,
            "r_scale": self._clf.r_scale if self._clf is not None else self.r_scale,
            "t_index": self.t_index,
            "start_estimate": self.start_estimate,
            "nis_window": list(self.nis_window),
            "consecutive_high_nis": self.consecutive_high_nis,
            "active_window": dict(self.active_window) if self.active_window else None,
            "classifier_state": self._clf.to_dict() if self._clf is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StreamingAdaptiveKF":
        """Restore a StreamingAdaptiveKF from a serialized state dict."""
        return cls(
            base_q=float(data.get("base_q", 0.05)),
            r=float(data.get("r", 1.0)),
            nis_threshold=float(data.get("nis_threshold", DEFAULT_NIS_THRESHOLD)),
            filter_mode=data.get("filter_mode", "two_tick" if data.get("classifier_state") is None else "classifier"),
            classifier_thr=float(data.get("classifier_thr", DEFAULT_CLASSIFIER_THR)),
            x=data.get("x"),
            p=data.get("p"),
            q_scale=float(data.get("q_scale", 1.0)),
            r_scale=float(data.get("r_scale", 1.0)),
            t_index=int(data.get("t_index", 0)),
            start_estimate=data.get("start_estimate"),
            nis_window=list(data.get("nis_window") or []),
            consecutive_high_nis=int(data.get("consecutive_high_nis", 0)),
            active_window=data.get("active_window"),
            classifier_state=data.get("classifier_state"),
        )

    def _update_window(
        self,
        *,
        t_r: float,
        raw_r: float,
        pred_r: float,
        nis_r: float,
        qs_r: float,
        gate_open: bool,
        label: str,
    ) -> dict[str, Any] | None:
        closed_window: dict[str, Any] | None = None
        if gate_open:
            if self.active_window is None:
                win: dict[str, Any] = {
                    "t_start": t_r,
                    "t_end": t_r,
                    "t_peak": t_r,
                    "raw_peak": raw_r,
                    "expected_at_peak": pred_r,
                    "peak_nis": nis_r,
                    "peak_q_scale": qs_r,
                    "duration_points": 1,
                }
                if self.filter_mode == "classifier":
                    win["_labels"] = [label]
                    win["label"] = _pick_window_semantic_label([label])
                self.active_window = win
            else:
                self.active_window["t_end"] = t_r
                self.active_window["duration_points"] = int(self.active_window["duration_points"]) + 1
                self.active_window["peak_q_scale"] = max(float(self.active_window["peak_q_scale"]), qs_r)
                if nis_r > float(self.active_window["peak_nis"]):
                    self.active_window["t_peak"] = t_r
                    self.active_window["raw_peak"] = raw_r
                    self.active_window["expected_at_peak"] = pred_r
                    self.active_window["peak_nis"] = nis_r
                if self.filter_mode == "classifier":
                    lbls = list(self.active_window.get("_labels") or [])
                    lbls.append(label)
                    self.active_window["_labels"] = lbls
                    self.active_window["label"] = _pick_window_semantic_label(lbls)
        elif self.active_window is not None:
            closed_window = {k: v for k, v in self.active_window.items() if k != "_labels"}
            self.active_window = None
        return closed_window

    def step(self, raw_value: float, t: float | None = None) -> dict[str, Any]:
        """Process one incoming sample in O(1) time with exact batch parity for both modes."""
        val = float(raw_value)
        if not math.isfinite(val):
            raise ValueError("raw_value must be a finite number.")

        t_val = float(self.t_index) if t is None else float(t)
        t_r = round(t_val, 3)
        raw_r = round(val, 3)

        if self.filter_mode == "classifier":
            assert self._clf is not None
            est, label, revised_prev = self._clf.step(val)
            self.x = self._clf.x
            self.p = self._clf.p
            self.q_scale = self._clf.q_scale
            self.r_scale = self._clf.r_scale
            if self.start_estimate is None:
                self.start_estimate = est
            nis = self._clf.last_nis
            x_pred = self._clf.last_pred
            gate_open = (self.t_index > 0) and (nis > self.nis_threshold or label in _SURPRISE_LABELS)
            closed_window = self._update_window(
                t_r=t_r,
                raw_r=raw_r,
                pred_r=round(x_pred, 3),
                nis_r=round(nis, 3),
                qs_r=round(self.q_scale, 2),
                gate_open=gate_open,
                label=label,
            )
            self.t_index += 1
            net_drift = round(est - self.start_estimate, 4)
            return {
                "t": t_r,
                "raw": raw_r,
                "estimate": round(est, 3),
                "estimate_exact": est,
                "label": label,
                "revised_prev": round(revised_prev, 3) if revised_prev is not None else None,
                "revised_prev_exact": revised_prev,
                "nis": round(nis, 3),
                "q_scale": round(self.q_scale, 2),
                "r_scale": round(self.r_scale, 2),
                "gate_open": gate_open,
                "closed_window": closed_window,
                "net_drift": net_drift,
            }

        # filter_mode == "two_tick"
        if self.x is None:
            self.x = val
            self.p = self.r
            self.start_estimate = val
            self.q_scale = 1.0
            self.consecutive_high_nis = 0
            self.t_index += 1
            return {
                "t": t_r,
                "raw": raw_r,
                "estimate": round(self.x, 3),
                "estimate_exact": self.x,
                "label": "init",
                "revised_prev": None,
                "revised_prev_exact": None,
                "nis": 0.0,
                "q_scale": 1.0,
                "r_scale": 1.0,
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

        label = "surprise" if gate_open else "calm"
        closed_window = self._update_window(
            t_r=t_r,
            raw_r=raw_r,
            pred_r=round(x_pred, 3),
            nis_r=round(nis, 3),
            qs_r=round(self.q_scale, 2),
            gate_open=gate_open,
            label=label,
        )
        self.t_index += 1
        start_est = self.start_estimate if self.start_estimate is not None else self.x
        net_drift = round(self.x - start_est, 4)

        return {
            "t": t_r,
            "raw": raw_r,
            "estimate": round(self.x, 3),
            "estimate_exact": self.x,
            "label": label,
            "revised_prev": None,
            "revised_prev_exact": None,
            "nis": round(nis, 3),
            "q_scale": round(self.q_scale, 2),
            "r_scale": 1.0,
            "gate_open": gate_open,
            "closed_window": closed_window,
            "net_drift": net_drift,
        }
