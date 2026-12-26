"""Suite 1: Physics & Mathematical Invariant Tests for the 4-state Kalman Filter."""

from __future__ import annotations

import math

import numpy as np

import server
from test_smoke import build_synthetic_replay


def _save_from_arrays(
    tp: np.ndarray,
    ms: np.ndarray,
    *,
    dt: float = 0.016,
    dts: list[float] | None = None,
    q: float = 10000.0,
    r: float = 225.0,
) -> dict:
    return server._save_session_record(
        dt=dt,
        dts=dts,
        true_path=tp.tolist(),
        measurements=ms.tolist(),
        current_q=q,
        current_r=r,
    )


def test_noiseless_constant_velocity_converges_near_zero_error() -> None:
    """With zero noise on a constant-velocity line, steady-state position and 0.5s prediction errors vanish."""
    dt = 0.016
    n = 250
    t = np.arange(n) * dt
    tp = np.column_stack([100.0 + 280.0 * t, 200.0 - 110.0 * t])
    sess = _save_from_arrays(tp, tp.copy(), dt=dt, q=10000.0, r=1.0)
    run = server._run_kalman_filter(sess, q=10000.0, r=1.0)

    # After initial velocity lock-in (~10 frames), tracking error should be sub-pixel
    settled_err = np.linalg.norm(run["estimates"][15:, :2] - tp[15:], axis=1)
    assert float(np.max(settled_err)) < 1e-2

    # Stationary noiseless target should have literally zero error across every frame
    tp_static = np.tile(np.array([300.0, 240.0]), (120, 1))
    sess_static = _save_from_arrays(tp_static, tp_static.copy(), dt=dt, q=10000.0, r=100.0)
    run_static = server._run_kalman_filter(sess_static, q=10000.0, r=100.0)
    assert run_static["pos_rmse_px"] == 0.0
    assert run_static["pred_05s_rmse_px"] == 0.0


def test_variable_dt_stability_and_juke_timing() -> None:
    """Irregular browser frame intervals (tab jitter) stay numerically stable and detect turns accurately."""
    rng = np.random.default_rng(101)
    dt_pattern = [0.008, 0.016, 0.032, 0.012, 0.040, 0.016, 0.010, 0.024]
    dts = [0.0]
    t_cum = [0.0]
    while t_cum[-1] < 6.0:
        step = dt_pattern[len(dts) % len(dt_pattern)]
        dts.append(step)
        t_cum.append(t_cum[-1] + step)

    ts = np.array(t_cum)
    turn_t = 2.5
    x = np.where(ts <= turn_t, 100.0 + 300.0 * ts, 100.0 + 300.0 * turn_t - 300.0 * (ts - turn_t))
    y = np.full_like(ts, 250.0)
    tp = np.column_stack([x, y])
    ms = tp + rng.normal(0.0, 15.0, size=tp.shape)

    sess = _save_from_arrays(tp, ms, dt=0.016, dts=dts, q=15000.0, r=225.0)
    run = server._run_kalman_filter(sess, q=15000.0, r=225.0)

    assert np.all(np.isfinite(run["estimates"]))
    assert math.isfinite(run["pos_rmse_px"]) and run["pos_rmse_px"] < 25.0
    assert math.isfinite(run["pred_05s_rmse_px"])
    assert len(run["juke_events"]) == 1
    assert abs(run["juke_events"][0]["time_s"] - turn_t) < 0.12
    assert run["juke_events"][0]["turn_angle_deg"] >= 170.0


def test_q_tradeoff_monotonicity() -> None:
    """Increasing Q strictly increases straight-line jitter while cutting post-juke lag & recovery."""
    synth = build_synthetic_replay(seed=42)
    sess = server._save_session_record(
        dt=synth["dt"],
        true_path=synth["true_path"],
        measurements=synth["measurements"],
        current_q=10000.0,
        current_r=225.0,
    )

    q_values = [5000.0, 25000.0, 150000.0, 1000000.0]
    runs = [server._run_kalman_filter(sess, q=q, r=225.0) for q in q_values]

    # Straight-line RMSE must increase monotonically as Panic Mode Q rises
    straight_rmses = [r["straight_rmse_px"] for r in runs]
    assert straight_rmses == sorted(straight_rmses)
    assert straight_rmses[-1] > straight_rmses[0] + 4.0

    # Post-juke RMSE & recovery time must drop substantially from low Q to high Q
    assert runs[2]["post_juke_rmse_px"] < runs[0]["post_juke_rmse_px"] - 10.0
    assert runs[2]["avg_recovery_ms"] < runs[0]["avg_recovery_ms"] - 150.0


def test_r_monotonic_spike_rejection() -> None:
    """Increasing Blurry Eyes R strictly reduces single-frame pull from an isolated measurement spike."""
    dt = 0.016
    n = 240
    t = np.arange(n) * dt
    tp = np.column_stack([80.0 + 240.0 * t, np.full(n, 240.0)])
    ms = tp.copy()  # Clean except for one massive glitch so spike pull is isolated cleanly
    spike_idx = 150
    ms[spike_idx] += np.array([0.0, 220.0])

    sess = _save_from_arrays(tp, ms, dt=dt, q=50000.0, r=225.0)
    r_values = [25.0, 225.0, 900.0, 2500.0]
    spike_pulls = []
    for r_val in r_values:
        run = server._run_kalman_filter(sess, q=50000.0, r=r_val)
        pull = float(np.linalg.norm(run["estimates"][spike_idx, :2] - tp[spike_idx]))
        spike_pulls.append(pull)

    assert spike_pulls == sorted(spike_pulls, reverse=True)
    assert spike_pulls[0] > spike_pulls[-1] * 1.5


def test_zero_juke_straight_line_has_no_false_positives() -> None:
    """A pure noisy straight line produces 0 jukes, 0 post-juke RMSE, and 0 spikes."""
    rng = np.random.default_rng(7)
    dt = 0.016
    n = 300
    t = np.arange(n) * dt
    tp = np.column_stack([60.0 + 220.0 * t, 120.0 + 80.0 * t])
    ms = tp + rng.normal(0.0, 12.0, size=tp.shape)

    sess = _save_from_arrays(tp, ms, dt=dt, q=20000.0, r=144.0)
    run = server._run_kalman_filter(sess, q=20000.0, r=144.0)

    assert run["juke_events"] == []
    assert run["post_juke_rmse_px"] == 0.0
    assert run["avg_recovery_ms"] == 0.0
    assert run["measurement_spikes"] == []


def test_stationary_hand_tremor_does_not_trigger_fake_jukes() -> None:
    """Tiny 2px stationary mouse tremor must not be classified as sharp player jukes."""
    rng = np.random.default_rng(13)
    n = 200
    tp = np.array([300.0, 250.0]) + rng.normal(0.0, 1.5, size=(n, 2))
    ms = tp + rng.normal(0.0, 15.0, size=(n, 2))

    sess = _save_from_arrays(tp, ms, dt=0.016, q=15000.0, r=225.0)
    run = server._run_kalman_filter(sess, q=15000.0, r=225.0)

    assert run["juke_events"] == []


def test_multi_juke_zigzag_detects_all_three_turns_without_duplicates() -> None:
    """A 3-turn zigzag (90 deg -> 180 deg -> 120 deg) detects exactly 3 distinct juke events."""
    rng = np.random.default_rng(99)
    dt = 0.016
    seg = 90  # ~1.44s per leg
    speed = 280.0
    headings_deg = [0.0, 90.0, 270.0, 30.0]  # turn deltas: 90 deg, 180 deg, 120 deg

    pts = [[150.0, 150.0]]
    for deg in headings_deg:
        rad = math.radians(deg)
        vx, vy = speed * math.cos(rad), speed * math.sin(rad)
        for _ in range(seg):
            pts.append([pts[-1][0] + vx * dt, pts[-1][1] + vy * dt])

    tp = np.array(pts, dtype=np.float64)
    ms = tp + rng.normal(0.0, 12.0, size=tp.shape)

    sess = _save_from_arrays(tp, ms, dt=dt, q=20000.0, r=144.0)
    run = server._run_kalman_filter(sess, q=20000.0, r=144.0)

    events = run["juke_events"]
    assert len(events) == 3, f"Expected 3 jukes, got {events}"
    angles = [ev["turn_angle_deg"] for ev in events]
    assert 85.0 <= angles[0] <= 95.0
    assert angles[1] >= 175.0
    assert 115.0 <= angles[2] <= 125.0


def test_isolated_glitch_inside_juke_window_still_flagged() -> None:
    """A massive isolated measurement spike during a juke recovery window is still flagged separately."""
    synth = build_synthetic_replay(seed=42)
    ms = np.array(synth["measurements"], dtype=np.float64)
    # Inject an extra 320px outlier 0.2s after the 2.5s juke (inside the post-juke window)
    juke_glitch_idx = int(round(2.7 / synth["dt"]))
    ms[juke_glitch_idx] += np.array([0.0, 320.0])

    sess = server._save_session_record(
        dt=synth["dt"],
        true_path=synth["true_path"],
        measurements=ms.tolist(),
        current_q=10000.0,
        current_r=225.0,
    )
    run = server._run_kalman_filter(sess, q=10000.0, r=225.0)

    assert len(run["juke_events"]) == 1
    spike_times = [s["time_s"] for s in run["measurement_spikes"]]
    assert any(abs(t - 2.7) < 0.08 for t in spike_times), f"Expected spike near 2.7s in {spike_times}"
    assert any(abs(t - 4.5) < 0.08 for t in spike_times), f"Expected spike near 4.5s in {spike_times}"


def test_deterministic_repeatability() -> None:
    """Evaluating the same session and (q, r) twice produces bit-for-bit identical metrics."""
    synth = build_synthetic_replay(seed=42)
    sess = server._save_session_record(
        dt=synth["dt"],
        true_path=synth["true_path"],
        measurements=synth["measurements"],
        current_q=10000.0,
        current_r=225.0,
    )
    r1 = server._run_kalman_filter(sess, q=45000.0, r=225.0)
    r2 = server._run_kalman_filter(sess, q=45000.0, r=225.0)

    for key in ("pos_rmse_px", "pred_05s_rmse_px", "straight_rmse_px", "post_juke_rmse_px", "avg_recovery_ms"):
        assert r1[key] == r2[key]
    assert r1["juke_events"] == r2["juke_events"]
    assert r1["measurement_spikes"] == r2["measurement_spikes"]
    assert np.array_equal(r1["estimates"], r2["estimates"])
