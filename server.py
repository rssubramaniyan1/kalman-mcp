"""FastAPI backend, 4-state Kalman filter engine, and MCP tool layer."""

from __future__ import annotations

import math
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field

from agent import run_coach_turn

BASE_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# In-memory replay & run stores (short IDs: s_01, r_01, r_02, ...)
# ---------------------------------------------------------------------------

sessions: dict[str, dict[str, Any]] = {}
runs: dict[str, dict[str, Any]] = {}
_session_counter = 0
_run_counter = 0


def _next_session_id() -> str:
    global _session_counter
    _session_counter += 1
    return f"s_{_session_counter:02d}"


def _next_run_id() -> str:
    global _run_counter
    _run_counter += 1
    return f"r_{_run_counter:02d}"


def reset_store() -> None:
    """Clear in-memory sessions and runs (useful for deterministic testing)."""
    global _session_counter, _run_counter
    sessions.clear()
    runs.clear()
    _session_counter = 0
    _run_counter = 0


# ---------------------------------------------------------------------------
# Trajectory geometry & 4-state [x, y, vx, vy] Constant-Velocity Kalman Filter
# ---------------------------------------------------------------------------

def _build_timestamps(n_frames: int, dt: float, dts: list[float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return per-step dt array (length n_frames, step_dts[0]=0) and cumulative timestamps."""
    if dts is not None and len(dts) == n_frames:
        step_dts = np.array([max(1e-4, float(v)) for v in dts], dtype=np.float64)
        step_dts[0] = 0.0
    else:
        step_dts = np.full(n_frames, float(dt), dtype=np.float64)
        step_dts[0] = 0.0
    timestamps = np.cumsum(step_dts)
    return step_dts, timestamps


def _analyze_true_path_geometry(
    true_path: np.ndarray,
    timestamps: np.ndarray,
    nominal_dt: float,
) -> dict[str, Any]:
    """Detect turn angles and discrete sharp juke apexes strictly from true_path."""
    n = len(true_path)
    turn_angles = np.zeros(n, dtype=np.float64)
    min_leg_dists = np.zeros(n, dtype=np.float64)

    # Short ~80ms heading window works for both 60Hz human mouse jukes and 1-frame synthetic reversals.
    w = max(2, min(int(round(0.08 / max(nominal_dt, 1e-3))), max(2, (n - 1) // 4)))

    for k in range(w, n - w):
        v_in = true_path[k] - true_path[k - w]
        v_out = true_path[k + w] - true_path[k]
        d_in = float(np.linalg.norm(v_in))
        d_out = float(np.linalg.norm(v_out))
        dt_in = max(float(timestamps[k] - timestamps[k - w]), 1e-4)
        dt_out = max(float(timestamps[k + w] - timestamps[k]), 1e-4)
        speed_in = d_in / dt_in
        speed_out = d_out / dt_out

        # Ignore stationary hand tremor (require meaningful displacement & speed over ~80ms).
        if min(d_in, d_out) < 8.0 or min(speed_in, speed_out) < 80.0:
            continue

        cos_theta = float(np.clip(np.dot(v_in, v_out) / (d_in * d_out), -1.0, 1.0))
        turn_angles[k] = float(np.degrees(np.arccos(cos_theta)))
        min_leg_dists[k] = min(d_in, d_out)

    # Extract sharp juke apexes (turn_angle >= 60 deg) with non-maximum suppression.
    juke_threshold_deg = 60.0
    raw_peaks: list[int] = []
    k = 0
    while k < n:
        if turn_angles[k] >= juke_threshold_deg:
            seg_start = k
            while k < n and turn_angles[k] >= juke_threshold_deg:
                k += 1
            seg_end = k
            # On exact plateaus (e.g. instant 180-deg turn), tie-break by largest clean incoming/outgoing leg.
            best_idx = max(
                range(seg_start, seg_end),
                key=lambda idx: (round(float(turn_angles[idx]), 2), float(min_leg_dists[idx])),
            )
            raw_peaks.append(best_idx)
        else:
            k += 1

    # Merge peaks closer than 0.35s, keeping the sharper turn.
    juke_indices: list[int] = []
    for idx in raw_peaks:
        if juke_indices and (timestamps[idx] - timestamps[juke_indices[-1]]) < 0.35:
            prev = juke_indices[-1]
            if (round(float(turn_angles[idx]), 2), float(min_leg_dists[idx])) > (
                round(float(turn_angles[prev]), 2),
                float(min_leg_dists[prev]),
            ):
                juke_indices[-1] = idx
        else:
            juke_indices.append(idx)

    return {
        "window_frames": w,
        "turn_angles": turn_angles,
        "juke_indices": juke_indices,
    }


def _save_session_record(
    *,
    dt: float,
    true_path: list[list[float]],
    measurements: list[list[float]],
    current_q: float,
    current_r: float,
    dts: list[float] | None = None,
) -> dict[str, Any]:
    """Validate, precompute true-path geometry, and store a new replay session."""
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be a positive finite number.")
    if not math.isfinite(current_q) or current_q <= 0 or not math.isfinite(current_r) or current_r <= 0:
        raise ValueError("current_q and current_r must be > 0.")
    if len(true_path) < 10 or len(true_path) != len(measurements):
        raise ValueError("true_path and measurements must have equal length with at least 10 frames.")

    tp = np.asarray(true_path, dtype=np.float64)
    ms = np.asarray(measurements, dtype=np.float64)
    if tp.ndim != 2 or tp.shape[1] != 2 or ms.ndim != 2 or ms.shape[1] != 2:
        raise ValueError("true_path and measurements must be lists of [x, y] pairs.")

    step_dts, timestamps = _build_timestamps(len(tp), dt, dts)
    nominal_dt = float(np.median(step_dts[1:])) if len(step_dts) > 1 else float(dt)
    geom = _analyze_true_path_geometry(tp, timestamps, nominal_dt)

    # Spike-immune settle threshold derived solely from session measurements so all runs compare fairly.
    raw_meas_err = np.linalg.norm(ms - tp, axis=1)
    settle_thresh_px = max(12.0, float(np.median(raw_meas_err)))

    session_id = _next_session_id()
    record = {
        "session_id": session_id,
        "dt": float(nominal_dt),
        "step_dts": step_dts,
        "timestamps": timestamps,
        "true_path": tp,
        "measurements": ms,
        "current_q": float(current_q),
        "current_r": float(current_r),
        "geometry": geom,
        "settle_thresh_px": settle_thresh_px,
    }
    sessions[session_id] = record
    return record


def _run_kalman_filter(session: dict[str, Any], q: float, r: float) -> dict[str, Any]:
    """Run 4-state [x, y, vx, vy] constant-velocity Kalman filter with dynamic dt and compute metrics."""
    tp: np.ndarray = session["true_path"]
    ms: np.ndarray = session["measurements"]
    step_dts: np.ndarray = session["step_dts"]
    timestamps: np.ndarray = session["timestamps"]
    nominal_dt: float = session["dt"]
    geom: dict[str, Any] = session["geometry"]
    settle_thresh_px: float = session["settle_thresh_px"]

    n = len(tp)
    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    R = np.array([[r, 0.0], [0.0, r]], dtype=np.float64)
    I4 = np.eye(4, dtype=np.float64)

    x = np.array([ms[0, 0], ms[0, 1], 0.0, 0.0], dtype=np.float64)
    P = np.diag([r, r, 500.0**2, 500.0**2]).astype(np.float64)

    estimates = np.zeros((n, 4), dtype=np.float64)
    innovation_sigma = np.zeros(n, dtype=np.float64)
    estimates[0] = x

    for k in range(1, n):
        dt_k = float(step_dts[k])
        F = np.array(
            [
                [1.0, 0.0, dt_k, 0.0],
                [0.0, 1.0, 0.0, dt_k],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        # Continuous White-Noise Acceleration process noise (exact for variable dt)
        dt2 = dt_k * dt_k
        dt3 = dt2 * dt_k
        Q = q * np.array(
            [
                [dt3 / 3.0, 0.0, dt2 / 2.0, 0.0],
                [0.0, dt3 / 3.0, 0.0, dt2 / 2.0],
                [dt2 / 2.0, 0.0, dt_k, 0.0],
                [0.0, dt2 / 2.0, 0.0, dt_k],
            ],
            dtype=np.float64,
        )

        # Predict
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q

        # Innovation & Mahalanobis sigma: sqrt(d^T S^-1 d)
        d = ms[k] - (H @ x_pred)
        S = H @ P_pred @ H.T + R
        S_inv = np.linalg.inv(S)
        mahal_sq = float(d @ S_inv @ d)
        innovation_sigma[k] = math.sqrt(max(0.0, mahal_sq))

        # Joseph-form covariance update for numerical stability
        K = P_pred @ H.T @ S_inv
        x = x_pred + K @ d
        IKH = I4 - K @ H
        P = IKH @ P_pred @ IKH.T + K @ R @ K.T

        estimates[k] = x

    pos_err = np.linalg.norm(estimates[:, :2] - tp, axis=1)
    pos_rmse_px = float(np.sqrt(np.mean(pos_err**2)))

    # 0.5-second forward prediction RMSE against actual true_path ~0.5s ahead
    pred_sq_errors: list[float] = []
    for k in range(n):
        target_t = timestamps[k] + 0.5
        if target_t > timestamps[-1]:
            break
        j = int(np.searchsorted(timestamps, target_t))
        if j >= n:
            break
        horizon = float(timestamps[j] - timestamps[k])
        p_pred = estimates[k, :2] + horizon * estimates[k, 2:4]
        diff = p_pred - tp[j]
        pred_sq_errors.append(float(diff[0] ** 2 + diff[1] ** 2))
    pred_05s_rmse_px = float(math.sqrt(np.mean(pred_sq_errors))) if pred_sq_errors else pos_rmse_px

    # Evaluate juke events, post-juke RMSE, and straight-line RMSE
    juke_indices: list[int] = geom["juke_indices"]
    turn_angles: np.ndarray = geom["turn_angles"]
    w: int = geom["window_frames"]

    post_juke_mask = np.zeros(n, dtype=bool)
    juke_exclusion_mask = np.zeros(n, dtype=bool)
    juke_events: list[dict[str, float]] = []

    for idx_pos, k0 in enumerate(juke_indices):
        next_juke_k = juke_indices[idx_pos + 1] if idx_pos + 1 < len(juke_indices) else n
        t0 = float(timestamps[k0])

        # Post-juke RMSE window: 0.5s after turn apex (capped before next juke)
        post_end = min(next_juke_k, int(np.searchsorted(timestamps, t0 + 0.5, side="right")))
        post_juke_mask[k0:post_end] = True

        # Exclusion mask for straight-line frames & juke-lag spike filtering
        excl_start = max(0, k0 - w)
        excl_end = min(next_juke_k, int(np.searchsorted(timestamps, t0 + 0.65, side="right")))
        juke_exclusion_mask[excl_start:excl_end] = True

        # Peak overshoot in the 0.6s after the turn
        peak_end = min(next_juke_k, int(np.searchsorted(timestamps, t0 + 0.6, side="right")))
        if peak_end <= k0:
            peak_end = min(n, k0 + 1)
        k_peak = k0 + int(np.argmax(pos_err[k0:peak_end]))
        overshoot_px = float(pos_err[k_peak])

        # Recovery time: first frame >= k_peak where error stays <= settle_thresh_px for 3 frames
        if overshoot_px <= settle_thresh_px:
            recovery_ms = 0.0
        else:
            rec_limit = min(next_juke_k, int(np.searchsorted(timestamps, t0 + 1.5, side="right")))
            rec_frame = rec_limit - 1
            consec = 0
            for k in range(k_peak, rec_limit):
                if pos_err[k] <= settle_thresh_px:
                    consec += 1
                    if consec >= 3:
                        rec_frame = k - 2
                        break
                else:
                    consec = 0
            recovery_ms = max(0.0, float((timestamps[rec_frame] - t0) * 1000.0))

        juke_events.append(
            {
                "time_s": round(t0, 3),
                "turn_angle_deg": round(float(turn_angles[k0]), 1),
                "overshoot_px": round(overshoot_px, 2),
                "recovery_ms": round(recovery_ms, 1),
            }
        )

    post_juke_rmse_px = (
        float(np.sqrt(np.mean(pos_err[post_juke_mask] ** 2))) if np.any(post_juke_mask) else 0.0
    )

    warmup = min(3, n - 1)
    straight_mask = (~juke_exclusion_mask) & (turn_angles < 15.0)
    straight_mask[:warmup] = False
    if np.any(straight_mask):
        straight_rmse_px = float(np.sqrt(np.mean(pos_err[straight_mask] ** 2)))
    elif np.any(~post_juke_mask):
        straight_rmse_px = float(np.sqrt(np.mean(pos_err[~post_juke_mask] ** 2)))
    else:
        straight_rmse_px = pos_rmse_px

    # Flag isolated noisy measurement spikes separately from real player jukes
    spike_candidates: list[int] = []
    for k in range(2, n):
        sig = float(innovation_sigma[k])
        if sig < 4.0:
            continue
        # Compare against nearby non-adjacent frames to confirm an isolated spike, not gradual drift
        left_nb = innovation_sigma[max(1, k - 6) : max(1, k - 1)]
        right_nb = innovation_sigma[min(n, k + 2) : min(n, k + 7)]
        neighbors = np.concatenate([left_nb, right_nb])
        local_med = float(np.median(neighbors)) if len(neighbors) else 1.0

        if not juke_exclusion_mask[k]:
            if sig >= local_med + 2.0:
                spike_candidates.append(k)
        else:
            # Inside a juke window, only flag if it is a dramatic isolated spike above local turn lag
            if sig >= max(5.5, local_med + 3.0):
                spike_candidates.append(k)

    # Merge adjacent spike frames within 0.10s, keeping the peak sigma frame
    merged_spikes: list[int] = []
    for k in spike_candidates:
        if merged_spikes and (timestamps[k] - timestamps[merged_spikes[-1]]) <= 0.10:
            if innovation_sigma[k] > innovation_sigma[merged_spikes[-1]]:
                merged_spikes[-1] = k
        else:
            merged_spikes.append(k)

    measurement_spikes = [
        {
            "time_s": round(float(timestamps[k]), 3),
            "innovation_sigma": round(float(innovation_sigma[k]), 2),
        }
        for k in merged_spikes
    ]

    avg_recovery_ms = (
        float(np.mean([ev["recovery_ms"] for ev in juke_events])) if juke_events else 0.0
    )

    run_id = _next_run_id()
    run_record = {
        "run_id": run_id,
        "session_id": session["session_id"],
        "q": float(q),
        "r": float(r),
        "pos_rmse_px": round(pos_rmse_px, 2),
        "pred_05s_rmse_px": round(pred_05s_rmse_px, 2),
        "straight_rmse_px": round(straight_rmse_px, 2),
        "post_juke_rmse_px": round(post_juke_rmse_px, 2),
        "avg_recovery_ms": round(avg_recovery_ms, 1),
        "juke_events": juke_events,
        "measurement_spikes": measurement_spikes,
        "estimates": estimates,
        "innovation_sigma": innovation_sigma,
    }
    runs[run_id] = run_record
    return run_record


def _validate_qr(q: float, r: float) -> tuple[float, float]:
    try:
        qf = float(q)
        rf = float(r)
    except (TypeError, ValueError) as exc:
        raise ToolError("Process noise q and measurement noise r must be numeric and > 0.") from exc
    if not (math.isfinite(qf) and math.isfinite(rf)) or qf <= 0 or rf <= 0:
        raise ToolError("Process noise q and measurement noise r must be > 0.")
    return qf, rf


# ---------------------------------------------------------------------------
# MCP Server & 3 Custom Tools
# ---------------------------------------------------------------------------

mcp_server = MCPServer(
    "kalman-replay-coach",
    instructions=(
        "Kalman Physics Sandbox MCP server. After a user saves a replay in the browser UI "
        "(e.g. session_id='s_01'), call run_kalman_replay(session_id, q, r) -> inspect_jukes(run_id) "
        "-> compare_qr_settings(run_id, q, r) to analyze jukes vs. measurement spikes and tune Q/R."
    ),
)


@mcp_server.tool()
def run_kalman_replay(session_id: str, q: float, r: float) -> dict[str, Any]:
    """Run the 4-state constant-velocity Kalman filter on a saved replay session.

    Stores the evaluated run under a new `run_id` and returns summary RMSE metrics
    (full position RMSE, 0.5-second forward prediction RMSE, and straight-line RMSE).
    """
    if session_id not in sessions:
        raise ToolError(f"Unknown session_id '{session_id}'. Play and save a run first.")
    qf, rf = _validate_qr(q, r)

    run = _run_kalman_filter(sessions[session_id], qf, rf)
    return {
        "run_id": run["run_id"],
        "session_id": run["session_id"],
        "q": run["q"],
        "r": run["r"],
        "pos_rmse_px": run["pos_rmse_px"],
        "pred_05s_rmse_px": run["pred_05s_rmse_px"],
        "straight_rmse_px": run["straight_rmse_px"],
    }


@mcp_server.tool()
def inspect_jukes(run_id: str) -> dict[str, Any]:
    """Inspect sharp player jukes and noisy measurement spikes for an evaluated run.

    Detects real sharp turns from `true_path` (`juke_events` with time_s, turn_angle_deg,
    overshoot_px, recovery_ms) and flags isolated high-innovation `measurement_spikes`
    (`time_s`, `innovation_sigma`) separately so real turns are not confused with sensor noise.
    """
    if run_id not in runs:
        raise ToolError(f"Unknown run_id '{run_id}'. Call run_kalman_replay first to generate a run_id.")

    run = runs[run_id]
    return {
        "run_id": run["run_id"],
        "session_id": run["session_id"],
        "juke_events": run["juke_events"],
        "measurement_spikes": run["measurement_spikes"],
    }


@mcp_server.tool()
def compare_qr_settings(run_id: str, q: float, r: float) -> dict[str, Any]:
    """Evaluate a candidate (q, r) on the exact same replay as `run_id` and report metric deltas.

    Stores the candidate evaluation as `new_run_id`. All delta fields are computed as
    `new - baseline` (negative deltas mean improvement/reduction in RMSE or recovery time;
    positive deltas mean increase/regression).
    """
    if run_id not in runs:
        raise ToolError(f"Unknown run_id '{run_id}'. Call run_kalman_replay first to generate a run_id.")
    qf, rf = _validate_qr(q, r)

    baseline = runs[run_id]
    session = sessions[baseline["session_id"]]
    candidate = _run_kalman_filter(session, qf, rf)

    return {
        "baseline_run_id": baseline["run_id"],
        "new_run_id": candidate["run_id"],
        "q": candidate["q"],
        "r": candidate["r"],
        "full_rmse_delta_px": round(candidate["pos_rmse_px"] - baseline["pos_rmse_px"], 2),
        "pred_05s_rmse_delta_px": round(candidate["pred_05s_rmse_px"] - baseline["pred_05s_rmse_px"], 2),
        "straight_rmse_delta_px": round(candidate["straight_rmse_px"] - baseline["straight_rmse_px"], 2),
        "post_juke_rmse_delta_px": round(candidate["post_juke_rmse_px"] - baseline["post_juke_rmse_px"], 2),
        "avg_recovery_delta_ms": round(candidate["avg_recovery_ms"] - baseline["avg_recovery_ms"], 1),
    }


# ---------------------------------------------------------------------------
# FastAPI App & REST Endpoints
# ---------------------------------------------------------------------------

def _build_mcp_transport_security() -> TransportSecuritySettings:
    """Allow local hosts by default plus any comma-separated tunnel hosts in MCP_ALLOWED_HOSTS."""
    allowed_hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*", "testserver"]
    allowed_origins = ["http://127.0.0.1:*", "http://localhost:*"]
    extra = os.getenv("MCP_ALLOWED_HOSTS", "").strip()
    for raw in extra.split(","):
        host = raw.strip()
        if host:
            allowed_hosts.append(host)
            allowed_origins.append(f"https://{host}")
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
    )


def _create_mcp_http_app() -> Any:
    return mcp_server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        transport_security=_build_mcp_transport_security(),
    )


_active_mcp_http_app: Any = _create_mcp_http_app()


async def _mcp_asgi_delegate(scope: Any, receive: Any, send: Any) -> None:
    await _active_mcp_http_app(scope, receive, send)


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global _active_mcp_http_app
    # Build a fresh Streamable HTTP app + session manager per lifespan (supports restarts & repeated TestClient runs)
    _active_mcp_http_app = _create_mcp_http_app()
    async with mcp_server.session_manager.run():
        yield


app = FastAPI(
    title="Kalman Physics Sandbox + Agentic Replay Coach",
    lifespan=_lifespan,
)


class SessionCreateRequest(BaseModel):
    dt: float = Field(default=0.016, gt=0)
    true_path: list[list[float]]
    measurements: list[list[float]]
    current_q: float = Field(..., gt=0)
    current_r: float = Field(..., gt=0)
    dts: list[float] | None = None


class CoachRequest(BaseModel):
    session_id: str
    message: str
    history: list[dict[str, Any]] = Field(default_factory=list)
    tone: str = Field(default="Sarcastic Friend")


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(BASE_DIR / "index.html")


@app.post("/api/sessions")
async def create_session(payload: SessionCreateRequest) -> dict[str, Any]:
    try:
        record = _save_session_record(
            dt=payload.dt,
            true_path=payload.true_path,
            measurements=payload.measurements,
            current_q=payload.current_q,
            current_r=payload.current_r,
            dts=payload.dts,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "session_id": record["session_id"],
        "frames": len(record["true_path"]),
        "duration_s": round(float(record["timestamps"][-1]), 2),
        "dt": round(record["dt"], 4),
        "current_q": record["current_q"],
        "current_r": record["current_r"],
        "detected_jukes": len(record["geometry"]["juke_indices"]),
    }


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str) -> dict[str, Any]:
    if run_id not in runs:
        raise HTTPException(status_code=404, detail=f"Unknown run_id '{run_id}'.")
    run = runs[run_id]
    return {
        "run_id": run["run_id"],
        "session_id": run["session_id"],
        "q": run["q"],
        "r": run["r"],
        "pos_rmse_px": run["pos_rmse_px"],
        "pred_05s_rmse_px": run["pred_05s_rmse_px"],
        "straight_rmse_px": run["straight_rmse_px"],
        "post_juke_rmse_px": run["post_juke_rmse_px"],
        "avg_recovery_ms": run["avg_recovery_ms"],
        "juke_events": run["juke_events"],
        "measurement_spikes": run["measurement_spikes"],
        "estimates": [[round(float(r[0]), 2), round(float(r[1]), 2)] for r in run["estimates"]],
    }


@app.get("/api/tools")
async def list_mcp_tools() -> list[dict[str, Any]]:
    tools = await mcp_server.list_tools()
    return [
        {
            "name": t.name,
            "description": t.description,
            "input_schema": getattr(t, "input_schema", None) or getattr(t, "inputSchema", None),
        }
        for t in tools
    ]


@app.post("/api/coach")
async def coach_replay(req: CoachRequest) -> dict[str, Any]:
    if req.session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown session_id '{req.session_id}'. Play and save a run first.",
        )
    try:
        result = await run_coach_turn(
            mcp_server=mcp_server,
            session_id=req.session_id,
            session=sessions[req.session_id],
            message=req.message,
            history=req.history,
            tone=req.tone,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return result


# Mount live Streamable HTTP MCP endpoint at /mcp (shares in-memory sessions & runs with the UI)
app.mount("/", _mcp_asgi_delegate)
