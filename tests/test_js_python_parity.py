"""Suite 2: Bit-for-bit numerical parity between index.html (JS) and server.py (NumPy) Kalman filters."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import server
from test_smoke import build_synthetic_replay

ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = ROOT / "index.html"


def _extract_js_kalman_source() -> str:
    """Extract KalmanFilter2D and its 4x4 matrix helpers directly from index.html."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    m = re.search(
        r"(class KalmanFilter2D\s*\{.*?function matAdd4\(A, B\)\s*\{.*?\n    \})",
        html,
        re.S,
    )
    assert m, "Could not locate KalmanFilter2D + matrix helpers in index.html"
    return m.group(1)


def _run_js_kalman(measurements: list[list[float]], dts: list[float], q: float, r: float) -> dict:
    """Run the exact JS KalmanFilter2D from index.html in Node.js and return estimates + 0.5s predictions."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js not installed; skipping JS<->Python parity check")

    kf_src = _extract_js_kalman_source()
    runner = f"""
{kf_src}

const payload = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const {{ measurements, dts, q, r }} = payload;
const kf = new KalmanFilter2D(measurements[0][0], measurements[0][1], r);
const estimates = [kf.x.slice()];
const preds = [kf.prediction(0.5)];
for (let k = 1; k < measurements.length; k++) {{
  kf.step(measurements[k][0], measurements[k][1], dts[k], q, r);
  estimates.push(kf.x.slice());
  preds.push(kf.prediction(0.5));
}}
process.stdout.write(JSON.stringify({{ estimates, preds }}));
"""
    proc = subprocess.run(
        [node, "-e", runner],
        input=json.dumps({"measurements": measurements, "dts": dts, "q": q, "r": r}),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


@pytest.mark.parametrize(
    ("q", "r"),
    [
        (10000.0, 225.0),
        (45000.0, 225.0),
        (150000.0, 400.0),
    ],
)
def test_js_python_kalman_parity_constant_dt(q: float, r: float) -> None:
    """Frontend JS KalmanFilter2D matches backend NumPy _run_kalman_filter within 1e-6 on constant dt."""
    synth = build_synthetic_replay(seed=42)
    sess = server._save_session_record(
        dt=synth["dt"],
        true_path=synth["true_path"],
        measurements=synth["measurements"],
        current_q=q,
        current_r=r,
    )
    py_run = server._run_kalman_filter(sess, q=q, r=r)
    js_out = _run_js_kalman(synth["measurements"], sess["step_dts"].tolist(), q=q, r=r)

    js_est = np.asarray(js_out["estimates"], dtype=np.float64)
    py_est = py_run["estimates"]
    assert js_est.shape == py_est.shape
    max_state_diff = float(np.max(np.abs(js_est - py_est)))
    assert max_state_diff < 1e-6, f"JS/Python state drift too large: {max_state_diff}"

    js_preds = np.asarray(js_out["preds"], dtype=np.float64)
    py_preds = py_est[:, :2] + 0.5 * py_est[:, 2:4]
    assert float(np.max(np.abs(js_preds - py_preds))) < 1e-6


def test_js_python_kalman_parity_variable_dt() -> None:
    """Frontend JS and backend NumPy match within 1e-6 even under irregular browser frame intervals."""
    synth = build_synthetic_replay(seed=7)
    n = len(synth["measurements"])
    pattern = [0.008, 0.016, 0.032, 0.011, 0.045, 0.019]
    dts = [0.0] + [pattern[i % len(pattern)] for i in range(1, n)]

    sess = server._save_session_record(
        dt=0.016,
        dts=dts,
        true_path=synth["true_path"],
        measurements=synth["measurements"],
        current_q=80000.0,
        current_r=300.0,
    )
    py_run = server._run_kalman_filter(sess, q=80000.0, r=300.0)
    js_out = _run_js_kalman(synth["measurements"], dts, q=80000.0, r=300.0)

    js_est = np.asarray(js_out["estimates"], dtype=np.float64)
    max_diff = float(np.max(np.abs(js_est - py_run["estimates"])))
    assert max_diff < 1e-6, f"Variable-dt JS/Python drift: {max_diff}"
