"""Data loaders for Scenes 5 and 6 — every plotted value comes from committed repo files.

Zero hardcoded benchmark numbers:
  - Scene 5 trace: `adaptive_lab/remotion_trace.json`
  - NAB scores: `$NAB_DIR/results/final_results.json` + `adaptive_lab/benchmarks/bench_nab.py`
  - Lookup results & paired 95% CIs: `adaptive_lab/benchmarks/qa_results_*_estimate_ok.json`
  - Discovery F1 & paired 95% CIs vs WG baseline: `adaptive_lab/benchmarks/qa_discovery_*.json`
    + `bench_qa.py` Windowed Gaussian scoring on `$NAB_DIR`
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

VIDEO_DIR = Path(__file__).resolve().parent
ADAPTIVE_DIR = VIDEO_DIR.parent
REPO_ROOT = ADAPTIVE_DIR.parent
BENCH_DIR = ADAPTIVE_DIR / "benchmarks"
WORK_DIR = VIDEO_DIR / "work"
WORK_DIR.mkdir(parents=True, exist_ok=True)
ROOT_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _resolve_nab_dir() -> Path:
    env = os.environ.get("NAB_DIR")
    if env and Path(env).exists():
        return Path(env)
    default = Path("/mnt/internal_1tb/datasets/NAB")
    if default.exists():
        return default
    fallback = Path("/tmp/NAB")
    if fallback.exists():
        return fallback
    raise FileNotFoundError(
        "NAB directory not found. Set NAB_DIR to your local numenta/NAB checkout."
    )


def load_scene5_trace() -> dict[str, Any]:
    """Load the committed boss_fight_demo filter trace + real traffic demo token counts."""
    trace_path = ADAPTIVE_DIR / "remotion_trace.json"
    trace = json.loads(trace_path.read_text(encoding="utf-8"))

    # Attach real traffic demo token counts from committed adaptive_lab/profiles.json
    profiles_path = ADAPTIVE_DIR / "profiles.json"
    if profiles_path.exists():
        profs = json.loads(profiles_path.read_text(encoding="utf-8"))
        t4013 = profs.get("traffic_t4013") or {}
        tc = t4013.get("token_compression") or {}
        if "raw_tokens_est" in tc and "compact_tokens_est" in tc:
            trace["real_demo_tokens"] = {
                "profile_id": "traffic_t4013",
                "raw_tokens_est": int(tc["raw_tokens_est"]),
                "compact_tokens_est": int(tc["compact_tokens_est"]),
            }
    return trace


def load_nab_scores() -> list[dict[str, Any]]:
    """Return full-58 NAB Standard scores computed from NAB files + bench_nab.py.

    Caches the computed local-detector scores in gitignored `work/nab_scores_cache.json`
    keyed by `bench_nab.py` mtime so re-renders are instantaneous while never hardcoding.
    """
    bench_py = BENCH_DIR / "bench_nab.py"
    cache_path = WORK_DIR / "nab_scores_cache.json"
    mtime = bench_py.stat().st_mtime

    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("bench_nab_mtime") == mtime and cached.get("rows"):
            return cached["rows"]

    nab_dir = _resolve_nab_dir()
    py_exe = str(ROOT_PYTHON) if ROOT_PYTHON.exists() else sys.executable
    helper = f"""
import json, pathlib, sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from adaptive_lab.benchmarks import bench_nab

nab_dir = pathlib.Path({str(nab_dir)!r})
sweeper_cls = bench_nab._import_nab_sweeper(nab_dir)
streams, profiles, thresholds_map, final_results = bench_nab.load_nab_corpus(nab_dir)
train_streams, holdout_streams = bench_nab.split_train_holdout(streams)

kf_grid = [
    {{"q_ratio": q_r, "score_scale": sc}}
    for q_r in (0.01, 0.05, 0.2)
    for sc in (4.0, 10.0, 25.0)
]
cusum_grid = [
    {{"k_drift": kd, "decay": dec, "score_scale": sc}}
    for kd in (0.25, 0.5, 1.0)
    for dec in (0.90, 0.95)
    for sc in (5.0, 15.0)
]

rows = []
for label, kind, key in [
    ("HTM (Numenta)", "ref", "numenta"),
    ("Random Cut Forest", "ref", "randomCutForest"),
    ("Windowed Gaussian", "packet", "windowedGaussian"),
]:
    rows.append({{
        "label": label,
        "kind": kind,
        "standard": round(float(final_results[key]["standard"]), 2),
        "source": "NAB final_results.json",
    }})

for label, kind, fn, grid in [
    ("Classifier KF (causal)", "kalman", bench_nab.score_stream_classifier_causal, kf_grid),
    ("2-tick KF", "kalman", bench_nab.score_stream_two_tick_kf, kf_grid),
    ("CUSUM baseline", "other", bench_nab.score_stream_cusum, cusum_grid),
]:
    res = bench_nab.optimize_and_evaluate(
        sweeper_cls=sweeper_cls,
        profiles=profiles,
        train_streams=train_streams,
        holdout_streams=holdout_streams,
        all_streams=streams,
        scorer_fn=fn,
        param_grid=grid,
    )
    rows.append({{
        "label": label,
        "kind": kind,
        "standard": round(float(res["full58"]["standard"]), 2),
        "source": "bench_nab.py (full 58, train-frozen)",
    }})

rows.sort(key=lambda r: r["standard"], reverse=True)
print(json.dumps(rows))
"""
    proc = subprocess.run([py_exe, "-c", helper], capture_output=True, text=True, check=True)
    rows = json.loads(proc.stdout)
    cache_path.write_text(
        json.dumps({"bench_nab_mtime": mtime, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    return rows


def _paired_bootstrap_acc(
    recs_a: list[dict[str, Any]],
    recs_b: list[dict[str, Any]],
    *,
    n_resamples: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    map_a = {r["id"]: 1 if r.get("correct") else 0 for r in recs_a}
    map_b = {r["id"]: 1 if r.get("correct") else 0 for r in recs_b}
    ids = sorted(set(map_a) & set(map_b))
    diffs = [map_a[i] - map_b[i] for i in ids]
    n = len(ids)
    mean_pp = (sum(diffs) / n) * 100.0
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_resamples):
        total = 0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        boots.append((total / n) * 100.0)
    boots.sort()
    lo = boots[int(0.025 * n_resamples)]
    hi = boots[int(0.975 * n_resamples)]
    return {
        "n": n,
        "diff_pp": round(mean_pp, 2),
        "ci_low_pp": round(lo, 2),
        "ci_high_pp": round(hi, 2),
        "crosses_zero": bool(lo <= 0.0 <= hi),
    }


def load_lookup_results() -> dict[str, Any]:
    """Load DeepSeek and MiniMax lookup results + exact paired 95% CIs (n=239)."""
    files = {
        "deepseek": BENCH_DIR / "qa_results_deepseek-v4p1-flash_estimate_ok.json",
        "minimax": BENCH_DIR / "qa_results_minimax-m3p1-flash_estimate_ok.json",
    }
    cache_path = WORK_DIR / "lookup_summary_cache.json"
    sig = {k: p.stat().st_mtime for k, p in files.items()}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("sig") == sig:
            return cached["data"]

    cond_order = [
        "compact_packet",
        "bucketed_aggregates",
        "packet_plus_inspect",
        "bucketed_plus_inspect",
        "packet_exact_aggregate",
        "bucketed_exact_aggregate",
        "metadata_exact_aggregate",
    ]
    pair_specs = [
        ("Packet − Buckets (summary only)", "compact_packet", "bucketed_aggregates"),
        ("Packet − Buckets (+ zoom)", "packet_plus_inspect", "bucketed_plus_inspect"),
        ("Packet − Buckets (+ exact)", "packet_exact_aggregate", "bucketed_exact_aggregate"),
        ("Packet − No-summary (+ exact)", "packet_exact_aggregate", "metadata_exact_aggregate"),
    ]

    data: dict[str, Any] = {"models": {}, "pairs": {}, "question_count": 0}
    for mkey, path in files.items():
        raw = json.loads(path.read_text(encoding="utf-8"))
        data["question_count"] = int(raw["question_count"])
        msum: dict[str, Any] = {}
        for ck in cond_order:
            s = raw["summary"][ck]
            msum[ck] = {
                "acc": round(float(s["overall_mean_acc"]), 2),
                "tok_per_correct": round(float(s["tokens_per_correct_answer"]), 1),
                "truncated_pct": round(float(s["truncated_pct"]), 2),
                "mean_in": round(float(s["mean_input_tokens_per_q"]), 1),
                "mean_out": round(float(s["mean_output_tokens_per_q"]), 1),
            }
        data["models"][mkey] = msum

        mpairs: list[dict[str, Any]] = []
        for label, ca, cb in pair_specs:
            st = _paired_bootstrap_acc(raw["records"][ca], raw["records"][cb])
            mpairs.append({"label": label, "a": ca, "b": cb, **st})
        data["pairs"][mkey] = mpairs

    cache_path.write_text(
        json.dumps({"sig": sig, "data": data}, indent=2),
        encoding="utf-8",
    )
    return data


def load_discovery_results() -> dict[str, Any]:
    """Load anomaly discovery F1 + paired 95% CIs vs Windowed Gaussian baseline."""
    files = {
        "deepseek": BENCH_DIR / "qa_discovery_deepseek-v4p1-flash.json",
        "minimax": BENCH_DIR / "qa_discovery_minimax-m3p1-flash.json",
    }
    cache_path = WORK_DIR / "discovery_summary_cache.json"
    sig = {k: p.stat().st_mtime for k, p in files.items()}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("sig") == sig:
            return cached["data"]

    nab_dir = _resolve_nab_dir()
    py_exe = str(ROOT_PYTHON) if ROOT_PYTHON.exists() else sys.executable
    helper = f"""
import json, pathlib, sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from adaptive_lab.benchmarks import bench_qa

nab_dir = pathlib.Path({str(nab_dir)!r})
streams = bench_qa._load_real_holdout_streams(nab_dir)
d_ds = json.loads(pathlib.Path({str(files['deepseek'])!r}).read_text(encoding="utf-8"))
lbl_by_s = {{r["stream"]: r["labelled_windows"] for r in d_ds["records"]["compact_packet"]}}

wg_per = {{}}
for st in streams:
    _, wins_by_id = bench_qa.build_windowed_gaussian_packet(st)
    top5 = sorted(wins_by_id.values(), key=lambda w: w["abs_z"], reverse=True)[:5]
    regs = [{{"t_start": w["t0"], "t_end": w["t1"]}} for w in top5]
    wg_per[st.rel_path] = bench_qa.score_discovery_regions(regs, lbl_by_s[st.rel_path], max_regions=5)
print(json.dumps(wg_per))
"""
    proc = subprocess.run([py_exe, "-c", helper], capture_output=True, text=True, check=True)
    wg_per = json.loads(proc.stdout)
    d_ds = json.loads(files["deepseek"].read_text(encoding="utf-8"))

    wg_f1 = round(float(d_ds["wg_baseline"]["f1_pct"]), 2)
    cond_order = [
        ("compact_packet", "Packet only", "packet"),
        ("bucketed_aggregates", "Buckets only", "buckets"),
        ("packet_plus_inspect", "Packet + zoom", "packet"),
        ("bucketed_plus_inspect", "Buckets + zoom", "buckets"),
        ("packet_exact_aggregate", "Packet + exact", "packet"),
        ("bucketed_exact_aggregate", "Buckets + exact", "buckets"),
    ]

    models_out: dict[str, list[dict[str, Any]]] = {}
    for mkey, path in files.items():
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries: list[dict[str, Any]] = []
        for ck, label, method in cond_order:
            by_s = {r["stream"]: r for r in raw["records"][ck]}
            snames = sorted(by_s)
            n = len(snames)

            def _calc(idxs: list[int]) -> tuple[float, float]:
                hm = pm = wm = hw = pw = ww = 0
                for idx in idxs:
                    s = snames[idx]
                    rm = by_s[s]
                    rw = wg_per[s]
                    hm += rm["hits"]
                    pm += rm["n_pred"]
                    wm += rm["n_windows"]
                    hw += rw["hits"]
                    pw += rw["n_pred"]
                    ww += rw["n_windows"]
                fm = 2 * hm / (pm + wm) * 100.0 if (pm + wm) else 0.0
                fw = 2 * hw / (pw + ww) * 100.0 if (pw + ww) else 0.0
                return fm, fm - fw

            obs_f1, obs_diff = _calc(list(range(n)))
            rng = random.Random(0)
            diffs: list[float] = []
            for _ in range(10000):
                _, df = _calc([rng.randrange(n) for _ in range(n)])
                diffs.append(df)
            diffs.sort()
            lo = diffs[250]
            hi = diffs[9750]
            entries.append(
                {
                    "key": ck,
                    "label": label,
                    "method": method,
                    "f1": round(obs_f1, 2),
                    "diff_vs_wg": round(obs_diff, 2),
                    "ci_low_vs_wg": round(lo, 2),
                    "ci_high_vs_wg": round(hi, 2),
                    "crosses_wg": bool(lo <= 0.0 <= hi),
                }
            )
        models_out[mkey] = entries

    out = {
        "streams": int(d_ds["stream_count"]),
        "wg_f1": wg_f1,
        "models": models_out,
    }
    cache_path.write_text(
        json.dumps({"sig": sig, "data": out}, indent=2),
        encoding="utf-8",
    )
    return out
