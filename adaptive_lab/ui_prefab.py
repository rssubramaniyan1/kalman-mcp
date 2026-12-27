"""3Blue1Brown-style Dark-Mode Prefab UI Dashboard for NIS-Adaptive KF & Two-Stage Token Compression."""

from __future__ import annotations

import json
from typing import Any

from prefab_ui.app import PrefabApp
from prefab_ui.components import (
    Badge,
    Card,
    CardContent,
    CardHeader,
    CardTitle,
    Column,
    H3,
    Muted,
    Row,
    Text,
)
from prefab_ui.components.charts import BarChart, ChartSeries, LineChart

DARK_3B1B_CSS = """
html, body, .pf-app-root {
  background-color: #0A0A0A !important;
  color: #E2E8F0 !important;
}
.pf-card {
  background-color: #111318 !important;
  border-color: #334155 !important;
  color: #E2E8F0 !important;
}
.pf-muted {
  color: #94A3B8 !important;
}
code, pre, .font-mono {
  font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace !important;
}
""".strip()


def _build_token_gate_series(
    timeline: list[dict[str, Any]],
    surprise_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Map every timestamp on the timeline to either Gate-Open (#00ff41 NIS) or Dropped (#334155 flat baseline)."""
    kept_ranges: list[tuple[float, float]] = [
        (float(ev.get("t_start", ev.get("t", -1))), float(ev.get("t_end", ev.get("t", -1))))
        for ev in surprise_events
    ]
    rows: list[dict[str, Any]] = []
    for pt in timeline:
        t_val = float(pt.get("t", 0.0))
        nis_val = float(pt.get("nis", 0.0))
        in_kept = any(lo <= t_val <= hi for lo, hi in kept_ranges)
        rows.append(
            {
                "t": pt.get("t", t_val),
                "kept_nis": round(nis_val, 3) if in_kept else 0.0,
                "dropped_tick": 0.0 if in_kept else 0.25,
            }
        )
    return rows


def build_adaptive_comparison_ui(profile: dict[str, Any]) -> PrefabApp:
    """Build a 3Blue1Brown dark-mode PrefabApp proving Stage-1 Math Gate + Stage-2 Compact Codec + Overflow."""
    profile_id = str(profile.get("profile_id", "unnamed_profile"))
    source_url = str(profile.get("source_url", "preset:regime_shift_demo"))
    points = int(profile.get("points", len(profile.get("timeline") or [])))
    base_q = float(profile.get("base_q", 0.05))
    r = float(profile.get("r", 1.0))

    vanilla_rmse = float(profile.get("vanilla_rmse", 0.0))
    adaptive_rmse = float(profile.get("adaptive_rmse", 0.0))
    adaptive_lag1_rmse = float(profile.get("adaptive_lag1_rmse", adaptive_rmse))
    improvement_pct = float(profile.get("rmse_improvement_pct", 0.0))
    lag1_improvement_pct = float(profile.get("lag1_rmse_improvement_pct", improvement_pct))

    tok_comp: dict[str, Any] = dict(profile.get("token_compression") or {})
    raw_tokens = int(tok_comp.get("raw_tokens_est", profile.get("raw_tokens", 0)))
    csv_raw_tokens = int(tok_comp.get("csv_raw_tokens_est", raw_tokens))
    compressed_tokens = int(tok_comp.get("compressed_tokens_est", profile.get("compressed_tokens", 0)))
    compact_tokens = int(tok_comp.get("compact_tokens_est", compressed_tokens))
    tokens_saved_pct = float(tok_comp.get("tokens_saved_pct", profile.get("tokens_saved_pct", 0.0)))
    compact_saved_pct = float(tok_comp.get("compact_tokens_saved_pct", tokens_saved_pct))
    saved_vs_csv_pct = float(tok_comp.get("tokens_saved_vs_csv_pct", compact_saved_pct))
    codec_extra_pct = float(tok_comp.get("codec_extra_savings_pct", 0.0))

    summary: dict[str, Any] = dict(profile.get("stream_summary") or {})
    filter_mode = str(profile.get("filter_mode", summary.get("filter_mode", "classifier")))
    start_estimate = float(summary.get("start_estimate", 0.0))
    current_estimate = float(summary.get("current_estimate", 0.0))
    net_drift = float(summary.get("net_drift", current_estimate - start_estimate))
    regime_status = str(summary.get("regime_status", "calm_stable"))
    nis_threshold = float(summary.get("nis_threshold", profile.get("nis_threshold", 3.84)))
    eff_nis_threshold = float(
        summary.get("effective_nis_threshold", profile.get("effective_nis_threshold", nis_threshold))
    )
    budget_applied = bool(summary.get("budget_applied", profile.get("budget_applied", False)))

    peak_q_scale = float(profile.get("peak_q_scale", 1.0))
    final_q_scale = float(profile.get("final_q_scale", 1.0))
    peak_r_scale = float(profile.get("peak_r_scale", summary.get("peak_r_scale", 1.0)))
    final_r_scale = float(profile.get("final_r_scale", summary.get("final_r_scale", 1.0)))
    error_metric = str(profile.get("error_metric", "ground_truth_rmse"))

    timeline: list[dict[str, Any]] = list(profile.get("timeline") or [])
    surprise_events: list[dict[str, Any]] = list(profile.get("surprise_events") or [])
    overflow_bucket: dict[str, Any] | None = profile.get("overflow_bucket")
    total_surprises = int(summary.get("total_surprises", profile.get("total_surprises", len(surprise_events))))
    returned_surprises = int(
        summary.get("returned_surprises", profile.get("returned_surprises", len(surprise_events)))
    )

    gate_series = _build_token_gate_series(timeline, surprise_events)
    mass_ratio_data = [
        {
            "payload": f"Raw Stream ({raw_tokens:,} tok)",
            "raw_mass": raw_tokens,
            "compressed_mass": 0,
            "compact_mass": 0,
        },
        {
            "payload": f"JSON Packet ({compressed_tokens:,} tok · {tokens_saved_pct:.1f}% saved)",
            "raw_mass": 0,
            "compressed_mass": compressed_tokens,
            "compact_mass": 0,
        },
        {
            "payload": f"Compact Codec ({compact_tokens:,} tok · {compact_saved_pct:.1f}% saved)",
            "raw_mass": 0,
            "compressed_mass": 0,
            "compact_mass": compact_tokens,
        },
    ]

    compact_packet_str = profile.get("compact_packet")
    compact_preview = (
        str(compact_packet_str)
        if compact_packet_str
        else json.dumps(
            {
                "stream_summary": {
                    "start_estimate": round(start_estimate, 3),
                    "current_estimate": round(current_estimate, 3),
                    "net_drift": round(net_drift, 3),
                    "regime_status": regime_status,
                    "returned_surprises": returned_surprises,
                    "total_surprises": total_surprises,
                },
                "surprise_events": surprise_events,
                "overflow_bucket": overflow_bucket,
            },
            indent=2,
        )
    )

    rmse_badge_variant = "success" if improvement_pct > 0 else "warning"
    rmse_badge_label = (
        f"{improvement_pct:.1f}% lower error"
        if improvement_pct >= 0
        else f"{abs(improvement_pct):.1f}% higher error"
    )
    thresh_note = (
        f"effective_nis_threshold={eff_nis_threshold} (budget_applied=True)"
        if budget_applied
        else f"effective_nis_threshold={eff_nis_threshold}"
    )
    card_cls = "pf-card bg-[#111318] border border-[#334155] text-slate-100"

    with Column(gap=4, css_class="bg-[#0A0A0A] text-slate-100 p-4") as view:
        # Header banner
        with Column(gap=1):
            with Row(gap=2, align="center", justify="between"):
                H3(f"Kalman Adaptive Lab · {profile_id}", code=True)
                with Row(gap=2):
                    Badge(f"mode: {filter_mode}", variant="info")
                    if budget_applied:
                        Badge(f"Budget Active · NIS>{eff_nis_threshold}", variant="info")
                    Badge(f"regime: {regime_status}", variant="outline")
                    Badge(f"{points} samples", variant="secondary")
            Muted(
                f"source={source_url}  |  mode={filter_mode}  |  base_q={base_q}  |  r={r}  |  {thresh_note}  |  metric={error_metric}",
                code=True,
            )

        # 1. Top KPI Row (Monospace High-Contrast Dark Cards)
        with Row(gap=4):
            with Card(css_class=card_cls):
                with CardHeader():
                    CardTitle("Tracking / Prediction RMSE")
                with CardContent():
                    with Column(gap=2):
                        H3(f"{adaptive_rmse:.3f} vs {vanilla_rmse:.3f}", code=True)
                        if filter_mode == "classifier":
                            Muted(
                                f"Causal: {adaptive_rmse:.3f} ({improvement_pct:+.1f}%)  |  Lag-1: {adaptive_lag1_rmse:.3f} ({lag1_improvement_pct:+.1f}%)",
                                code=True,
                            )
                        else:
                            Muted("Adaptive (#00ff41) vs Vanilla (#f59e0b)")
                        Badge(rmse_badge_label, variant=rmse_badge_variant)

            with Card(css_class=card_cls):
                with CardHeader():
                    CardTitle("Two-Stage Token Footprint")
                with CardContent():
                    with Column(gap=2):
                        H3(f"{raw_tokens:,} → {compressed_tokens:,} → {compact_tokens:,} tok", code=True)
                        Muted(
                            f"Stage 1 Gate: {tokens_saved_pct:.1f}% saved  |  Stage 2 Codec: -{codec_extra_pct:.1f}% more"
                        )
                        Badge(f"{compact_saved_pct:.1f}% total saved", variant="info")

            with Card(css_class=card_cls):
                with CardHeader():
                    CardTitle("Peak Q / R Adaptation")
                with CardContent():
                    with Column(gap=2):
                        H3(f"Q {peak_q_scale:.1f}×  ·  R {peak_r_scale:.1f}×", code=True)
                        Muted(
                            f"Final Q {final_q_scale:.1f}× / R {final_r_scale:.1f}×  ·  {returned_surprises}/{total_surprises} surprise windows",
                            code=True,
                        )
                        if regime_status == "active_storm" or final_r_scale >= 2.0:
                            status_lbl, status_var = "Storm Active", "warning"
                        elif final_q_scale > 1.5:
                            status_lbl, status_var = "Regime Shift Active", "warning"
                        elif peak_q_scale > 1.5 or peak_r_scale >= 2.0:
                            status_lbl, status_var = "Settled After Shift", "success"
                        else:
                            status_lbl, status_var = "Calm Regime", "secondary"
                        Badge(status_lbl, variant=status_var)

        # 2. Main LineChart: Raw (#334155) vs Vanilla KF (#f59e0b) vs NIS-Adaptive KF (#00ff41)
        with Card(css_class=card_cls):
            with CardHeader():
                CardTitle("Signal Trajectory: Vanilla KF (#f59e0b) vs. NIS-Adaptive KF (#00ff41)")
            with CardContent():
                with Column(gap=2):
                    Muted(
                        "Static-Q Vanilla KF lags during sudden regime shifts; NIS-Adaptive KF opens Q on high surprise and settles back when calm."
                    )
                    LineChart(
                        data=timeline,
                        series=[
                            ChartSeries(data_key="raw", label="Raw Noisy", color="#334155"),
                            ChartSeries(data_key="vanilla", label="Vanilla KF (static Q)", color="#f59e0b"),
                            ChartSeries(data_key="adaptive", label="NIS-Adaptive KF", color="#00ff41"),
                        ],
                        x_axis="t",
                        x_axis_label="Time Step (t)",
                        y_axis_label="Signal Value",
                        height=280,
                        show_dots=False,
                        show_legend=True,
                        show_grid=True,
                    )

        # 3. Token Gate Strip BarChart aligned on the exact same t axis
        with Card(css_class=card_cls):
            with CardHeader():
                CardTitle("Token Gate Strip: Kept Surprise Moments (#00ff41) vs. Dropped Locally (#334155)")
            with CardContent():
                with Column(gap=2):
                    Muted(
                        f"Only timestamps inside the top {returned_surprises}/{total_surprises} debounced windows "
                        f"(NIS > {eff_nis_threshold}) open the gate to the LLM; all dim baseline ticks cost 0 tokens."
                    )
                    BarChart(
                        data=gate_series,
                        series=[
                            ChartSeries(
                                data_key="kept_nis",
                                label="Gate Open · Kept Surprise (NIS)",
                                color="#00ff41",
                            ),
                            ChartSeries(
                                data_key="dropped_tick",
                                label="Dropped Locally (0 LLM tokens)",
                                color="#334155",
                            ),
                        ],
                        x_axis="t",
                        x_axis_label="Time Step (t)",
                        y_axis_label="Gate NIS",
                        height=155,
                        stacked=True,
                        bar_radius=2,
                        show_legend=True,
                        show_grid=True,
                    )

        # 4. Dynamic Q Proof Strip BarChart (q_scale over time)
        with Card(css_class=card_cls):
            with CardHeader():
                CardTitle("Proof Strip: Dynamic Q Scaling (q_scale × over time)")
            with CardContent():
                with Column(gap=2):
                    Muted(
                        "q_scale holds near 1× during calm stretches, surges during shocks/storms, and decays back down once settled."
                    )
                    BarChart(
                        data=timeline,
                        series=[
                            ChartSeries(
                                data_key="q_scale",
                                label="Q Scale Multiplier (×)",
                                color="#00ff41",
                            )
                        ],
                        x_axis="t",
                        x_axis_label="Time Step (t)",
                        y_axis_label="q_scale (×)",
                        height=145,
                        bar_radius=2,
                        show_legend=True,
                        show_grid=True,
                    )

        # 5. Three-Tier Payload Mass Ratio Bar: Raw (#334155) -> JSON Packet (#00ff41) -> Compact Codec (#38bdf8)
        with Card(css_class=card_cls):
            with CardHeader():
                CardTitle(
                    f"Payload Mass Ratio: Raw ({raw_tokens:,}) → JSON ({compressed_tokens:,}) → Compact Codec ({compact_tokens:,} tok)"
                )
            with CardContent():
                with Column(gap=2):
                    Muted(
                        f"Stage 1 (NIS Math Gate) saves {tokens_saved_pct:.1f}% vs JSON; "
                        f"Stage 2 (Compact Tuple Codec, #38bdf8) trims an extra {codec_extra_pct:.1f}% "
                        f"({compact_saved_pct:.1f}% vs JSON · {saved_vs_csv_pct:.1f}% vs compact CSV {csv_raw_tokens:,} tok)."
                    )
                    BarChart(
                        data=mass_ratio_data,
                        series=[
                            ChartSeries(
                                data_key="raw_mass",
                                label="Raw Stream (tokens)",
                                color="#334155",
                            ),
                            ChartSeries(
                                data_key="compressed_mass",
                                label="JSON Packet · Stage 1 (tokens)",
                                color="#00ff41",
                            ),
                            ChartSeries(
                                data_key="compact_mass",
                                label="Compact Codec · Stage 2 (tokens)",
                                color="#38bdf8",
                            ),
                        ],
                        x_axis="payload",
                        y_axis_label="Estimated Tokens",
                        height=150,
                        horizontal=True,
                        stacked=True,
                        bar_radius=4,
                        show_legend=True,
                        show_grid=True,
                    )

        # 6. Drift-Safe Callout, Top-K Windows, Tiered Overflow Bucket & Compact Codec Preview
        with Card(css_class=card_cls):
            with CardHeader():
                CardTitle(
                    f"Compressed LLM Context Packet ({returned_surprises} of {total_surprises} Surprise Windows)"
                )
            with CardContent():
                with Column(gap=3):
                    with Row(gap=3, align="center", justify="between"):
                        Text(
                            f"start={start_estimate:.2f}  →  current={current_estimate:.2f}  |  net_drift={net_drift:+.2f}  |  kept={returned_surprises}/{total_surprises}  |  {thresh_note}",
                            code=True,
                        )
                        Badge(f"status: {regime_status}", variant="outline")

                    if not surprise_events:
                        Text(
                            "No NIS surprise windows exceeded threshold; gradual drift is preserved in stream_summary.",
                            code=True,
                        )
                    else:
                        for ev in surprise_events:
                            peak_nis = float(ev.get("peak_nis", ev.get("nis", 0.0)))
                            t_start = ev.get("t_start", ev.get("t"))
                            t_end = ev.get("t_end", ev.get("t"))
                            t_peak = ev.get("t_peak", ev.get("t"))
                            raw_peak = ev.get("raw_peak", ev.get("raw"))
                            expected_peak = ev.get("expected_at_peak", ev.get("adaptive"))
                            peak_q = ev.get("peak_q_scale", ev.get("q_scale"))
                            dur_pts = int(ev.get("duration_points", 1))

                            window_str = (
                                f"t={t_start}–{t_end} (peak {t_peak}, {dur_pts} pts)"
                                if dur_pts > 1
                                else f"t={t_peak} (1 pt)"
                            )
                            sem_lbl = str(ev.get("label") or "").strip()
                            sev_variant = "destructive" if peak_nis >= 15.0 else "success"
                            lbl_variant = (
                                "destructive"
                                if sem_lbl in ("SHIFT", "STORM+DRIFT")
                                else ("warning" if sem_lbl in ("GLITCH", "STORM") else "info")
                            )
                            with Row(gap=3, align="center", justify="between"):
                                Text(
                                    f"{window_str}  |  raw={raw_peak} vs exp={expected_peak}  |  q_scale={peak_q}×",
                                    code=True,
                                )
                                with Row(gap=2):
                                    if sem_lbl:
                                        Badge(sem_lbl, variant=lbl_variant)
                                    Badge(f"peak NIS {peak_nis:.2f}", variant=sev_variant)

                    # Hierarchical Overflow Bucket Callout (Zero Silent Loss)
                    if overflow_bucket and int(overflow_bucket.get("count", 0)) > 0:
                        ov_cnt = int(overflow_bucket["count"])
                        ov_t0 = overflow_bucket["t_start"]
                        ov_t1 = overflow_bucket["t_end"]
                        ov_mean = float(overflow_bucket["mean_nis"])
                        ov_max = float(overflow_bucket["max_nis"])
                        with Row(gap=3, align="center", justify="between"):
                            Text(
                                f"+{ov_cnt} minor events folded into overflow bucket [{ov_t0}–{ov_t1}], "
                                f"mean_nis={ov_mean:.2f}, max_nis={ov_max:.2f}",
                                code=True,
                            )
                            Badge("Overflow · Zero Silent Loss", variant="warning")

                    Muted("Stage-2 Compact Codec Preview (dense tuple packet sent to LLM):", code=True)
                    Text(compact_preview, code=True)

    return PrefabApp(
        view=view,
        title=f"Kalman Adaptive Lab · {profile_id}",
        css_class="dark bg-[#0A0A0A] text-slate-100",
        css=[DARK_3B1B_CSS],
    )
