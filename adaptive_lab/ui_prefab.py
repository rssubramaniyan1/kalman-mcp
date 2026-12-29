"""3Blue1Brown-style Dark-Mode Prefab UI Dashboard for NIS-Adaptive KF & Two-Stage Token Compression."""

from __future__ import annotations

import json
import secrets
from datetime import datetime, timezone
from typing import Any

from prefab_ui.actions import AppendState, CallTool, PopState, SendMessage, SetState
from prefab_ui.app import PrefabApp
from prefab_ui.components import (
    Alert,
    AlertDescription,
    AlertTitle,
    Badge,
    Button,
    Card,
    CardContent,
    CardDescription,
    CardHeader,
    CardTitle,
    Column,
    Elif,
    Else,
    ForEach,
    Grid,
    H3,
    If,
    Input,
    Label,
    Muted,
    Row,
    Select,
    SelectOption,
    Table,
    TableBody,
    TableCell,
    TableHead,
    TableHeader,
    TableRow,
    Text,
)
from prefab_ui.components.charts import BarChart, ChartSeries, LineChart
from prefab_ui.rx import ERROR, RESULT, STATE

try:
    from .benchmarks import bench_nab, bench_qa
    from .data_loaders import load_time_series
    from .exact_ops import EXACT_AGG_OPS, TS_FMT, parse_flexible_ts
    from .provenance import CallLedger, DEFAULT_SESSION_ID, VERIFICATION_NOTE, verify_answer_against_ledger
except ImportError:
    from benchmarks import bench_nab, bench_qa
    from data_loaders import load_time_series
    from exact_ops import EXACT_AGG_OPS, TS_FMT, parse_flexible_ts
    from provenance import CallLedger, DEFAULT_SESSION_ID, VERIFICATION_NOTE, verify_answer_against_ledger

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


_EPOCH_SEC_MIN = 946684800.0  # 2000-01-01T00:00:00Z


def _format_stage2_delta(codec_extra_pct: float) -> str:
    """Format Stage-2 codec size delta from sign so it never reads 'negative more'."""
    if codec_extra_pct > 0:
        return f"{codec_extra_pct:.1f}% smaller"
    if codec_extra_pct < 0:
        return f"{abs(codec_extra_pct):.1f}% larger"
    return "0.0% change"


def _format_event_time(raw_t: Any) -> str:
    """Format an event timestamp as UTC YYYY-MM-DD HH:MM when `raw_t` is Unix epoch seconds."""
    if isinstance(raw_t, (int, float)) and not isinstance(raw_t, bool) and float(raw_t) >= _EPOCH_SEC_MIN:
        return datetime.fromtimestamp(float(raw_t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
    return str(raw_t)


def _prepare_adaptive_timeline(
    timeline: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str | None]:
    """Attach human-readable `t_label` values (UTC dates when `t` is epoch seconds) without mutating numeric `t`."""
    if not timeline:
        return [], None
    numeric_ts: list[float] = []
    all_epoch = True
    for pt in timeline:
        raw_t = pt.get("t")
        if isinstance(raw_t, (int, float)) and not isinstance(raw_t, bool) and float(raw_t) >= _EPOCH_SEC_MIN:
            numeric_ts.append(float(raw_t))
        else:
            all_epoch = False
            break

    if not all_epoch or not numeric_ts:
        return [{**pt, "t_label": pt.get("t")} for pt in timeline], None

    dts = [datetime.fromtimestamp(ts, tz=timezone.utc) for ts in numeric_ts]
    same_year = dts[0].year == dts[-1].year
    fmt = "%m-%d %H:%M" if same_year else "%Y-%m-%d %H:%M"
    span_str = f"{dts[0].strftime(TS_FMT)} to {dts[-1].strftime(TS_FMT)} UTC"
    enriched = [{**pt, "t_label": dt.strftime(fmt)} for pt, dt in zip(timeline, dts)]
    return enriched, span_str


def _build_token_gate_series(
    timeline: list[dict[str, Any]],
    surprise_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Map every timestamp on the timeline to either Gate-Open NIS or Dropped flat baseline."""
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
                "t_label": pt.get("t_label", pt.get("t", t_val)),
                "kept_nis": round(nis_val, 3) if in_kept else 0.0,
                "dropped_tick": 0.0 if in_kept else 0.25,
            }
        )
    return rows


def build_adaptive_comparison_ui(profile: dict[str, Any]) -> PrefabApp:
    """Build a dark-mode PrefabApp comparing Vanilla KF vs. Adaptive KF and Two-Stage Token Compression."""
    profile_id = str(profile.get("profile_id", "unnamed_profile"))
    source_url = str(profile.get("source_url", "preset:regime_shift_demo"))
    source_meta: dict[str, Any] = dict(profile.get("source_meta") or {})
    points = int(profile.get("points", len(profile.get("timeline") or [])))
    total_samples = int(profile.get("total_samples") or source_meta.get("total_rows") or points)
    is_truncated = bool(profile.get("truncated", total_samples > points))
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

    raw_timeline: list[dict[str, Any]] = list(profile.get("timeline") or [])
    timeline, epoch_span_str = _prepare_adaptive_timeline(raw_timeline)
    surprise_events: list[dict[str, Any]] = list(profile.get("surprise_events") or [])
    overflow_bucket: dict[str, Any] | None = profile.get("overflow_bucket")
    total_surprises = int(summary.get("total_surprises", profile.get("total_surprises", len(surprise_events))))
    returned_surprises = int(
        summary.get("returned_surprises", profile.get("returned_surprises", len(surprise_events)))
    )

    gate_series = _build_token_gate_series(timeline, surprise_events)
    mass_ratio_data = [
        {
            "payload": "Raw",
            "raw_mass": raw_tokens,
            "compressed_mass": 0,
            "compact_mass": 0,
        },
        {
            "payload": "JSON",
            "raw_mass": 0,
            "compressed_mass": compressed_tokens,
            "compact_mass": 0,
        },
        {
            "payload": "Compact",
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
    if improvement_pct > 0:
        trajectory_caption = (
            f"Measured causal RMSE is {improvement_pct:.1f}% lower for Adaptive KF ({adaptive_rmse:.3f}) "
            f"than static-Q Vanilla KF ({vanilla_rmse:.3f}) on this window."
        )
    elif improvement_pct < 0:
        trajectory_caption = (
            f"Measured causal RMSE is {abs(improvement_pct):.1f}% higher for Adaptive KF ({adaptive_rmse:.3f}) "
            f"than static-Q Vanilla KF ({vanilla_rmse:.3f}) on this window."
        )
    else:
        trajectory_caption = (
            f"Measured causal RMSE matches static-Q Vanilla KF ({adaptive_rmse:.3f} vs {vanilla_rmse:.3f}) on this window."
        )
    if filter_mode == "classifier" and abs(adaptive_lag1_rmse - adaptive_rmse) > 1e-6:
        trajectory_caption += (
            f" Lag-1 confirmed RMSE: {adaptive_lag1_rmse:.3f} ({lag1_improvement_pct:+.1f}% vs Vanilla)."
        )

    sample_badge_label = (
        f"{points:,} of {total_samples:,} samples"
        if is_truncated and total_samples > points
        else f"{points:,} samples"
    )
    thresh_note = (
        f"effective_nis_threshold={eff_nis_threshold} (budget_applied=True)"
        if budget_applied
        else f"effective_nis_threshold={eff_nis_threshold}"
    )
    card_cls = "pf-card bg-[#111318] border border-[#334155] text-slate-100"

    subtitle_parts = [
        f"source={source_url}",
        f"mode={filter_mode}",
        f"base_q={base_q}",
        f"r={r}",
        thresh_note,
        f"metric={error_metric}",
    ]
    if epoch_span_str:
        subtitle_parts.append(f"window={epoch_span_str}")
    if is_truncated and total_samples > points:
        subtitle_parts.append(f"showing last {points:,} of {total_samples:,} samples")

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
                    Badge(sample_badge_label, variant="secondary")
            Muted("  |  ".join(subtitle_parts), code=True)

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
                            Muted("Adaptive KF vs Vanilla KF")
                        Badge(rmse_badge_label, variant=rmse_badge_variant)

            with Card(css_class=card_cls):
                with CardHeader():
                    CardTitle("Two-Stage Token Footprint")
                with CardContent():
                    with Column(gap=2):
                        H3(f"{raw_tokens:,} → {compressed_tokens:,} → {compact_tokens:,} tok", code=True)
                        Muted(
                            f"Stage 1 Gate: {tokens_saved_pct:.1f}% saved  |  Stage 2 Codec: {_format_stage2_delta(codec_extra_pct)}"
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

        # 2. Main LineChart: Raw vs Vanilla KF vs NIS-Adaptive KF
        with Card(css_class=card_cls):
            with CardHeader():
                CardTitle("Signal Trajectory: Vanilla KF vs. NIS-Adaptive KF")
            with CardContent():
                with Column(gap=2):
                    Muted(trajectory_caption)
                    LineChart(
                        data=timeline,
                        series=[
                            ChartSeries(data_key="raw", label="Raw Noisy", color="#334155"),
                            ChartSeries(data_key="vanilla", label="Vanilla KF (static Q)", color="#f59e0b"),
                            ChartSeries(data_key="adaptive", label="NIS-Adaptive KF", color="#00ff41"),
                        ],
                        x_axis="t_label",
                        y_axis_label="Signal Value",
                        height=260,
                        show_dots=False,
                        show_legend=True,
                        show_grid=True,
                    )

        # 3. Token Gate Strip BarChart aligned on the exact same time axis
        with Card(css_class=card_cls):
            with CardHeader():
                CardTitle("Token Gate Strip: Kept Surprise Moments vs. Dropped Locally")
            with CardContent():
                with Column(gap=2):
                    Muted(
                        f"Only timestamps inside the top {returned_surprises}/{total_surprises} debounced windows "
                        f"(NIS > {eff_nis_threshold}) open the gate to the LLM; all baseline ticks cost 0 tokens."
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
                        x_axis="t_label",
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
                        f"q_scale peaked at {peak_q_scale:.1f}× and ended at {final_q_scale:.1f}× across this window."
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
                        x_axis="t_label",
                        y_axis_label="q_scale (×)",
                        height=145,
                        bar_radius=2,
                        show_legend=False,
                        show_grid=True,
                    )

        # 5. Three-Tier Payload Mass Ratio Bar: Raw -> JSON Packet -> Compact Codec
        with Card(css_class=card_cls):
            with CardHeader():
                CardTitle(
                    f"Payload Mass Ratio: Raw ({raw_tokens:,}) → JSON ({compressed_tokens:,}) → Compact Codec ({compact_tokens:,} tok)"
                )
            with CardContent():
                with Column(gap=2):
                    Muted(
                        f"Stage 1 (NIS Math Gate) saves {tokens_saved_pct:.1f}% vs JSON; "
                        f"Stage 2 (Compact Tuple Codec) is {_format_stage2_delta(codec_extra_pct)} "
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

                            t_start_lbl = _format_event_time(t_start)
                            t_end_lbl = _format_event_time(t_end)
                            t_peak_lbl = _format_event_time(t_peak)

                            window_str = (
                                f"{t_start_lbl} to {t_end_lbl} (peak {t_peak_lbl}, {dur_pts} pts)"
                                if dur_pts > 1
                                else f"{t_peak_lbl} (1 pt)"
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
                        ov_t0 = _format_event_time(overflow_bucket["t_start"])
                        ov_t1 = _format_event_time(overflow_bucket["t_end"])
                        ov_mean = float(overflow_bucket["mean_nis"])
                        ov_max = float(overflow_bucket["max_nis"])
                        with Row(gap=3, align="center", justify="between"):
                            Text(
                                f"+{ov_cnt} minor events folded into overflow bucket [{ov_t0} to {ov_t1}], "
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


CLAIMS_LEDGER_CSS = """
html, body, .pf-app-root {
  background-color: #0A0A0A !important;
  color: #E2E8F0 !important;
}
#root {
  max-width: 1440px !important;
  margin: 0 auto !important;
  padding: 1.5rem !important;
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


def _format_ts_label(ts: datetime | float | int | str) -> str:
    """Format a timestamp consistently for display headers."""
    if isinstance(ts, datetime):
        return ts.strftime(TS_FMT)
    if isinstance(ts, (int, float)):
        return f"{float(ts):g}"
    return str(ts)


def _format_chart_tick_label(
    ts: datetime | float | int | str,
    *,
    compact_year: bool = False,
) -> str:
    """Format a readable chart x-axis tick label so ~6 ticks fit cleanly without crowding."""
    if isinstance(ts, datetime):
        return ts.strftime("%m-%d %H:%M") if compact_year else ts.strftime("%Y-%m-%d %H:%M")
    if isinstance(ts, (int, float)):
        return f"{float(ts):g}"
    return str(ts)


def _format_count_share(count: Any, total_rows: int) -> str:
    """Format a call's row count and share of the full stream (number only)."""
    if count is None or isinstance(count, bool):
        return "—"
    try:
        c_int = int(count)
    except (TypeError, ValueError):
        return str(count)
    if total_rows <= 0:
        return f"{c_int:,}"
    pct = (100.0 * c_int) / float(total_rows)
    return f"{c_int:,} of {total_rows:,} ({pct:.1f}% of stream)"


def _downsample_chart_rows(
    timestamps: list[datetime] | list[float],
    values: list[float],
    *,
    max_points: int = 240,
    compact_ticks: bool = False,
) -> list[dict[str, Any]]:
    """Build chart rows (`t`, `value`), preserving endpoints and downsampling long streams cleanly."""
    n = min(len(timestamps), len(values))
    if n == 0:
        return []
    same_year = (
        compact_ticks
        and isinstance(timestamps[0], datetime)
        and isinstance(timestamps[n - 1], datetime)
        and timestamps[0].year == timestamps[n - 1].year
    )
    if n <= max_points:
        return [
            {
                "t": _format_chart_tick_label(timestamps[i], compact_year=same_year),
                "value": round(float(values[i]), 6),
            }
            for i in range(n)
        ]

    # Bucketed min/max preservation keeps sharp spikes visible while staying <= max_points
    buckets = max(1, (max_points - 2) // 2)
    indices: set[int] = {0, n - 1}
    step = (n - 2) / buckets
    for b in range(buckets):
        lo = 1 + int(b * step)
        hi = min(n - 1, max(lo + 1, 1 + int((b + 1) * step)))
        sub_vals = values[lo:hi]
        if not sub_vals:
            continue
        min_rel = min(range(len(sub_vals)), key=lambda j: sub_vals[j])
        max_rel = max(range(len(sub_vals)), key=lambda j: sub_vals[j])
        indices.add(lo + min_rel)
        indices.add(lo + max_rel)

    ordered = sorted(indices)
    return [
        {
            "t": _format_chart_tick_label(timestamps[i], compact_year=same_year),
            "value": round(float(values[i]), 6),
        }
        for i in ordered
    ]


def _slice_stream_range(
    timestamps: list[datetime] | list[float],
    values: list[float],
    t_start: Any,
    t_end: Any,
) -> tuple[list[datetime] | list[float], list[float]]:
    """Extract the exact `[t_start, t_end]` slice matching `exact_ops.compute_exact_aggregate`."""
    if not timestamps:
        return [], []
    is_dt = isinstance(timestamps[0], datetime)
    if is_dt:
        dt_list: list[datetime] = list(timestamps)  # type: ignore[arg-type]
        lo = parse_flexible_ts(str(t_start)) if t_start is not None else dt_list[0]
        hi = parse_flexible_ts(str(t_end)) if t_end is not None else dt_list[-1]
        sel_ts: list[datetime] = []
        sel_vals: list[float] = []
        for ts_i, v_i in zip(dt_list, values):
            if lo <= ts_i <= hi:
                sel_ts.append(ts_i)
                sel_vals.append(float(v_i))
        return sel_ts, sel_vals

    f_list = [float(t) for t in timestamps]  # type: ignore[arg-type]
    lo_f = float(t_start) if t_start is not None else f_list[0]
    hi_f = float(t_end) if t_end is not None else f_list[-1]
    sel_f: list[float] = []
    sel_fv: list[float] = []
    for t_i, v_i in zip(f_list, values):
        if lo_f <= t_i <= hi_f:
            sel_f.append(t_i)
            sel_fv.append(float(v_i))
    return sel_f, sel_fv


def _resolve_stream_for_ledger(
    stream: str,
) -> tuple[str | None, list[datetime] | list[float] | None, list[float] | None, dict[str, Any] | None]:
    """Resolve a NAB stream (via `bench_nab`) or built-in preset without hardcoding paths."""
    clean_stream = str(stream or "").strip()
    if not clean_stream:
        return None, None, None, bench_nab.build_missing_nab_error("")

    if clean_stream.startswith("preset:"):
        try:
            pts, _ = load_time_series(clean_stream)
        except ValueError as exc:
            return None, None, None, {
                "error": "STREAM_NOT_FOUND",
                "stream": clean_stream,
                "expected_location": clean_stream,
                "how_to_set": "Pass a valid preset name or a NAB stream relative path.",
                "message": str(exc),
            }
        if not pts:
            return None, None, None, {
                "error": "EMPTY_STREAM",
                "stream": clean_stream,
                "expected_location": clean_stream,
                "how_to_set": "Ensure the stream contains at least one reading.",
                "message": f"Preset stream '{clean_stream}' returned 0 readings.",
            }
        return (
            clean_stream,
            [float(p["t"]) for p in pts],
            [float(p["value"]) for p in pts],
            None,
        )

    nab_root = bench_nab.resolve_nab_dir()
    expected_csv = nab_root / "data" / clean_stream.lstrip("/")
    try:
        nab_st = bench_nab.load_nab_stream(clean_stream)
    except FileNotFoundError as exc:
        return None, None, None, bench_nab.build_missing_nab_error(clean_stream, exc)

    vals = [float(v) for v in nab_st.values.tolist()]
    if not nab_st.timestamps or not vals:
        return None, None, None, {
            "error": "EMPTY_STREAM",
            "stream": nab_st.rel_path,
            "expected_location": str(expected_csv),
            "env_var": bench_nab.NAB_DIR_ENV_VAR,
            "how_to_set": f"Verify '{expected_csv}' contains valid timestamp,value rows.",
            "message": f"NAB stream '{nab_st.rel_path}' has 0 readings.",
        }
    return nab_st.rel_path, nab_st.timestamps, vals, None


def _status_badge_variant(status: str) -> str:
    """Map verify_answer status strings to neutral/diagnostic badge variants."""
    if status == "verified":
        return "info"
    if status == "mismatch":
        return "destructive"
    return "warning"


def _format_returned_value(returned: dict[str, Any]) -> str:
    """Format stored ledger returned payload concisely for the claim certificate."""
    if not isinstance(returned, dict) or not returned:
        return "—"
    if "error" in returned:
        return f"error: {returned['error']}"
    parts: list[str] = []
    if "result" in returned:
        parts.append(f"result={returned['result']}")
    if "value" in returned:
        parts.append(f"value={returned['value']}")
    if "timestamp" in returned:
        parts.append(f"timestamp={returned['timestamp']}")
    return ", ".join(parts) if parts else json.dumps(returned)


def _get_default_ledger() -> CallLedger:
    """Lazily obtain the MCP server's shared CallLedger without circular top-level imports."""
    try:
        from . import server as _server_mod
    except ImportError:
        import server as _server_mod  # type: ignore[no-redef]
    return _server_mod._CALL_LEDGER


def render_claims_ledger(
    stream: str = bench_nab.DEFAULT_NAB_STREAM,
    answer_text: str = "",
    claims: list[dict[str, Any]] | None = None,
    session_id: str | None = None,
    *,
    ledger: CallLedger | None = None,
    demo_caption: str | None = None,
) -> PrefabApp | dict[str, Any]:
    """Verify claims against the session call ledger and render the Prefab Claims Ledger view.

    - Reuses `bench_nab.load_nab_stream` (via `NAB_DIR` or default NAB location) with no
      hardcoded paths. Missing NAB data returns a structured error dict (never an empty chart).
    - Displays only the statuses returned by `verify_answer` (`verified`, `mismatch`,
      `unknown_call`) and always shows the fixed verification note.
    - Selecting a claim reveals each referenced call's stored certificate plus a dedicated
      sub-range `LineChart` of `[t_start, t_end]` (since `prefab-ui` 0.22.0 `LineChart`
      has no native range highlight).
    """
    resolved_stream, timestamps, values, err = _resolve_stream_for_ledger(stream)
    if err is not None or resolved_stream is None or timestamps is None or values is None:
        return err or {
            "error": "NAB_DATA_NOT_FOUND",
            "stream": stream,
            "expected_location": str(bench_nab.resolve_nab_dir()),
            "env_var": bench_nab.NAB_DIR_ENV_VAR,
            "how_to_set": f"Set {bench_nab.NAB_DIR_ENV_VAR} to a local numenta/NAB clone.",
            "message": f"Unable to resolve stream '{stream}'.",
        }

    active_ledger = ledger if ledger is not None else _get_default_ledger()
    sid = (session_id or DEFAULT_SESSION_ID).strip() or DEFAULT_SESSION_ID
    verification = verify_answer_against_ledger(
        active_ledger,
        list(claims or []),
        answer_text=answer_text,
        session_id=sid,
    )

    row_count = len(values)
    t_first = _format_ts_label(timestamps[0])
    t_last = _format_ts_label(timestamps[-1])
    main_chart_rows = _downsample_chart_rows(timestamps, values, max_points=240, compact_ticks=False)
    claim_results: list[dict[str, Any]] = list(verification.get("claims") or [])
    unclaimed_numbers: list[Any] = list(verification.get("unclaimed_numbers") or [])
    fixed_note = str(verification.get("note") or "")

    card_cls = "pf-card bg-[#111318] border border-[#334155] text-slate-100"

    with Column(gap=4, css_class="bg-[#0A0A0A] text-slate-100 p-4") as view:
        # 1. Header: stream name, time span, row count
        with Column(gap=1):
            with Row(gap=2, align="center", justify="between"):
                H3(f"Claims Ledger · {resolved_stream}", code=True)
                with Row(gap=2):
                    Badge(f"{row_count:,} rows", variant="secondary")
                    Badge(f"session: {sid}", variant="outline")
            Muted(f"Time span: {t_first} to {t_last}  |  Total readings: {row_count:,}", code=True)
            if demo_caption:
                with Alert(variant="warning"):
                    AlertTitle("Demo Case Note")
                    AlertDescription(demo_caption)

        # 2. Fixed note from verify_answer — always visible, never collapsed
        with Alert(variant="info"):
            AlertTitle("Provenance Scope")
            AlertDescription(fixed_note)

        # 3. Main stream chart
        with Card(css_class=card_cls):
            with CardHeader():
                CardTitle(f"Stream Overview · {resolved_stream}")
                CardDescription(
                    f"Full range {t_first} to {t_last} ({row_count:,} raw readings"
                    + (
                        f", plotted at {len(main_chart_rows)} points"
                        if len(main_chart_rows) < row_count
                        else ""
                    )
                    + ")"
                )
            with CardContent():
                LineChart(
                    data=main_chart_rows,
                    series=[
                        ChartSeries(
                            data_key="value",
                            label=resolved_stream,
                            color="#38bdf8",
                        )
                    ],
                    x_axis="t",
                    y_axis_label="Value",
                    height=240,
                    show_dots=False,
                    show_legend=False,
                    show_grid=True,
                )

        # 4. Answer panel
        with Card(css_class=card_cls):
            with CardHeader():
                CardTitle("Answer Text")
            with CardContent():
                Text(answer_text if answer_text else "(No answer text supplied.)")

        # 5. Claims table (one row per claim; click button to select and inspect certificate)
        with Card(css_class=card_cls):
            with CardHeader():
                CardTitle(f"Claims ({len(claim_results)})")
                CardDescription(
                    "Select a claim row to inspect its source-call certificates and exact query ranges below."
                )
            with CardContent():
                if not claim_results:
                    Muted("No structured claims were submitted.")
                else:
                    with Table():
                        with TableHeader():
                            with TableRow():
                                TableHead("Select")
                                TableHead("Value")
                                TableHead("How")
                                TableHead("Source Calls")
                                TableHead("Status")
                                TableHead("Recomputed")
                        with TableBody():
                            for idx, cr in enumerate(claim_results):
                                status_str = str(cr.get("status", "mismatch"))
                                src_list = cr.get("source_calls") or []
                                src_label = (
                                    ", ".join(f"#{cid}" for cid in src_list)
                                    if isinstance(src_list, list) and src_list
                                    else "—"
                                )
                                recomp_val = cr.get("recomputed")
                                recomp_str = (
                                    str(recomp_val)
                                    if recomp_val is not None
                                    else "—"
                                )
                                with TableRow():
                                    with TableCell():
                                        Button(
                                            f"Claim #{idx + 1}",
                                            size="sm",
                                            variant="outline",
                                            on_click=SetState("selected_claim", idx),
                                        )
                                    with TableCell():
                                        Text(str(cr.get("value", "—")), code=True)
                                    with TableCell():
                                        Text(str(cr.get("how", "—")), code=True)
                                    with TableCell():
                                        Text(src_label, code=True)
                                    with TableCell():
                                        Badge(status_str, variant=_status_badge_variant(status_str))
                                    with TableCell():
                                        if status_str == "mismatch":
                                            Text(f"recomputed: {recomp_str}", code=True)
                                        else:
                                            Text(recomp_str, code=True)

        # 6. Unclaimed numbers — separate warning section under exact heading "Numbers with no claim"
        with Card(css_class=card_cls):
            with CardHeader():
                CardTitle("Numbers with no claim")
            with CardContent():
                if unclaimed_numbers:
                    with Alert(variant="warning"):
                        AlertTitle("Unclaimed numeric values in answer text")
                        AlertDescription(
                            "The numbers below appear in the answer text without a matching structured claim: "
                            + ", ".join(str(n) for n in unclaimed_numbers)
                        )
                    with Row(gap=2):
                        for num in unclaimed_numbers:
                            Badge(str(num), variant="warning")
                else:
                    Muted("None detected in answer text.")

        # 7. Selected claim certificate + per-call range sub-chart(s)
        if claim_results:
            with Card(css_class=card_cls):
                with CardHeader():
                    CardTitle("Selected Claim Certificate & Source Call Ranges")
                    CardDescription(
                        "Stored ledger arguments, returned values, and dedicated sub-range charts for the selected claim."
                    )
                with CardContent():
                    for idx, cr in enumerate(claim_results):
                        cond_cls = If if idx == 0 else Elif
                        status_str = str(cr.get("status", "mismatch"))
                        src_list = cr.get("source_calls") if isinstance(cr.get("source_calls"), list) else []
                        with cond_cls(f"selected_claim == {idx}"):
                            with Column(gap=4):
                                with Row(gap=2, align="center", justify="between"):
                                    Text(
                                        f"Claim #{idx + 1}  |  value={cr.get('value')}  |  how={cr.get('how')}",
                                        code=True,
                                    )
                                    with Row(gap=2):
                                        Badge(status_str, variant=_status_badge_variant(status_str))
                                        if status_str == "mismatch" and cr.get("recomputed") is not None:
                                            Badge(
                                                f"recomputed: {cr.get('recomputed')}",
                                                variant="destructive",
                                            )

                                if cr.get("error"):
                                    with Alert(variant="warning"):
                                        AlertTitle("Verification Detail")
                                        AlertDescription(str(cr["error"]))

                                for raw_cid in src_list:
                                    try:
                                        cid_int = int(raw_cid)
                                        entry = active_ledger.get_call(sid, cid_int)
                                    except (TypeError, ValueError):
                                        cid_int = -1
                                        entry = None

                                    if entry is None:
                                        with Alert(variant="warning"):
                                            AlertTitle(f"Source Call #{raw_cid}")
                                            AlertDescription(
                                                f"Call #{raw_cid} is not present in session '{sid}' ledger."
                                            )
                                        continue

                                    ret_dict = entry.get("returned") or {}
                                    op_str = str(entry.get("op", "—"))
                                    call_t0 = entry.get("t_start")
                                    call_t1 = entry.get("t_end")
                                    call_thresh = entry.get("threshold")
                                    call_count = ret_dict.get("count")
                                    returned_str = _format_returned_value(ret_dict)

                                    with Card(css_class=card_cls):
                                        with CardHeader():
                                            with Row(gap=2, align="center", justify="between"):
                                                CardTitle(f"Call #{entry['call_id']} · op={op_str}")
                                                Badge(returned_str, variant="outline")
                                        with CardContent():
                                            with Column(gap=3):
                                                with Table():
                                                    with TableHeader():
                                                        with TableRow():
                                                            TableHead("Call ID")
                                                            TableHead("Op")
                                                            TableHead("t_start")
                                                            TableHead("t_end")
                                                            TableHead("Threshold")
                                                            TableHead("Count")
                                                            TableHead("Returned Value")
                                                    with TableBody():
                                                        with TableRow():
                                                            with TableCell():
                                                                Text(f"#{entry['call_id']}", code=True)
                                                            with TableCell():
                                                                Text(op_str, code=True)
                                                            with TableCell():
                                                                Text(
                                                                    str(call_t0) if call_t0 is not None else "None",
                                                                    code=True,
                                                                )
                                                            with TableCell():
                                                                Text(
                                                                    str(call_t1) if call_t1 is not None else "None",
                                                                    code=True,
                                                                )
                                                            with TableCell():
                                                                Text(
                                                                    str(call_thresh)
                                                                    if call_thresh is not None
                                                                    else "None",
                                                                    code=True,
                                                                )
                                                            with TableCell():
                                                                Text(
                                                                    _format_count_share(call_count, row_count),
                                                                    code=True,
                                                                )
                                                            with TableCell():
                                                                Text(returned_str, code=True)

                                                # Second chart of just [t_start, t_end] under the certificate
                                                sub_ts, sub_vals = _slice_stream_range(
                                                    timestamps, values, call_t0, call_t1
                                                )
                                                sub_rows = _downsample_chart_rows(
                                                    sub_ts,
                                                    sub_vals,
                                                    max_points=200,
                                                    compact_ticks=True,
                                                )
                                                if sub_rows:
                                                    Muted(
                                                        f"Query Range Slice for Call #{entry['call_id']}: "
                                                        f"{call_t0} to {call_t1} ({_format_count_share(len(sub_vals), row_count)})",
                                                        code=True,
                                                    )
                                                    LineChart(
                                                        data=sub_rows,
                                                        series=[
                                                            ChartSeries(
                                                                data_key="value",
                                                                label=f"Call #{entry['call_id']} ({op_str})",
                                                                color="#f59e0b",
                                                            )
                                                        ],
                                                        x_axis="t",
                                                        y_axis_label="Value",
                                                        height=180,
                                                        show_dots=False,
                                                        show_legend=False,
                                                        show_grid=True,
                                                    )
                                                else:
                                                    Muted(
                                                        f"No raw readings matched slice [{call_t0}, {call_t1}].",
                                                        code=True,
                                                    )

    return PrefabApp(
        view=view,
        state={"selected_claim": 0},
        title=f"Claims Ledger · {resolved_stream}",
        mode="dark",
        css_class="dark bg-[#0A0A0A] text-slate-100",
        css=[CLAIMS_LEDGER_CSS],
    )


def render_investigation_board(
    stream: str = bench_nab.DEFAULT_NAB_STREAM,
    session_id: str | None = None,
    *,
    ledger: CallLedger | None = None,
) -> PrefabApp | dict[str, Any]:
    """Render the read-only Prefab Investigation Board for interactive exact querying and pinning.

    - Reuses `bench_nab.load_nab_stream` (no hardcoded paths) and `bench_qa.build_windowed_gaussian_packet`
      for left-rail candidate detector flags.
    - When `session_id` is omitted or blank, generates a short readable id (`board-<6 hex>`)
      and displays it in the header.
    - Calls READ-ONLY server tools only (`exact_aggregate`, `pinned_summary`), explicitly passing
      the board's `session_id` so every UI-triggered query is logged in that session's ledger.
    - Never fakes chart brushing or range highlighting.
    """
    resolved_stream, timestamps, values, err = _resolve_stream_for_ledger(stream)
    if err is not None or resolved_stream is None or timestamps is None or values is None:
        return err or bench_nab.build_missing_nab_error(stream)

    cleaned_sid = (session_id or "").strip()
    sid = cleaned_sid if cleaned_sid else f"board-{secrets.token_hex(3)}"
    row_count = len(values)
    t_first = _format_ts_label(timestamps[0])
    t_last = _format_ts_label(timestamps[-1])
    main_chart_rows = _downsample_chart_rows(timestamps, values, max_points=240, compact_ticks=False)

    # Extract detector flags using existing bench_qa.build_windowed_gaussian_packet when stream is a NAB stream
    detector_windows: list[tuple[str, dict[str, Any]]] = []
    if not resolved_stream.startswith("preset:"):
        try:
            nab_st = bench_nab.load_nab_stream(resolved_stream)
            _, windows_by_id = bench_qa.build_windowed_gaussian_packet(nab_st)
            detector_windows = list(windows_by_id.items())
        except FileNotFoundError:
            detector_windows = []

    card_cls = "pf-card bg-[#111318] border border-[#334155] text-slate-100"

    with Column(gap=4, css_class="bg-[#0A0A0A] text-slate-100 p-4") as view:
        # 1. Header: stream, time span, rows, session id
        with Column(gap=1):
            with Row(gap=2, align="center", justify="between"):
                H3(f"Investigation Board · {resolved_stream}", code=True)
                with Row(gap=2):
                    Badge(f"{row_count:,} rows", variant="secondary")
                    Badge(f"session: {sid}", variant="outline")
            Muted(f"Time span: {t_first} to {t_last}  |  Total readings: {row_count:,}", code=True)

        # 2. Fixed VERIFICATION_NOTE — always visible
        with Alert(variant="info"):
            AlertTitle("Provenance Scope")
            AlertDescription(VERIFICATION_NOTE)

        # 3. Main workspace: Left rail (Detector flags) + Right workspace (Chart, Query bar, Pinned findings)
        with Grid(columns=["320px", 1], gap=4):
            # Left rail: Detector flags
            with Card(css_class=card_cls):
                with CardHeader():
                    CardTitle("Detector flags (not confirmed anomalies)")
                    CardDescription(
                        "Windowed Gaussian candidate ranges. Select a flag to populate t_start and t_end."
                    )
                with CardContent():
                    with Column(gap=2):
                        Button(
                            "Full stream range",
                            size="sm",
                            variant="outline",
                            on_click=[
                                SetState("t_start", t_first),
                                SetState("t_end", t_last),
                                SetState("selected_flag", ""),
                            ],
                        )
                        if not detector_windows:
                            Muted("No detector flags exceeded threshold on this stream.")
                        else:
                            for wid, win in detector_windows:
                                w_t0 = str(win["t0"])
                                w_t1 = str(win["t1"])
                                w_z = float(win["z_peak"])
                                w_dir = str(win["dir"])
                                w_dur = int(win["dur"])
                                with Card(css_class=card_cls):
                                    with CardContent():
                                        with Column(gap=1):
                                            with Row(gap=2, align="center", justify="between"):
                                                Badge(f"{wid} · z={w_z:+.2f}", variant="warning")
                                                Badge(f"{w_dir} · {w_dur} pts", variant="outline")
                                            Muted(f"{w_t0} to {w_t1}", code=True)
                                            Button(
                                                f"Use {wid} range",
                                                size="sm",
                                                variant="secondary",
                                                on_click=[
                                                    SetState("t_start", w_t0),
                                                    SetState("t_end", w_t1),
                                                    SetState("selected_flag", wid),
                                                ],
                                            )

            # Right column: Stream chart + Query bar + Pinned findings
            with Column(gap=4):
                # Stream chart
                with Card(css_class=card_cls):
                    with CardHeader():
                        CardTitle(f"Stream Overview · {resolved_stream}")
                        CardDescription(
                            f"Full range {t_first} to {t_last} ({row_count:,} raw readings"
                            + (
                                f", plotted at {len(main_chart_rows)} points"
                                if len(main_chart_rows) < row_count
                                else ""
                            )
                            + ")"
                        )
                    with CardContent():
                        LineChart(
                            data=main_chart_rows,
                            series=[
                                ChartSeries(
                                    data_key="value",
                                    label=resolved_stream,
                                    color="#38bdf8",
                                )
                            ],
                            x_axis="t",
                            y_axis_label="Value",
                            height=240,
                            show_dots=False,
                            show_legend=False,
                            show_grid=True,
                        )

                # Query bar (read-only exact_aggregate)
                with Card(css_class=card_cls):
                    with CardHeader():
                        CardTitle("Exact Query Bar")
                        CardDescription(
                            f"Runs read-only exact_aggregate on raw data and logs every call to session '{sid}'."
                        )
                    with CardContent():
                        with Column(gap=3):
                            with Grid(columns=2, gap=3):
                                with Column(gap=1):
                                    Label("t_start")
                                    t0_inp = Input(
                                        name="t_start",
                                        value=t_first,
                                        placeholder="YYYY-MM-DD HH:MM:SS",
                                    )
                                with Column(gap=1):
                                    Label("t_end")
                                    t1_inp = Input(
                                        name="t_end",
                                        value=t_last,
                                        placeholder="YYYY-MM-DD HH:MM:SS",
                                    )

                            with Grid(columns=2, gap=3):
                                with Column(gap=1):
                                    Label("op")
                                    op_sel = Select(name="op", value="median", placeholder="Select op...")
                                    with op_sel:
                                        for op_name in EXACT_AGG_OPS:
                                            SelectOption(op_name, value=op_name)
                                with Column(gap=1):
                                    Label("threshold (optional)")
                                    thresh_inp = Input(
                                        name="threshold",
                                        value="",
                                        placeholder="Required for count_above / crossings_above",
                                    )

                            with Row(gap=2, align="center", justify="between"):
                                Muted(f"Target session: {sid}", code=True)
                                Button(
                                    "Compute exact",
                                    variant="default",
                                    on_click=CallTool(
                                        "exact_aggregate",
                                        arguments={
                                            "stream": resolved_stream,
                                            "op": op_sel.rx,
                                            "t_start": t0_inp.rx,
                                            "t_end": t1_inp.rx,
                                            "threshold": thresh_inp.rx,
                                            "session_id": sid,
                                            "raise_on_error": True,
                                        },
                                        on_success=[
                                            SetState("query_error", ""),
                                            AppendState("pinned", RESULT),
                                            AppendState("pinned_ids", RESULT.call_id),
                                        ],
                                        on_error=SetState("query_error", ERROR),
                                    ),
                                )

                            with If("query_error"):
                                with Alert(variant="destructive"):
                                    AlertTitle("Query Error")
                                    AlertDescription("{{ query_error }}")

                # Pinned findings + Explain pinned findings
                with Card(css_class=card_cls):
                    with CardHeader():
                        with Row(gap=2, align="center", justify="between"):
                            with Column(gap=1):
                                CardTitle("Pinned Findings")
                                CardDescription(
                                    "Each pinned card comes directly from an exact_aggregate call in this session ledger."
                                )
                            Button(
                                "Explain pinned findings",
                                variant="secondary",
                                disabled=STATE.pinned.length() == 0,
                                on_click=CallTool(
                                    "pinned_summary",
                                    arguments={
                                        "session_id": sid,
                                        "call_ids": "{{ pinned_ids }}",
                                    },
                                    on_success=[
                                        SetState("query_error", ""),
                                        SetState("last_summary", RESULT.summary),
                                        SendMessage("{{ $result.summary }}"),
                                    ],
                                    on_error=SetState("query_error", ERROR),
                                ),
                            )
                    with CardContent():
                        with Column(gap=3):
                            with If(STATE.pinned.length() == 0):
                                Muted("No pinned findings yet. Pick a range or detector flag and click Compute exact.")
                            with Else():
                                with ForEach("pinned") as (idx, card):
                                    with Card(css_class=card_cls):
                                        with CardContent():
                                            with Column(gap=2):
                                                with Row(gap=2, align="center", justify="between"):
                                                    with Row(gap=2, align="center"):
                                                        Badge(f"Call #{card.call_id}", variant="info")
                                                        Badge(card.op, variant="outline")
                                                        Text(f"result={card.result}", code=True)
                                                    Button(
                                                        "Remove",
                                                        size="sm",
                                                        variant="ghost",
                                                        on_click=[
                                                            PopState("pinned", idx),
                                                            PopState("pinned_ids", idx),
                                                        ],
                                                    )
                                                Text(
                                                    f"Range: {card.t_start} to {card.t_end}",
                                                    code=True,
                                                )
                                                Muted(
                                                    f"Count: {card.count} of {row_count:,} ({card.share_pct}% of stream)",
                                                    code=True,
                                                )

                            with If("last_summary"):
                                with Card(css_class=card_cls):
                                    with CardHeader():
                                        CardTitle("Last Ledger Summary Sent")
                                    with CardContent():
                                        Text("{{ last_summary }}", code=True)

    return PrefabApp(
        view=view,
        state={
            "t_start": t_first,
            "t_end": t_last,
            "op": "median",
            "threshold": "",
            "selected_flag": "",
            "query_error": "",
            "pinned": [],
            "pinned_ids": [],
            "last_summary": "",
        },
        title=f"Investigation Board · {resolved_stream}",
        mode="dark",
        css_class="dark bg-[#0A0A0A] text-slate-100",
        css=[CLAIMS_LEDGER_CSS],
    )
