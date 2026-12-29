"""Scene 5 — What the Filter Does (sentence-cued Manim animation + 2 review stills).

Draws strictly from `adaptive_lab/remotion_trace.json` and `adaptive_lab/profiles.json`
via `data_loader.py`. Uses `Text` only (no LaTeX). Dark `#0A0A0A` canvas, constant
palette from `theme.py`.

Choreography (cued to per-sentence timestamps in `work/audio/durations.json`):
  - Surprise panel is never empty: threshold line (`NIS = 3.84`) is visible from start,
    and real low calm-tick NIS bars grow in lockstep under the threshold line as the
    stream draws progressively left to right.
  - Calm ticks fade to muted grey as they are dropped locally (`0 tok`); the drift
    header fills in during slow drift.
  - On the spike sentence, W1 and W2 erupt across the threshold line in terminal green.
  - Continuous shape transform (no hard cut): chart morphs into the Raw Stream card +
    NIS Gate while the drift header and green W1/W2 windows physically lift out and
    transform into the Stage-2 Compact Packet rows.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    FadeTransform,
    GrowFromEdge,
    Line,
    Rectangle,
    ReplacementTransform,
    Scene,
    VGroup,
    VMobject,
)

from data_loader import load_scene5_trace
from theme import (
    BG_COLOR,
    BORDER_COLOR,
    COLOR_DROPPED,
    COLOR_GATE,
    COLOR_KALMAN,
    COLOR_PACKET,
    COLOR_ZERO,
    GRID_COLOR,
    SURFACE_ALT,
    SURFACE_COLOR,
    TEXT_DIM,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    make_card,
    make_header,
    make_method_legend,
    txt,
)

COLOR_RAW_ACTIVE = "#94A3B8"
COLOR_NIS_CALM_ACTIVE = "#64748B"


class CueClock:
    """Tracks exact animation time against sentence start timestamps."""

    def __init__(self, scene: Scene) -> None:
        self.scene = scene
        self.t = 0.0

    def wait_until(self, target_t: float) -> None:
        dt = target_t - self.t
        if dt > 0.02:
            self.scene.wait(dt)
            self.t += dt

    def play(self, *anims: Any, run_time: float = 1.0, **kwargs: Any) -> None:
        rt = max(0.05, float(run_time))
        self.scene.play(*anims, run_time=rt, **kwargs)
        self.t += rt


def _map_xy(
    x_val: float,
    y_val: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    left: float,
    right: float,
    bottom: float,
    top: float,
) -> np.ndarray:
    fx = (x_val - x_min) / max(1e-9, x_max - x_min)
    fy = (y_val - y_min) / max(1e-9, y_max - y_min)
    fy = max(0.0, min(1.0, fy))
    return np.array([left + fx * (right - left), bottom + fy * (top - bottom), 0.0])


def _load_scene5_sentences() -> tuple[list[dict[str, Any]], float]:
    p = Path(__file__).resolve().parent / "work" / "audio" / "durations.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        sc = d.get("scenes", {}).get("5")
        if sc and sc.get("sentences"):
            return sc["sentences"], float(sc["duration_sec"])
    # Fallback synthetic timings if audio hasn't been synthesized yet
    starts = [0.0, 5.0, 8.0, 15.3, 22.1, 30.0, 35.2, 44.7, 51.0, 52.4]
    ends = starts[1:] + [55.2]
    return (
        [{"index": i, "start_sec": s, "end_sec": e, "duration_sec": e - s, "text": f"S{i}"}
         for i, (s, e) in enumerate(zip(starts, ends))],
        55.2,
    )


def _segment_polyline(coords: list[np.ndarray], color: str, width: float, opacity: float = 0.9) -> VMobject:
    m = VMobject(color=color, stroke_width=width, stroke_opacity=opacity)
    m.set_points_as_corners(coords)
    return m


def build_gate_components(trace: dict[str, Any]) -> dict[str, Any]:
    """Build granular Scene 5 Part A components (reused by both Still01 and Scene5Filter)."""
    pts = trace["points"]
    wins = trace["windows"]
    meta = trace["meta"]

    header = make_header(
        "What the Filter Does — Innovation Gate",
        f"250 sequential ticks (synthetic demo stream)  ·  gate opens when surprise (NIS) exceeds {meta['nis_threshold']:.2f}",
    )
    synth_lbl = txt("synthetic demo stream", size=12.5, color=TEXT_MUTED, mono=True)
    synth_pill = make_card(synth_lbl.width + 0.24, 0.34, fill=SURFACE_ALT, stroke=BORDER_COLOR, stroke_width=1.1, radius=0.07)
    synth_badge = VGroup(synth_pill, synth_lbl).to_corner(UP + RIGHT, buff=0.40)

    legend = make_method_legend(
        [
            ("Raw readings (calm = dropped)", COLOR_DROPPED),
            ("Kalman estimate", COLOR_KALMAN),
            ("Gate open (kept surprise)", COLOR_GATE),
        ],
        font_size=13.5,
    )
    legend.move_to([1.95, 2.38, 0])

    left_x, right_x = -5.85, 6.25
    top_bottom, top_top = -0.15, 2.02
    bot_bottom, bot_top = -2.62, -0.78

    t_vals = [float(p["t"]) for p in pts]
    t_min, t_max = min(t_vals), max(t_vals)
    y_all = [float(p["raw"]) for p in pts] + [float(p["adaptive"]) for p in pts]
    y_min = math.floor(min(y_all) / 5.0) * 5.0 - 2.0
    y_max = math.ceil(max(y_all) / 5.0) * 5.0 + 3.0

    axes_group = VGroup()
    top_box = Rectangle(
        width=right_x - left_x,
        height=top_top - top_bottom,
        fill_color=SURFACE_ALT,
        fill_opacity=0.65,
        stroke_color=GRID_COLOR,
        stroke_width=1.2,
    ).move_to([(left_x + right_x) / 2, (top_bottom + top_top) / 2, 0])
    bot_box = Rectangle(
        width=right_x - left_x,
        height=bot_top - bot_bottom,
        fill_color=SURFACE_ALT,
        fill_opacity=0.65,
        stroke_color=GRID_COLOR,
        stroke_width=1.2,
    ).move_to([(left_x + right_x) / 2, (bot_bottom + bot_top) / 2, 0])
    axes_group.add(top_box, bot_box)

    for yv in [20, 30, 40]:
        if y_min <= yv <= y_max:
            yp = _map_xy(t_min, yv, t_min, t_max, y_min, y_max, left_x, right_x, top_bottom, top_top)[1]
            axes_group.add(
                Line([left_x, yp, 0], [right_x, yp, 0], color=GRID_COLOR, stroke_width=0.9),
                txt(f"{yv}", size=13, color=TEXT_DIM, mono=True).move_to([left_x - 0.34, yp, 0]),
            )

    axes_group.add(
        txt("Signal & Running Estimate", size=14, color=TEXT_SECONDARY, weight="BOLD").move_to(
            [left_x + 1.35, top_top + 0.17, 0]
        ),
        txt("Token Gate Strip — Surprise Score (log NIS)", size=14, color=TEXT_SECONDARY, weight="BOLD").move_to(
            [left_x + 2.15, bot_top + 0.17, 0]
        ),
    )

    for tv in [0, 50, 100, 150, 200, 250]:
        xp = _map_xy(min(tv, t_max), 0, t_min, t_max, 0, 1, left_x, right_x, bot_bottom, bot_top)[0]
        axes_group.add(
            Line([xp, bot_bottom, 0], [xp, bot_bottom - 0.08, 0], color=BORDER_COLOR, stroke_width=1.2),
            txt(f"t={tv}", size=12, color=TEXT_DIM, mono=True).move_to([xp, bot_bottom - 0.24, 0]),
        )

    # Threshold line (always shown from the start so surprise panel is never empty!)
    nis_thr = float(meta["nis_threshold"])
    log_max = math.log1p(max(float(p["nis"]) for p in pts) * 1.15)
    thr_y = _map_xy(
        t_min, math.log1p(nis_thr), t_min, t_max, 0.0, log_max, left_x, right_x, bot_bottom, bot_top
    )[1]
    thr_line = DashedLine(
        [left_x, thr_y, 0], [right_x, thr_y, 0], color=COLOR_ZERO, stroke_width=1.5, dash_length=0.10
    )
    thr_lbl = txt(f"threshold NIS = {nis_thr:.2f}", size=12, color=COLOR_ZERO, mono=True).move_to(
        [right_x - 1.35, thr_y + 0.16, 0]
    )
    threshold_group = VGroup(thr_line, thr_lbl)

    # Precompute coordinates for every tick
    raw_coords = [
        _map_xy(float(p["t"]), float(p["raw"]), t_min, t_max, y_min, y_max, left_x, right_x, top_bottom, top_top)
        for p in pts
    ]
    est_coords = [
        _map_xy(float(p["t"]), float(p["adaptive"]), t_min, t_max, y_min, y_max, left_x, right_x, top_bottom, top_top)
        for p in pts
    ]

    # Build real-NIS bars (calm ticks show real low NIS under threshold; kept ticks shoot above!)
    bar_w = (right_x - left_x) / len(pts) * 0.85

    def make_nis_bar(p: dict[str, Any], *, calm_color: str = COLOR_DROPPED, calm_real_height: bool = True) -> Rectangle:
        xp = _map_xy(float(p["t"]), 0, t_min, t_max, 0, 1, left_x, right_x, bot_bottom, bot_top)[0]
        if p.get("kept"):
            yp = _map_xy(
                float(p["t"]), math.log1p(float(p["nis"])),
                t_min, t_max, 0.0, log_max, left_x, right_x, bot_bottom, bot_top,
            )[1]
            h = max(0.06, yp - bot_bottom)
            return Rectangle(
                width=max(bar_w, 0.055),
                height=h,
                fill_color=COLOR_GATE,
                fill_opacity=0.95,
                stroke_width=0,
            ).move_to([xp, bot_bottom + h / 2, 0])
        if calm_real_height:
            # Cap strictly below threshold so calm ticks visually stay under the red line
            nis_c = min(float(p["nis"]), nis_thr * 0.85)
            yp = _map_xy(
                float(p["t"]), math.log1p(nis_c),
                t_min, t_max, 0.0, log_max, left_x, right_x, bot_bottom, bot_top,
            )[1]
            h = max(0.045, yp - bot_bottom)
        else:
            h = 0.05
        return Rectangle(
            width=max(bar_w, 0.032),
            height=h,
            fill_color=calm_color,
            fill_opacity=0.78,
            stroke_width=0,
        ).move_to([xp, bot_bottom + h / 2, 0])

    # Segment indices:
    #   calm1: 0..59 (calm baseline)
    #   w1:    60..62 (spike 1 at t=61..62)
    #   drift: 63..129 (slow upward drift)
    #   w2:    130..132 (step shift at t=131..132)
    #   plat:  133..249 (calm high plateau)
    def build_seg(idx_range: range, *, raw_col: str, dot_col: str, dot_r: float, nis_col: str, real_h: bool = True):
        r_line = _segment_polyline([raw_coords[i] for i in idx_range], raw_col, 1.6, 0.88)
        e_line = _segment_polyline([est_coords[i] for i in idx_range], COLOR_KALMAN, 2.6, 1.0)
        dots = VGroup(*[Dot(raw_coords[i], radius=dot_r, color=dot_col, fill_opacity=0.85) for i in idx_range])
        bars = VGroup(*[make_nis_bar(pts[i], calm_color=nis_col, calm_real_height=real_h) for i in idx_range])
        return r_line, e_line, dots, bars

    # Two window highlight bands + callout pills kept separate from compact spike markers
    # so bands & old labels can fade out cleanly BEFORE the packet card titles appear!
    win_labels = ["W1: 1-tick spike", "W2: step shift"]
    win_groups: list[VGroup] = []
    win_bands_and_labels: list[VGroup] = []
    win_spikes: list[VGroup] = []
    win_callouts: list[VGroup] = []
    for idx, w in enumerate(wins):
        x0 = _map_xy(float(w["t_start"]) - 1.2, 0, t_min, t_max, 0, 1, left_x, right_x, bot_bottom, top_top)[0]
        x1 = _map_xy(float(w["t_end"]) + 1.2, 0, t_min, t_max, 0, 1, left_x, right_x, bot_bottom, top_top)[0]
        band_w = max(0.18, x1 - x0)
        cx = (x0 + x1) / 2
        band = Rectangle(
            width=band_w,
            height=top_top - bot_bottom,
            fill_color=COLOR_GATE,
            fill_opacity=0.11,
            stroke_color=COLOR_GATE,
            stroke_width=1.0,
            stroke_opacity=0.55,
        ).move_to([cx, (top_top + bot_bottom) / 2, 0])

        tag_txt = win_labels[idx] if idx < len(win_labels) else f"W{idx + 1}"
        tag = txt(
            f"{tag_txt} (NIS {w['peak_nis']:.0f})",
            size=12.5,
            color=COLOR_GATE,
            weight="BOLD",
            mono=True,
        )
        tag_bg = make_card(tag.width + 0.22, 0.29, fill=BG_COLOR, stroke=COLOR_GATE, stroke_width=1.0, radius=0.06)
        callout = VGroup(tag_bg, tag).move_to([cx + tag_bg.width / 2 + 0.22, top_top - 0.19, 0])

        win_dots = VGroup(
            *[Dot(raw_coords[i], radius=0.055, color=COLOR_GATE)
              for i, p in enumerate(pts)
              if p.get("kept") and float(w["t_start"]) <= float(p["t"]) <= float(w["t_end"])]
        )
        win_bars = VGroup(
            *[make_nis_bar(p)
              for p in pts
              if p.get("kept") and float(w["t_start"]) <= float(p["t"]) <= float(w["t_end"])]
        )
        win_callouts.append(callout)
        win_bands_and_labels.append(VGroup(band, callout))
        win_spikes.append(VGroup(win_dots, win_bars))
        win_groups.append(VGroup(band, win_dots, win_bars, callout))

    # Drift-safe header pill at bottom
    kept_n = sum(1 for p in pts if p.get("kept"))
    dropped_n = len(pts) - kept_n
    start_est = float(pts[0]["adaptive"])
    end_est = float(pts[-1]["adaptive"])
    net_drift = float(meta["net_drift"])

    drift_bar = make_card(12.10, 0.52, fill=SURFACE_COLOR, stroke=BORDER_COLOR, stroke_width=1.2, radius=0.09)
    drift_bar.move_to([0.20, -3.32, 0])
    drift_left = txt(
        f"Drift header (kept): start {start_est:.1f} → end {end_est:.1f} (net {net_drift:+.1f})",
        size=12.5,
        color=COLOR_PACKET,
        mono=True,
    )
    drift_right = txt(
        f"{dropped_n} calm dropped (0 tok) · {kept_n} kept in {len(wins)} windows",
        size=12.5,
        color=TEXT_SECONDARY,
        mono=True,
    )
    drift_left.move_to([drift_bar.get_left()[0] + drift_left.width / 2 + 0.26, -3.32, 0])
    drift_right.move_to([drift_bar.get_right()[0] - drift_right.width / 2 - 0.26, -3.32, 0])
    drift_div = Line([0.52, -3.48, 0], [0.52, -3.16, 0], color=BORDER_COLOR, stroke_width=1.2)

    return {
        "header": header,
        "synth_badge": synth_badge,
        "legend": legend,
        "axes": axes_group,
        "threshold": threshold_group,
        "raw_coords": raw_coords,
        "est_coords": est_coords,
        "pts": pts,
        "build_seg": build_seg,
        "make_nis_bar": make_nis_bar,
        "win_groups": win_groups,
        "win_bands_and_labels": win_bands_and_labels,
        "win_spikes": win_spikes,
        "win_callouts": win_callouts,
        "drift_bar": drift_bar,
        "drift_left": drift_left,
        "drift_div": drift_div,
        "drift_right": drift_right,
    }


def build_packet_components(trace: dict[str, Any]) -> dict[str, Any]:
    """Build granular Scene 5 Part B components (reused by Still02 and Scene5Filter morph)."""
    pts = trace["points"]
    wins = trace["windows"]
    meta = trace["meta"]
    real_tok = trace.get("real_demo_tokens")

    header = make_header(
        "From 250 Raw Readings to a Compact Packet",
        "Synthetic demo stream  ·  merge adjacent spikes, fold overflow, strip repeated JSON keys",
    )
    synth_lbl = txt("synthetic demo stream", size=12.5, color=TEXT_MUTED, mono=True)
    synth_pill = make_card(synth_lbl.width + 0.24, 0.34, fill=SURFACE_ALT, stroke=BORDER_COLOR, stroke_width=1.1, radius=0.07)
    synth_badge = VGroup(synth_pill, synth_lbl).to_corner(UP + RIGHT, buff=0.40)

    # Left card: Raw Telemetry Stream
    left_card = make_card(4.55, 3.85, fill=SURFACE_COLOR, stroke=BORDER_COLOR, stroke_width=1.3)
    left_card.move_to([-4.22, 0.32, 0])
    left_title = txt("Raw Telemetry Stream (250 rows)", size=15.5, color=TEXT_SECONDARY, weight="BOLD")
    left_title.move_to([left_card.get_left()[0] + left_title.width / 2 + 0.22, left_card.get_top()[1] - 0.32, 0])

    sample_rows = [
        ("t=000  val=20.24  nis=0.00   drop", TEXT_DIM),
        ("t=001  val=19.81  nis=0.14   drop", TEXT_DIM),
        ("  ...  59 calm ticks dropped ...", TEXT_DIM),
        (f"t=061  val={wins[0]['raw_peak']:.2f}  nis={wins[0]['peak_nis']:.1f}  KEEP", COLOR_GATE),
        ("t=062  val=19.95  nis=18.4   KEEP", COLOR_GATE),
        ("  ...  68 drift ticks dropped ...", TEXT_DIM),
        (f"t=131  val={wins[1]['raw_peak']:.2f}  nis={wins[1]['peak_nis']:.1f}  KEEP", COLOR_GATE),
        ("t=132  val=41.98  nis=44.2   KEEP", COLOR_GATE),
        ("  ...  117 plateau ticks dropped ...", TEXT_DIM),
        ("t=249  val=42.10  nis=0.08   drop", TEXT_DIM),
    ]
    raw_lines = VGroup(*[txt(s, size=12.5, color=c, mono=True) for s, c in sample_rows]).arrange(
        DOWN, aligned_edge=LEFT, buff=0.13
    )
    raw_lines.move_to([left_card.get_left()[0] + raw_lines.width / 2 + 0.22, 0.08, 0])
    left_group = VGroup(left_card, left_title, raw_lines)

    # Center funnel
    gate_pill = make_card(1.65, 0.95, fill=SURFACE_ALT, stroke=COLOR_GATE, stroke_width=1.8, radius=0.12)
    gate_pill.move_to([-0.68, 0.32, 0])
    gate_txt = VGroup(
        txt("NIS GATE", size=13.5, color=COLOR_GATE, weight="BOLD", mono=True),
        txt("debounce +", size=11.5, color=TEXT_SECONDARY, mono=True),
        txt("compact codec", size=11.5, color=TEXT_SECONDARY, mono=True),
    ).arrange(DOWN, buff=0.05).move_to(gate_pill)
    arr1 = Arrow(
        left_card.get_right(), gate_pill.get_left(), buff=0.08, color=COLOR_GATE, stroke_width=2.6,
        max_tip_length_to_length_ratio=0.35,
    )

    # Right card: Stage-2 Compact Packet
    right_card = make_card(5.85, 4.05, fill=SURFACE_COLOR, stroke=COLOR_PACKET, stroke_width=1.6)
    right_card.move_to([3.58, 0.28, 0])
    arr2 = Arrow(
        gate_pill.get_right(), right_card.get_left(), buff=0.08, color=COLOR_PACKET, stroke_width=2.6,
        max_tip_length_to_length_ratio=0.35,
    )
    right_title = txt("Stage-2 Compact Packet", size=15.5, color=COLOR_PACKET, weight="BOLD")
    right_title.move_to([right_card.get_left()[0] + right_title.width / 2 + 0.22, right_card.get_top()[1] - 0.30, 0])

    start_est = float(pts[0]["adaptive"])
    end_est = float(pts[-1]["adaptive"])
    pkt_specs = [
        (
            f"DRIFT start={start_est:.1f} end={end_est:.1f} net={meta['net_drift']:+.1f} | KEPT={meta['returned_surprises']}/{meta['total_surprises']}",
            COLOR_PACKET,
        ),
        ("WIN t0,t1,tp,raw,exp,nis,dur", TEXT_MUTED),
        (
            f"W1  {wins[0]['t_start']:.0f},{wins[0]['t_end']:.0f},{wins[0]['t_peak']:.0f},"
            f"{wins[0]['raw_peak']:.1f},{wins[0]['expected_at_peak']:.1f},{wins[0]['peak_nis']:.0f},{wins[0]['duration_points']}",
            COLOR_GATE,
        ),
        (
            f"W2  {wins[1]['t_start']:.0f},{wins[1]['t_end']:.0f},{wins[1]['t_peak']:.0f},"
            f"{wins[1]['raw_peak']:.1f},{wins[1]['expected_at_peak']:.1f},{wins[1]['peak_nis']:.0f},{wins[1]['duration_points']}",
            COLOR_GATE,
        ),
        ("OVERFLOW count=0  (extra windows fold here)", TEXT_SECONDARY),
    ]
    pkt_lines = VGroup(*[txt(s, size=12, color=c, mono=True) for s, c in pkt_specs]).arrange(
        DOWN, aligned_edge=LEFT, buff=0.12
    )
    pkt_lines.move_to([right_card.get_left()[0] + pkt_lines.width / 2 + 0.22, 1.06, 0])

    # Payload size bars
    mass_title = txt("Payload Size (estimated tokens)", size=13, color=TEXT_SECONDARY, weight="BOLD")
    mass_title.move_to([right_card.get_left()[0] + mass_title.width / 2 + 0.22, -0.06, 0])

    raw_tok = int(meta["raw_tokens_est"])
    csv_tok = int(meta["csv_raw_tokens_est"])
    cmp_tok = int(meta["compact_tokens_est"])
    max_bar_w = 2.85
    bar_x0 = right_card.get_left()[0] + 1.48

    mass_item_groups: list[VGroup] = []
    for i, (lbl, val, col) in enumerate([
        ("Raw JSON", raw_tok, "#475569"),
        ("Raw CSV", csv_tok, COLOR_DROPPED),
        ("Compact", cmp_tok, COLOR_GATE),
    ]):
        yc = -0.39 - i * 0.31
        w = max(0.10, max_bar_w * (val / max(1, raw_tok)))
        l_obj = txt(lbl, size=12, color=TEXT_SECONDARY, mono=True)
        l_obj.move_to([bar_x0 - 0.14 - l_obj.width / 2, yc, 0])
        bar = Rectangle(width=w, height=0.19, fill_color=col, fill_opacity=0.95, stroke_width=0)
        bar.move_to([bar_x0 + w / 2, yc, 0])
        v_obj = txt(f"{val:,} tok", size=12, color=col if col == COLOR_GATE else TEXT_MUTED, mono=True)
        v_obj.move_to([bar_x0 + w + 0.14 + v_obj.width / 2, yc, 0])
        mass_item_groups.append(VGroup(l_obj, bar, v_obj))

    real_note = None
    if real_tok:
        real_note = txt(
            f"real traffic stream in the demo: {real_tok['raw_tokens_est']:,} → {real_tok['compact_tokens_est']:,} tokens",
            size=11.5,
            color=COLOR_PACKET,
            mono=True,
        )
        real_note.move_to([right_card.get_left()[0] + real_note.width / 2 + 0.22, -1.44, 0])

    # Bottom question banner
    q_card = make_card(12.80, 0.72, fill=SURFACE_ALT, stroke=COLOR_PACKET, stroke_width=1.4, radius=0.10)
    q_card.move_to([0.0, -2.78, 0])
    q_txt_part1 = txt("It looks tidy on paper.", size=19, color=TEXT_PRIMARY, weight="BOLD").move_to(q_card)
    q_txt_full = txt(
        "It looks tidy on paper.  Does it help a language model answer questions?",
        size=19,
        color=TEXT_PRIMARY,
        weight="BOLD",
    ).move_to(q_card)

    return {
        "header": header,
        "synth_badge": synth_badge,
        "left_group": left_group,
        "funnel_group": VGroup(gate_pill, gate_txt, arr1, arr2),
        "right_shell": VGroup(right_card, right_title),
        "pkt_drift": pkt_lines[0],
        "pkt_win_hdr": pkt_lines[1],
        "pkt_w1": pkt_lines[2],
        "pkt_w2": pkt_lines[3],
        "pkt_overflow": pkt_lines[4],
        "mass_title": mass_title,
        "mass_items": mass_item_groups,
        "real_note": real_note,
        "q_card": q_card,
        "q_txt_part1": q_txt_part1,
        "q_txt_full": q_txt_full,
    }


class Scene5Filter(Scene):
    """Full sentence-cued Scene 5 animation (zero empty panels, zero hard cuts)."""

    def construct(self) -> None:
        self.camera.background_color = BG_COLOR
        trace = load_scene5_trace()
        sents, total_dur = _load_scene5_sentences()
        clk = CueClock(self)

        g = build_gate_components(trace)
        p = build_packet_components(trace)

        def s_start(idx: int) -> float:
            return float(sents[idx]["start_sec"])

        # ------------------------------------------------------------------
        # S00: "What is the filter doing between a noisy stream and a language model?"
        # Show header, synthetic badge, legend, BOTH panels, AND threshold line immediately!
        # ------------------------------------------------------------------
        clk.play(
            FadeIn(g["header"]),
            FadeIn(g["synth_badge"]),
            FadeIn(g["legend"]),
            FadeIn(g["axes"]),
            FadeIn(g["threshold"]),
            run_time=1.3,
        )

        # Build chronological stream segments (calm1, drift, plateau)
        r_calm1, e_calm1, d_calm1, b_calm1 = g["build_seg"](
            range(0, 60), raw_col=COLOR_RAW_ACTIVE, dot_col=COLOR_RAW_ACTIVE, dot_r=0.025,
            nis_col=COLOR_NIS_CALM_ACTIVE, real_h=True,
        )
        r_w1_conn = _segment_polyline([g["raw_coords"][i] for i in range(59, 64)], "#475569", 1.6, 0.85)
        e_w1_conn = _segment_polyline([g["est_coords"][i] for i in range(59, 64)], COLOR_KALMAN, 2.6, 1.0)

        r_drift, e_drift, d_drift, b_drift = g["build_seg"](
            range(63, 130), raw_col=COLOR_RAW_ACTIVE, dot_col=COLOR_RAW_ACTIVE, dot_r=0.025,
            nis_col=COLOR_NIS_CALM_ACTIVE, real_h=True,
        )
        r_w2_conn = _segment_polyline([g["raw_coords"][i] for i in range(129, 134)], "#475569", 1.6, 0.85)
        e_w2_conn = _segment_polyline([g["est_coords"][i] for i in range(129, 134)], COLOR_KALMAN, 2.6, 1.0)

        r_plat, e_plat, d_plat, b_plat = g["build_seg"](
            range(133, len(g["pts"])), raw_col="#475569", dot_col=COLOR_DROPPED, dot_r=0.022,
            nis_col=COLOR_DROPPED, real_h=True,
        )

        # Show first 15 calm ticks gently during S00 so the surprise panel is ALREADY populated
        r_seed, e_seed, d_seed, b_seed = g["build_seg"](
            range(0, 15), raw_col=COLOR_RAW_ACTIVE, dot_col=COLOR_RAW_ACTIVE, dot_r=0.025,
            nis_col=COLOR_NIS_CALM_ACTIVE, real_h=True,
        )
        clk.play(Create(r_seed), FadeIn(d_seed), Create(b_seed), run_time=1.8)
        clk.wait_until(s_start(1))

        # ------------------------------------------------------------------
        # S01: "Readings arrive one tick at a time."
        # Progressive left-to-right arrival of calm baseline + low NIS bars under threshold
        # ------------------------------------------------------------------
        r_calm1_rest, e_calm1_rest, d_calm1_rest, b_calm1_rest = g["build_seg"](
            range(14, 60), raw_col=COLOR_RAW_ACTIVE, dot_col=COLOR_RAW_ACTIVE, dot_r=0.025,
            nis_col=COLOR_NIS_CALM_ACTIVE, real_h=True,
        )
        clk.play(
            Create(r_calm1_rest),
            Create(d_calm1_rest),
            Create(b_calm1_rest),
            run_time=max(1.8, s_start(2) - clk.t - 0.15),
        )
        clk.wait_until(s_start(2))

        # ------------------------------------------------------------------
        # S02: "Each step predicts the next value and scores how surprising the new reading is..."
        # Violet Kalman estimate traces smoothly left-to-right following the stream
        # ------------------------------------------------------------------
        clk.play(Create(e_calm1), run_time=2.6)
        # Pulse low calm NIS bars subtly cyan to show scoring against threshold
        all_calm1_bars = VGroup(b_seed, b_calm1_rest)
        clk.play(all_calm1_bars.animate.set_fill(COLOR_PACKET, opacity=0.75), run_time=1.2)
        clk.wait_until(s_start(3))

        # ------------------------------------------------------------------
        # S03: "When readings stay calm, the gate stays closed, and those points are dropped locally at zero tokens."
        # Fade calm ticks & calm NIS bars to dark muted grey as they are dropped; show drop counter
        # ------------------------------------------------------------------
        all_calm1_raw = VGroup(r_seed, r_calm1_rest)
        all_calm1_dots = VGroup(d_seed, d_calm1_rest)
        clk.play(
            all_calm1_raw.animate.set_stroke("#475569", opacity=0.70),
            all_calm1_dots.animate.set_fill(COLOR_DROPPED, opacity=0.65),
            all_calm1_bars.animate.set_fill(COLOR_DROPPED, opacity=0.55),
            FadeIn(g["drift_bar"]),
            FadeIn(g["drift_div"]),
            FadeIn(g["drift_right"]),
            run_time=2.4,
        )
        clk.wait_until(s_start(4))

        # ------------------------------------------------------------------
        # S04: "A small header still tracks the starting estimate, current estimate, and net drift..."
        # Draw slow drift region (t=63..129) with calm low-NIS bars staying under threshold
        # while the drift header fills in (`start 20.2 -> end 42.1 (net +21.9)`)
        # ------------------------------------------------------------------
        clk.play(
            Create(r_drift),
            Create(d_drift),
            Create(b_drift),
            run_time=2.4,
        )
        clk.play(
            Create(e_drift),
            FadeIn(g["drift_left"]),
            run_time=2.0,
        )
        # Fade calm drift dots/bars to muted grey as they remain below threshold
        clk.play(
            r_drift.animate.set_stroke("#475569", opacity=0.70),
            d_drift.animate.set_fill(COLOR_DROPPED, opacity=0.65),
            b_drift.animate.set_fill(COLOR_DROPPED, opacity=0.55),
            run_time=1.2,
        )
        clk.wait_until(s_start(5))

        # ------------------------------------------------------------------
        # S05: "When a sudden jump hits, surprise crosses the threshold and opens the gate."
        # Both spikes erupt across the red threshold line in terminal green + plateau sweeps to t=250
        # ------------------------------------------------------------------
        clk.play(
            Create(r_w1_conn),
            Create(e_w1_conn),
            FadeIn(g["win_bands_and_labels"][0]),
            FadeIn(g["win_spikes"][0]),
            run_time=1.5,
        )
        clk.play(
            Create(r_w2_conn),
            Create(e_w2_conn),
            FadeIn(g["win_bands_and_labels"][1]),
            FadeIn(g["win_spikes"][1]),
            run_time=1.5,
        )
        clk.play(
            Create(r_plat),
            Create(e_plat),
            FadeIn(d_plat),
            Create(b_plat),
            run_time=max(1.2, s_start(6) - clk.t - 0.15),
        )
        clk.wait_until(s_start(6))

        # ------------------------------------------------------------------
        # S06: "Adjacent spikes merge into one window ranked by peak surprise, and extra windows
        #       fold into an overflow summary instead of vanishing."
        # CLEAN 3-STEP MORPH (zero overlapping text!):
        #   Step 1: Fade out old green bands + old window label pills + legend + drift extras BEFORE card titles appear!
        #   Step 2: Transform header + chart axes into left Raw Telemetry card + NIS GATE + right Packet shell.
        #   Step 3: Lift compact green spike markers & drift header into packet DRIFT/W1/W2 rows, then fade in WIN header.
        # ------------------------------------------------------------------
        chart_bg_stuff = VGroup(
            g["axes"],
            g["threshold"],
            all_calm1_raw,
            all_calm1_dots,
            all_calm1_bars,
            e_calm1,
            r_w1_conn,
            e_w1_conn,
            r_drift,
            d_drift,
            b_drift,
            e_drift,
            r_w2_conn,
            e_w2_conn,
            r_plat,
            d_plat,
            b_plat,
            e_plat,
        )
        old_overlays = VGroup(
            g["legend"],
            g["win_bands_and_labels"][0],
            g["win_bands_and_labels"][1],
            g["drift_bar"],
            g["drift_div"],
            g["drift_right"],
        )

        # Keep all packet contents cleanly above the card shell
        g["drift_left"].set_z_index(10)
        g["win_spikes"][0].set_z_index(10)
        g["win_spikes"][1].set_z_index(10)
        p["pkt_drift"].set_z_index(10)
        p["pkt_win_hdr"].set_z_index(10)
        p["pkt_w1"].set_z_index(10)
        p["pkt_w2"].set_z_index(10)
        p["pkt_overflow"].set_z_index(10)
        p["mass_title"].set_z_index(10)
        for item in p["mass_items"]:
            item.set_z_index(10)
        if p["real_note"] is not None:
            p["real_note"].set_z_index(10)
        p["right_shell"].set_z_index(0)

        # Step 1 (~34.6 -> 35.6s): Fade out old green bands, old window labels, and chart axes cleanly BEFORE card titles appear!
        clk.play(
            FadeOut(old_overlays),
            FadeOut(chart_bg_stuff),
            FadeOut(g["header"]),
            run_time=0.95,
        )

        # Step 2 (~35.6 -> 36.8s): Cleanly reveal new header, Raw Telemetry card, NIS GATE, and empty Packet card shell
        # (green spike shapes and drift header remain cleanly visible on canvas ready to lift into the packet!)
        clk.play(
            FadeIn(p["header"]),
            FadeIn(p["left_group"], shift=RIGHT * 0.20),
            FadeIn(p["funnel_group"]),
            FadeIn(p["right_shell"]),
            run_time=1.05,
        )

        # Step 3 (~36.8 -> 38.4s): Smoothly lift & glide drift header and green spike shapes into packet rows (zero glyph warp!)
        clk.play(
            FadeTransform(g["drift_left"], p["pkt_drift"]),
            FadeTransform(g["win_spikes"][0], p["pkt_w1"]),
            FadeTransform(g["win_spikes"][1], p["pkt_w2"]),
            run_time=1.45,
        )
        # Fade in WIN column header right after W1/W2 land so zero text ever overlaps in flight!
        clk.play(FadeIn(p["pkt_win_hdr"]), run_time=0.45)

        # Reveal OVERFLOW line as narration mentions overflow summary
        clk.wait_until(min(s_start(7) - 1.2, clk.t + 1.4))
        clk.play(FadeIn(p["pkt_overflow"]), run_time=0.9)
        clk.wait_until(s_start(7))

        # ------------------------------------------------------------------
        # S07: "Dense formatting strips repeated keys, shrinking hundreds of rows into a handful of lines."
        # Payload mass bars grow left-to-right + real traffic demo comparison line
        # ------------------------------------------------------------------
        clk.play(FadeIn(p["mass_title"]), run_time=0.6)
        for item in p["mass_items"]:
            lbl_obj, bar_obj, val_obj = item[0], item[1], item[2]
            clk.play(
                FadeIn(lbl_obj),
                GrowFromEdge(bar_obj, LEFT),
                FadeIn(val_obj),
                run_time=0.9,
            )
        if p["real_note"] is not None:
            clk.play(FadeIn(p["real_note"]), run_time=0.9)
        clk.wait_until(s_start(8))

        # ------------------------------------------------------------------
        # S08: "It looks tidy."  ->  S09: "Does it help a model answer questions?"
        # ------------------------------------------------------------------
        clk.play(FadeIn(p["q_card"]), FadeIn(p["q_txt_part1"]), run_time=0.7)
        clk.wait_until(s_start(9))
        clk.play(ReplacementTransform(p["q_txt_part1"], p["q_txt_full"]), run_time=0.8)
        clk.wait_until(total_dur)


# ---------------------------------------------------------------------------
# Dedicated 1-frame review stills (exact approved figures, labels, colours)
# ---------------------------------------------------------------------------
class Still01Scene5Gate(Scene):
    """Review Still 1: Scene 5 busiest moment — stream + estimate + aligned NIS token gate strip."""

    def construct(self) -> None:
        self.camera.background_color = BG_COLOR
        g = build_gate_components(load_scene5_trace())
        pts = g["pts"]
        r_full = _segment_polyline(g["raw_coords"], "#475569", 1.6, 0.85)
        e_full = _segment_polyline(g["est_coords"], COLOR_KALMAN, 2.6, 1.0)
        calm_dots = VGroup(
            *[Dot(g["raw_coords"][i], radius=0.022, color=COLOR_DROPPED, fill_opacity=0.75)
              for i, p in enumerate(pts) if not p.get("kept")]
        )
        calm_bars = VGroup(
            *[g["make_nis_bar"](p, calm_color=COLOR_DROPPED, calm_real_height=True)
              for p in pts if not p.get("kept")]
        )
        self.add(
            g["header"], g["synth_badge"], g["legend"], g["axes"], g["threshold"],
            r_full, calm_dots, calm_bars, e_full,
            g["win_groups"][0], g["win_groups"][1],
            g["drift_bar"], g["drift_left"], g["drift_div"], g["drift_right"],
        )


class Still02Scene5Packet(Scene):
    """Review Still 2: Scene 5 busiest moment — collapse into compact packet + payload mass bar."""

    def construct(self) -> None:
        self.camera.background_color = BG_COLOR
        p = build_packet_components(load_scene5_trace())
        objs = [
            p["header"], p["synth_badge"], p["left_group"], p["funnel_group"], p["right_shell"],
            p["pkt_drift"], p["pkt_win_hdr"], p["pkt_w1"], p["pkt_w2"], p["pkt_overflow"],
            p["mass_title"], *p["mass_items"], p["q_card"], p["q_txt_full"],
        ]
        if p["real_note"] is not None:
            objs.append(p["real_note"])
        self.add(*objs)
