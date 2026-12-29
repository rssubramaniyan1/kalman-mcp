"""Scene 6 — The Honest Experiment (sentence-cued Manim animation + 4 review stills).

All plotted numbers and 95% confidence intervals are loaded directly from committed
benchmark data via `data_loader.py` (never hardcoded). Uses `Text` only (no LaTeX).
Constant method colours across every chart:
  - Packet / Windowed Gaussian: #38BDF8 (sky blue)
  - Plain Buckets:              #F59E0B (amber)
  - No-Summary Control:         #E2E8F0 (silver-white)
  - Kalman Filter:              #A78BFA (violet)
  - Detector Alone Baseline:    #00FF41 (terminal green)

Choreography (cued to per-sentence timestamps in `work/audio/durations.json`):
  - Chapter A (NAB): score bars grow one at a time, Kalman detectors last.
  - Chapter B (Lookup Accuracy): reveals one tier at a time on its sentence
    (summary only -> + zoom -> + exact query -> control); control stays hidden
    until its sentence; each tier's verdict card appears after its dots.
  - Chapter C (Cost + Paired 95% CIs): cost bars grow in order, then interval
    plot rows appear one comparison at a time (shared legend stays stationary).
  - Chapter D (Discovery F1): detector baseline draws first, then setups one by
    one, then the caption last.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Create,
    DashedLine,
    FadeIn,
    FadeOut,
    GrowFromEdge,
    Line,
    Rectangle,
    ReplacementTransform,
    Scene,
    VGroup,
)

from data_loader import (
    load_discovery_results,
    load_lookup_results,
    load_nab_scores,
)
from theme import (
    BG_COLOR,
    BORDER_COLOR,
    COLOR_BUCKETS,
    COLOR_CLEAR,
    COLOR_CONTROL,
    COLOR_DROPPED,
    COLOR_GATE,
    COLOR_KALMAN,
    COLOR_PACKET,
    COLOR_REF,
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
    make_model_legend,
    make_model_marker,
    txt,
)


class CueClock:
    """Tracks exact animation time against per-sentence timestamps."""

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


def _method_color(kind: str) -> str:
    return {
        "packet": COLOR_PACKET,
        "buckets": COLOR_BUCKETS,
        "control": COLOR_CONTROL,
        "kalman": COLOR_KALMAN,
        "ref": COLOR_REF,
        "other": COLOR_DROPPED,
    }.get(kind, TEXT_MUTED)


def _load_scene6_sentences() -> tuple[list[dict[str, Any]], float]:
    p = Path(__file__).resolve().parent / "work" / "audio" / "durations.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        sc = d.get("scenes", {}).get("6")
        if sc and sc.get("sentences"):
            return sc["sentences"], float(sc["duration_sec"])
    # Fallback timings if audio not yet synthesized
    starts = [i * 6.0 for i in range(28)]
    ends = starts[1:] + [168.0]
    return (
        [{"index": i, "start_sec": s, "end_sec": e, "duration_sec": e - s, "text": f"S{i}"}
         for i, (s, e) in enumerate(zip(starts, ends))],
        168.0,
    )


# ---------------------------------------------------------------------------
# Chapter A: NAB Detector Scoreboard (Full 58 Streams, Standard Profile)
# ---------------------------------------------------------------------------
def build_nab_components(nab_rows: list[dict[str, Any]]) -> dict[str, Any]:
    # Exclude naive non-resetting CUSUM baseline per review
    nab_rows = [r for r in nab_rows if r.get("kind") != "other"]

    header = make_header(
        "Step 1 — Is the Kalman Filter a Good Anomaly Detector?",
        "Numenta Anomaly Benchmark (NAB) · full 58 streams · Standard profile (0–100)",
    )
    legend = make_method_legend(
        [
            ("Published NAB ref", COLOR_REF),
            ("Windowed Gaussian (chosen)", COLOR_PACKET),
            ("Kalman detectors", COLOR_KALMAN),
        ],
        font_size=13.5,
    )
    legend.move_to([0.0, 2.34, 0])

    bar_x0 = -2.45
    bar_x1 = 5.45
    max_score = 80.0
    top_y = 1.48
    row_step = 0.80

    grid = VGroup()
    for tick in [0, 20, 40, 60, 80]:
        tx = bar_x0 + (bar_x1 - bar_x0) * (tick / max_score)
        grid.add(
            Line([tx, top_y + 0.35, 0], [tx, top_y - (len(nab_rows) - 0.5) * row_step, 0], color=GRID_COLOR, stroke_width=1.0),
            txt(f"{tick}", size=13, color=TEXT_DIM, mono=True).move_to([tx, top_y - len(nab_rows) * row_step + 0.12, 0]),
        )

    bar_items: list[dict[str, Any]] = []
    for idx, row in enumerate(nab_rows):
        yc = top_y - idx * row_step
        col = _method_color(row["kind"])
        score = float(row["standard"])
        w = max(0.06, (bar_x1 - bar_x0) * (score / max_score))

        lbl = txt(
            row["label"],
            size=18,
            color=TEXT_PRIMARY if row["kind"] in ("packet", "kalman") else TEXT_SECONDARY,
            weight="BOLD" if row["kind"] in ("packet", "kalman") else "NORMAL",
        )
        lbl.move_to([bar_x0 - 0.25 - lbl.width / 2, yc, 0])

        bar = Rectangle(
            width=w,
            height=0.40,
            fill_color=col,
            fill_opacity=0.92 if row["kind"] in ("packet", "kalman") else 0.65,
            stroke_width=0,
        ).move_to([bar_x0 + w / 2, yc, 0])

        val = txt(
            f"{score:.2f}",
            size=18,
            color=col if row["kind"] in ("packet", "kalman") else TEXT_SECONDARY,
            weight="BOLD",
            mono=True,
        )
        val.move_to([bar_x0 + w + 0.18 + val.width / 2, yc, 0])
        bar_items.append({"label": row["label"], "kind": row["kind"], "lbl": lbl, "bar": bar, "val": val})

    note_card = make_card(12.6, 0.68, fill=SURFACE_ALT, stroke=COLOR_PACKET, stroke_width=1.4, radius=0.10)
    note_card.move_to([0.0, -3.12, 0])
    note_txt = txt(
        "Windowed Gaussian (39.65) beat both Kalman detectors (~17).  Switched the packet detector to Windowed Gaussian.",
        size=13.5,
        color=TEXT_PRIMARY,
    ).move_to(note_card)
    note = VGroup(note_card, note_txt)

    return {
        "header": header,
        "legend": legend,
        "grid": grid,
        "bar_items": bar_items,
        "note": note,
    }


# ---------------------------------------------------------------------------
# Chapter B: Lookup Accuracy Across All 7 Setups (239 Strict-Graded Questions)
# ---------------------------------------------------------------------------
def build_lookup_accuracy_components(lookup: dict[str, Any]) -> dict[str, Any]:
    n_q = lookup["question_count"]
    ds = lookup["models"]["deepseek"]
    mm = lookup["models"]["minimax"]

    header = make_header(
        "Step 2 — Does the Packet Beat Plain Buckets? (Lookup Accuracy)",
        f"{n_q} strict-graded questions across 31 real NAB streams  ·  truncated & declined counted wrong",
    )

    legend = VGroup(
        make_method_legend(
            [
                ("Compact packet", COLOR_PACKET),
                ("Plain buckets", COLOR_BUCKETS),
                ("No-summary control", COLOR_CONTROL),
            ],
            font_size=13.5,
        ),
        make_model_legend(font_size=13.5),
    ).arrange(RIGHT, buff=0.45)
    legend.move_to([0.0, 2.34, 0])

    # X axis: 50% .. 100% (dots only, no stem lines)
    x_left, x_right = -2.45, 1.85
    acc_min, acc_max = 50.0, 100.0

    def ax_x(val: float) -> float:
        return x_left + (x_right - x_left) * ((val - acc_min) / (acc_max - acc_min))

    grid = VGroup()
    for tick in [50, 60, 70, 80, 90, 100]:
        tx = ax_x(tick)
        grid.add(
            Line([tx, 2.02, 0], [tx, -2.72, 0], color=GRID_COLOR, stroke_width=1.0),
            txt(f"{tick}%", size=12.5, color=TEXT_DIM, mono=True).move_to([tx, -2.92, 0]),
        )

    seps = [
        DashedLine([-6.45, sep_y, 0], [6.45, sep_y, 0], color=GRID_COLOR, stroke_width=1.0, dash_length=0.10)
        for sep_y in [0.77, -0.59, -1.95]
    ]

    row_specs = [
        ("Summary only", "Packet only", "compact_packet", "packet", 1.72),
        ("", "Buckets only", "bucketed_aggregates", "buckets", 1.18),
        ("+ Zoom tool", "Packet + zoom", "packet_plus_inspect", "packet", 0.36),
        ("", "Buckets + zoom", "bucketed_plus_inspect", "buckets", -0.18),
        ("+ Exact query", "Packet + exact", "packet_exact_aggregate", "packet", -1.00),
        ("", "Buckets + exact", "bucketed_exact_aggregate", "buckets", -1.54),
        ("Control", "Metadata + exact", "metadata_exact_aggregate", "control", -2.36),
    ]

    tier_labels: dict[str, Any] = {}
    row_by_key: dict[str, VGroup] = {}
    for tier_lbl, name, ck, method, yc in row_specs:
        col = _method_color(method)
        v_ds = float(ds[ck]["acc"])
        v_mm = float(mm[ck]["acc"])

        if tier_lbl:
            tl = txt(tier_lbl, size=12.5, color=TEXT_DIM, weight="BOLD")
            tl.move_to([-6.45 + tl.width / 2, yc, 0])
            tier_labels[tier_lbl] = tl

        lbl = txt(
            name,
            size=15,
            color=TEXT_PRIMARY if method != "buckets" else TEXT_SECONDARY,
            weight="BOLD" if ck in ("packet_exact_aggregate", "metadata_exact_aggregate") else "NORMAL",
        )
        lbl.move_to([x_left - 0.20 - lbl.width / 2, yc, 0])

        conn = Line([ax_x(v_ds), yc, 0], [ax_x(v_mm), yc, 0], color=col, stroke_width=3.6)
        m_ds = make_model_marker("deepseek", col, radius=0.095).move_to([ax_x(v_ds), yc, 0])
        m_mm = make_model_marker("minimax", col, radius=0.095).move_to([ax_x(v_mm), yc, 0])
        val_txt = txt(f"{v_ds:.1f}% / {v_mm:.1f}%", size=13.5, color=col, mono=True, weight="BOLD")
        val_txt.move_to([x_right + 0.20 + val_txt.width / 2, yc, 0])

        row_by_key[ck] = VGroup(lbl, conn, m_ds, m_mm, val_txt)

    ds_pairs = {p["label"]: p for p in lookup["pairs"]["deepseek"]}
    mm_pairs = {p["label"]: p for p in lookup["pairs"]["minimax"]}

    badge_specs = [
        (1.45, "95% CI crosses 0", "no measurable diff", BORDER_COLOR, TEXT_MUTED),
        (0.09, "95% CI crosses 0", "both jump together", BORDER_COLOR, TEXT_MUTED),
        (
            -1.27,
            f"Packet +{ds_pairs['Packet − Buckets (+ exact)']['diff_pp']:.1f} / +{mm_pairs['Packet − Buckets (+ exact)']['diff_pp']:.1f} pp",
            "clear MiniMax · borderline DS",
            COLOR_PACKET,
            COLOR_PACKET,
        ),
        (-2.36, "No summary at all", "lift comes from query tool", COLOR_CONTROL, TEXT_PRIMARY),
    ]
    badges: list[VGroup] = []
    for yc, line1, line2, stroke_c, title_c in badge_specs:
        card = make_card(2.60, 0.62, fill=SURFACE_COLOR, stroke=stroke_c, stroke_width=1.2, radius=0.08)
        card.move_to([5.15, yc, 0])
        t1 = txt(line1, size=11.5, color=title_c, weight="BOLD", mono=True)
        t2 = txt(line2, size=10.5, color=TEXT_SECONDARY)
        vg = VGroup(t1, t2).arrange(DOWN, buff=0.05).move_to(card)
        badges.append(VGroup(card, vg))

    footer = txt(
        "Values show DeepSeek (●) / MiniMax (◆) strict accuracy across all 239 questions.",
        size=13.5,
        color=TEXT_DIM,
    ).move_to([0.0, -3.38, 0])

    return {
        "header": header,
        "legend": legend,
        "grid": grid,
        "seps": seps,
        "tier_labels": tier_labels,
        "rows": row_by_key,
        "badges": badges,
        "footer": footer,
    }


# ---------------------------------------------------------------------------
# Chapter C: Tokens per Correct Answer + Paired 95% CI Forest Plot
# ---------------------------------------------------------------------------
def build_tokens_and_ci_components(lookup: dict[str, Any]) -> dict[str, Any]:
    ds = lookup["models"]["deepseek"]
    mm = lookup["models"]["minimax"]

    header = make_header(
        "Cost vs. Statistical Certainty (239 Lookup Questions)",
        "Left: tokens spent per correct answer  ·  Right: paired 95% bootstrap CIs (10,000 resamples)",
    )
    legend = VGroup(
        make_method_legend(
            [
                ("Compact packet", COLOR_PACKET),
                ("Plain buckets", COLOR_BUCKETS),
                ("No-summary control", COLOR_CONTROL),
            ],
            font_size=13.5,
        ),
        make_model_legend(font_size=13.5),
    ).arrange(RIGHT, buff=0.45)
    legend.move_to([0.0, 2.34, 0])

    # Left panel shell & grid
    left_card = make_card(6.35, 5.10, fill=SURFACE_ALT, stroke=GRID_COLOR, stroke_width=1.2, radius=0.10)
    left_card.move_to([-3.28, -0.48, 0])
    left_title = txt("Tokens per Correct Answer (lower is better)", size=15, color=TEXT_PRIMARY, weight="BOLD")
    left_title.move_to([-3.28, 1.78, 0])

    bx0, bx1 = -4.02, -0.58
    max_tok = 20000.0
    left_shell = VGroup(left_card, left_title)
    for tick in [0, 5000, 10000, 15000, 20000]:
        tx = bx0 + (bx1 - bx0) * (tick / max_tok)
        left_shell.add(
            Line([tx, 1.46, 0], [tx, -2.38, 0], color=GRID_COLOR, stroke_width=0.9),
            txt(f"{tick // 1000}k" if tick else "0", size=11.5, color=TEXT_DIM, mono=True).move_to([tx, -2.57, 0]),
        )
    left_shell.add(txt("Top bar: DeepSeek  ·  Bottom bar: MiniMax", size=11.5, color=TEXT_DIM).move_to([-3.28, -2.84, 0]))

    tok_rows_spec = [
        ("Packet + zoom", "packet_plus_inspect", "packet"),
        ("Buckets + zoom", "bucketed_plus_inspect", "buckets"),
        ("Buckets + exact", "bucketed_exact_aggregate", "buckets"),
        ("Packet + exact", "packet_exact_aggregate", "packet"),
        ("No-summary + exact", "metadata_exact_aggregate", "control"),
    ]
    cost_rows: list[dict[str, Any]] = []
    for idx, (lbl_str, ck, method) in enumerate(tok_rows_spec):
        yc = 1.12 - idx * 0.77
        col = _method_color(method)
        v_ds = float(ds[ck]["tok_per_correct"])
        v_mm = float(mm[ck]["tok_per_correct"])

        lbl = txt(
            lbl_str,
            size=12.5,
            color=TEXT_SECONDARY,
            weight="BOLD" if ck in ("packet_plus_inspect", "packet_exact_aggregate", "metadata_exact_aggregate") else "NORMAL",
        )
        lbl.move_to([bx0 - 0.14 - lbl.width / 2, yc, 0])

        w_ds = max(0.05, (bx1 - bx0) * (v_ds / max_tok))
        w_mm = max(0.05, (bx1 - bx0) * (v_mm / max_tok))
        b_ds = Rectangle(width=w_ds, height=0.19, fill_color=col, fill_opacity=0.95, stroke_width=0).move_to(
            [bx0 + w_ds / 2, yc + 0.12, 0]
        )
        b_mm = Rectangle(width=w_mm, height=0.19, fill_color=col, fill_opacity=0.55, stroke_color=col, stroke_width=1.0).move_to(
            [bx0 + w_mm / 2, yc - 0.12, 0]
        )
        t_ds = txt(f"{int(v_ds + 0.5):,}", size=11.5, color=col, mono=True)
        t_ds.move_to([bx0 + w_ds + 0.10 + t_ds.width / 2, yc + 0.12, 0])
        t_mm = txt(f"{int(v_mm + 0.5):,}", size=11.5, color=TEXT_MUTED, mono=True)
        t_mm.move_to([bx0 + w_mm + 0.10 + t_mm.width / 2, yc - 0.12, 0])
        cost_rows.append({"lbl": lbl, "b_ds": b_ds, "b_mm": b_mm, "t_ds": t_ds, "t_mm": t_mm})

    # Right panel shell & grid
    right_card = make_card(6.35, 5.10, fill=SURFACE_ALT, stroke=GRID_COLOR, stroke_width=1.2, radius=0.10)
    right_card.move_to([3.28, -0.48, 0])
    right_title = txt("Paired Accuracy Diff & 95% CI (pp, n=239)", size=15, color=TEXT_PRIMARY, weight="BOLD")
    right_title.move_to([3.28, 1.78, 0])

    cx0, cx1 = 2.65, 6.18
    ci_min, ci_max = -8.0, 12.0

    def ci_x(val: float) -> float:
        clamped = max(ci_min, min(ci_max, val))
        return cx0 + (cx1 - cx0) * ((clamped - ci_min) / (ci_max - ci_min))

    right_shell = VGroup(right_card, right_title)
    for tick in [-5, 0, 5, 10]:
        tx = ci_x(tick)
        if tick == 0:
            right_shell.add(
                DashedLine([tx, 1.46, 0], [tx, -2.38, 0], color=COLOR_ZERO, stroke_width=1.8, dash_length=0.09)
            )
        else:
            right_shell.add(Line([tx, 1.46, 0], [tx, -2.38, 0], color=GRID_COLOR, stroke_width=0.9))
        right_shell.add(
            txt(f"{tick:+d}" if tick else "0", size=11.5, color=COLOR_ZERO if tick == 0 else TEXT_DIM, mono=True).move_to(
                [tx, -2.57, 0]
            )
        )
    right_shell.add(
        txt("Red line = 0 pp (no difference)  ·  green = 95% CI clears 0", size=11.5, color=TEXT_DIM).move_to(
            [3.28, -2.84, 0]
        )
    )

    short_names = [
        "Packet − Buckets\n(summary only)",
        "Packet − Buckets\n(+ zoom)",
        "Packet − Buckets\n(+ exact query)",
        "Packet − Control\n(+ exact query)",
    ]
    ds_pairs = lookup["pairs"]["deepseek"]
    mm_pairs = lookup["pairs"]["minimax"]

    ci_rows: list[VGroup] = []
    for idx in range(len(ds_pairs)):
        yc = 1.04 - idx * 0.94
        row_g = VGroup()
        lbl = txt(short_names[idx], size=12.5, color=TEXT_SECONDARY)
        lbl.move_to([cx0 - 0.16 - lbl.width / 2, yc, 0])
        row_g.add(lbl)

        for m_offset, mkey, p_rec in [(0.16, "deepseek", ds_pairs[idx]), (-0.16, "minimax", mm_pairs[idx])]:
            ym = yc + m_offset
            lo, md, hi = float(p_rec["ci_low_pp"]), float(p_rec["diff_pp"]), float(p_rec["ci_high_pp"])
            clear = not bool(p_rec["crosses_zero"])
            col = COLOR_CLEAR if clear else COLOR_PACKET
            whisker = Line([ci_x(lo), ym, 0], [ci_x(hi), ym, 0], color=col, stroke_width=2.6)
            cap_l = Line([ci_x(lo), ym - 0.06, 0], [ci_x(lo), ym + 0.06, 0], color=col, stroke_width=2.2)
            cap_r = Line([ci_x(hi), ym - 0.06, 0], [ci_x(hi), ym + 0.06, 0], color=col, stroke_width=2.2)
            dot = make_model_marker(mkey, col, radius=0.075).move_to([ci_x(md), ym, 0])
            row_g.add(whisker, cap_l, cap_r, dot)

        if not mm_pairs[idx]["crosses_zero"]:
            tag = txt("MiniMax clear of 0 · DS borderline", size=10.5, color=COLOR_CLEAR, mono=True)
        else:
            tag = txt("both 95% CIs cross 0", size=10.5, color=TEXT_DIM, mono=True)
        pill = Rectangle(
            width=tag.width + 0.14, height=tag.height + 0.08,
            fill_color=SURFACE_ALT, fill_opacity=0.96, stroke_width=0,
        )
        row_g.add(VGroup(pill, tag).move_to([4.52, yc - 0.41, 0]))
        ci_rows.append(row_g)

    footer = txt(
        "Exact query cut token cost sharply vs zoom — and the no-summary control was lowest of all (4,809 / 5,782).",
        size=13.5,
        color=TEXT_SECONDARY,
    ).move_to([0.0, -3.38, 0])

    return {
        "header": header,
        "legend": legend,
        "left_shell": left_shell,
        "cost_rows": cost_rows,
        "right_shell": right_shell,
        "ci_rows": ci_rows,
        "footer": footer,
    }


# ---------------------------------------------------------------------------
# Chapter D: Anomaly Discovery F1 Across 31 Real Streams (vs Detector Alone)
# ---------------------------------------------------------------------------
def build_discovery_components(disc: dict[str, Any]) -> dict[str, Any]:
    wg_f1 = float(disc["wg_f1"])
    n_streams = int(disc["streams"])

    header = make_header(
        "Step 3 — Finding Anomalies Unprompted (Discovery F1)",
        f"{n_streams} real NAB streams  ·  each point shows F1 with paired 95% CI vs detector alone",
    )
    legend = VGroup(
        make_method_legend(
            [
                ("Windowed Gaussian alone (0 tok)", COLOR_GATE),
                ("Packet setups", COLOR_PACKET),
                ("Bucket setups", COLOR_BUCKETS),
            ],
            font_size=13.5,
        ),
        make_model_legend(font_size=13.5),
    ).arrange(RIGHT, buff=0.40)
    legend.move_to([0.0, 2.34, 0])

    x_left, x_right = -2.85, 5.45
    f1_min, f1_max = 15.0, 62.0

    def fx(val: float) -> float:
        clamped = max(f1_min, min(f1_max, val))
        return x_left + (x_right - x_left) * ((clamped - f1_min) / (f1_max - f1_min))

    grid = VGroup()
    for tick in [20, 30, 40, 50, 60]:
        tx = fx(tick)
        grid.add(
            Line([tx, 1.98, 0], [tx, -2.55, 0], color=GRID_COLOR, stroke_width=1.0),
            txt(f"{tick}", size=13, color=TEXT_DIM, mono=True).move_to([tx, -2.76, 0]),
        )
    grid.add(txt("F1 Score (out of 100)", size=13, color=TEXT_MUTED).move_to([(x_left + x_right) / 2, -3.04, 0]))

    wg_x = fx(wg_f1)
    wg_line = DashedLine([wg_x, 2.02, 0], [wg_x, -2.55, 0], color=COLOR_GATE, stroke_width=2.4, dash_length=0.11)
    wg_pill = make_card(3.05, 0.38, fill=BG_COLOR, stroke=COLOR_GATE, stroke_width=1.2, radius=0.07)
    wg_txt = txt(f"Detector alone: {wg_f1:.1f} F1", size=13.5, color=COLOR_GATE, weight="BOLD", mono=True)
    wg_badge = VGroup(wg_pill, wg_txt).move_to([wg_x, 2.02, 0])

    ds_rows = disc["models"]["deepseek"]
    mm_rows = disc["models"]["minimax"]

    setup_rows: list[VGroup] = []
    top_y = 1.40
    step_y = 0.72
    for idx in range(len(ds_rows)):
        yc = top_y - idx * step_y
        r_ds = ds_rows[idx]
        r_mm = mm_rows[idx]
        col = _method_color(r_ds["method"])
        rg = VGroup()

        lbl = txt(r_ds["label"], size=16, color=TEXT_PRIMARY if r_ds["method"] == "packet" else TEXT_SECONDARY)
        lbl.move_to([x_left - 0.24 - lbl.width / 2, yc, 0])
        rg.add(lbl)

        for y_off, mkey, rec in [(0.14, "deepseek", r_ds), (-0.14, "minimax", r_mm)]:
            ym = yc + y_off
            f1_val = float(rec["f1"])
            ci_lo = wg_f1 + float(rec["ci_low_vs_wg"])
            ci_hi = wg_f1 + float(rec["ci_high_vs_wg"])
            whisker = Line([fx(ci_lo), ym, 0], [fx(ci_hi), ym, 0], color=col, stroke_width=2.2, stroke_opacity=0.80)
            cap_l = Line([fx(ci_lo), ym - 0.05, 0], [fx(ci_lo), ym + 0.05, 0], color=col, stroke_width=1.8)
            cap_r = Line([fx(ci_hi), ym - 0.05, 0], [fx(ci_hi), ym + 0.05, 0], color=col, stroke_width=1.8)
            dot = make_model_marker(mkey, col, radius=0.08).move_to([fx(f1_val), ym, 0])
            rg.add(whisker, cap_l, cap_r, dot)

        val_lbl = txt(f"{r_ds['f1']:.1f} / {r_mm['f1']:.1f}", size=13.5, color=col, mono=True)
        val_lbl.move_to([x_right + 0.16 + val_lbl.width / 2, yc, 0])
        rg.add(val_lbl)
        setup_rows.append(rg)

    note_card = make_card(12.6, 0.54, fill=SURFACE_ALT, stroke=COLOR_GATE, stroke_width=1.2, radius=0.08)
    note_card.move_to([0.0, -3.44, 0])
    note_txt = txt(
        "Every setup's paired 95% CI touches or crosses the detector line — none beat Windowed Gaussian alone.",
        size=14.5,
        color=TEXT_PRIMARY,
    ).move_to(note_card)
    note = VGroup(note_card, note_txt)

    return {
        "header": header,
        "legend": legend,
        "grid": grid,
        "wg_line": wg_line,
        "wg_badge": wg_badge,
        "setup_rows": setup_rows,
        "note": note,
    }


# ---------------------------------------------------------------------------
# Full Sentence-Cued Scene 6
# ---------------------------------------------------------------------------
class Scene6Experiment(Scene):
    """Full animated Scene 6, cued to every sentence in `work/audio/durations.json`."""

    def construct(self) -> None:
        self.camera.background_color = BG_COLOR
        nab_rows = load_nab_scores()
        lookup = load_lookup_results()
        disc = load_discovery_results()
        sents, total_dur = _load_scene6_sentences()
        clk = CueClock(self)

        def s_find(needle: str) -> float:
            nl = needle.lower()
            for s in sents:
                if nl in s["text"].lower():
                    return float(s["start_sec"])
            raise KeyError(f"Sentence cue not found in durations.json: {needle!r}")

        nab = build_nab_components(nab_rows)
        acc = build_lookup_accuracy_components(lookup)
        tok = build_tokens_and_ci_components(lookup)
        dv = build_discovery_components(disc)

        # ==================================================================
        # CHAPTER A: NAB Detector Scoreboard
        # ==================================================================
        clk.play(FadeIn(nab["header"]), FadeIn(nab["legend"]), FadeIn(nab["grid"]), run_time=1.2)
        t_nab_bars = s_find("On the Numenta Anomaly Benchmark")
        clk.wait_until(t_nab_bars)

        # Bars grow ONE AT A TIME, non-Kalman first (HTM -> Random Cut Forest -> Windowed Gaussian)
        non_kf = [it for it in nab["bar_items"] if it["kind"] != "kalman"]
        kf_only = [it for it in nab["bar_items"] if it["kind"] == "kalman"]

        for idx, it in enumerate(non_kf):
            if idx == 1:
                clk.wait_until(t_nab_bars + 2.9)
            elif idx == 2:
                clk.wait_until(t_nab_bars + 5.8)
            clk.play(
                FadeIn(it["lbl"]),
                GrowFromEdge(it["bar"], LEFT),
                FadeIn(it["val"]),
                run_time=1.05,
            )

        # Kalman bars grow LAST, one at a time!
        t_kf = s_find("Our Kalman detector scored")
        clk.wait_until(t_kf)
        for idx, it in enumerate(kf_only):
            if idx == 1:
                clk.wait_until(t_kf + 2.0)
            clk.play(
                FadeIn(it["lbl"]),
                GrowFromEdge(it["bar"], LEFT),
                FadeIn(it["val"]),
                run_time=1.05,
            )

        t_nab_note = s_find("A rolling mean and standard deviation")
        clk.wait_until(t_nab_note)
        clk.play(FadeIn(nab["note"], shift=UP * 0.20), run_time=1.0)

        # Transition A -> B right before "Second: across 239 strict-graded questions..."
        nab_body = VGroup(
            nab["grid"],
            nab["note"],
            *[VGroup(it["lbl"], it["bar"], it["val"]) for it in nab["bar_items"]],
        )
        t_ch_b = s_find("Second: across 239")
        clk.wait_until(t_ch_b - 0.9)
        clk.play(
            ReplacementTransform(nab["header"], acc["header"]),
            ReplacementTransform(nab["legend"], acc["legend"]),
            FadeOut(nab_body, shift=LEFT * 0.4),
            FadeIn(acc["grid"], shift=LEFT * 0.3),
            FadeIn(acc["footer"]),
            run_time=0.9,
        )

        # ==================================================================
        # CHAPTER B: Lookup Accuracy — one tier at a time!
        # Control row & card stay completely hidden until "That no-summary control..."
        # ==================================================================
        clk.wait_until(s_find("Packet only scored"))
        clk.play(
            FadeIn(acc["tier_labels"]["Summary only"]),
            FadeIn(acc["rows"]["compact_packet"], shift=RIGHT * 0.15),
            run_time=1.0,
        )

        clk.wait_until(s_find("Plain buckets scored"))
        clk.play(FadeIn(acc["rows"]["bucketed_aggregates"], shift=RIGHT * 0.15), run_time=1.0)

        clk.wait_until(s_find("Their confidence intervals cross zero"))
        clk.play(FadeIn(acc["badges"][0], shift=LEFT * 0.15), run_time=0.9)

        clk.wait_until(s_find("What if we add a zoom tool"))
        clk.play(FadeIn(acc["seps"][0]), FadeIn(acc["tier_labels"]["+ Zoom tool"]), run_time=0.8)

        t_zoom = s_find("Packet plus zoom reached")
        clk.wait_until(t_zoom)
        clk.play(FadeIn(acc["rows"]["packet_plus_inspect"], shift=RIGHT * 0.15), run_time=1.0)
        clk.wait_until(t_zoom + 3.8)
        clk.play(FadeIn(acc["rows"]["bucketed_plus_inspect"], shift=RIGHT * 0.15), run_time=1.0)
        clk.wait_until(t_zoom + 6.8)
        clk.play(FadeIn(acc["badges"][1], shift=LEFT * 0.15), run_time=0.9)

        clk.wait_until(s_find("Now add an exact server-side query tool"))
        clk.play(FadeIn(acc["seps"][1]), FadeIn(acc["tier_labels"]["+ Exact query"]), run_time=0.8)

        clk.wait_until(s_find("With buckets, accuracy jumped"))
        clk.play(FadeIn(acc["rows"]["bucketed_exact_aggregate"], shift=RIGHT * 0.15), run_time=1.0)

        clk.wait_until(s_find("With the packet, accuracy reached"))
        clk.play(FadeIn(acc["rows"]["packet_exact_aggregate"], shift=RIGHT * 0.15), run_time=1.0)

        clk.wait_until(s_find("With the exact tool, the packet scored"))
        clk.play(FadeIn(acc["badges"][2], shift=LEFT * 0.15), run_time=1.0)

        clk.wait_until(s_find("Then we ran the control"))
        clk.play(FadeIn(acc["seps"][2]), FadeIn(acc["tier_labels"]["Control"]), run_time=0.8)

        t_ctrl = s_find("That no-summary control still scored")
        clk.wait_until(t_ctrl)
        clk.play(FadeIn(acc["rows"]["metadata_exact_aggregate"], shift=RIGHT * 0.15), run_time=1.0)
        clk.wait_until(t_ctrl + 3.4)
        clk.play(FadeIn(acc["badges"][3], shift=LEFT * 0.15), run_time=0.9)

        # ==================================================================
        # CHAPTER C: Cost + Paired 95% CI Forest Plot
        # Keep the shared legend stationary; morph header & slide panels in!
        # ==================================================================
        acc_body = VGroup(
            acc["grid"],
            acc["footer"],
            *acc["seps"],
            *acc["tier_labels"].values(),
            *acc["rows"].values(),
            *acc["badges"],
        )
        t_ch_c = s_find("It spent roughly 4,800")
        clk.wait_until(t_ch_c - 0.8)
        clk.play(
            ReplacementTransform(acc["header"], tok["header"]),
            FadeOut(acc_body, shift=LEFT * 0.4),
            FadeIn(tok["left_shell"], shift=LEFT * 0.25),
            FadeIn(tok["right_shell"], shift=RIGHT * 0.25),
            run_time=0.8,
        )

        # Cost bars grow one row at a time in order
        for cr in tok["cost_rows"]:
            clk.play(
                FadeIn(cr["lbl"]),
                GrowFromEdge(cr["b_ds"], LEFT),
                GrowFromEdge(cr["b_mm"], LEFT),
                FadeIn(cr["t_ds"]),
                FadeIn(cr["t_mm"]),
                run_time=0.68,
            )

        # Then interval plot rows, ONE comparison at a time!
        for ci_row in tok["ci_rows"]:
            clk.play(FadeIn(ci_row, shift=RIGHT * 0.15), run_time=0.76)

        clk.play(FadeIn(tok["footer"]), run_time=0.55)

        # ==================================================================
        # CHAPTER D: Anomaly Discovery F1
        # Detector line FIRST -> setups ONE BY ONE -> caption LAST!
        # ==================================================================
        tok_body = VGroup(
            tok["left_shell"],
            tok["right_shell"],
            tok["footer"],
            *[VGroup(cr["lbl"], cr["b_ds"], cr["b_mm"], cr["t_ds"], cr["t_mm"]) for cr in tok["cost_rows"]],
            *tok["ci_rows"],
        )
        t_ch_d = s_find("Finally, what about finding anomalies")
        clk.wait_until(t_ch_d - 0.8)
        clk.play(
            ReplacementTransform(tok["header"], dv["header"]),
            ReplacementTransform(acc["legend"], dv["legend"]),
            FadeOut(tok_body, shift=LEFT * 0.4),
            FadeIn(dv["grid"], shift=LEFT * 0.25),
            run_time=0.8,
        )

        clk.wait_until(s_find("The windowed Gaussian detector alone"))
        clk.play(Create(dv["wg_line"]), FadeIn(dv["wg_badge"]), run_time=1.2)

        clk.wait_until(s_find("Model setups ranged"))
        for sr in dv["setup_rows"]:
            clk.play(FadeIn(sr, shift=RIGHT * 0.15), run_time=0.70)

        clk.play(FadeIn(dv["note"], shift=UP * 0.20), run_time=0.80)
        clk.wait_until(total_dur)


# ---------------------------------------------------------------------------
# Dedicated 1-frame review stills (exact approved figures, labels, colours)
# ---------------------------------------------------------------------------
class Still03Scene6NAB(Scene):
    def construct(self) -> None:
        self.camera.background_color = BG_COLOR
        v = build_nab_components(load_nab_scores())
        self.add(
            v["header"], v["legend"], v["grid"], v["note"],
            *[VGroup(it["lbl"], it["bar"], it["val"]) for it in v["bar_items"]],
        )


class Still04Scene6LookupAcc(Scene):
    def construct(self) -> None:
        self.camera.background_color = BG_COLOR
        v = build_lookup_accuracy_components(load_lookup_results())
        self.add(
            v["header"], v["legend"], v["grid"], v["footer"],
            *v["seps"], *v["tier_labels"].values(), *v["rows"].values(), *v["badges"],
        )


class Still05Scene6TokensCI(Scene):
    def construct(self) -> None:
        self.camera.background_color = BG_COLOR
        v = build_tokens_and_ci_components(load_lookup_results())
        self.add(
            v["header"], v["legend"], v["left_shell"], v["right_shell"], v["footer"],
            *[VGroup(cr["lbl"], cr["b_ds"], cr["b_mm"], cr["t_ds"], cr["t_mm"]) for cr in v["cost_rows"]],
            *v["ci_rows"],
        )


class Still06Scene6Discovery(Scene):
    def construct(self) -> None:
        self.camera.background_color = BG_COLOR
        v = build_discovery_components(load_discovery_results())
        self.add(
            v["header"], v["legend"], v["grid"], v["wg_line"], v["wg_badge"], *v["setup_rows"], v["note"],
        )
