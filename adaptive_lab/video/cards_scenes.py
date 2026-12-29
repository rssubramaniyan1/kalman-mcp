"""Simple Manim card scenes for Scenes 1, 9, and 10 (1920x1080, 30 fps).

Uses `Text` only (no LaTeX), strict `#0A0A0A` dark theme from `theme.py`, and
contains zero new claims or numbers beyond `adaptive_lab/video/narration.md`.
Timed directly from `adaptive_lab/video/work/audio/durations.json`.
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
    FadeIn,
    Line,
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
    txt,
)


class CueClock:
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


def _load_scene_sents(scene_num: str) -> tuple[list[dict[str, Any]], float]:
    p = Path(__file__).resolve().parent / "work" / "audio" / "durations.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    sc = d["scenes"][scene_num]
    return sc["sentences"], float(sc["duration_sec"])


# ---------------------------------------------------------------------------
# Scene 1 — Cold Open (Title card + subtle dark-mode trace + 3-part arch line)
# ---------------------------------------------------------------------------
class Scene1ColdOpen(Scene):
    def construct(self) -> None:
        self.camera.background_color = BG_COLOR
        sents, total_dur = _load_scene_sents("1")
        clk = CueClock(self)

        # Subtle dark-mode telemetry curve across background (from committed remotion_trace.json)
        trace = load_scene5_trace()
        pts = trace["points"]
        t_vals = [float(p["t"]) for p in pts]
        y_vals = [float(p["raw"]) for p in pts]
        t_min, t_max = min(t_vals), max(t_vals)
        y_min, y_max = min(y_vals), max(y_vals)
        coords = [
            np.array([
                -6.6 + 13.2 * (t - t_min) / max(1e-9, t_max - t_min),
                -2.6 + 2.0 * (y - y_min) / max(1e-9, y_max - y_min),
                0.0,
            ])
            for t, y in zip(t_vals, y_vals)
        ]
        bg_curve = VMobject(color=COLOR_PACKET, stroke_width=2.0, stroke_opacity=0.22)
        bg_curve.set_points_as_corners(coords)

        title = txt("Kalman Adaptive Lab MCP", size=44, color=TEXT_PRIMARY, weight="BOLD")
        subtitle = txt("What survived testing on real telemetry", size=22, color=COLOR_PACKET)
        title_blk = VGroup(title, subtitle).arrange(DOWN, buff=0.22).move_to([0.0, 1.35, 0])

        rule = Line([-4.8, 0.35, 0], [4.8, 0.35, 0], color=GRID_COLOR, stroke_width=1.6)

        # Three-part architecture line (matches narration)
        boxes = []
        labels = [
            ("Telemetry Stream", "noisy real-world data", BORDER_COLOR, TEXT_SECONDARY),
            ("Filter & Tools", "gate + exact queries", COLOR_PACKET, COLOR_PACKET),
            ("Interactive Views", "board + claims ledger", COLOR_GATE, COLOR_GATE),
        ]
        for head, sub, sc, hc in labels:
            c = make_card(3.45, 1.15, fill=SURFACE_COLOR, stroke=sc, stroke_width=1.4, radius=0.10)
            t1 = txt(head, size=17, color=hc, weight="BOLD")
            t2 = txt(sub, size=13, color=TEXT_MUTED)
            tg = VGroup(t1, t2).arrange(DOWN, buff=0.10).move_to(c)
            boxes.append(VGroup(c, tg))

        arch_row = VGroup(*boxes).arrange(RIGHT, buff=0.75).move_to([0.0, -0.75, 0])
        arr1 = Arrow(boxes[0].get_right(), boxes[1].get_left(), buff=0.08, color=BORDER_COLOR, stroke_width=2.4)
        arr2 = Arrow(boxes[1].get_right(), boxes[2].get_left(), buff=0.08, color=COLOR_PACKET, stroke_width=2.4)

        # S00: "Raw sensor streams fill a language model's context fast."
        clk.play(FadeIn(title_blk), Create(bg_curve), run_time=1.8)
        clk.wait_until(float(sents[1]["start_sec"]))

        # S01: "We started with a simple idea: put an adaptive Kalman filter..."
        clk.play(FadeIn(rule), FadeIn(boxes[0]), FadeIn(arr1), FadeIn(boxes[1]), run_time=1.5)
        clk.wait_until(float(sents[4]["start_sec"]))

        # S04: "Here is what held up, and the tool server built around it."
        clk.play(FadeIn(arr2), FadeIn(boxes[2]), run_time=1.2)
        clk.wait_until(total_dur)


# ---------------------------------------------------------------------------
# Scene 9 — What Was Retired, and the Limits
# ---------------------------------------------------------------------------
class Scene9RetiredLimits(Scene):
    def construct(self) -> None:
        self.camera.background_color = BG_COLOR
        sents, total_dur = _load_scene_sents("9")
        clk = CueClock(self)

        def s_find(needle: str) -> float:
            nl = needle.lower()
            for s in sents:
                if nl in s["text"].lower():
                    return float(s["start_sec"])
            return 0.0

        header = make_header(
            "What Was Retired — and the Study Limits",
            "Three ideas dropped after measurement, and the boundaries of what we tested",
        )

        # Top section: 3 retired ideas in muted slate cards
        sec1_lbl = txt("RETIRED AFTER MEASUREMENT", size=13.5, color=TEXT_DIM, weight="BOLD", mono=True)
        sec1_lbl.move_to([-6.35 + sec1_lbl.width / 2, 2.02, 0])

        retired_specs = [
            ("1. Kalman anomaly detector", "Lost to simple rolling mean + std on NAB (~17 vs 39.65)"),
            ("2. Compression as accuracy lift", "Packet is much smaller than raw data, but did not raise accuracy"),
            ("3. Argument validation as major catcher", "Rejected only 2 of 3,445 recorded tool calls"),
        ]
        retired_cards = []
        for idx, (head, desc) in enumerate(retired_specs):
            yc = 1.28 - idx * 0.92
            card = make_card(12.70, 0.76, fill=SURFACE_ALT, stroke=BORDER_COLOR, stroke_width=1.2, radius=0.09)
            card.move_to([0.0, yc, 0])
            pill = make_card(1.12, 0.34, fill=BG_COLOR, stroke=COLOR_DROPPED, stroke_width=1.0, radius=0.06)
            pill_t = txt("RETIRED", size=11.5, color=TEXT_DIM, weight="BOLD", mono=True)
            pill_g = VGroup(pill, pill_t).move_to([card.get_left()[0] + 0.76, yc, 0])
            h_txt = txt(head, size=16.5, color=TEXT_SECONDARY, weight="BOLD")
            h_txt.move_to([pill_g.get_right()[0] + 0.28 + h_txt.width / 2, yc + 0.14, 0])
            d_txt = txt(desc, size=13.5, color=TEXT_MUTED)
            d_txt.move_to([pill_g.get_right()[0] + 0.28 + d_txt.width / 2, yc - 0.17, 0])
            retired_cards.append(VGroup(card, pill_g, h_txt, d_txt))

        # Bottom section: Study scope limits (4 pills matching narration)
        sec2_lbl = txt("STUDY SCOPE LIMITS", size=13.5, color=COLOR_PACKET, weight="BOLD", mono=True)
        sec2_lbl.move_to([-6.35 + sec2_lbl.width / 2, -1.52, 0])

        limit_card = make_card(12.70, 1.38, fill=SURFACE_COLOR, stroke=COLOR_PACKET, stroke_width=1.4, radius=0.10)
        limit_card.move_to([0.0, -2.52, 0])

        lim_items = [
            ("2 mid-size models", "DeepSeek & MiniMax"),
            ("1 public benchmark", "Numenta Anomaly Benchmark"),
            ("31 real streams", "holdout real-world telemetry"),
            ("Query-friendly questions", "exact aggregate lookups"),
        ]
        lim_cols = []
        for idx, (lh, ls) in enumerate(lim_items):
            xc = -4.65 + idx * 3.10
            t1 = txt(lh, size=16, color=TEXT_PRIMARY, weight="BOLD")
            t2 = txt(ls, size=12.5, color=TEXT_MUTED)
            lim_cols.append(VGroup(t1, t2).arrange(DOWN, buff=0.12).move_to([xc, -2.52, 0]))

        # Cue choreography
        clk.play(FadeIn(header), FadeIn(sec1_lbl), run_time=1.0)

        clk.wait_until(s_find("First, the Kalman filter"))
        clk.play(FadeIn(retired_cards[0], shift=RIGHT * 0.15), run_time=0.9)

        clk.wait_until(s_find("Second, expecting compression"))
        clk.play(FadeIn(retired_cards[1], shift=RIGHT * 0.15), run_time=0.9)

        clk.wait_until(s_find("Third, server-side argument"))
        clk.play(FadeIn(retired_cards[2], shift=RIGHT * 0.15), run_time=0.9)

        clk.wait_until(s_find("Keep the limits clear"))
        clk.play(FadeIn(sec2_lbl), FadeIn(limit_card), run_time=0.9)

        clk.wait_until(s_find("Every finding here comes"))
        clk.play(FadeIn(lim_cols[0]), FadeIn(lim_cols[1]), run_time=0.9)

        clk.wait_until(s_find("It covers 31 streams"))
        clk.play(FadeIn(lim_cols[2]), FadeIn(lim_cols[3]), run_time=0.9)

        clk.wait_until(total_dur)


# ---------------------------------------------------------------------------
# Scene 10 — Close (Three-role split + all 10 MCP tools + repo URL)
# ---------------------------------------------------------------------------
class Scene10Close(Scene):
    def construct(self) -> None:
        self.camera.background_color = BG_COLOR
        sents, total_dur = _load_scene_sents("10")
        clk = CueClock(self)

        # Top split banner: Detector finds · Tool computes · Model plans and explains
        roles = [
            ("Detector finds", COLOR_GATE),
            ("Tool computes", COLOR_PACKET),
            ("Model plans and explains", TEXT_PRIMARY),
        ]
        role_cards = []
        for label, col in roles:
            c = make_card(3.90, 0.86, fill=SURFACE_COLOR, stroke=col, stroke_width=1.6, radius=0.10)
            t = txt(label, size=19, color=col, weight="BOLD").move_to(c)
            role_cards.append(VGroup(c, t))
        role_row = VGroup(*role_cards).arrange(RIGHT, buff=0.45).move_to([0.0, 2.55, 0])

        # Center card: all 10 MCP tools in 2 clean columns
        tools_card = make_card(12.60, 3.35, fill=SURFACE_ALT, stroke=BORDER_COLOR, stroke_width=1.3, radius=0.12)
        tools_card.move_to([0.0, -0.02, 0])
        tools_hdr = txt("All 10 MCP Server Tools (adaptive_lab/server.py)", size=15.5, color=TEXT_SECONDARY, weight="BOLD")
        tools_hdr.move_to([tools_card.get_left()[0] + tools_hdr.width / 2 + 0.30, tools_card.get_top()[1] - 0.35, 0])

        col_left_tools = [
            ("fetch_and_benchmark_stream", "internet ingest & benchmark"),
            ("manage_filter_profiles", "server-role local JSON CRUD"),
            ("list_streams", "NAB stream catalog"),
            ("exact_aggregate", "server-side exact queries + ledger"),
            ("verify_answer", "recompute claims against ledger"),
        ]
        col_right_tools = [
            ("pinned_summary", "ledger-only findings summary"),
            ("render_adaptive_dashboard", "Prefab KF comparison view"),
            ("render_investigation_board", "Prefab zero-token query board"),
            ("render_claims_ledger", "Prefab provenance inspector"),
            ("render_claims_demo", "Prefab Case A / Case D demo"),
        ]

        def make_col(items: list[tuple[str, str]], x_left: float) -> VGroup:
            rows = []
            for idx, (name, desc) in enumerate(items):
                yc = 0.80 - idx * 0.50
                n_t = txt(name, size=13.5, color=COLOR_PACKET, weight="BOLD", mono=True)
                n_t.move_to([x_left + n_t.width / 2, yc, 0])
                d_t = txt(f"— {desc}", size=12.5, color=TEXT_MUTED)
                d_t.move_to([n_t.get_right()[0] + 0.14 + d_t.width / 2, yc, 0])
                rows.append(VGroup(n_t, d_t))
            return VGroup(*rows)

        left_col = make_col(col_left_tools, tools_card.get_left()[0] + 0.30)
        right_col = make_col(col_right_tools, 0.20)
        tools_grp = VGroup(tools_card, tools_hdr, left_col, right_col)

        # Bottom repo URL card
        repo_card = make_card(12.60, 0.88, fill=SURFACE_COLOR, stroke=COLOR_PACKET, stroke_width=1.5, radius=0.10)
        repo_card.move_to([0.0, -2.72, 0])
        repo_lbl = txt("Repository, offline tests, benchmark logs & interactive views:", size=13.5, color=TEXT_MUTED)
        repo_url = txt("https://github.com/rssubramaniyan1/kalman-mcp", size=20, color=TEXT_PRIMARY, weight="BOLD", mono=True)
        repo_txt = VGroup(repo_lbl, repo_url).arrange(DOWN, buff=0.08).move_to(repo_card)
        repo_grp = VGroup(repo_card, repo_txt)

        # S00: "The split that held up is plain: the detector finds, the tool computes, and the model plans and explains."
        clk.play(FadeIn(role_cards[0], shift=DOWN * 0.15), run_time=0.8)
        clk.play(FadeIn(role_cards[1], shift=DOWN * 0.15), run_time=0.8)
        clk.play(FadeIn(role_cards[2], shift=DOWN * 0.15), run_time=0.8)

        # S01: "All ten tools, the offline tests, the benchmark logs, and the interactive views are in the repository linked below."
        if len(sents) >= 2:
            clk.wait_until(float(sents[1]["start_sec"]))
        clk.play(FadeIn(tools_grp), run_time=1.1)
        clk.play(FadeIn(repo_grp, shift=UP * 0.15), run_time=0.9)
        clk.wait_until(total_dur)
