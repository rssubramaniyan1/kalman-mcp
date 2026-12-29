"""Shared visual theme and typography helpers for Kalman Adaptive Lab video scenes.

All text uses Manim `Text` (Pango/Cairo) — never LaTeX (`Tex`/`MathTex`).
Method colours are strictly constant across every chart in Scenes 5 and 6.
"""
from __future__ import annotations

from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Circle,
    Line,
    RoundedRectangle,
    Square,
    Text,
    VGroup,
)

# Canvas and surfaces
BG_COLOR = "#0A0A0A"
SURFACE_COLOR = "#111827"
SURFACE_ALT = "#0F172A"
BORDER_COLOR = "#334155"
GRID_COLOR = "#1E293B"

# Text hierarchy
TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#CBD5E1"
TEXT_MUTED = "#94A3B8"
TEXT_DIM = "#64748B"

# Constant method palette (never reused for a different method)
COLOR_PACKET = "#38BDF8"      # Sky blue: Windowed Gaussian / Compact Packet
COLOR_BUCKETS = "#F59E0B"     # Amber: Plain Equal-Width Buckets
COLOR_CONTROL = "#E2E8F0"     # Crisp silver-white: No-Summary Control
COLOR_KALMAN = "#A78BFA"      # Violet: Kalman Filter (detector & estimate)
COLOR_GATE = "#00FF41"        # Terminal green: NIS gate open / kept surprise
COLOR_DROPPED = "#334155"     # Muted slate: dropped calm points
COLOR_REF = "#94A3B8"         # Cool grey: published NAB reference detectors
COLOR_ZERO = "#F43F5E"        # Coral red: zero / threshold reference
COLOR_CLEAR = "#22C55E"       # Emerald: CI clear of zero

# Fonts
FONT_SANS = "DejaVu Sans"
FONT_MONO = "DejaVu Sans Mono"

# Frame safe margins (16:9 Manim canvas is 14.22 x 8.0)
SAFE_X_MIN = -6.55
SAFE_X_MAX = 6.55
SAFE_Y_MAX = 3.65
SAFE_Y_MIN = -3.65


def txt(
    content: str,
    *,
    size: float = 22,
    color: str = TEXT_PRIMARY,
    weight: str = "NORMAL",
    mono: bool = False,
) -> Text:
    """Create a Pango-backed Manim Text object (no LaTeX)."""
    return Text(
        content,
        font=FONT_MONO if mono else FONT_SANS,
        font_size=size,
        color=color,
        weight=weight,
    )


def make_header(title: str, subtitle: str) -> VGroup:
    """Consistent top-left scene header inside safe bounds."""
    t = txt(title, size=26, color=TEXT_PRIMARY, weight="BOLD")
    s = txt(subtitle, size=14.5, color=TEXT_MUTED)
    group = VGroup(t, s).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
    group.to_corner(UP + LEFT, buff=0.40)
    rule = Line(
        [SAFE_X_MIN, group.get_bottom()[1] - 0.12, 0],
        [SAFE_X_MAX, group.get_bottom()[1] - 0.12, 0],
        color=GRID_COLOR,
        stroke_width=1.5,
    )
    return VGroup(group, rule)


def make_card(
    width: float,
    height: float,
    *,
    fill: str = SURFACE_COLOR,
    stroke: str = BORDER_COLOR,
    stroke_width: float = 1.4,
    radius: float = 0.12,
    fill_opacity: float = 0.92,
) -> RoundedRectangle:
    return RoundedRectangle(
        width=width,
        height=height,
        corner_radius=radius,
        fill_color=fill,
        fill_opacity=fill_opacity,
        stroke_color=stroke,
        stroke_width=stroke_width,
    )


def make_model_marker(model_key: str, color: str, radius: float = 0.085):
    """DeepSeek = filled circle; MiniMax = filled diamond (rotated square)."""
    if model_key.lower().startswith("deepseek"):
        return Circle(
            radius=radius,
            fill_color=color,
            fill_opacity=1.0,
            stroke_color=BG_COLOR,
            stroke_width=1.5,
        )
    sq = Square(
        side_length=radius * 1.65,
        fill_color=color,
        fill_opacity=1.0,
        stroke_color=BG_COLOR,
        stroke_width=1.5,
    )
    sq.rotate(3.14159265 / 4.0)
    return sq


def make_model_legend(font_size: float = 15) -> VGroup:
    """Compact top-right legend explaining circle=DeepSeek, diamond=MiniMax."""
    c1 = make_model_marker("deepseek", TEXT_PRIMARY, radius=0.07)
    l1 = txt("DeepSeek", size=font_size, color=TEXT_SECONDARY)
    g1 = VGroup(c1, l1).arrange(RIGHT, buff=0.10)

    c2 = make_model_marker("minimax", TEXT_PRIMARY, radius=0.07)
    l2 = txt("MiniMax", size=font_size, color=TEXT_SECONDARY)
    g2 = VGroup(c2, l2).arrange(RIGHT, buff=0.10)

    return VGroup(g1, g2).arrange(RIGHT, buff=0.35)


def make_method_legend(items: list[tuple[str, str]], font_size: float = 15) -> VGroup:
    """Horizontal legend of (label, hex_color) swatches."""
    entries = []
    for label, color in items:
        dot = RoundedRectangle(
            width=0.22,
            height=0.12,
            corner_radius=0.03,
            fill_color=color,
            fill_opacity=1.0,
            stroke_width=0,
        )
        lbl = txt(label, size=font_size, color=TEXT_SECONDARY)
        entries.append(VGroup(dot, lbl).arrange(RIGHT, buff=0.10))
    return VGroup(*entries).arrange(RIGHT, buff=0.35)
