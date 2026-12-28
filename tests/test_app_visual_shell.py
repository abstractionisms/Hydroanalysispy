"""Both color schemes stay readable and complete."""

import tomllib
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import pytest
from matplotlib.colors import to_rgb

from hydrology.app.styles import CSS, share_html
from hydrology.visualization import palette

ROOT = Path(__file__).resolve().parents[1]


def _contrast(a, b):
    def light(color):
        rgb = np.array(to_rgb(color))
        return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722]

    low, high = sorted([light(a), light(b)])
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("c", [palette.NIGHT, palette.DAY], ids=["night", "day"])
def test_text_is_readable_on_every_background(c):
    for ground in (c.ground, c.card):
        assert min(_contrast(text, ground) for text in (c.ink, c.soft, c.low)) >= 4.5
    assert _contrast(c.on_now, c.now) >= 4.5


def test_both_schemes_define_the_same_colors_and_match_the_controls():
    assert vars(palette.NIGHT).keys() == vars(palette.DAY).keys()
    theme = tomllib.loads((ROOT / ".streamlit/config.toml").read_text(encoding="utf-8"))["theme"]
    for c in (palette.NIGHT, palette.DAY):
        assert theme[c.name]["primaryColor"] == c.now
        assert theme[c.name]["backgroundColor"] == c.ground


def test_charts_switch_to_day_colors():
    fig = go.Figure(go.Scatter(x=[1], y=[2], line=dict(color="#5ff0dc")))
    try:
        palette.use("light")
        assert palette.themed(fig).data[0].line.color == palette.DAY.now
        palette.use("dark")
        assert palette.themed(fig) is fig
    finally:
        palette.use("dark")


def test_phone_layout_and_reduced_motion_are_covered():
    assert "scroll-snap-type" in CSS and "max-width: 760px" in CSS and "prefers-reduced-motion" in CSS


def test_share_bar_says_the_number_and_handles_missing_data():
    assert "34% of usual" in share_html("Volume", 0.34, "now")
    assert "not available" in share_html("Rain", None, "rain")
