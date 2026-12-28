"""
Night and day colors for everything the app draws.

Charts are written once in night colors; themed() swaps them for day. The app
calls use() at the start of each run with the reader's own setting.
"""

import json
import threading
from types import SimpleNamespace

NIGHT = SimpleNamespace(
    name="dark", ground="#0b0a1a", card="#17153a", ink="#f3f1ff", soft="#bdb7ea", line="#4b4686", track="#37346a",
    now="#5ff0dc", on_now="#0b0a1a", rain="#7db4ff", snow="#d9b8ff", low="#ff9e78",
    wet="#2a55b8", usual="#3a3672", dry="#8f4a3a", median="#d7d2ff",
    basin="#15132f", basin_edge="#4b4686", gage="#ff8a5c", rivers=["#4d68e0", "#5fa8ff", "#a9d8ff", "#ffffff"],
)
DAY = SimpleNamespace(
    name="light", ground="#f3f7f0", card="#ffffff", ink="#14231d", soft="#4c5b54", line="#a9b8ab", track="#d5ddd6",
    now="#c23a1b", on_now="#ffffff", rain="#1766a8", snow="#7a4fb0", low="#a8470f",
    wet="#8fbde2", usual="#f8faf6", dry="#f0bf7d", median="#5b6a63",
    basin="#c3d9b5", basin_edge="#8a4f22", gage="#c23a1b", rivers=["#5b93c4", "#1766a8", "#1766a8", "#0f4f86"],
)

# Night color -> day color, for charts
_SWAP = {
    "#e7eef7": "#14231d", "#c9d6e2": "#33433b", "#aebccb": "#5b6a63", "#9bb4c8": "#4c5b54", "#8b9cb0": "#4c5b54",
    "#8a9bb0": "#4c5b54", "#5d7185": "#b9c4bb", "#c3d0dc": "#8ea096", "#101c2e": "#ffffff", "#0b1524": "#ffffff",
    "#5ff0dc": "#c23a1b", "#3dd6c6": "#c23a1b", "#74c2ff": "#1766a8", "#fdbf6f": "#d9822b", "#e8651a": "#c4500f",
    "#7db4ff": "#1766a8", "#d9b8ff": "#7a4fb0", "#1f77b4": "#1766a8", "#4ecdc4": "#0f8578", "#f0b429": "#a86a00", "#e377c2": "#a03a80",
    "rgba(253,191,111,": "rgba(217,130,43,", "rgba(116,194,255,": "rgba(23,102,168,",
    "rgba(215,225,235,": "rgba(80,100,90,", "rgba(118, 169, 192,": "rgba(20,35,29,",
    "rgba(139, 156, 176,": "rgba(20,35,29,",
}

_local = threading.local()


def use(theme: str) -> None:
    """Draw in 'light' or 'dark' from here on, in this thread."""
    _local.colors = DAY if theme == "light" else NIGHT


def current() -> SimpleNamespace:
    return getattr(_local, "colors", NIGHT)


def themed(fig):
    """The same Plotly figure in the reader's colors."""
    if current() is NIGHT:
        return fig
    import plotly.graph_objects as go

    text = fig.to_json()
    for night, day in _SWAP.items():
        text = text.replace(night, day)
    return go.Figure(json.loads(text))
