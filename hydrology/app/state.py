"""
What the app remembers while someone moves between pages.

Streamlit forgets a widget as soon as a run does not draw it, which happens on
every page or view change. keep_inputs() holds on to those values, and
remember() keeps figures that take a few seconds to draw.
"""

from typing import Any, Callable

import streamlit as st

# Streamlit refuses to have these set, so their keys carry a prefix.
BUTTON_PREFIX = "btn_"
MAP_PREFIX = "map_"

KEPT_PER_SLOT = 6

GAGE_KEY = "site"
DEFAULT_GAGE = "12422500"  # Spokane River at Spokane


def keep_inputs() -> None:
    """Keep every input's value, including those the next page does not draw."""
    for key in list(st.session_state):
        if not str(key).startswith((BUTTON_PREFIX, MAP_PREFIX)):
            st.session_state[key] = st.session_state[key]


def choose_gage(site_id: str) -> None:
    """Make this the current gage on every page, from the next run on."""
    st.session_state["_next_gage"] = site_id


def current_gage(options: list) -> str:
    """The gage shared by all pages: just chosen, already open, linked, or the default."""
    linked = None if GAGE_KEY in st.session_state else st.query_params.get("site")
    for site_id in (
        st.session_state.pop("_next_gage", None), linked, st.session_state.get(GAGE_KEY), DEFAULT_GAGE,
    ):
        if site_id in options:
            return site_id
    return options[0]


def remember(slot: str, settings: Any, make: Callable[[], Any]) -> Any:
    """
    A figure or result for these settings, made once and then kept.

    Going to another page and back, or trying a setting and returning, shows
    the kept result at once. The last few per slot are kept.
    """
    results = st.session_state.setdefault(f"_results_{slot}", {})
    if settings not in results:
        results[settings] = make()
        while len(results) > KEPT_PER_SLOT:
            del results[next(iter(results))]
    return results[settings]
