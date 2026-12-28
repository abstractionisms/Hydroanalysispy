"""Choices and results survive page changes."""

import ast
from pathlib import Path

from streamlit.testing.v1 import AppTest

from hydrology.app.state import BUTTON_PREFIX, MAP_PREFIX

APP = Path(__file__).resolve().parents[1] / "hydrology" / "app"

TWO_PAGES = """
import streamlit as st
from hydrology.app.state import keep_inputs, remember

keep_inputs()
page = st.sidebar.radio("page", ["a", "b"], key="page")
if page == "a":
    size = st.slider("size", 0, 10, 3, key="size")
    st.button("Refresh", key="btn_refresh")

    def make():
        st.session_state["drawn"] = st.session_state.get("drawn", 0) + 1
        return f"figure of size {size}, drawn {st.session_state['drawn']} times"

    st.text(remember("figure", size, make))
"""


def _key_start(call):
    key = next((k.value for k in call.keywords if k.arg == "key"), None)
    if isinstance(key, ast.JoinedStr):
        key = key.values[0]
    return key.value if isinstance(key, ast.Constant) else None


def test_buttons_and_maps_have_keys_that_are_not_restored():
    """Streamlit raises an error when a button's value is set for it."""
    prefixes = {"button": BUTTON_PREFIX, "download_button": BUTTON_PREFIX, "st_folium": MAP_PREFIX}
    checked = 0
    for path in APP.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "attr", getattr(node.func, "id", None))
            if name in prefixes:
                assert str(_key_start(node)).startswith(prefixes[name]), f"{path.name}:{node.lineno}"
                checked += 1
    assert checked > 10


def test_pages_link_without_reloading_the_browser():
    """An HTML link to another page starts a new session and loses everything."""
    for path in APP.rglob("*.py"):
        assert 'target="_self"' not in path.read_text(encoding="utf-8"), path.name


def test_inputs_and_results_survive_another_page():
    app = AppTest.from_string(TWO_PAGES).run()
    app.slider(key="size").set_value(7).run()
    assert app.text[0].value == "figure of size 7, drawn 2 times"

    app.radio(key="page").set_value("b").run()
    app.radio(key="page").set_value("a").run()

    assert app.slider(key="size").value == 7
    assert app.text[0].value == "figure of size 7, drawn 2 times"
    assert not app.exception
