"""
Hydrology Analysis Dashboard - Multipage App Entry Point

Run with: streamlit run hydrology/app/app.py
"""

import sys
import threading
from pathlib import Path

# Ensure the hydrology package is importable
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st

from hydrology.core.memory import return_freed_memory

return_freed_memory()

st.set_page_config(
    page_title="HydroPlot",
    page_icon="\U0001f4a7",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from hydrology.app.styles import (
    apply_custom_css,
    render_footer,
    render_title,
    render_main_nav,
)
from hydrology.app.maps import warm_map
from hydrology.app.state import keep_inputs
from hydrology.visualization import palette

# Page imports
from hydrology.app.page_modules import (
    overview,
    single_analysis,
    comparisons,
    reach_analysis,
    watershed,
)

keep_inputs()
palette.use(st.context.theme.type)
apply_custom_css()
render_title("HydroPlot", "USGS and Washington Ecology stream gages: live conditions, records, and comparisons.")

PAGES = {
    "stations": st.Page(overview.show, title="Stations", default=True, url_path="overview"),
    "analysis": st.Page(single_analysis.show, title="Site Analysis", url_path="single-analysis"),
    "compare": st.Page(comparisons.show, title="Compare", url_path="comparisons"),
    "reach": st.Page(reach_analysis.show, title="Reach Analysis", url_path="reach-analysis"),
    "watershed": st.Page(watershed.show, title="Watershed", url_path="watershed"),
}
st.session_state["_pages"] = PAGES

pg = st.navigation(list(PAGES.values()), position="hidden")
render_main_nav(PAGES.values(), pg)

# Fetch the map's live flow in the background, so the first visitor waits less
if "_warmup_started" not in st.session_state:
    st.session_state["_warmup_started"] = True
    threading.Thread(target=warm_map, daemon=True).start()

pg.run()

render_footer()
