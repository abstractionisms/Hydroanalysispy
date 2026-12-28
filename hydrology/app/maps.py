"""The gage map shared by the pages: draws layers and turns a click into a choice."""

from html import escape
from typing import Dict, Optional

import pandas as pd
import streamlit as st
from shapely.geometry import mapping

from hydrology.app.shared import get_basin_shapes, get_gages, get_site_condition_details, logger
from hydrology.app.state import choose_gage
from hydrology.app.styles import mark_folium_slot
from hydrology.visualization.map_utils import (
    base_map, basin_layer, gages_layer, legend_html, selected_layer, zoom_to_fit)

MAP_HEIGHT = 480
REACH_COLOR = "#ffd166"


def gage_map(gages: pd.DataFrame, gage: Dict) -> None:
    """
    Map of all gages with the current one ringed and its basin outlined.

    Clicking a gage makes it the current one everywhere. The view only moves
    when the gage was picked from the list, not when it was clicked.
    """
    from streamlit_folium import st_folium

    site_id = gage["site_id"]
    options = st.container(horizontal=True, gap="medium")
    live = options.checkbox("Color by live flow", value=True, key="show_live",
                              help="Today's flow against the same time of year in past years (USGS gages).")
    basin = options.checkbox("Upstream basin", value=True, key="show_basin",
                                help="Basin outline, rivers within 100 km upstream, and dams.")

    shapes = get_basin_shapes(site_id, gage["latitude"], gage["longitude"]) if basin else None
    outline = shapes["outline"] if shapes else None

    # Keep the reader's own pan and zoom unless the gage came from the list
    view = st.session_state.get("_map_view")
    if st.session_state.get("_map_clicked") != site_id and (view is None or view["site_id"] != site_id):
        view = {"site_id": site_id, **_view_of(outline.bounds if outline is not None else _around(gage))}
        st.session_state["_map_view"] = view
        st.session_state["_map_last_click"] = None

    conditions = _live_conditions(gages) if live else {}

    layers = [basin_layer(outline, shapes["rivers"], shapes["dams"])] if shapes else []
    layers += [gages_layer(gages.to_dict("records"), conditions), selected_layer(gage)]

    mark_folium_slot()
    result = st_folium(
        base_map([45.5, -118.0], 5), center=view["center"], zoom=view["zoom"], feature_group_to_add=layers,
        width=None, height=MAP_HEIGHT, returned_objects=["last_active_drawing"], key=f"map_gages_{view['site_id']}",  # a new view starts a new map
    )
    if live:
        st.markdown(legend_html(), unsafe_allow_html=True)

    clicked = _clicked_gage(result)
    if clicked and clicked != st.session_state.get("_map_last_click"):
        st.session_state["_map_last_click"] = clicked
        if clicked != site_id:
            st.session_state["_map_clicked"] = clicked
            choose_gage(clicked)
            st.rerun()


def _live_conditions(gages: pd.DataFrame) -> Dict:
    return get_site_condition_details(gages.loc[gages["agency"] == "USGS", "site_id"].tolist())


def warm_map() -> None:
    """Load what the first map needs. Anything that fails is retried by the page."""
    try:
        _live_conditions(get_gages())
    except Exception as error:
        logger.warning(f"Map warm-up failed: {error}")


def basin_map(gage: Dict, shapes: Dict) -> None:
    """One gage's basin with its rivers and dams."""
    from streamlit_folium import st_folium

    view = _view_of(shapes["outline"].bounds)
    m = base_map(view["center"], view["zoom"])
    basin_layer(shapes["outline"], shapes["rivers"], shapes["dams"]).add_to(m)
    selected_layer(gage).add_to(m)
    mark_folium_slot()
    st_folium(m, width=None, height=MAP_HEIGHT, returned_objects=[], key=f"map_basin_{gage['site_id']}")
    st.caption("Blue: rivers within 100 km upstream. Pink: dams.")


def reach_map(upstream: Dict, downstream: Dict, rivers: list, path) -> None:
    """Two gages and the river between them."""
    import folium
    from streamlit_folium import st_folium

    lons, lats = zip(*((g["longitude"], g["latitude"]) for g in (upstream, downstream)))
    pad = max(max(lons) - min(lons), max(lats) - min(lats)) * 0.15 + 0.01
    view = _view_of((min(lons) - pad, min(lats) - pad, max(lons) + pad, max(lats) + pad))
    m = base_map(view["center"], view["zoom"])
    basin_layer(None, rivers).add_to(m)
    if path is not None:
        folium.GeoJson(mapping(path), style_function=lambda _: {"color": REACH_COLOR, "weight": 5}).add_to(m)
    for gage, color, role in [(upstream, "#74c2ff", "Upstream"), (downstream, "#fdbf6f", "Downstream")]:
        folium.CircleMarker([gage["latitude"], gage["longitude"]], radius=9, color="#0b1524", weight=1, fill=True,
                            fill_color=color, fill_opacity=1, tooltip=f"{role}: {escape(gage['description'])}").add_to(m)
    mark_folium_slot()
    st_folium(m, width=None, height=MAP_HEIGHT, returned_objects=[],
              key=f"map_reach_{upstream['site_id']}_{downstream['site_id']}")
    st.caption("Blue dot: upstream gage. Orange dot: downstream gage. "
               + ("Gold: the river between them." if path is not None else "The river path between them could not be traced."))


def gages_only_map(gages: pd.DataFrame) -> None:
    """Gages without live flow, sized to fit them all."""
    from streamlit_folium import st_folium

    gages = gages.dropna(subset=["latitude", "longitude"]).assign(agency="USGS")
    # Ignore outliers such as Aleutian gages past the date line
    low, high = gages[["longitude", "latitude"]].quantile(0.02), gages[["longitude", "latitude"]].quantile(0.98)
    view = _view_of((low["longitude"], low["latitude"], high["longitude"], high["latitude"]))
    m = base_map(view["center"], view["zoom"])
    gages_layer(gages.to_dict("records"), {}).add_to(m)
    mark_folium_slot()
    st_folium(m, width=None, height=MAP_HEIGHT, returned_objects=[], key="map_national")


def _around(gage: Dict, degrees: float = 0.4):
    lon, lat = gage["longitude"], gage["latitude"]
    return lon - degrees, lat - degrees, lon + degrees, lat + degrees


def _view_of(bounds) -> Dict:
    west, south, east, north = bounds
    return {"center": ((south + north) / 2, (west + east) / 2), "zoom": zoom_to_fit(bounds)}


def _clicked_gage(result: Optional[dict]) -> Optional[str]:
    drawing = (result or {}).get("last_active_drawing") or {}
    return (drawing.get("properties") or {}).get("site_id")
