"""
Map layers for the dashboard: one basemap, one palette, one way to draw a gage.

Layers are plain Folium objects. hydrology/app/maps.py shows them and reads
clicks.
"""

from html import escape
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

from ..data.gages import record_label
from . import palette

# Esri World Dark Gray. Public raster tiles, no API key.
# Carto's dark_matter endpoint now returns "API key required" tiles.
BASEMAP_TILES = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/"
    "World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"
)
BASEMAP_LABELS = BASEMAP_TILES.replace("_Base/", "_Reference/")
BASEMAP_ATTR = "Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ"

# Lowest percentile of each class, wettest first. Orange to blue stays readable
# with red-green color blindness.
CONDITIONS = [
    (90, "#2f7bff", "Much Above Normal", "wetter than 90% of years"),
    (75, "#74c2ff", "Above Normal", "75-90%"),
    (25, "#e8e8e8", "Normal", "25-75%"),
    (10, "#fdbf6f", "Below Normal", "10-25%"),
    (0, "#e8651a", "Much Below Normal", "drier than 90% of years"),
]
UNKNOWN_COLOR = "#7d8fa3"
RIVER_COLOR = "#4a90c8"
DAM_COLOR = "#e377c2"


def add_basemap(m, *, no_wrap: bool = False):
    """Add the shared dark basemap and place labels to a Folium map."""
    import folium

    shade = "Dark" if palette.current().name == "dark" else "Light"
    for tiles, name, overlay in [(BASEMAP_TILES, "Base map", False), (BASEMAP_LABELS, "Place labels", True)]:
        folium.TileLayer(
            tiles=tiles.replace("World_Dark", f"World_{shade}"), attr=BASEMAP_ATTR, name=name, overlay=overlay, control=False, show=True,
            no_wrap=no_wrap, max_zoom=16, max_native_zoom=16,
        ).add_to(m)
    return m


def base_map(center: List[float], zoom: int, *, no_wrap: bool = False):
    """An empty map. Canvas drawing keeps a thousand gages smooth on a phone."""
    import folium

    m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True, prefer_canvas=True)
    return add_basemap(m, no_wrap=no_wrap)


def _condition(percentile: Optional[float]):
    if percentile is None or np.isnan(percentile):
        return None
    return next(c for c in CONDITIONS if percentile >= c[0])


def get_condition_color(percentile: Optional[float]) -> str:
    """Color for a seasonal flow percentile (0-100)."""
    condition = _condition(percentile)
    return condition[1] if condition else UNKNOWN_COLOR


def get_condition_label(percentile: Optional[float]) -> str:
    """Name for a seasonal flow percentile (0-100)."""
    condition = _condition(percentile)
    return condition[2] if condition else "Unknown"


def legend_html() -> str:
    """Condition legend as one wrapping row, for under the map."""
    items = [(color, f"{label} ({meaning})") for _, color, label, meaning in CONDITIONS]
    items.append((UNKNOWN_COLOR, "No live comparison"))
    return '<div class="map-legend">' + "".join(
        f'<span><i style="background:{color}"></i>{text}</span>' for color, text in items
    ) + "</div>"


def gages_layer(gages: Iterable[Dict[str, Any]], conditions: Dict[str, Dict[str, Any]]):
    """All gages as one clickable layer. Each feature carries its site_id."""
    import folium

    features = []
    for gage in gages:
        now = conditions.get(gage["site_id"], {})
        percentile, flow = now.get("percentile"), now.get("flow_cfs")
        lines = [f"<b>{escape(str(gage['description']))}</b>", f"{gage['agency']} {escape(gage['site_id'])}"]
        if gage.get("first_year"):
            stage = ", flow and stage" if gage.get("has_stage") else ", flow"
            lines.append(f"Record {record_label(gage)}{stage}")
        if flow is not None:
            lines.append(f"{flow:,.0f} cfs now")
        if percentile is not None:
            lines.append(f"{get_condition_label(percentile)} for the season")
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [gage["longitude"], gage["latitude"]]},
            "properties": {
                "site_id": gage["site_id"], "tip": "<br>".join(lines),
                "color": get_condition_color(percentile),
            },
        })
    layer = folium.FeatureGroup(name="Gages")
    edge = palette.current().ink if palette.current().name == "light" else palette.current().ground
    if features:
        folium.GeoJson(
            {"type": "FeatureCollection", "features": features},
            marker=folium.CircleMarker(radius=6, fill=True),
            style_function=lambda feature: {
                "color": edge,
                "weight": 1,
                "fillColor": feature["properties"]["color"],
                "fillOpacity": 0.95,
            },
            tooltip=folium.GeoJsonTooltip(fields=["tip"], labels=False),
        ).add_to(layer)
    return layer


def selected_layer(gage: Dict[str, Any]):
    """A ring around the current gage that lets clicks through."""
    import folium

    layer = folium.FeatureGroup(name="Selected gage")
    ring = folium.CircleMarker(
        [gage["latitude"], gage["longitude"]], radius=12, color=palette.current().now, weight=3, fill=False,
    )
    ring.options["interactive"] = False
    ring.add_to(layer)
    return layer


def basin_layer(
    outline: Optional[BaseGeometry], rivers: Iterable[BaseGeometry] = (), dams: Iterable[Dict[str, Any]] = ()
):
    """Upstream basin outline and rivers (not clickable), with dams on top."""
    import folium

    layer = folium.FeatureGroup(name="Upstream basin")
    background = []
    if outline is not None:
        background.append(({"type": "Feature", "properties": {}, "geometry": mapping(outline.simplify(0.002))},
                           {"color": palette.current().now, "weight": 2, "fillColor": palette.current().now, "fillOpacity": 0.08}))
    rivers = list(rivers)
    if rivers:
        background.append(({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {}, "geometry": mapping(line)} for line in rivers
        ]}, {"color": RIVER_COLOR, "weight": 1.5, "opacity": 0.8}))
    for data, style in background:
        shape = folium.GeoJson(data, style_function=lambda _, style=style: style)
        shape.options["interactive"] = False
        shape.add_to(layer)
    for dam in dams:
        details = [
            f"{dam['height_ft']:,.0f} ft high" if dam.get("height_ft") else "",
            f"{dam['storage_acre_ft']:,.0f} acre-ft" if dam.get("storage_acre_ft") else "",
            f"built {dam['year']}" if dam.get("year") else "",
            escape(str(dam["purpose"])) if dam.get("purpose") else "",
        ]
        folium.CircleMarker(
            [dam["latitude"], dam["longitude"]], radius=4, color=DAM_COLOR, weight=1, fill=True,
            fill_opacity=0.8,
            tooltip=f"<b>{escape(str(dam['name']))}</b> (dam)<br>" + ", ".join(d for d in details if d),
        ).add_to(layer)
    return layer


def zoom_to_fit(bounds, width_px: int = 380, height_px: int = 380) -> int:
    """Zoom level that shows (west, south, east, north) in a small window."""
    west, south, east, north = bounds
    across = max(east - west, 1e-3) / width_px
    down = max(north - south, 1e-3) / np.cos(np.radians((south + north) / 2)) / height_px
    return int(np.clip(np.floor(np.log2(360 / 256 / max(across, down))), 4, 12))
