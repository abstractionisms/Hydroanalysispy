from pathlib import Path

from hydrology.visualization.map_utils import BASEMAP_ATTR, BASEMAP_LABELS, BASEMAP_TILES


ROOT = Path(__file__).resolve().parents[1]


def test_basemap_tiles_do_not_use_carto():
    assert "carto" not in BASEMAP_TILES.lower()
    assert "carto" not in BASEMAP_LABELS.lower()
    assert "{z}" in BASEMAP_TILES and "{y}" in BASEMAP_TILES and "{x}" in BASEMAP_TILES
    assert "Esri" in BASEMAP_ATTR


def test_basemap_stops_at_esri_native_zoom():
    import folium

    from hydrology.visualization.map_utils import add_basemap

    m = folium.Map(location=[47.6, -117.4], zoom_start=10, tiles=None)
    add_basemap(m)
    html = m.get_root().render()
    assert "cartocdn" not in html.lower()
    assert "arcgisonline.com" in html
    assert '"maxZoom": 16' in html
    assert '"maxNativeZoom": 16' in html


def test_dashboard_maps_use_shared_basemap():
    for path in [*(ROOT / "hydrology").rglob("*.py"), ROOT / "spokane_flood_explorer.py"]:
        text = path.read_text(encoding="utf-8")
        assert "CartoDB" not in text
        if "folium.Map(" in text:
            assert "add_basemap" in text, path.name


def test_condition_colors_differ_for_every_class():
    from hydrology.visualization.map_utils import UNKNOWN_COLOR, get_condition_color, get_condition_label

    percentiles = [5, 17.5, 50, 82.5, 95]
    assert len({get_condition_color(p) for p in percentiles} | {UNKNOWN_COLOR}) == 6
    assert [get_condition_label(p) for p in percentiles] == [
        "Much Below Normal", "Below Normal", "Normal", "Above Normal", "Much Above Normal"]
    assert get_condition_color(None) == UNKNOWN_COLOR


def test_basin_and_ring_let_clicks_reach_the_gages():
    from shapely.geometry import box

    from hydrology.visualization.map_utils import base_map, basin_layer, selected_layer

    m = base_map([47, -117], 8)
    basin_layer(box(-118, 47, -117, 48)).add_to(m)
    selected_layer({"latitude": 47.5, "longitude": -117.5}).add_to(m)
    assert m.get_root().render().count('"interactive": false') == 2
