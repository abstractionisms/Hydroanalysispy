from hydrology.app.page_modules.reach_analysis import (
    _build_reach_candidate_options,
    _build_recommended_reach_pairs,
    _clip_flowlines_between_gages,
    _estimate_reach_km,
    _pair_key,
)


def test_estimate_reach_km_from_navigation_distance_difference():
    related_sites = [
        {"site_id": "up", "direction": "upstream", "distance_km": 12.0},
        {"site_id": "down", "direction": "downstream", "distance_km": 8.0},
    ]

    assert _estimate_reach_km("up", "origin", related_sites, "origin") == 12.0
    assert _estimate_reach_km("origin", "down", related_sites, "origin") == 8.0
    assert _estimate_reach_km("up", "down", related_sites, "origin") == 20.0


def test_build_reach_candidate_options_groups_both_directions():
    candidates = _build_reach_candidate_options(
        "anchor",
        "Anchor gage",
        [
            {
                "site_id": "up",
                "name": "Upstream gage",
                "direction": "upstream",
                "distance_km": 5.2,
            },
            {
                "site_id": "down",
                "name": "Downstream gage",
                "direction": "downstream",
                "distance_km": 7.8,
            },
        ],
    )

    labels = [candidate["label"] for candidate in candidates]

    assert labels[0].startswith("Anchor | anchor")
    assert labels[1].startswith("Upstream | up")
    assert labels[2].startswith("Downstream | down")
    assert candidates[1]["site_id"] == "up"
    assert candidates[2]["site_id"] == "down"


def test_build_recommended_reach_pairs_prefers_mainstem_pairs():
    candidates = [
        {"site_id": "anchor", "name": "Anchor", "position": "Anchor", "distance_km": 0.0, "label": "Anchor | anchor | 0.0 km | Anchor"},
        {"site_id": "up", "name": "Upper", "position": "Upstream", "distance_km": 5.0, "label": "Upstream | up | 5.0 km | Upstream"},
        {"site_id": "trib", "name": "Creek", "position": "Tributary", "distance_km": 3.0, "label": "Tributary | trib | 3.0 km | Tributary"},
        {"site_id": "down", "name": "Lower", "position": "Downstream", "distance_km": 8.0, "label": "Downstream | down | 8.0 km | Downstream"},
    ]

    pairs = _build_recommended_reach_pairs("anchor", candidates, max_pairs=5)

    assert pairs[0]["upstream_id"] == "up"
    assert pairs[0]["downstream_id"] == "anchor"
    assert pairs[1]["upstream_id"] == "anchor"
    assert pairs[1]["downstream_id"] == "down"
    assert all(pair["upstream_id"] != pair["downstream_id"] for pair in pairs)
    assert any(pair["kind"] == "tributary context" for pair in pairs)


def test_pair_key_is_stable_and_readable():
    assert _pair_key("12419000", "12422000") == "12419000__12422000"


def test_clip_flowlines_between_gages_limits_highlight_to_selected_points():
    import geopandas as gpd
    from shapely.geometry import LineString

    flowlines = gpd.GeoDataFrame(
        {"name": ["mainstem"]},
        geometry=[LineString([(0, 0), (10, 0)])],
        crs="EPSG:3857",
    )

    clipped = _clip_flowlines_between_gages(
        flowlines,
        upstream_lat=0,
        upstream_lon=3,
        downstream_lat=0,
        downstream_lon=7,
    )

    assert clipped is not None
    assert round(clipped.geometry.iloc[0].length, 6) == 4
    assert list(clipped.geometry.iloc[0].coords) == [(3.0, 0.0), (7.0, 0.0)]


def test_clip_flowlines_between_gages_traces_connected_mainline_segments():
    import geopandas as gpd
    from shapely.geometry import LineString

    flowlines = gpd.GeoDataFrame(
        {"name": ["lower", "middle", "upper"]},
        geometry=[
            LineString([(0, 0), (4, 0)]),
            LineString([(4, 0), (4, 3)]),
            LineString([(4, 3), (8, 3)]),
        ],
        crs="EPSG:3857",
    )

    clipped = _clip_flowlines_between_gages(
        flowlines,
        upstream_lat=3,
        upstream_lon=7,
        downstream_lat=0,
        downstream_lon=1,
    )

    assert clipped is not None
    coords = list(clipped.geometry.iloc[0].coords)
    assert coords == [(7.0, 3.0), (4.0, 3.0), (4.0, 0.0), (1.0, 0.0)]
    assert round(clipped.geometry.iloc[0].length, 6) == 9.0


def test_pair_labels_name_the_other_gage_and_its_distance():
    candidates = _build_reach_candidate_options("1", "Anchor", [
        {"site_id": "2", "name": "Upper River", "direction": "upstream", "distance_km": 12.4},
        {"site_id": "3", "name": "Side Creek", "direction": "upstream", "navigation_mode": "upstream_trib",
         "distance_km": 5.0},
    ])

    assert [pair["label"] for pair in _build_recommended_reach_pairs("1", candidates)] == [
        "Upper River (2), 12 km upstream", "Side Creek (3), 5 km on a tributary"]
