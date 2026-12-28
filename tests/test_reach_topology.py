from hydrology.analysis.reach_topology import (
    ReachPair,
    build_reach_chain,
    classify_pair_direction,
    derive_adjacent_reaches,
    validate_reach_pair,
)


def test_classify_pair_direction_accepts_downstream_metadata():
    sites = [
        {"site_id": "up", "direction": "upstream", "distance_km": 8.0},
        {"site_id": "down", "direction": "downstream", "distance_km": 12.0},
    ]

    assert classify_pair_direction("up", "down", sites, origin_site_id="origin") == "ordered"


def test_validate_reach_pair_flags_same_station():
    pair = validate_reach_pair("12422500", "12422500", related_sites=[])

    assert pair.status == "invalid"
    assert "same station" in pair.notes[0]


def test_validate_reach_pair_flags_unverified_direction():
    pair = validate_reach_pair(
        "12422500",
        "12424000",
        related_sites=[{"site_id": "12424000", "direction": "upstream"}],
    )

    assert isinstance(pair, ReachPair)
    assert pair.status == "unverified"


def test_build_reach_chain_orders_sites_from_upstream_to_downstream():
    selected = ["A", "B", "C"]
    navigation_sites = [
        {"site_id": "C", "direction": "downstream", "distance_km": 20.0},
        {"site_id": "A", "direction": "upstream", "distance_km": 15.0},
        {"site_id": "B", "direction": "upstream", "distance_km": 5.0},
    ]

    chain = build_reach_chain(selected, navigation_sites, origin_site_id="origin")

    assert [station.site_id for station in chain.stations] == ["A", "B", "C"]
    assert chain.status == "verified"


def test_derive_adjacent_reaches_returns_continuum_pairs():
    selected = ["A", "B", "C"]
    navigation_sites = [
        {"site_id": "A", "direction": "upstream", "distance_km": 15.0},
        {"site_id": "B", "direction": "upstream", "distance_km": 5.0},
        {"site_id": "C", "direction": "downstream", "distance_km": 20.0},
    ]
    chain = build_reach_chain(selected, navigation_sites, origin_site_id="origin")

    reaches = derive_adjacent_reaches(chain)

    assert [(reach.upstream_site_id, reach.downstream_site_id) for reach in reaches] == [("A", "B"), ("B", "C")]


def test_sampling_points_do_not_crowd_out_gages(monkeypatch):
    from hydrology.data import nldi

    points = [{"site_id": f"lake{i}", "latitude": 47.0 + i / 1000, "longitude": -117.0} for i in range(30)]
    gage = {"site_id": "12419000", "latitude": 47.7, "longitude": -116.9}
    monkeypatch.setattr(nldi, "get_site_info", lambda site: {"latitude": 47.0, "longitude": -117.0})
    monkeypatch.setattr(nldi, "navigate_network",
                        lambda site, mode, km: [*points, gage] if mode.startswith("up") else [])

    found = nldi.discover_related_sites("12422500", max_sites=25, only_sites={"12419000"})

    assert [site["site_id"] for site in found] == ["12419000"]


def test_a_dam_listed_as_several_structures_is_counted_once(monkeypatch):
    from shapely.geometry import box

    from hydrology.data import basins

    def structure(nid, name, storage, lon):
        return {"geometry": {"type": "Point", "coordinates": [lon, 47.5]}, "properties": {
            "NIDID": nid, "NAME": name, "NID_STORAGE": storage, "DAM_HEIGHT": 60, "YEAR_COMPLETED": 1906,
            "PRIMARY_PURPOSE": "Hydroelectric"}}

    class Answer:
        raise_for_status = staticmethod(lambda: None)
        json = staticmethod(lambda: {"features": [
            structure("ID1", "North channel", 225000, -117.1), structure("ID1", "South channel", 225000, -117.2),
            structure("WA2", "Small", None, -117.3), structure("WA3", "Outside", 9, -110.0)]})

    monkeypatch.setattr(basins.requests, "get", lambda *a, **k: Answer)

    dams = basins.dams_in_basin(box(-118, 47, -117, 48))

    assert [(d["name"], d["storage_acre_ft"]) for d in dams] == [("North channel", 225000), ("Small", None)]


def test_channels_of_one_dam_with_their_own_ids_count_once(monkeypatch):
    """Post Falls: three channels, two more NIDIDs, one lake of 225,000 acre-feet."""
    from shapely.geometry import box

    from hydrology.data import basins

    def channel(nidid, federal, name, storage=225000):
        return {"geometry": {"type": "Point", "coordinates": [-117.5, 47.5]}, "properties": {
            "NIDID": nidid, "FEDERAL_ID": federal, "NAME": name, "DAM_HEIGHT": 30, "NID_STORAGE": storage,
            "YEAR_COMPLETED": 1906, "PRIMARY_PURPOSE": "Hydroelectric"}}

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"features": [
                channel("ID00497", "ID00220S002", "South"), channel("ID00220", "ID00220", "Middle"),
                channel("ID00496", "ID00220S001", "North"), channel("ID00262", "ID00262", "Hayden Lake", 38000)]}

    monkeypatch.setattr(basins.requests, "get", lambda *a, **k: Reply())

    assert [dam["storage_acre_ft"] for dam in basins.dams_in_basin(box(-118, 47, -117, 48))] == [225000, 38000]


def test_dikes_around_one_lake_count_once_and_other_dams_all_count(monkeypatch):
    """Lake Tapps is one lake behind 14 dikes; mine ponds with one name are separate."""
    from shapely.geometry import box

    from hydrology.data import basins

    def dam(number, name, storage, lon=-122.15):
        return {"geometry": {"type": "Point", "coordinates": [lon, 47.2]}, "properties": {
            "NIDID": f"WA{number}", "FEDERAL_ID": f"WA{number}", "NAME": name, "DAM_HEIGHT": 30, "NID_STORAGE": storage,
            "YEAR_COMPLETED": 1911, "PRIMARY_PURPOSE": "Hydroelectric"}}

    class Reply:
        raise_for_status = staticmethod(lambda: None)
        json = staticmethod(lambda: {"features": [
            dam(1, "Mud Mountain Dam", 106000), dam(2, "Tapps Lake Dike No 4", 58340), dam(3, "Tapps Lake Dike No 6", 43000),
            dam(4, "Tapps Lake Backflow Prevention Structure", 55500), dam(5, "Tapps Lake Dike No 9", 26000, lon=-121.0),
            dam(6, "Lucky Friday No 3", 1130), dam(7, "Lucky Friday No 4", 624)]})

    monkeypatch.setattr(basins.requests, "get", lambda *a, **k: Reply)

    found = basins.dams_in_basin(box(-123, 47, -120, 48))

    assert [d["storage_acre_ft"] for d in found] == [106000, 58340, 26000, 1130, 624]
