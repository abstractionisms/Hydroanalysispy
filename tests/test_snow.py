"""Snow water comes from long-running stations in the basin."""

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from hydrology.data import snow

STATIONS = pd.DataFrame({
    "station": ["low", "high", "late", "new", "nearby", "far"],
    "name": ["Low", "High", "Late", "New", "Nearby", "Far"],
    "latitude": [47.2, 47.8, 47.5, 47.5, 48.05, 49.0], "longitude": [-121.0] * 6,
    "elevation_m": [900, 1800, 1500, 1400, 1300, 1200], "first_year": [1980, 1981, 2001, 2020, 1980, 1980],
})

REPORTING_ON = snow._reporting_on


@pytest.fixture(autouse=True)
def service(monkeypatch):
    monkeypatch.setattr(snow, "snow_stations", lambda: STATIONS)
    monkeypatch.setattr(snow, "basin_outline", lambda *a: box(-121.5, 47, -120.5, 48))
    monkeypatch.setattr(snow, "_reporting_on", lambda codes, day: frozenset(codes))


def _names(outline=None, monkeypatch=None):
    if monkeypatch:
        monkeypatch.setattr(snow, "basin_outline", lambda *a: outline)
    return list(snow.stations_for_gage("1", 47, -121)["station"])


def test_long_records_in_the_basin_are_used_lowest_first():
    assert _names() == ["low", "high"]  # not the late one, which would shorten the average


def test_a_nearby_station_stands_in_only_when_the_basin_has_none(monkeypatch):
    assert _names(box(-121.5, 47.9, -120.5, 48.0), monkeypatch) == ["nearby"]


def test_no_station_or_no_basin_means_no_snow(monkeypatch):
    assert _names(box(-118, 45, -117, 46), monkeypatch) == []
    assert _names(None, monkeypatch) == []
    assert snow.load_snow("1", 47, -121, "2020-01-01", "2020-01-05").data.empty


def test_a_day_counts_only_when_every_station_reports(monkeypatch):
    def reply(path, **ask):
        days = [str(d.date()) for d in pd.date_range("2020-01-01", "2020-01-20")]
        low = [{"date": d, "value": 10.0} for d in days[2:]]                      # starts two days late
        high = [{"date": d, "value": 20.0} for i, d in enumerate(days) if i != 5]  # one day missing
        return [{"stationTriplet": name, "data": [{"values": rows}]} for name, rows in [("low", low), ("high", high)]]

    monkeypatch.setattr(snow, "_get", reply)
    data = snow.load_snow("1", 47, -121, "2020-01-01", "2020-01-20").data[snow.SNOW_WATER]

    assert data.index[0] == pd.Timestamp("2020-01-03") and len(data) == 18
    np.testing.assert_allclose(data, 15 * 25.4)  # inches to millimeters, gap of one day filled


def test_a_refused_request_is_tried_again_and_a_dead_service_is_reported(monkeypatch):
    class Reply:
        def __init__(self, status):
            self.status_code = status

        def raise_for_status(self):
            if self.status_code != 200:
                raise snow.requests.HTTPError(str(self.status_code))

        def json(self):
            return ["ok"]

    replies = [403, 403, 200]
    monkeypatch.setattr(snow.time, "sleep", lambda s: None)
    monkeypatch.setattr(snow.requests, "get", lambda *a, **k: Reply(replies.pop(0)))
    assert snow._get("data") == ["ok"]

    monkeypatch.setattr(snow.requests, "get", lambda *a, **k: Reply(403))
    result = snow.load_snow("1", 47, -121, "2020-01-01", "2020-01-05")
    assert result.data.empty and result.failed_ranges == [("2020-01-01", "2020-01-05")]


def test_the_saved_list_covers_the_northwest():
    stations = pd.read_csv(snow.STATIONS_CSV)

    assert stations["station"].is_unique and stations.notna().all().all()
    assert {"WA", "OR", "ID", "MT"} <= set(stations["station"].str.split(":").str[1])


def test_a_station_that_went_quiet_does_not_stop_the_average(monkeypatch):
    """On the Chiwawa one station stopped in July, and the snow with it."""
    monkeypatch.setattr(snow, "_reporting_on", REPORTING_ON.__wrapped__)
    now = pd.Timestamp.now().normalize()

    def reply(path, stationTriplets, beginDate, endDate, **ask):
        days = pd.date_range(beginDate, endDate)
        values = {"low": [d for d in days if d < now - pd.Timedelta(days=145)], "high": list(days)}
        return [{"stationTriplet": code, "data": [{"values": [{"date": str(d.date()), "value": 10.0} for d in values[code]]}]}
                for code in stationTriplets.split(",")]

    monkeypatch.setattr(snow, "_get", reply)

    data = snow.load_snow("1", 47, -121, str((now - pd.Timedelta(days=300)).date()), str(now.date())).data

    assert data.index[-1] == now and len(data) == 301
    assert _names() == ["high"]
