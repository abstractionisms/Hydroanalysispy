"""Instantaneous values keep their timestamps until they are averaged."""

import pandas as pd

from hydrology.data import usgs


def _mock_iv(monkeypatch, times, values):
    """Serve readings only from the continuous collection, stamped in UTC like USGS."""
    readings = [{"time": pd.Timestamp(t).tz_convert("UTC").isoformat(), "value": v,
                 "approval_status": "Approved", "qualifier": None, "time_series_id": "a"}
                for t, v in zip(times, values)]
    monkeypatch.setattr(usgs, "get_items",
                        lambda collection, **filters: readings if collection == "continuous" else [])
    monkeypatch.setattr(usgs, "station_timezone", lambda site: "America/Los_Angeles")


def test_instantaneous_values_are_averaged_per_local_day(monkeypatch):
    times = [f"2024-01-01T{h:02d}:00:00.000-08:00" for h in range(24)]
    _mock_iv(monkeypatch, times, range(24))

    df = usgs.fetch_instantaneous_values("1", start_date="2024-01-01", end_date="2024-01-01")

    assert df["value"].tolist() == [11.5]
    assert df.index.tolist() == [pd.Timestamp("2024-01-01")]


def test_raw_instantaneous_values_keep_their_timestamps(monkeypatch):
    times = ["2024-01-01T22:00:00.000-08:00", "2024-01-01T23:00:00.000-08:00"]
    _mock_iv(monkeypatch, times, [1, 2])
    args = dict(start_date="2024-01-01", end_date="2024-01-01", aggregate_to_daily=False)

    local = usgs.fetch_instantaneous_values("1", **args)
    in_utc = usgs.fetch_instantaneous_values("1", utc=True, **args)

    assert local.index[-1] == pd.Timestamp("2024-01-01 23:00")
    assert in_utc.index[-1] == pd.Timestamp("2024-01-02 07:00", tz="UTC")


def test_instantaneous_values_handle_daylight_saving_offsets(monkeypatch):
    times = ["2024-03-10T01:00:00.000-08:00", "2024-03-10T03:00:00.000-07:00"]
    _mock_iv(monkeypatch, times, [1, 3])

    df = usgs.fetch_instantaneous_values("1", start_date="2024-03-10", end_date="2024-03-10")

    assert df["value"].tolist() == [2.0]


def test_local_days_are_requested_in_utc(monkeypatch):
    asked = []
    monkeypatch.setattr(usgs, "get_items", lambda collection, **filters: asked.append(filters["time"]) or [])
    monkeypatch.setattr(usgs, "station_timezone", lambda site: "America/Los_Angeles")

    usgs.fetch_instantaneous_values("1", start_date="2024-07-01", end_date="2024-07-01")

    assert asked == ["2024-07-01T07:00:00Z/2024-07-02T06:59:59Z"]


def test_missing_values_are_not_averaged(monkeypatch):
    times = ["2024-01-01T01:00:00.000-08:00", "2024-01-01T02:00:00.000-08:00"]
    _mock_iv(monkeypatch, times, ["5", None])

    df = usgs.fetch_instantaneous_values("1", start_date="2024-01-01", end_date="2024-01-01")

    assert df["value"].tolist() == [5.0]
