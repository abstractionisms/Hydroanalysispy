"""USGS and Ecology gages load into the same format."""

import pandas as pd
import pytest

from hydrology.data import ecology_export, records, usgs
from hydrology.data.usgs import DailyValuesResult

DAYS = pd.date_range("2024-01-01", periods=3)


def _usgs_items(collection, **filters):
    if filters["parameter_code"] == "00065":
        rows = [("2.0", "Approved", None)] * 3
    else:
        rows = [("10", "Approved", None), ("11", "Provisional", None), ("12", "Approved", ["ESTIMATED"])]
    return [{"time": f"{d:%Y-%m-%d}", "value": v, "approval_status": a, "qualifier": q, "time_series_id": "a"}
            for d, (v, a, q) in zip(DAYS, rows)]


def _ecology_daily(code, start, end):
    return DailyValuesResult(pd.DataFrame({
        "Discharge_cfs": [10.0, 11.0, 12.0], "Gage_Height_ft": 2.0, "Discharge_max_cfs": 13.0,
        "status": ["Approved", "Provisional", "Estimated"]}, index=DAYS))


@pytest.mark.parametrize("station", ["12422500", "35B150"])
def test_both_agencies_give_the_same_frame(station, monkeypatch):
    monkeypatch.setattr(usgs, "get_items", _usgs_items)
    monkeypatch.setattr(ecology_export, "load_ecology_daily", _ecology_daily)

    frame = records.load_station(station, "2024-01-01", "2024-01-03").data

    assert set(frame.columns) == {"Discharge_cfs", "Gage_Height_ft", "status"}
    assert frame["Discharge_cfs"].tolist() == [10, 11, 12]
    assert frame["status"].tolist() == ["Approved", "Provisional", "Estimated"]
    assert frame.index.tz is None and frame.index.equals(DAYS)


@pytest.mark.parametrize("note, status", [
    ("Good quality REVIEWED data", "Approved"),
    ("Good quality provisional data-edited", "Provisional"),
    ("Data not yet checked", "Provisional"),
    ("", "Provisional"),
    ("Estimated from another station, same variable", "Estimated"),
    ("Linear interpolation across gap in records.", "Estimated"),
    ("Questionable estimate", "Estimated"),
])
def test_ecology_notes_map_to_the_common_status(note, status):
    assert ecology_export._status(note) == status
