"""One daily-value loader that says when part of a record failed to load."""

import pandas as pd

from hydrology.data import usgs
from hydrology.data.usgs_api import UsgsRateLimitError, UsgsRequestError


def _readings(start, end):
    return [{"time": f"{d:%Y-%m-%d}", "value": "100", "approval_status": "Approved",
             "qualifier": None, "time_series_id": "a"} for d in pd.date_range(start, end)]


def _serve(monkeypatch, failing_year=None, error=None):
    requests_made = []

    def fake_get(collection, **filters):
        start, end = filters["time"].split("/")
        requests_made.append((start, end))
        if start <= f"{failing_year}-06-01" <= end:
            raise error
        return _readings(start, end)

    monkeypatch.setattr(usgs, "get_items", fake_get)
    return requests_made


def test_failed_chunk_is_reported(monkeypatch):
    _serve(monkeypatch, 2005, UsgsRequestError("HTTP 503"))

    result = usgs.fetch_daily_values_result("1", start_date="2000-01-01", end_date="2014-12-31")

    assert len(result.failed_ranges) == 1
    start, end = result.failed_ranges[0]
    assert start < "2005-06-01" < end
    assert result.data.loc[start:end].empty
    assert len(result.data) + (pd.Timestamp(end) - pd.Timestamp(start)).days + 1 == 5479


def test_whole_range_is_one_request(monkeypatch):
    requests_made = _serve(monkeypatch, 1900, UsgsRequestError("HTTP 503"))

    result = usgs.fetch_daily_values_result("1", start_date="1950-01-01", end_date="2024-12-31")

    assert len(requests_made) == 1
    assert len(result.data) == 27394


def test_no_data_is_not_a_failure(monkeypatch):
    monkeypatch.setattr(usgs, "get_items", lambda *a, **k: [])

    result = usgs.fetch_daily_values_result("1", start_date="2000-01-01", end_date="2014-12-31")

    assert result.data.empty and result.failed_ranges == []


def test_rate_limit_stops_further_requests(monkeypatch):
    requests_made = _serve(monkeypatch, 2005, UsgsRateLimitError("limit"))

    result = usgs.fetch_daily_values_result("1", start_date="2000-01-01", end_date="2014-12-31")

    assert len(requests_made) == 1
    assert result.failed_ranges == [("2000-01-01", "2014-12-31")]


def test_app_loader_returns_flow_and_failed_ranges(monkeypatch):
    from hydrology.app import shared

    shared.fetch_discharge_result.clear()
    data = pd.DataFrame({"value": [0.0, 5.0]}, index=pd.date_range("2024-01-01", periods=2))
    failed = [("2020-01-01", "2023-12-31")]
    monkeypatch.setattr(shared, "load_daily_values",
                        lambda *a, **k: usgs.DailyValuesResult(data, failed))

    df, missing = shared.fetch_discharge_result("1", "00060", "2020-01-01", "2024-01-02")

    assert df["Discharge_cfs"].tolist() == [0.0, 5.0]
    assert missing == failed


def test_dry_and_tidal_days_are_kept(monkeypatch):
    data = pd.DataFrame({"value": [0.0, -40.0, 5.0]}, index=pd.date_range("2024-01-01", periods=3))
    monkeypatch.setattr(usgs, "fetch_daily_values_result", lambda *a, **k: usgs.DailyValuesResult(data))

    assert usgs.fetch_discharge_data("1")["Discharge_cfs"].tolist() == [0.0, -40.0, 5.0]
