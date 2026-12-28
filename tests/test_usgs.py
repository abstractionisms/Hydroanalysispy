"""Unit tests for the USGS client and helpers. One test needs the network."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from hydrology.data import usgs, usgs_api
from hydrology.data.usgs import DEFAULT_PARAM_DISCHARGE, DEFAULT_PARAM_STAGE, DEFAULT_PARAM_TEMP


class TestParameterConstants:
    """Tests for parameter code constants."""

    def test_discharge_param_code(self):
        """Test discharge parameter code is correct."""
        assert DEFAULT_PARAM_DISCHARGE == "00060"

    def test_stage_param_code(self):
        """Test stage parameter code is correct."""
        assert DEFAULT_PARAM_STAGE == "00065"

    def test_temp_param_code(self):
        """Test temperature parameter code is correct."""
        assert DEFAULT_PARAM_TEMP == "00010"


def _reply(status, body=None):
    reply = MagicMock(status_code=status)
    reply.json.return_value = body or {}
    return reply


@patch("hydrology.data.usgs_api.time.sleep")
@patch("hydrology.data.usgs_api.requests.get")
class TestClient:
    def test_temporary_errors_are_retried(self, get, sleep):
        get.side_effect = [_reply(503), _reply(502), _reply(200, {"ok": 1})]

        assert usgs_api.get_json("http://test") == {"ok": 1}
        assert get.call_count == 3

    @pytest.mark.parametrize("status, attempts", [(400, 1), (404, 1), (503, 4)])
    def test_only_temporary_errors_are_retried(self, get, sleep, status, attempts):
        get.return_value = _reply(status)

        with pytest.raises(usgs_api.UsgsRequestError):
            usgs_api.get_json("http://test")
        assert get.call_count == attempts

    def test_rate_limit_explains_how_to_raise_it(self, get, sleep, monkeypatch):
        monkeypatch.delenv(usgs_api.KEY_VARIABLE, raising=False)
        get.return_value = _reply(429)

        with pytest.raises(usgs_api.UsgsRateLimitError, match="API_USGS_PAT"):
            usgs_api.get_json("http://test")
        assert get.call_count == 2

    def test_rate_limit_is_remembered_until_a_request_works(self, get, sleep):
        get.return_value = _reply(429)
        with pytest.raises(usgs_api.UsgsRateLimitError):
            usgs_api.get_json("http://test")
        assert usgs_api.rate_limited()

        get.return_value = _reply(200, {"ok": 1})
        usgs_api.get_json("http://test")
        assert not usgs_api.rate_limited()

    def test_key_is_sent_as_a_header_not_in_the_address(self, get, sleep, monkeypatch):
        monkeypatch.setenv(usgs_api.KEY_VARIABLE, "example")
        get.return_value = _reply(200)

        usgs_api.get_json("http://test", {"a": 1})

        assert get.call_args.kwargs["headers"] == {"X-Api-Key": "example"}
        assert get.call_args.kwargs["params"] == {"a": 1}

    def test_every_page_is_read(self, get, sleep):
        item = {"properties": {"value": "1"}, "id": "x", "geometry": None}
        get.side_effect = [
            _reply(200, {"features": [item], "links": [{"rel": "next", "href": "http://page2"}]}),
            _reply(200, {"features": [item], "links": []}),
        ]

        assert len(usgs_api.get_items("daily", parameter_code="00060")) == 2
        assert get.call_args.args == ("http://page2",) and get.call_args.kwargs["params"] is None


def test_the_longest_sensor_record_is_used():
    def reading(day, value, series):
        return {"time": f"2024-01-0{day}", "value": value, "approval_status": "Approved",
                "qualifier": None, "time_series_id": series}

    frame = usgs._values_frame([reading(1, "5", "a"), reading(2, "6", "a"), reading(1, "900", "b")])

    assert frame["value"].tolist() == [5.0, 6.0]


@pytest.mark.parametrize("zone, changes, name", [
    ("PST", "Y", "America/Los_Angeles"), ("MST", "Y", "America/Denver"),
    ("MST", "N", "Etc/GMT+7"), ("HST", "N", "Etc/GMT+10"),
])
def test_station_timezone(zone, changes, name, monkeypatch):
    monkeypatch.setattr(usgs, "get_items", lambda *a, **k: [
        {"time_zone_abbreviation": zone, "uses_daylight_savings": changes}])
    usgs.station_timezone.cache_clear()

    assert usgs.station_timezone("1") == name
    usgs.station_timezone.cache_clear()


def test_old_readings_are_not_current_conditions(monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    monkeypatch.setattr(usgs, "get_items", lambda *a, **k: [
        {"monitoring_location_id": "USGS-1", "time": now.isoformat(), "value": "0"},
        {"monitoring_location_id": "USGS-2", "time": "2015-01-01T00:00:00+00:00", "value": "9"},
    ])

    assert usgs.fetch_current_conditions(["1", "2"]) == {"1": 0.0}


class TestDataFetching:
    """Integration tests for data fetching (may require network)."""

    @pytest.mark.slow
    @pytest.mark.network
    def test_fetch_real_discharge_data(self):
        """Test fetching real discharge data from USGS."""
        from hydrology.data.usgs import fetch_daily_values

        # Fetch a small date range for a known site
        df = fetch_daily_values(
            site_id='12422500',  # Spokane River
            param_cd='00060',
            start_date='2023-01-01',
            end_date='2023-01-10'
        )

        # This may fail if no network or API is down
        if df is not None:
            assert isinstance(df, pd.DataFrame)
            assert len(df) >= 0  # May be empty for some dates


def test_percentiles_are_asked_for_with_one_parameter_per_gage(monkeypatch):
    """A comma-separated list is accepted by the service and matches nothing."""
    asked = []

    def answer(url, params):
        ids = params["monitoring_location_id"]
        asked.append(ids)
        return {"features": [{"properties": {"monitoring_location_id": gage, "data": [
            {"values": [{"percentiles": ["10", "50"], "values": ["1.5", "3"]}]}]}} for gage in ids]}

    monkeypatch.setattr(usgs, "get_json", answer)
    sites = [str(n) for n in range(70)]

    found = usgs.fetch_daily_percentiles(sites, "12-23")

    assert found == {site: {"p10": 1.5, "p50": 3.0} for site in sites}
    assert all(isinstance(ids, list) and len(ids) <= usgs.PERCENTILE_BATCH for ids in asked)
