"""Ecology's export service: ids, parsing, full days, and local copies."""

import io
import zipfile
from types import SimpleNamespace

import pandas as pd
import pytest

from hydrology.data import ecology_datastream as archive
from hydrology.data import ecology_export as export
from hydrology.data.ecology_datastream import EcologyDataError

FLOW_ID = "cbad62bc-c920-448b-866b-a4b289499512"
STAGE_ID = "d940ed45-b67d-47d0-a043-1874f1b9c88c"
PAGE = f"""
<label for="chkParam-{FLOW_ID}" class="form-check-label small mb-1">
    Discharge
</label>
<label for="chkParam-{STAGE_ID}" class="form-check-label"> Gage Height </label>
<label for="chkAllParams">All Available Parameters</label>
"""


def _zip(times, values, parameter="Discharge", note="Estimated data; Secondary Quality Codes<=4"):
    stamps = pd.DatetimeIndex(times).strftime("%m/%d/%Y %I:%M:%S %p")
    rows = "".join(f"35B150,{parameter},ft^3/s,None,{t},{v},{note},Unspecified,Working\n"
                   for t, v in zip(stamps, values))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as file:
        file.writestr("data.csv", "Location,Parameter,Unit,Method,Date/Time,Result Value,"
                                  "Qualifier,Grade,Approval Level\n" + rows)
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def separate_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "CACHE_DIR", tmp_path / "ecology")


def test_series_ids_come_from_the_export_form():
    assert export.parse_series_ids(PAGE) == {"Discharge": FLOW_ID, "Gage Height": STAGE_ID}


@pytest.mark.parametrize("step, readings", [("15min", 96), ("30min", 48)])
def test_full_days_are_averaged(step, readings):
    times = pd.date_range("2024-03-10", periods=readings, freq=step)

    days = export.daily_means(export.parse_export(_zip(times, range(readings))))

    assert days["Discharge_cfs"].tolist() == [(readings - 1) / 2]
    assert days["status"].tolist() == ["Estimated"]


@pytest.mark.parametrize("few, expected", [("Good quality provisional data", "Provisional"),
                                           ("Estimated data", "Estimated")])
def test_a_day_is_only_as_certain_as_its_least_certain_reading(few, expected):
    times = pd.date_range("2024-03-10", periods=96, freq="15min")
    readings = pd.DataFrame({"parameter": "Discharge", "time": times, "value": 5.0,
                             "qualifier": ["Good quality reviewed data"] * 93 + [few] * 3})

    assert export.daily_means(readings)["status"].tolist() == [expected]


def test_days_with_withheld_readings_are_left_out():
    times = pd.date_range("2024-01-01", periods=96, freq="15min")[:80]

    assert export.daily_means(export.parse_export(_zip(times, [5.0] * 80)))["Discharge_cfs"].empty


def test_unexpected_reply_is_a_clear_error():
    with pytest.raises(EcologyDataError, match="expected format"):
        export.parse_export(b"<html>maintenance</html>")


def test_long_periods_are_split_and_failures_are_reported():
    asked = []

    def get(url, params):
        if "sta" in params:
            return SimpleNamespace(text=PAGE)
        asked.append(params)
        if params["periodStart"] >= "2013-01-01":
            raise EcologyDataError("HTTP 500")
        times = pd.date_range(params["periodStart"], periods=96, freq="15min")
        return SimpleNamespace(content=_zip(times, [2.0] * 96))

    result = export.fetch_daily_means("35B150", "2010-01-01", "2015-12-31", get=get, sleep=lambda s: None)

    assert [p["paramArray"] for p in asked] == [[FLOW_ID, STAGE_ID]] * 2
    assert result.data["Discharge_cfs"].tolist() == [2.0]
    assert result.failed_ranges == [(asked[1]["periodStart"], "2015-12-31")]


def test_station_without_exported_discharge_says_so():
    page = PAGE.replace("Discharge", "Air Temp")

    with pytest.raises(EcologyDataError, match="no discharge"):
        export.fetch_daily_means("35B150", "2020-01-01", "2020-12-31",
                                 get=lambda url, params: SimpleNamespace(text=page))


def test_annual_peaks_use_whole_water_years(monkeypatch):
    index = pd.date_range("2010-10-01", "2013-01-31")
    daily = pd.DataFrame({"Discharge_max_cfs": 10.0}, index=index)
    daily.loc["2011-12-05"] = 900.0
    monkeypatch.setattr(export, "load_ecology_daily", lambda *a: export.DailyValuesResult(daily))

    peaks = export.annual_peaks("35B150")

    assert peaks["water_year"].tolist() == [2011, 2012]
    assert peaks["peak_discharge_cfs"].tolist() == [10.0, 900.0]
