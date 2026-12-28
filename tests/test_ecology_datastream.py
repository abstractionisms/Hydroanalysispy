"""Tests for the one-file-at-a-time Ecology DataStream cache."""

from datetime import date

import pandas as pd

from hydrology.data.ecology_datastream import (
    DISCHARGE_SUFFIX,
    STAGE_SUFFIX,
    EcologyDataError,
    EcologyFileMissing,
    download_queue,
    load_cached_series,
    parse_daily_table,
    parse_published_years,
    pending_downloads,
    read_index,
    refresh_published_years,
    water_years_overlapping,
)

DISCHARGE = """\
32B100--Touchet R. @ Bolles

DATE         Discharge (cfs)   QUALITY
----------   ---------------   -------
10/01/2023              51.5         1
10/02/2023              49.9         1
11/02/2023                         254

Quality Codes Key:
1 - Good quality REVIEWED data
254 - Rating table exceeded (data will not be reported)
"""

STAGE = """\
DATE         Stage (ft.)   QUALITY
----------   -----------   -------
10/01/2023          3.08         1
10/02/2023          3.07         1
"""

PROVISIONAL = DISCHARGE.replace("         1", "         2", 1)


def test_water_years_follow_the_october_boundary():
    assert water_years_overlapping(date(2024, 1, 1), date(2024, 12, 31)) == [2024, 2025]
    assert water_years_overlapping(date(2024, 10, 1), date(2025, 9, 30)) == [2025]


def test_parser_keeps_withheld_days_blank_and_stops_at_the_code_key():
    table = parse_daily_table(DISCHARGE)

    assert list(table["value"].iloc[:2]) == [51.5, 49.9]
    assert pd.isna(table["value"].iloc[2])
    assert list(table["quality"]) == [1, 1, 254]
    assert table["date"].dt.tz.zone == "America/Los_Angeles"


def test_published_years_ignore_other_stations():
    html = "32B100_2024_DSG_DV 32B100_2024_STG_DV 35B150_2024_DSG_DV"
    years = parse_published_years(html, "32b100")

    assert years == {"discharge_years": [2024], "stage_years": [2024]}


def test_queue_saves_one_file_at_a_time_and_stops_on_failure(tmp_path):
    calls = []

    def fetch(url):
        calls.append(url)
        if len(calls) == 1:
            return b"32B100_2023_DSG_DV 32B100_2024_DSG_DV 32B100_2024_STG_DV"
        if "2023_DSG" in url:
            return DISCHARGE.encode()
        raise EcologyDataError("DataStream returned HTTP 503.")

    refresh_published_years("32B100", fetch=fetch, cache_dir=tmp_path)
    pending = pending_downloads(
        "32B100",
        [2023, 2024],
        DISCHARGE_SUFFIX,
        cache_dir=tmp_path,
    )
    pauses = []
    result = download_queue(
        "32B100",
        pending,
        pause_seconds=2,
        fetch=fetch,
        sleep=pauses.append,
        cache_dir=tmp_path,
    )

    assert [item[0] for item in pending] == [2023, 2024]
    assert len(result.saved) == 1
    assert result.stopped_on == "DataStream returned HTTP 503."
    assert pauses == [2]
    assert not any("STG" in url for url in calls)
    assert pending_downloads("32B100", [2023, 2024], STAGE_SUFFIX, cache_dir=tmp_path) == []


def test_stage_waits_until_discharge_for_that_year_is_saved(tmp_path):
    refresh_published_years(
        "32B100",
        fetch=lambda url: b"32B100_2024_DSG_DV 32B100_2024_STG_DV",
        cache_dir=tmp_path,
    )
    assert pending_downloads("32B100", [2024], STAGE_SUFFIX, cache_dir=tmp_path) == []

    download_queue(
        "32B100",
        [(2024, DISCHARGE_SUFFIX)],
        pause_seconds=0,
        fetch=lambda url: DISCHARGE.encode(),
        cache_dir=tmp_path,
    )

    assert pending_downloads("32B100", [2024], STAGE_SUFFIX, cache_dir=tmp_path) == [
        (2024, STAGE_SUFFIX)
    ]
    download_queue(
        "32B100",
        [(2024, STAGE_SUFFIX)],
        pause_seconds=0,
        fetch=lambda url: STAGE.encode(),
        cache_dir=tmp_path,
    )
    frame = load_cached_series("32B100", date(2023, 10, 1), date(2023, 10, 2), tmp_path)

    assert list(frame["Discharge_cfs"]) == [51.5, 49.9]
    assert list(frame["Gage_Height_ft"]) == [3.08, 3.07]


def test_unknown_station_does_not_call_datastream(tmp_path):
    def fetch(url):
        raise AssertionError(url)

    try:
        download_queue("ZZZ999", [(2024, DISCHARGE_SUFFIX)], fetch=fetch, cache_dir=tmp_path)
    except EcologyDataError as exc:
        assert "catalog" in str(exc)
    else:
        raise AssertionError("expected a catalog error")


# The details page as published from December 2026: periods, but no file links.
DETAILS_PAGE = """
<tr>
  <td data-label="Parameter Name">
      Discharge
      <span class="badge bg-warning-subtle ms-2">
          No data since 12/23/2006
      </span>
  </td>
  <td data-label="Period of Record">
      2004-01-14 - 2006-12-23
  </td>
</tr>
<tr>
  <td data-label="Parameter Name"> Gage Height </td>
  <td data-label="Period of Record"> 2003-06-03 - 2006-12-23 </td>
</tr>
<tr>
  <td data-label="Parameter Name"> Water Temp </td>
  <td data-label="Period of Record"> 1999-06-03 - 2006-12-23 </td>
</tr>
"""


def test_published_years_come_from_the_period_of_record():
    assert parse_published_years(DETAILS_PAGE, "35B150") == {
        "discharge_years": [2004, 2005, 2006, 2007],
        "stage_years": [2003, 2004, 2005, 2006, 2007],
    }


def test_a_year_without_daily_values_does_not_block_later_years(tmp_path):
    def fetch(url):
        if "StationDetails" in url:
            return DETAILS_PAGE.encode()
        if "_2004_" in url:
            raise EcologyFileMissing("no file")
        if "_2005_" in url:
            return b"DATE FLOW QUALITY\n10/01/2004   00:00   No Data   255\n"
        return DISCHARGE.encode()

    refresh_published_years("35B150", fetch=fetch, cache_dir=tmp_path)
    years = [2004, 2005, 2006]
    result = download_queue(
        "35B150",
        pending_downloads("35B150", years, DISCHARGE_SUFFIX, tmp_path),
        pause_seconds=0,
        fetch=fetch,
        cache_dir=tmp_path,
    )

    assert result.stopped_on is None
    assert result.skipped == [(2004, DISCHARGE_SUFFIX), (2005, DISCHARGE_SUFFIX)]
    assert len(result.saved) == 1
    assert pending_downloads("35B150", years, DISCHARGE_SUFFIX, tmp_path) == []
    assert read_index("35B150", tmp_path)["unavailable_discharge_years"] == [2004, 2005]


def test_missing_days_are_not_read_as_zero_flow():
    table = parse_daily_table(
        "08/28/2023              0.00       151\n08/29/2023              0.00         1\n"
    )

    assert pd.isna(table["value"].iloc[0])
    assert table["value"].iloc[1] == 0.0
