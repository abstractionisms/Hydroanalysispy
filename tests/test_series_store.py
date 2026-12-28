"""The local store downloads only what it does not already hold."""

from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from hydrology.data import series_store
from hydrology.data.usgs import DailyValuesResult


class Source:
    """Stands in for a data service and remembers what it was asked for."""

    def __init__(self, value=1.0, tz=None):
        self.value, self.tz, self.asked, self.fail = value, tz, [], False

    def __call__(self, start, end):
        self.asked.append((start, end))
        if self.fail:
            return DailyValuesResult(pd.DataFrame(columns=["value"]), [(start, end)])
        index = pd.date_range(start, end, tz=self.tz)
        return DailyValuesResult(pd.DataFrame({"value": self.value}, index=index))


@pytest.fixture
def source():
    return Source()


def _age(monkeypatch, delta):
    class Later(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + delta

    monkeypatch.setattr(series_store, "datetime", Later)


@pytest.mark.parametrize("tz", [None, "UTC"])
def test_repeat_and_narrower_requests_do_not_download(tz):
    source = Source(tz=tz)
    series_store.load_series("a", "2000-01-01", "2010-12-31", source)
    result = series_store.load_series("a", "2005-01-01", "2005-01-31", source)

    assert len(source.asked) == 1
    assert len(result.data) == 31


def test_only_missing_dates_are_downloaded(source):
    series_store.load_series("a", "2005-01-01", "2006-12-31", source)
    result = series_store.load_series("a", "2004-01-01", "2008-12-31", source)

    assert source.asked[1:] == [("2004-01-01", "2004-12-31"), ("2007-01-01", "2008-12-31")]
    assert result.data.index.equals(pd.date_range("2004-01-01", "2008-12-31"))


def test_a_separate_period_fills_the_gap_between(source):
    series_store.load_series("a", "2000-01-01", "2000-12-31", source)
    series_store.load_series("a", "2005-01-01", "2005-12-31", source)

    assert source.asked[-1] == ("2001-01-01", "2005-12-31")


def test_recent_values_are_rechecked_and_replaced(source, monkeypatch):
    today = datetime.now(timezone.utc).date()
    series_store.load_series("a", "2015-01-01", today.isoformat(), source)
    source.value = 2.0
    _age(monkeypatch, timedelta(hours=2))
    result = series_store.load_series("a", "2015-01-01", today.isoformat(), source).data

    assert len(source.asked) == 2
    assert date.fromisoformat(source.asked[1][0]) >= today - timedelta(days=121)
    assert result["value"].iloc[0] == 1.0 and result["value"].iloc[-1] == 2.0
    assert not result.index.has_duplicates


def test_old_periods_are_not_rechecked_hourly(source, monkeypatch):
    series_store.load_series("a", "2000-01-01", "2005-12-31", source)
    _age(monkeypatch, timedelta(days=2))
    series_store.load_series("a", "2000-01-01", "2005-12-31", source)

    assert len(source.asked) == 1


def test_everything_is_refreshed_monthly(source, monkeypatch):
    series_store.load_series("a", "2000-01-01", "2005-12-31", source)
    _age(monkeypatch, timedelta(days=31))
    series_store.load_series("a", "2001-01-01", "2001-12-31", source)

    assert source.asked[-1] == ("2000-01-01", "2005-12-31")


def test_failures_are_reported_and_not_saved(source):
    source.fail = True
    first = series_store.load_series("a", "2000-01-01", "2000-12-31", source)
    source.fail = False
    second = series_store.load_series("a", "2000-01-01", "2000-12-31", source)

    assert first.failed_ranges == [("2000-01-01", "2000-12-31")] and first.data.empty
    assert second.failed_ranges == [] and len(second.data) == 366


def test_failed_recheck_keeps_the_saved_copy(source, monkeypatch):
    today = datetime.now(timezone.utc).date().isoformat()
    series_store.load_series("a", "2020-01-01", today, source)
    source.fail = True
    _age(monkeypatch, timedelta(hours=2))
    result = series_store.load_series("a", "2020-01-01", today, source)

    assert result.failed_ranges == []
    assert result.data.index[-1] == pd.Timestamp(today)


def test_damaged_file_is_downloaded_again(source):
    series_store.load_series("a", "2000-01-01", "2000-12-31", source)
    next(series_store.STORE_DIR.glob("*.parquet")).write_bytes(b"broken")

    assert len(series_store.load_series("a", "2000-01-01", "2000-12-31", source).data) == 366
    assert len(source.asked) == 2


def test_a_gage_without_data_is_remembered():
    asked = []

    def nothing(start, end):
        asked.append(start)
        return DailyValuesResult(pd.DataFrame(columns=["value"]))

    for _ in range(2):
        assert series_store.load_series("a", "2000-01-01", "2000-12-31", nothing).data.empty
    assert len(asked) == 1
