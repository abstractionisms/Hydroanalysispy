from datetime import date

import numpy as np
import pandas as pd

from hydrology.app import shared
from hydrology.app.page_modules import overview
from hydrology.core import columns


def test_latest_flow_compares_with_the_reading_24_hours_earlier():
    times = pd.date_range("2026-01-01", periods=24 * 12 * 2, freq="5min", tz="UTC")  # not every gage reports every 15 min
    readings = pd.DataFrame({"value": np.linspace(100, 200, len(times))}, index=times)

    flow, change, when = overview._latest_flow(readings, None)

    day_before = np.interp(len(times) - 1 - 288, [0, len(times) - 1], [100, 200])
    assert flow == 200 and when == times[-1]
    assert change == f"{200 / day_before - 1:+.1%} in 24 h"


def test_seasonal_thresholds_wrap_around_new_year():
    """In late December, early January counts as the same season."""
    days = pd.date_range("2010-01-01", "2020-12-31", freq="D")
    winter = (days.dayofyear <= 40) | (days.dayofyear >= 330)
    history = pd.DataFrame({columns.DISCHARGE: np.where(winter, 100.0, 1.0)}, index=days)
    history.loc[(days.dayofyear <= 7), columns.DISCHARGE] = 500.0

    limits = shared.seasonal_thresholds("35B150", history, date(2020, 12, 28))

    nearby = history[(days.dayofyear >= 348) | (days.dayofyear <= 12)][columns.DISCHARGE]
    assert limits["p50"] == nearby.median() == 100
    assert limits["p90"] == nearby.quantile(0.9) == 500


def test_usgs_thresholds_are_used_when_published(monkeypatch):
    shared._seasonal_thresholds.clear()
    monkeypatch.setattr(shared, "fetch_daily_percentiles", lambda sites, day: {sites[0]: {"p50": 7.0}})

    assert shared.seasonal_thresholds("12422500", None, date(2026, 12, 23)) == {"p50": 7.0}
    shared._seasonal_thresholds.clear()
