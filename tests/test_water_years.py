"""The period picker offers only what a gage has."""

import numpy as np
import pandas as pd
import pytest

from hydrology.analysis.seasonal_context import by_water_year
from hydrology.app import water_years as wy
from hydrology.visualization.interactive import monthly_change


def _flow(start, end, value=1.0):
    days = pd.date_range(start, end, freq="D")
    return pd.Series(value, index=days)


def test_a_water_year_runs_from_october_and_is_named_after_its_end():
    period = wy.Period(2001, 2003)

    assert (period.start, period.end, period.years) == ("2000-10-01", "2003-09-30", 3)


def test_yearly_summary_shows_gaps_and_part_years():
    flow = pd.concat([_flow("2000-10-01", "2001-09-30", 10.0), _flow("2003-04-01", "2003-09-30", 30.0)])

    summary = wy.yearly_summary(flow)

    assert list(summary.index) == [2001, 2002, 2003]
    assert summary["share"].tolist() == pytest.approx([1.0, 0.0, 183 / 365])
    assert summary["mean"][2001] == 10.0 and np.isnan(summary["mean"][2002])


def test_this_year_counts_as_full_so_far_but_not_complete():
    today = pd.Timestamp.now().normalize()
    start = pd.Timestamp(today.year - (today.month < 10), 10, 1)
    if (today - start).days < 5 or (today - start).days > 320:
        pytest.skip("too close to the turn of the water year")

    summary = wy.yearly_summary(_flow(start, today - pd.Timedelta(days=1)))

    assert summary["share"].iloc[-1] == pytest.approx(1) and not summary["complete"].iloc[-1]


def test_the_opening_period_is_the_latest_thirty_years_all_gages_share():
    long = wy.yearly_summary(_flow("1950-10-01", "2020-09-30"))
    short = wy.yearly_summary(_flow("1998-10-01", "2015-09-30"))

    assert wy.best_period([long]) == wy.Period(1991, 2020)
    assert wy.best_period([long, short]) == wy.Period(1999, 2015)
    assert wy.limits([long, short]) == (1951, 2020)


def test_gages_that_never_overlap_still_open_on_their_own_years():
    early = wy.yearly_summary(_flow("1960-10-01", "1965-09-30"))
    late = wy.yearly_summary(_flow("2000-10-01", "2005-09-30"))

    assert wy.best_period([early, late]).last == 2005


def test_monthly_change_compares_the_same_month():
    first, second = _flow("2000-10-01", "2002-09-30", 100.0), _flow("2010-10-01", "2012-09-30", 100.0)
    second[second.index.month == 4] = 150.0

    change = monthly_change(by_water_year(first), by_water_year(second))

    assert list(change.index[[0, -1]]) == ["Oct", "Sep"]
    assert change["Apr"] == pytest.approx(0.5) and change.drop("Apr").abs().max() == pytest.approx(0)


def test_the_opening_period_does_not_reach_back_across_a_long_gap():
    whole = wy.yearly_summary(_flow("1940-10-01", "2025-09-30"))
    broken = wy.yearly_summary(pd.concat([_flow("1947-10-01", "1950-09-30"), _flow("2015-10-01", "2025-09-30")]))

    assert wy.best_period([whole, broken]) == wy.Period(2016, 2025)
