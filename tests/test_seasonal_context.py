"""One water year against the others."""

import numpy as np
import pandas as pd
import pytest

from hydrology.analysis import seasonal_context as sc


@pytest.fixture(scope="module")
def flow():
    days = pd.date_range("1999-10-01", "2026-03-15", freq="D", tz="UTC")
    return pd.Series(np.random.default_rng(5).gamma(2, 100, len(days)), index=days)


def test_every_day_lands_in_its_row_including_leap_years(flow):
    table = sc.by_water_year(flow)

    for day in ("2003-10-01", "2004-02-28", "2004-03-01", "2005-03-01", "2004-09-30", "2020-12-31"):
        date = pd.Timestamp(day)
        year = date.year + (date.month >= 10)
        row = table.index[table[year] == flow[day + " 00:00:00+00:00"]]
        assert len(row) == 1 and sc.day_date(row[0], year) == date
    assert table[2004].notna().sum() == 365  # February 29 is left out


def test_usual_flow_pools_a_week_either_side_of_other_years(flow):
    usual = sc.usual_flow(sc.by_water_year(flow), 2026)

    past = flow[:"2025-09-30"]
    keep = [(d.month, d.day) in {(1, n) for n in range(1, 9)} | {(12, n) for n in range(25, 32)} for d in past.index]
    assert usual.loc[93, "p25"] == pytest.approx(np.percentile(past[keep], 25))  # January 1


def test_shares_compare_the_same_days(flow):
    table = sc.by_water_year(flow)
    precip = table / 50

    so_far = sc.compare_year(table, precip, 2026)

    totals = [flow[f"{y - 1}-10-01":f"{y}-03-15"].pipe(lambda s: s[~((s.index.month == 2) & (s.index.day == 29))]).sum()
              for y in range(2000, 2027)]
    assert so_far.day == 166  # March 15
    assert so_far.flow_share == pytest.approx(totals[-1] / np.median(totals[:-1]))
    assert so_far.precip_share == pytest.approx(so_far.flow_share)


def test_too_few_years_gives_no_range(flow):
    table = sc.by_water_year(flow["2020-10-01":])

    assert sc.usual_flow(table, 2026) is None
    assert sc.compare_year(table, None, 2026).flow_share is None


def test_a_river_that_is_usually_dry_is_not_called_a_short_record():
    days = pd.date_range("2000-10-01", "2026-12-20", freq="D")
    flow = pd.Series(np.where(days.month == 6, 50.0, 0.0), index=days)

    so_far = sc.compare_year(sc.by_water_year(flow), None, 2027)

    assert so_far.usually_dry and so_far.flow_share is None
    assert "no water by this date" in sc.describe_year(so_far, 2027)
