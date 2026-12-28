"""Similar years are picked by what is known on the day, and tested on the past."""

import numpy as np
import pandas as pd
import pytest

from hydrology.analysis import similar_years as sy
from hydrology.analysis.seasonal_context import compare_year, describe_year

YEARS = range(1985, 2028)
APRIL = 183


def _tables(snow_drives_flow: bool):
    """Winter flow is noise. Summer flow is each year's snow, or more noise."""
    rng = np.random.default_rng(3)
    size = pd.Series(rng.uniform(100, 900, len(YEARS)), index=YEARS)
    days = pd.Index(range(1, 366), name="day")
    winter = pd.DataFrame(rng.uniform(50, 150, (365, len(YEARS))), index=days, columns=YEARS)
    summer = size if snow_drives_flow else pd.Series(rng.uniform(100, 900, len(YEARS)), index=YEARS)
    flow = winter.copy()
    flow.loc[APRIL + 1:] = np.tile(summer, (365 - APRIL, 1))
    snow = pd.DataFrame(np.tile(size, (365, 1)), index=days, columns=YEARS)
    return flow, snow, size


def test_picks_have_the_closest_snow_when_snow_makes_the_summer():
    flow, snow, size = _tables(True)
    flow.loc[APRIL + 1:, 2027] = np.nan

    found = sy.find_similar(flow, None, snow, 2027, APRIL)

    closest = (size.rank() - size.rank()[2027]).drop(2027).abs().nsmallest(12).index
    assert len(found.years) == 7 and set(found.years) <= set(closest)
    assert found.rest[found.years[0]] == pytest.approx(size[found.years[0]] / size.drop(2027).median())
    assert found.actual is None and found.pool == 42
    assert found.gain > 0.6
    assert "Worth watching" in sy.describe_trust(found)


def test_no_link_to_the_past_is_called_no_forecast():
    flow, snow, _ = _tables(False)

    found = sy.find_similar(flow, None, snow, 2027, APRIL)

    assert found.gain < sy.HELPS
    assert "Not a forecast" in sy.describe_trust(found)


def test_what_really_happened_never_affects_the_picks():
    flow, snow, _ = _tables(True)
    before = sy.find_similar(flow, None, snow, 2010, APRIL)
    flow.loc[APRIL + 1:, 2010] *= 50

    after = sy.find_similar(flow, None, snow, 2010, APRIL)

    assert after.years == before.years and after.gain == before.gain
    assert after.actual == pytest.approx(50 * before.actual)
    assert "2010 itself carried" in sy.describe_similar(after)


def test_too_few_years_or_a_dry_river_gives_nothing():
    flow, snow, _ = _tables(True)

    assert sy.find_similar(flow.loc[:, 2010:], None, snow, 2027, APRIL) is None
    flow.loc[APRIL + 1:] = 0
    assert sy.find_similar(flow, None, snow, 2027, APRIL) is None


def test_missing_snow_or_a_bare_summer_is_left_out_of_the_match():
    flow, snow, _ = _tables(True)

    late = snow.copy()
    late.loc[:, 2027] = np.nan
    assert "snow" not in sy.find_similar(flow, None, late, 2027, APRIL).signals
    assert "snow" not in sy.find_similar(flow, None, snow / 100, 2027, APRIL).signals


def test_the_year_so_far_reads_snow_on_the_same_day():
    flow, snow, size = _tables(True)
    flow.loc[APRIL + 1:, 2027] = np.nan
    snow.loc[APRIL - 1:, 2027] = np.nan  # two days late

    so_far = compare_year(flow, None, 2027, snow)

    assert so_far.snow_share == pytest.approx(size[2027] / size.drop(2027).median())
    assert "Mountain snow holds" in describe_year(so_far, 2027)
    assert compare_year(flow, None, 2027, snow / 100).snow_share is None
