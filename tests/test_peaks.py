"""Regulated and dam-affected peaks stay out of natural flood estimates."""

import pandas as pd

from hydrology.analysis import peaks as pk


def _peaks(*runs):
    """Runs of (count, code), one peak a year from 1920."""
    codes = [code for count, code in runs for _ in range(count)]
    return pd.DataFrame({"peak_discharge_cfs": range(100, 100 + len(codes)),
                         "water_year": range(1920, 1920 + len(codes)), "qualifier": codes})


def test_natural_peaks_come_first_and_point_to_todays_river():
    split = pk.split_peaks(_peaks((30, ""), (1, "DAMFAILURE"), (50, "REGULATED"), (2, "MAXDAILYMEAN, REGULATED")))

    assert split.default == pk.NATURAL
    assert {name: len(part) for name, part in split.groups.items()} == {pk.NATURAL: 30, pk.REGULATED: 52, pk.ALL: 82}
    text = pk.describe_group(split, pk.NATURAL)
    assert "not today's flood risk" in text and "1 dam-failure peak left out" in text


def test_a_river_that_is_always_regulated_is_still_shown_and_said():
    split = pk.split_peaks(_peaks((135, "REGULATED")))  # the Spokane at Spokane

    assert list(split.groups) == [pk.REGULATED]
    assert "only while operations stay the same" in pk.describe_group(split, split.default)


def test_too_few_natural_peaks_are_not_fitted():
    split = pk.split_peaks(_peaks((7, ""), (53, "REGULATED")))

    assert split.default == pk.REGULATED and pk.NATURAL not in split.groups


def test_unknown_regulation_stays_in_and_is_counted():
    split = pk.split_peaks(_peaks((20, ""), (15, "UNKNOWNREGULATION")))

    assert len(split.groups[pk.ALL]) == 35 and split.default == pk.ALL
    assert "For 15 of them" in pk.describe_group(split, pk.ALL)


def test_dry_years_and_missing_codes_and_short_records():
    peaks = _peaks((12, ""))
    peaks.loc[0, "peak_discharge_cfs"] = 0

    assert len(pk.split_peaks(peaks.drop(columns="qualifier")).groups[pk.ALL]) == 11  # Ecology has no codes
    assert pk.split_peaks(_peaks((9, ""))).groups == {}
    assert pk.split_peaks(pd.DataFrame()).groups == {}  # a gage without a peak-flow record
