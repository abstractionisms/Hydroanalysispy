"""Low flows are N-day averages, computed one way everywhere."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from hydrology.analysis import frequency


def _flow_with_one_day_dips(years=12):
    index = pd.date_range("2000-01-01", periods=365 * years, freq="D")
    flow = pd.Series(100.0, index=index)
    flow[(index.month == 8) & (index.day == 15)] = 30.0
    return flow


def test_seven_day_low_is_an_average_not_a_single_day():
    lows = frequency.annual_n_day_low_flow(_flow_with_one_day_dips(), days=7)

    assert lows.to_numpy() == pytest.approx(90.0)


def test_seven_day_low_does_not_average_across_seasons_or_gaps():
    index = pd.date_range("2000-01-01", "2002-12-31", freq="D")
    flow = pd.Series(np.where(index.month == 6, 10.0, 100.0), index=index)
    flow = flow.drop(flow.loc["2001-06-05":"2001-06-28"].index)

    lows = frequency.annual_n_day_low_flow(flow, days=7, months=[6, 7, 8, 9])

    assert lows.loc[2000] == pytest.approx(10.0)
    # Only 29-30 June survive the gap, so the lowest full window is 29 June - 5 July.
    assert lows.loc[2001] == pytest.approx((2 * 10 + 5 * 100) / 7)


def test_7q10_plot_uses_seven_day_average():
    from hydrology.visualization.plots import plot_7q10_analysis

    rng = np.random.default_rng(0)
    flow = _flow_with_one_day_dips(20) + rng.normal(0, 0.5, 365 * 20)
    fig, ax = plt.subplots()
    plot_7q10_analysis(ax, df_q=flow.to_frame("Discharge_cfs"))
    label = " ".join(t.get_text() for t in ax.texts)
    plt.close(fig)

    assert float(label.split("7Q10 = ")[1].split(" cfs")[0]) == pytest.approx(90, abs=2)


def test_7q10_ignores_partial_years_at_the_ends_of_a_record():
    flow = pd.Series(100.0, index=pd.date_range("2000-01-01", "2012-12-31", freq="D"))

    lows = frequency.low_flow_frequency(flow)["annual_mins"]["7d_min"]

    assert lows.index.tolist() == list(range(2000, 2012))


def _years_with_dry_summers(dry_years, years=20):
    index = pd.date_range("2000-10-01", periods=366 * years, freq="D")
    noise = np.random.default_rng(4).normal(0, 1, len(index))
    flow = pd.Series(50 + noise + 5 * (index.year % 7), index=index)
    flow[(index.month == 8) & (index.year <= 2000 + dry_years)] = 0.0
    return flow


def test_7q10_is_zero_when_more_than_one_year_in_ten_runs_dry():
    assert frequency.low_flow_frequency(_years_with_dry_summers(5))["7q10"] == 0


def test_occasional_dry_years_lower_the_7q10_estimate():
    never_dry = frequency.low_flow_frequency(_years_with_dry_summers(0))["7q10"]
    once_dry = frequency.low_flow_frequency(_years_with_dry_summers(1))["7q10"]

    assert 0 < once_dry < never_dry


def test_7q10_plot_handles_a_river_that_runs_dry():
    from hydrology.visualization.plots import plot_7q10_analysis

    fig, ax = plt.subplots()
    plot_7q10_analysis(ax, df_q=_years_with_dry_summers(8).to_frame("Discharge_cfs"))
    text = " ".join(t.get_text() for t in ax.texts)
    plt.close(fig)

    assert "7Q10 = 0.0 cfs" in text


def test_seven_day_average_covers_seven_days_across_daylight_saving():
    index = pd.date_range("2024-03-01", "2024-03-31", freq="D", tz="America/Los_Angeles")
    flow = pd.Series(range(31), index=index, dtype=float)

    means = frequency.n_day_mean_flow(flow, 7).dropna()

    assert np.allclose(means, flow.iloc[6:] - 3)


def test_two_years_of_another_regime_are_called_a_poor_fit():
    """Cedar River: 4 cfs in two years, then never below 31 once a minimum was kept."""
    lows = [4.1, 4.4, *np.linspace(31.6, 42.4, 23)]
    days = pd.date_range("2000-10-01", periods=25 * 365 + 7, freq="D")
    year = days.year + (days.month >= 10) - 2001
    flow = pd.Series(np.where(days.month == 8, np.array([*lows, 40])[year], 200.0), index=days)

    assert frequency.low_flow_fit_is_poor(frequency.low_flow_frequency(flow))
    steady = flow.where(year >= 2, 35.0 + 165 * (days.month != 8))
    assert not frequency.low_flow_fit_is_poor(frequency.low_flow_frequency(steady))
