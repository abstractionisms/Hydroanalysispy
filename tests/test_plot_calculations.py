"""Plots show the same numbers as the analysis functions."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from hydrology.analysis.baseflow import lyne_hollick_filter
from hydrology.analysis.frequency import fit_flood_frequency, flood_quantile, low_flow_frequency
from hydrology.analysis.indicators import calculate_baseflow_index_timeseries
from hydrology.visualization import plots


@pytest.fixture(scope="module")
def flow():
    index = pd.date_range("1995-10-01", "2020-09-30", freq="D")
    noise = np.random.default_rng(0).normal(0, 0.25, len(index))
    season = np.cos((index.dayofyear - 120) / 365 * 2 * np.pi)
    return pd.Series(np.exp(6 + season + noise), index=index)


def _draw(function, flow):
    fig, ax = plt.subplots()
    function(ax, df_q=flow.to_frame("Discharge_cfs"))
    text = " ".join([ax.get_title(), *(t.get_text() for t in ax.texts)])
    plt.close(fig)
    return text


def test_7q10_plot_matches_low_flow_frequency(flow):
    assert f"7Q10 = {low_flow_frequency(flow)['7q10']:.1f} cfs" in _draw(plots.plot_7q10_analysis, flow)


def test_flood_plot_matches_lp3_fit(flow):
    fit = fit_flood_frequency(flow.groupby(flow.index.year + (flow.index.month >= 10)).max().to_numpy(), distributions=["lp3"])["lp3"]

    assert f"Q100 = {flood_quantile(fit, 0.01):,.0f} cfs" in _draw(plots.plot_flood_frequency, flow)


def test_baseflow_plot_and_indicator_match_the_filter(flow):
    separation = lyne_hollick_filter(flow)
    indicator = calculate_baseflow_index_timeseries(flow)

    assert f"Baseflow Index = {separation.bfi:.2f}" in _draw(plots.plot_baseflow_separation, flow)
    pd.testing.assert_series_equal(indicator["baseflow"], separation.components["baseflow"])


@pytest.mark.parametrize("name", ["gev", "gumbel", "lp3", "pearson3", "lognormal"])
def test_flood_quantile_matches_stored_quantiles(name):
    peaks = stats.gumbel_r.rvs(loc=9000, scale=2500, size=60, random_state=2)
    fit = fit_flood_frequency(peaks, distributions=[name])[name]

    assert flood_quantile(fit, 0.01) == pytest.approx(fit.quantiles[100])


def _axis(function, **data):
    fig, ax = plt.subplots()
    function(ax, **data)
    return fig, ax


def test_lag_plot_finds_the_response_time_despite_opposite_seasons():
    """Rain falls in winter, snowmelt peaks in June, and rain reaches the river 2 days later."""
    index = pd.date_range("2005-01-01", "2020-12-31", freq="D")
    rng = np.random.default_rng(1)
    wet_season = 1 + np.cos(index.dayofyear / 365 * 2 * np.pi)
    precip = pd.Series(rng.gamma(0.3, 8, len(index)) * wet_season, index=index)
    snowmelt = 1000 * np.exp(-1.5 * np.cos((index.dayofyear - 10) / 365 * 2 * np.pi))
    flow = snowmelt * (1 + 0.02 * precip.shift(2, fill_value=0))
    assert precip.corr(flow) < 0  # flow itself points the wrong way

    fig, ax = _axis(plots.plot_lag_correlation,
                    df_merged=pd.DataFrame({"Discharge_cfs": flow, "Precip_mm": precip}))
    assert "2 days later" in ax.get_title()
    plt.close(fig)


def test_trend_is_only_named_when_it_beats_the_scatter():
    years = pd.date_range("1990-01-01", "2019-12-31", freq="D")
    noise = np.random.default_rng(3).normal(0, 100, 30)[years.year - 1990]
    level = pd.Series(1000 + noise, index=years)
    assert "no clear trend" in _draw(plots.plot_annual_trend, level)
    assert "increasing" in _draw(plots.plot_annual_trend, level + 40 * (years.year - 1990))


def test_annual_means_leave_out_part_years(flow):
    fig, ax = _axis(plots.plot_annual_trend, df_q=flow.to_frame("Discharge_cfs"))
    assert [ax.lines[0].get_xdata()[i] for i in (0, -1)] == [1996, 2019]
    plt.close(fig)


@pytest.mark.parametrize("function", [plots.plot_timeseries, plots.plot_anomaly_detection])
def test_dry_spells_are_shown_and_not_bridged_by_a_line(flow, function):
    dry = flow.copy()
    dry["2019-07-01":"2019-09-30"] = 0
    fig, ax = _axis(function, df_q=dry.to_frame("Discharge_cfs"))
    line = next(item for item in ax.lines if item.get_label() == "Discharge")
    assert np.isnan(pd.Series(line.get_ydata(), index=line.get_xdata())["2019-08-01"])
    assert "No flow (92 days)" in [item.get_label() for item in ax.lines]
    plt.close(fig)


def test_low_flow_window_plot_reports_the_trend_it_finds():
    """The title used to say "declining" for every pair of gages."""
    days = pd.date_range("2005-01-01", "2024-12-31", freq="D")
    window = (days.month == 8) | (days.month == 9)
    upstream = pd.Series(np.where(window, 500.0, 5000.0), index=days)
    gain = 200 + 10 * (days.year - 2005) + np.random.default_rng(2).normal(0, 1, 20)[days.year - 2005]
    fig, ax = _axis(plots.plot_paired_annual_lows,
                    df_upstream=upstream.to_frame("Discharge_cfs"),
                    df_downstream=(upstream + gain).to_frame("Discharge_cfs"))
    assert "+10.0 cfs per year" in ax.get_title()
    plt.close(fig)


def test_dark_theme_leaves_no_dark_text_or_lines(flow):
    from matplotlib.colors import to_rgb

    from hydrology.visualization.composer import style_matplotlib_dark

    fig, ax = _axis(plots.plot_7q10_analysis, df_q=flow.to_frame("Discharge_cfs"))
    ax.plot([2, 5], [1, 1], color="navy")
    style_matplotlib_dark(fig)
    colors = [item.get_color() for item in [*ax.texts, *ax.lines]]
    assert min(np.dot(to_rgb(c), (0.2126, 0.7152, 0.0722)) for c in colors) > 0.4
    assert all(np.mean(t.get_bbox_patch().get_facecolor()[:3]) < 0.2 for t in ax.texts if t.get_bbox_patch())
    plt.close(fig)


def test_flood_plot_uses_the_published_peaks_it_is_given(flow):
    peaks = pd.DataFrame({"peak_discharge_cfs": np.linspace(5000, 9000, 30), "water_year": range(1930, 1960), "group": "Not regulated"})
    fig, ax = plt.subplots()
    plots.plot_flood_frequency(ax, df_q=flow.to_frame("Discharge_cfs"), peaks=peaks)
    title = ax.get_title()
    plt.close(fig)

    assert "30 peaks (not regulated, 1930-1959)" in title


def test_a_year_that_starts_in_october_has_no_annual_low_flow(flow):
    """1995 has only its wet months, so its lowest week is not the year's."""
    fig, ax = plt.subplots()
    plots.plot_low_flow_trend(ax, df_q=flow.to_frame("Discharge_cfs"))
    years = [round(bar.get_x() + bar.get_width() / 2) for bar in ax.patches]
    plt.close(fig)

    assert years == list(range(1996, 2020))  # 2020 ends in September
