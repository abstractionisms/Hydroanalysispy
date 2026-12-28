from hydrology.app import plot_config
from hydrology.visualization.plots import PLOTS


def test_sets_and_compare_list_only_name_real_single_gage_plots():
    named = [key for keys in plot_config.FIGURE_SETS.values() for key in keys]

    assert sorted(named) == sorted(plot_config.SINGLE_SITE_PLOTS)  # every figure, once
    assert set(plot_config.SINGLE_SITE_PLOTS) | set(plot_config.REACH_PLOTS) == set(PLOTS)


def test_figures_a_record_cannot_fill_are_not_offered():
    short = plot_config.supported_plots(plot_config.SINGLE_SITE_PLOTS, years=3, has_stage=False)

    assert "timeseries" in short
    assert not {"flood_frequency", "7q10_analysis", "annual_trend", "rating_curve"} & set(short)
    assert plot_config.supported_plots(plot_config.SINGLE_SITE_PLOTS, 40, True) == plot_config.SINGLE_SITE_PLOTS
