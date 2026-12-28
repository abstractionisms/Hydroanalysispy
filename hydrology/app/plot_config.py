"""Which figures each page offers, and the chips to pick them."""

from typing import Iterable, List

import streamlit as st

from hydrology.visualization.plots import PLOTS
from hydrology.visualization.registry import keys_in_category

REACH_PLOTS = keys_in_category(PLOTS, "reach")
SINGLE_SITE_PLOTS = [key for key in PLOTS if key not in REACH_PLOTS]

# Every single-gage figure is in exactly one set, so none is hard to find
FIGURE_SETS = {
    "Summary": ["timeseries", "flow_duration", "monthly_boxplot", "annual_trend"],
    "Floods": ["flood_frequency", "rating_curve", "recession_curves", "anomaly_detection"],
    "Low flow": ["low_flow_trend", "7q10_analysis", "summer_low_flow_trend", "baseflow_separation"],
    "Rain": ["precip_discharge", "lag_correlation", "lagged_precip", "double_mass_curve"],
    "Temperature": ["hexbin_temp", "seasonal_scatter", "correlation_matrix", "anomaly"],
    "Patterns": ["discharge_heatmap", "temporal_heatmap", "cumulative_departure", "spectral_analysis"],
}

# Already four panels, so it cannot be one of several
NOT_SIDE_BY_SIDE = {"temporal_heatmap"}


def supported_plots(keys: Iterable[str], years: int, has_stage: bool) -> List[str]:
    """The figures that this much record can fill."""
    return [key for key in keys if PLOTS[key].min_years <= years and (has_stage or PLOTS[key].category != "stage")]


def figure_set_picker(years: int, has_stage: bool) -> List[str]:
    """Tap a ready-made set, or change it figure by figure."""
    name = st.pills("Figures", list(FIGURE_SETS), default="Summary", key="figure_set", required=True)
    offered = supported_plots(SINGLE_SITE_PLOTS, years, has_stage)
    with st.expander("Change the figures"):
        chosen = st.pills(
            "Figures in this set", offered, selection_mode="multi", format_func=lambda key: PLOTS[key].name,
            default=[key for key in FIGURE_SETS[name] if key in offered],
            key=f"figures_{name}_{len(offered)}", label_visibility="collapsed")
    return [key for key in offered if key in chosen]


def compare_plot_picker(key: str, years: int, has_stage: bool) -> str:
    """Tap a set, then one of its figures, to draw side by side."""
    offered = {name: [plot for plot in supported_plots(keys, years, has_stage) if plot not in NOT_SIDE_BY_SIDE]
               for name, keys in FIGURE_SETS.items()}
    offered = {name: keys for name, keys in offered.items() if keys}
    set_key = f"{key}_set"
    if st.session_state.get(set_key) not in offered:
        st.session_state[set_key] = next(iter(offered))
    name = st.pills("Figures", list(offered), key=set_key, required=True)
    return st.pills("Figure", offered[name], default=offered[name][0], format_func=lambda k: PLOTS[k].name,
                    key=f"{key}_{name}_{len(offered[name])}", required=True, label_visibility="collapsed")
