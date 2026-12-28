"""Drought history and baseflow share, shown inside Site Analysis."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hydrology.app.shared import fetch_climate, show_chart
from hydrology.app.interpretation import describe_standardized_index
from hydrology.core import columns
from hydrology.analysis.indicators import (
    calculate_spi, calculate_sri,
    calculate_baseflow_index_timeseries)
from hydrology.analysis.baseflow import compare_baseflow_methods
from hydrology.visualization.interactive import _log_ticks, apply_hydro_theme, drought_figure


def _summarize_baseflow_methods(flow: pd.Series) -> dict:
    """Return dashboard-ready baseflow method comparison labels."""
    comparison = compare_baseflow_methods(flow)
    return {
        "Lyne-Hollick BFI": f"{comparison['lyne_hollick_bfi']:.2f}",
        "Eckhardt BFI": f"{comparison['eckhardt_bfi']:.2f}",
        "Difference": f"{comparison['bfi_difference']:.2f}",
        "Agreement": str(comparison["agreement"]).title(),
    }


def render_drought(flow, site_id, site_info, start_str, end_str):
    """Precipitation and flow on the same standardized scale."""
    months = st.radio("Averaged over", [1, 3, 6, 12], index=1, horizontal=True, key="drought_months",
                      format_func=lambda m: f"{m} month" + ("s" if m > 1 else ""),
                      help="Short windows show recent weather. Long windows show groundwater and reservoirs.")
    sri = calculate_sri(flow, windows=[months])
    if sri.empty or sri.iloc[:, 0].notna().sum() == 0:
        st.warning("This needs at least 10 years of flow.")
        return
    sri = sri.iloc[:, 0]
    with st.spinner("Loading basin precipitation (up to a minute the first time)..."):
        climate = _fetch_precip_data_result(site_id, site_info["latitude"], site_info["longitude"], start_str, end_str)
    spi = None
    if climate["precip"] is not None:
        spi = calculate_spi(climate["precip"], windows=[months]).iloc[:, 0]

    cards = st.columns(2)
    for card, name, index in [(cards[0], "Precipitation now", spi), (cards[1], "River flow now", sri)]:
        latest = None if index is None else index.dropna()
        if latest is None or latest.empty:
            card.metric(name, "N/A")
            continue
        card.metric(name, f"{latest.iloc[-1]:+.1f}", delta=describe_standardized_index(latest.iloc[-1])[0],
                    delta_color="off", delta_arrow="off", help=f"Standardized index for the {months} month(s) to {latest.index[-1]:%B %Y}.")
    show_chart(drought_figure(sri, spi, months), key="chart_drought")
    st.caption("0 is usual for the time of year. Below the dotted line (-1.3) is severe drought. "
               "Flow that stays low after precipitation recovers points to depleted groundwater. " + climate["note"])


def render_baseflow(df_q, desc):
    """Render Baseflow Index trend analysis."""
    st.caption(
        "Ratio of baseflow to total flow. Declining BFI may indicate "
        "reduced baseflow contribution; interpret as a groundwater proxy, not a direct aquifer measurement."
    )

    window = st.slider("Rolling window (days)", 30, 365, 90, step=30, key="bfi_window")

    bfi_df = calculate_baseflow_index_timeseries(df_q[columns.DISCHARGE], window_days=window)

    if bfi_df.empty:
        st.warning("Insufficient data for BFI analysis")
        return

    # Current BFI
    current_bfi = bfi_df['bfi'].dropna().iloc[-1] if not bfi_df['bfi'].dropna().empty else None

    col1, col2, col3 = st.columns(3)
    with col1:
        if current_bfi is not None:
            st.metric("Current BFI", f"{current_bfi:.2f}",
                         help="Baseflow Index: fraction of flow separated as baseflow. 0-1, higher = more sustained/baseflow-dominated flow.")
    with col2:
        mean_bfi = bfi_df['bfi'].mean()
        st.metric("Mean BFI", f"{mean_bfi:.2f}",
                         help="Long-term average Baseflow Index. Higher = more sustained/baseflow-dominated flow.")
    with col3:
        if current_bfi is not None:
            delta = current_bfi - mean_bfi
            st.metric("vs Mean", f"{delta:+.2f}",
                     delta="Above" if delta > 0 else "Below",
                     delta_color="normal" if delta > 0 else "inverse")

    method_summary = _summarize_baseflow_methods(df_q[columns.DISCHARGE])
    st.caption("Method comparison for the selected period")
    method_cols = st.columns(4)
    for col, (label, value) in zip(method_cols, method_summary.items()):
        with col:
            st.metric(label, value, delta_color="off", delta_arrow="off")

    # BFI time series
    fig = make_subplots(
        rows=2, cols=1, row_heights=[0.6, 0.4],
        shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=["Baseflow Separation", f"Rolling {window}-Day BFI"])

    # Baseflow + quickflow stacked area
    fig.add_trace(go.Scatter(
        x=bfi_df.index, y=bfi_df['baseflow'],
        mode='lines', name='Baseflow',
        line=dict(width=0), fill='tozeroy',
        fillcolor='rgba(31, 119, 180, 0.4)',
        hovertemplate='%{x|%Y-%m-%d}<br>Baseflow: %{y:,.0f} cfs<extra></extra>'), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=bfi_df.index, y=bfi_df['total_flow'],
        mode='lines', name='Total Flow',
        line=dict(color='#1f77b4', width=1),
        fill='tonexty', fillcolor='rgba(255, 127, 14, 0.3)',
        hovertemplate='%{x|%Y-%m-%d}<br>Total: %{y:,.0f} cfs<extra></extra>'), row=1, col=1)

    # BFI line
    bfi_series = bfi_df['bfi'].dropna()
    fig.add_trace(go.Scatter(
        x=bfi_series.index, y=bfi_series.values,
        mode='lines', name='BFI',
        line=dict(color='#2ca02c', width=2),
        hovertemplate='%{x|%Y-%m-%d}<br>BFI: %{y:.2f}<extra></extra>'), row=2, col=1)

    # Mean BFI reference line
    fig.add_hline(
        y=mean_bfi, line_dash="dash", line_color="#8b9cb0",
        row=2, col=1, annotation_text=f"Mean: {mean_bfi:.2f}",
        annotation_font_color="#e7eef7",
    )

    fig.update_layout(
        height=600,
        hovermode='x unified',
    )
    flowing = bfi_df["total_flow"][bfi_df["total_flow"] > 0]
    fig.update_yaxes(title_text="Discharge (cfs)", type="log", **_log_ticks(flowing.min(), flowing.max()), row=1, col=1)
    fig.update_yaxes(title_text="BFI", range=[0, 1], row=2, col=1)
    apply_hydro_theme(fig)

    show_chart(fig, key="bfi_chart")


def _valid_coords(lat, lon) -> tuple[float, float] | tuple[None, None]:
    """Parse and validate lat/lon (reject None/NaN/out-of-range)."""
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return None, None
    if not (np.isfinite(lat_f) and np.isfinite(lon_f)):
        return None, None
    if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
        return None, None
    return lat_f, lon_f


def _fetch_precip_data_result(site_id, lat, lon, start_str, end_str):
    """Basin precipitation as {'precip': series or None, 'note': what it stands for}."""
    lat_f, lon_f = _valid_coords(lat, lon)
    if lat_f is None:
        return {"precip": None, "note": "This gage has no usable coordinates, so its basin cannot be found."}
    climate, note = fetch_climate(site_id, lat_f, lon_f, start_str, end_str)
    precip = climate[columns.PRECIPITATION].dropna() if climate is not None else None
    return {"precip": precip if precip is not None and not precip.empty else None, "note": note}
