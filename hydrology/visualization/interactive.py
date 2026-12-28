"""
Interactive Plotly chart functions for the Hydrology Dashboard.

Provides hover/zoom/pan versions of the most-used plots:
- Hydrograph with percentile bands
- Flow Duration Curve with Koehler (2025) dQ/dt coloring
- Multi-site comparison overlay with unified hover
- Baseflow separation waterfall for reach analysis
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, Any, Optional

from ..analysis.frequency import flood_quantile
from ..core.logging_setup import get_logger

logger = get_logger(__name__)


def _discharge_yaxis_layout(values, title: str = "Discharge (cfs)") -> dict:
    """Build a Plotly y-axis config that fits the data instead of a fixed log span.

    Uses log only when the positive data truly spans multiple orders of magnitude.
    Otherwise linear with padding so moderate-range FDCs/hydrographs are readable.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"title": title, "type": "linear", "rangemode": "tozero"}

    pos = arr[arr > 0]
    if pos.size == 0:
        # All non-positive — stay linear and pin near zero
        lo, hi = float(np.min(arr)), float(np.max(arr))
        if lo == hi:
            pad = abs(lo) * 0.1 + 1.0
            return {"title": title, "type": "linear", "range": [lo - pad, hi + pad]}
        pad = (hi - lo) * 0.08
        return {"title": title, "type": "linear", "range": [lo - pad, hi + pad]}

    # Use robust high/low so a few zeros or spikes do not crush the scale
    q_lo = float(np.nanpercentile(pos, 1))
    q_hi = float(np.nanpercentile(pos, 99.5))
    q_lo = max(q_lo, float(np.min(pos)))
    q_hi = max(q_hi, float(np.max(pos)), q_lo * 1.01)
    span_ratio = q_hi / max(q_lo, 1e-9)

    # Multi-order FDC (flashy basins): log, but clamp range to the data envelope
    if span_ratio >= 40 and q_lo > 0:
        log_lo = np.log10(max(q_lo * 0.85, 1e-3))
        log_hi = np.log10(q_hi * 1.15)
        if log_hi <= log_lo:
            log_hi = log_lo + 0.5
        return {
            "title": title,
            "type": "log",
            "range": [log_lo, log_hi],
            **_log_ticks(q_lo, q_hi),
        }

    # Typical moderate range: linear, data-driven
    lo = float(np.min(arr[arr >= 0])) if np.any(arr >= 0) else float(np.min(arr))
    hi = float(np.max(arr))
    if hi <= lo:
        pad = abs(hi) * 0.1 + 1.0
        return {"title": title, "type": "linear", "range": [max(0.0, lo - pad), hi + pad]}
    pad = (hi - lo) * 0.08
    return {
        "title": title,
        "type": "linear",
        "range": [max(0.0, lo - pad), hi + pad],
        "rangemode": "tozero" if lo >= 0 and lo < hi * 0.05 else "normal",
    }


def _log_ticks(low: float, high: float) -> dict:
    """Axis settings for plain numbers on a log scale: 1-2-5 steps when few decades show."""
    return {"tickformat": ",.6~g", "dtick": "D2" if high / max(low, 1e-9) < 200 else 1, "exponentformat": "none"}


def _daily_with_gaps(series: pd.Series) -> pd.Series:
    """Daily values with missing days kept empty, so a line does not bridge them."""
    return series.dropna().resample("D").mean()


def interactive_hydrograph(
    df_q: pd.DataFrame,
    df_hist: pd.DataFrame = None,
    discharge_col: str = 'Discharge_cfs',
    title: str = "Discharge Hydrograph",
    show_percentile_bands: bool = False,
    aggregation: str = "daily",
) -> go.Figure:
    """
    Interactive Plotly hydrograph with hover, zoom, and optional percentile bands.

    Args:
        df_q: Discharge DataFrame (datetime index, discharge_col column)
        df_hist: Optional historical DataFrame for computing percentile bands
        discharge_col: Column name for discharge values
        title: Plot title
        show_percentile_bands: Whether to show 10/25/50/75/90th percentile envelopes
        aggregation: 'daily', 'weekly', or 'monthly'

    Returns:
        Plotly Figure
    """
    if df_q is None or df_q.empty or discharge_col not in df_q.columns:
        fig = go.Figure()
        fig.add_annotation(text="No discharge data available", xref="paper", yref="paper",
                          x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="#9bb4c8"))
        return apply_hydro_theme(fig)

    # Resample if requested
    q_series = _daily_with_gaps(df_q[discharge_col])
    if aggregation == "weekly":
        q_series = q_series.resample('W').mean()
    elif aggregation == "monthly":
        q_series = q_series.resample('ME').mean()

    fig = go.Figure()

    # Percentile bands from historical data
    hist_source = df_hist if df_hist is not None else df_q
    if show_percentile_bands and hist_source is not None and not hist_source.empty:
        hist_col = discharge_col if discharge_col in hist_source.columns else 'value'
        if hist_col in hist_source.columns:
            hist_vals = hist_source[hist_col].dropna()
            if len(hist_vals) > 365:
                # Compute day-of-year percentiles
                hist_df = pd.DataFrame({'value': hist_vals, 'doy': hist_vals.index.dayofyear})
                percentiles = hist_df.groupby('doy')['value'].quantile([0.10, 0.25, 0.50, 0.75, 0.90]).unstack()
                percentiles.columns = ['p10', 'p25', 'p50', 'p75', 'p90']

                # Map to current year's dates for display
                year = q_series.index.max().year if not q_series.empty else pd.Timestamp.now().year
                band_dates = pd.date_range(f'{year}-01-01', f'{year}-12-31', freq='D')
                band_doy = band_dates.dayofyear

                # Only plot bands for DOYs we have
                valid_doys = percentiles.index.intersection(band_doy)
                if len(valid_doys) > 30:
                    band_x = [band_dates[band_dates.dayofyear == d][0] for d in valid_doys if d in band_dates.dayofyear]
                    p10 = [percentiles.loc[d, 'p10'] for d in valid_doys]
                    p25 = [percentiles.loc[d, 'p25'] for d in valid_doys]
                    p50 = [percentiles.loc[d, 'p50'] for d in valid_doys]
                    p75 = [percentiles.loc[d, 'p75'] for d in valid_doys]
                    p90 = [percentiles.loc[d, 'p90'] for d in valid_doys]

                    # 10-90th band
                    fig.add_trace(go.Scatter(
                        x=band_x + band_x[::-1],
                        y=p90 + p10[::-1],
                        fill='toself', fillcolor='rgba(100, 149, 237, 0.1)',
                        line=dict(width=0), name='10-90th percentile',
                        hoverinfo='skip', showlegend=True
                    ))

                    # 25-75th band
                    fig.add_trace(go.Scatter(
                        x=band_x + band_x[::-1],
                        y=p75 + p25[::-1],
                        fill='toself', fillcolor='rgba(100, 149, 237, 0.2)',
                        line=dict(width=0), name='25-75th percentile',
                        hoverinfo='skip', showlegend=True
                    ))

                    # Median line
                    fig.add_trace(go.Scatter(
                        x=band_x, y=p50,
                        mode='lines', name='Median',
                        line=dict(color='rgba(100, 149, 237, 0.5)', width=1, dash='dash'),
                        hovertemplate='Median: %{y:,.0f} cfs<extra></extra>'
                    ))

    # Main discharge trace
    fig.add_trace(go.Scatter(
        x=q_series.index, y=q_series.values,
        mode='lines', name='Discharge',
        line=dict(color='#1f77b4', width=2),
        hovertemplate='%{x|%Y-%m-%d}<br>%{y:,.0f} cfs<extra></extra>'
    ))

    yaxis = _discharge_yaxis_layout(q_series.values)
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis=yaxis,
        height=450,
        hovermode='x unified',
    )

    return apply_hydro_theme(fig)


def interactive_fdc(
    df_q: pd.DataFrame,
    discharge_col: str = 'Discharge_cfs',
    title: str = "Flow Duration Curve",
    color_by_dqdt: bool = True,
) -> go.Figure:
    """
    Interactive Flow Duration Curve with optional Koehler (2025) dQ/dt coloring.

    Points colored by rate of change:
    - Blue = rising limb (dQ/dt > 0)
    - Red = falling limb (dQ/dt < 0)
    - Gray = stable (|dQ/dt| < threshold)

    Args:
        df_q: Discharge DataFrame
        discharge_col: Column name
        title: Plot title
        color_by_dqdt: Whether to color points by dQ/dt (Koehler 2025 enhancement)

    Returns:
        Plotly Figure
    """
    from ..analysis.stage_discharge import flow_duration_curve

    if df_q is None or df_q.empty or discharge_col not in df_q.columns:
        fig = go.Figure()
        fig.add_annotation(text="No discharge data available", xref="paper", yref="paper",
                          x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="#9bb4c8"))
        return apply_hydro_theme(fig)

    q = df_q[discharge_col].dropna().sort_index()
    y_for_scale = np.asarray(q.values, dtype=float)

    if color_by_dqdt and len(q) > 2:
        # Calculate dQ/dt (rate of change)
        dq = q.diff()

        # Classify: rising, falling, stable
        threshold = q.std() * 0.01  # 1% of std as stability threshold
        conditions = np.where(dq > threshold, 'rising',
                    np.where(dq < -threshold, 'falling', 'stable'))

        # Sort by discharge (descending) for FDC
        sorted_idx = q.argsort()[::-1]
        q_sorted = q.iloc[sorted_idx].values
        conditions_sorted = conditions[sorted_idx]
        n = len(q_sorted)
        exceedance = np.arange(1, n + 1) / (n + 1) * 100
        y_for_scale = np.asarray(q_sorted, dtype=float)

        fig = go.Figure()

        # Plot each category
        colors = {'rising': '#2196F3', 'falling': '#F44336', 'stable': '#9E9E9E'}
        labels = {'rising': 'Rising (dQ/dt > 0)', 'falling': 'Falling (dQ/dt < 0)', 'stable': 'Stable'}

        for condition, color in colors.items():
            mask = conditions_sorted == condition
            if mask.any():
                fig.add_trace(go.Scattergl(
                    x=exceedance[mask], y=q_sorted[mask],
                    mode='markers', name=labels[condition],
                    marker=dict(color=color, size=3, opacity=0.6),
                    hovertemplate='Exceedance: %{x:.1f}%<br>Flow: %{y:,.0f} cfs<extra></extra>'
                ))

    else:
        # Standard FDC
        fdc = flow_duration_curve(q)
        if fdc.empty:
            fig = go.Figure()
            fig.add_annotation(text="No data for FDC", xref="paper", yref="paper",
                              x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="#9bb4c8"))
            return apply_hydro_theme(fig)

        y_for_scale = np.asarray(fdc["discharge"].values, dtype=float)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fdc['exceedance_pct'], y=fdc['discharge'],
            mode='lines', name='FDC',
            line=dict(color='#1f77b4', width=2),
            hovertemplate='Exceedance: %{x:.1f}%<br>Flow: %{y:,.0f} cfs<extra></extra>'
        ))

    # Add reference lines for key percentiles (use same scale as curve)
    if not q.empty:
        marks = []
        for pct, label in [(10, "Q10"), (50, "Q50"), (90, "Q90")]:
            q_val = float(np.percentile(q.values, 100 - pct))
            if q_val <= 0:
                continue
            fig.add_hline(y=q_val, line_dash="dash", line_color="#8b9cb0", line_width=1, opacity=0.7)
            marks.append((label, q_val))

    yaxis = _discharge_yaxis_layout(y_for_scale)
    for label, value in marks if not q.empty else []:
        # On a log axis Plotly places annotations by exponent
        fig.add_annotation(
            xref="paper", x=0.99, xanchor="right", yanchor="bottom", showarrow=False,
            y=np.log10(value) if yaxis["type"] == "log" else value,
            text=f"{label}: {value:,.0f} cfs", font=dict(color="#c9d6e2", size=11))
    fig.update_layout(
        title=title,
        xaxis_title="Exceedance Probability (%)",
        yaxis=yaxis,
        xaxis=dict(range=[0, 100]),
        height=450,
    )

    return apply_hydro_theme(fig)


def interactive_comparison(
    site_data: Dict[str, pd.DataFrame],
    discharge_col: str = 'Discharge_cfs',
    value_col_fallback: str = 'value',
    title: str = "Multi-Site Comparison",
) -> go.Figure:
    """
    Interactive multi-site comparison overlay with synchronized crosshair.

    Args:
        site_data: Dict mapping site labels to DataFrames
        discharge_col: Column name for discharge
        value_col_fallback: Fallback column name
        title: Plot title

    Returns:
        Plotly Figure
    """
    fig = go.Figure()

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
              '#8c564b', '#e377c2', '#7f7f7f']

    shown = []
    for i, (label, df) in enumerate(site_data.items()):
        if df is None or df.empty:
            continue

        col = discharge_col if discharge_col in df.columns else value_col_fallback
        if col not in df.columns:
            continue

        color = colors[i % len(colors)]
        daily = _daily_with_gaps(df[col])
        shown.append(daily[daily > 0])
        fig.add_trace(go.Scatter(
            x=daily.index, y=daily.where(daily > 0),
            mode='lines', name=label,
            line=dict(color=color, width=2),
            hovertemplate=f'{label}<br>%{{x|%Y-%m-%d}}<br>%{{y:,.0f}} cfs<extra></extra>'
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Discharge (cfs)",
        yaxis_type="log",
        height=450,
        hovermode='x unified',
    )
    values = pd.concat(shown) if shown else pd.Series(dtype=float)
    if not values.empty:
        fig.update_yaxes(**_log_ticks(values.min(), values.max()))

    return apply_hydro_theme(fig)


def raster_hydrograph(
    df_q: pd.DataFrame,
    discharge_col: str = 'Discharge_cfs',
    title: str = "Raster Hydrograph",
) -> go.Figure:
    """
    Raster hydrograph: x=day-of-year, y=year, color=flow.

    Entire station history at a glance - each pixel represents one day.
    Inspired by USGS hyswap raster hydrograph pattern.

    Args:
        df_q: Discharge DataFrame with datetime index
        discharge_col: Column name for discharge
        title: Plot title

    Returns:
        Plotly Figure
    """
    if df_q is None or df_q.empty or discharge_col not in df_q.columns:
        fig = go.Figure()
        fig.add_annotation(text="No data available", xref="paper", yref="paper",
                          x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="#9bb4c8"))
        return apply_hydro_theme(fig)

    q = df_q[discharge_col].dropna()
    if q.empty:
        fig = go.Figure()
        fig.add_annotation(text="No discharge data", xref="paper", yref="paper",
                          x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="#9bb4c8"))
        return apply_hydro_theme(fig)

    # Build matrix: rows=years, cols=day-of-year
    df_work = pd.DataFrame({'q': q, 'year': q.index.year, 'doy': q.index.dayofyear})
    years = sorted(df_work['year'].unique())
    n_years = len(years)

    if n_years < 2:
        fig = go.Figure()
        fig.add_annotation(text="Need 2+ years for raster hydrograph",
                          xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
                          font=dict(size=16, color="#9bb4c8"))
        return apply_hydro_theme(fig)

    # Create matrix (log-scaled for better contrast)
    matrix = np.full((n_years, 366), np.nan)
    for i, year in enumerate(years):
        year_data = df_work[df_work['year'] == year]
        for _, row in year_data.iterrows():
            doy = int(row['doy']) - 1  # 0-indexed
            if 0 <= doy < 366:
                matrix[i, doy] = np.log10(max(row['q'], 0.01))

    month_starts = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

    fig = go.Figure(data=go.Heatmap(
        z=matrix,
        x=list(range(1, 367)),
        y=years,
        colorscale='Viridis',
        colorbar=dict(
            title=dict(text="log10(cfs)", font=dict(color="#e7eef7")),
            tickfont=dict(color="#8b9cb0"),
        ),
        hovertemplate='Day %{x}<br>Year %{y}<br>Flow: 10^%{z:.1f} cfs<extra></extra>',
        zsmooth='best',
    ))

    fig.update_layout(
        title=title,
        xaxis=dict(title="Day of Year", tickvals=month_starts, ticktext=month_labels),
        yaxis=dict(title="Year", autorange='reversed'),
        height=max(300, n_years * 15 + 100),
    )

    return apply_hydro_theme(fig)


DRY, USUAL, WET = "rgba(253,191,111,0.30)", "rgba(215,225,235,0.26)", "rgba(116,194,255,0.30)"
FLOW_COLOR, RAIN_COLOR, SNOW_COLOR = "#5ff0dc", "#7db4ff", "#d9b8ff"


def _range_bands(fig, x, usual: pd.DataFrame, floor: Optional[float], unit: str, row: int):
    """Dry, usual, and wet ranges with the median, in one panel."""
    usual = usual.clip(lower=floor)
    for low, high, color, name in [("p10", "p25", DRY, "Drier than usual (10-25%)"), ("p25", "p75", USUAL, "Usual range (25-75%)"),
                                   ("p75", "p90", WET, "Wetter than usual (75-90%)")]:
        fig.add_trace(go.Scatter(x=x, y=usual[low], mode="lines", line=dict(width=0), hoverinfo="skip",
                                 showlegend=False), row=row, col=1)
        fig.add_trace(go.Scatter(x=x, y=usual[high], mode="lines", line=dict(width=0), hoverinfo="skip",
                                 fill="tonexty", fillcolor=color, name=name, showlegend=row == 1), row=row, col=1)
    fig.add_trace(go.Scatter(x=x, y=usual["p50"], mode="lines", name="Median",
                             line=dict(color="#aebccb", width=1.2, dash="dash"), showlegend=row == 1,
                             hovertemplate="Median: %{y:,.4~r} " + unit + "<extra></extra>"), row=row, col=1)


def water_year_figure(flow: pd.DataFrame, precip: Optional[pd.DataFrame], year: int,
                      snow: Optional[pd.DataFrame] = None) -> go.Figure:
    """
    One water year against the usual range: daily flow, precipitation since October 1, and mountain snow.

    ``flow``, ``precip`` and ``snow`` are tables from seasonal_context.by_water_year().
    """
    from ..analysis.seasonal_context import day_date, usual_flow, usual_total

    has_precip = precip is not None and year in precip
    has_snow = snow is not None and year in snow
    titles = ["Daily flow (cfs)"] + ["Precipitation since October 1 (mm)"] * has_precip + ["Water held in mountain snow (mm)"] * has_snow
    rows = len(titles)
    fig = make_subplots(
        rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.09 if rows < 3 else 0.07,
        row_heights={1: None, 2: [0.62, 0.38], 3: [0.46, 0.27, 0.27]}[rows], subplot_titles=titles,
    )
    dates = [day_date(day, year) for day in flow.index]
    _log_or_linear_flow(fig, dates, flow[year], usual_flow(flow, year), year)

    def panel(row, values, usual, color, name):
        if usual is not None:
            _range_bands(fig, dates, usual, 0.0, "mm", row)
        fig.add_trace(go.Scatter(
            x=dates[:len(values)], y=values, mode="lines", name=name, showlegend=False,
            line=dict(color=color, width=2.4), hovertemplate=f"{year}: %{{y:,.0f}} mm<extra></extra>"), row=row, col=1)
        fig.update_yaxes(rangemode="tozero", row=row, col=1)

    if has_precip:
        panel(2, precip[year].loc[:precip[year].last_valid_index()].cumsum(), usual_total(precip, year), RAIN_COLOR, "Precipitation")
    if has_snow:
        panel(rows, snow[year].loc[:snow[year].last_valid_index()], usual_flow(snow, year), SNOW_COLOR, "Snow")
    fig.update_xaxes(tickformat="%b", dtick="M2", tickangle=0, hoverformat="%b %d", range=[dates[0], dates[-1]])
    fig.update_layout(height={1: 420, 2: 600, 3: 760}[rows], hovermode="x unified")
    fig = apply_hydro_theme(fig)
    fig.update_layout(legend=dict(orientation="h", y=-0.06, x=0, yanchor="top"), margin=dict(l=52, r=12, t=40, b=10))
    return fig


def _log_or_linear_flow(fig, dates, this_year: pd.Series, usual: Optional[pd.DataFrame], year: int) -> None:
    """The flow panel, on a log axis when flow spans more than a factor of 20."""
    shown = np.concatenate([this_year.to_numpy(), [] if usual is None else usual.to_numpy().ravel()])
    floor = _flow_axis(fig, shown)
    if usual is not None:
        _range_bands(fig, dates, usual, floor, "cfs", 1)
    fig.add_trace(go.Scatter(
        x=dates, y=this_year.clip(lower=floor), customdata=this_year, mode="lines",
        name=f"Water year {year}", line=dict(color=FLOW_COLOR, width=2.4),
        hovertemplate=f"{year}: %{{customdata:,.4~r}} cfs<extra></extra>"), row=1, col=1)


def _flow_axis(fig, shown: np.ndarray) -> Optional[float]:
    """
    Set the first panel's flow axis. Returns the lowest value a log axis can
    show, where dry days are drawn, or None on a linear axis.
    """
    positive = shown[shown > 0]
    if positive.size == 0 or positive.max() / positive.min() < 20:
        fig.update_yaxes(rangemode="tozero", tickformat=",", row=1, col=1)
        return None
    floor = positive.min() / 1.6
    fig.update_yaxes(type="log", range=[np.log10(floor), np.log10(positive.max() * 1.2)],
                     **_log_ticks(floor, positive.max()), row=1, col=1)
    return floor


def similar_years_figure(flow: pd.DataFrame, found) -> go.Figure:
    """
    This year up to a day, then what its most similar years did next.

    Args:
        flow: Table from seasonal_context.by_water_year()
        found: Result of similar_years.find_similar()
    """
    from ..analysis.seasonal_context import day_date

    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.16, row_heights=[0.66, 0.34], subplot_titles=[
        "Flow (cfs, weekly average)", "Flow after that day, share of usual"])
    dates = [day_date(day, found.year) for day in flow.index]
    # Weekly averages, or seven daily lines cannot be told apart
    smooth = flow.rolling(7, center=True, min_periods=1).mean().where(flow.notna())
    now, after = found.day, dates[found.day - 1:]
    so_far, middle = smooth[found.year].loc[:now], flow.drop(columns=found.year).median(axis=1).rolling(15, center=True, min_periods=1).mean()
    ended = found.actual is not None
    lines = {year: smooth[year].loc[now:] for year in found.years}
    floor = _flow_axis(fig, np.concatenate([so_far, middle, *lines.values(), smooth[found.year] if ended else []]))

    def line(x, values, name, color, width, **style):
        fig.add_trace(go.Scatter(
            x=x, y=values.clip(lower=floor), customdata=values, mode="lines", name=name,
            line=dict(color=color, width=width, dash=style.pop("dash", None)),
            hovertemplate=f"{name}: %{{customdata:,.4~r}} cfs<extra></extra>", **style), row=1, col=1)

    line(dates, middle, "Median of all years", "#aebccb", 1.4, dash="dash")
    order = found.rest.sort_values(ascending=False)
    for i, year in enumerate(found.years):
        line(after, lines[year], str(year), _more_or_less(found.rest[year]), 1.3, opacity=0.75, showlegend=False)
    line(dates[:now], so_far, f"Water year {found.year}", FLOW_COLOR, 2.8)
    if ended:
        line(after, smooth[found.year].loc[now:], f"What {found.year} then did", FLOW_COLOR, 2.2, dash="dot")
    fig.add_vline(x=dates[now - 1], line=dict(color="#aebccb", width=1), row=1, col=1)

    names = [str(year) for year in order.index]
    values, colors = list(order), [_more_or_less(share) for share in order]
    if ended:
        names, values, colors = [*names, f"<b>{found.year}</b>"], [*values, found.actual], [*colors, FLOW_COLOR]
    text = ["#0b1524"] * len(values)  # dark on light bars, and white by day through palette.themed
    fig.add_trace(go.Bar(x=names, y=values, marker_color=colors, showlegend=False, text=[f"{v:.0%}" for v in values],
                         textposition="inside", insidetextanchor="end", textangle=0, textfont=dict(color=text), hovertemplate="%{x}: %{y:.0%} of usual<extra></extra>"), row=2, col=1)
    fig.add_hline(y=1, line=dict(color="#aebccb", width=1.2, dash="dash"), row=2, col=1)
    fig.update_yaxes(tickformat=".0%", range=[0, max(1.0, *values) * 1.08], row=2, col=1)
    fig.update_xaxes(type="category", row=2, col=1)
    fig.update_xaxes(tickformat="%b", dtick="M2", tickangle=0, hoverformat="%b %d", range=[dates[0], dates[-1]], row=1, col=1)
    fig.update_layout(height=640, hovermode="closest")
    fig = apply_hydro_theme(fig)
    fig.update_layout(legend=dict(orientation="h", y=-0.07, x=0, yanchor="top"), margin=dict(l=52, r=12, t=40, b=10))
    return fig


def _more_or_less(share: float) -> str:
    """Blue for more water than usual, orange for less."""
    return "#74c2ff" if share >= 1 else "#fdbf6f"


def record_strip(summaries: Dict[str, pd.DataFrame], chosen) -> go.Figure:
    """
    A gage's whole record at a glance, one mark per water year.

    One gage: bars show how wet each year was. Several gages: rows of cells show
    where they overlap. Gray marks are years with days missing; years outside
    the chosen period are dimmed.
    """
    fig = go.Figure()
    several = len(summaries) > 1
    for name, summary in summaries.items():
        inside = (summary.index >= chosen[0]) & (summary.index <= chosen[1])
        whole = summary["complete"]
        rank = summary["mean"].where(whole).rank(pct=True)
        color = [("#74c2ff" if r > 0.75 else "#fdbf6f" if r <= 0.25 else "#c3d0dc") if ok and pd.notna(r) else "#5d7185"
                 for r, ok in zip(rank, whole)]
        hover = [_year_hover(*row) for row in zip(summary.index, summary["mean"], summary["share"])]
        fig.add_trace(go.Bar(
            x=summary.index, y=(summary["share"] > 0).astype(float) * 0.8 if several else summary["mean"],
            width=0.8, marker=dict(color=color, opacity=np.where(inside, 1.0, 0.28)),
            hovertext=hover, hovertemplate="%{hovertext}<extra>" + (name if several else "") + "</extra>",
            showlegend=False,
        ))
    if several:
        for i, trace in enumerate(fig.data):
            trace.base = [len(fig.data) - 1 - i] * len(trace.x)
        fig.update_yaxes(tickvals=[len(fig.data) - 1 - i + 0.4 for i in range(len(fig.data))], ticktext=list(summaries),
                         range=[-0.15, len(fig.data)])
    fig.update_layout(barmode="overlay", bargap=0)
    fig = apply_hydro_theme(fig)
    fig.update_yaxes(visible=several, showgrid=False)
    fig.update_xaxes(showgrid=False, tickformat="d")
    fig.update_layout(height=70 + 26 * len(summaries) if several else 120, margin=dict(l=4, r=4, t=6, b=22),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def _year_hover(year, mean, share) -> str:
    if not share > 0:
        return f"Water year {year}<br>no data"
    return f"Water year {year}<br>mean {mean:,.0f} cfs, {share:.0%} of days"


def period_figure(first: pd.DataFrame, second: pd.DataFrame, first_name: str, second_name: str) -> go.Figure:
    """
    A usual year in each of two periods, and how much each month changed.

    Tables come from seasonal_context.by_water_year().
    """
    from ..analysis.seasonal_context import day_date

    fig = make_subplots(rows=2, cols=1, shared_xaxes=False, vertical_spacing=0.14, row_heights=[0.62, 0.38],
                        subplot_titles=["Median flow (cfs)",
                                        "Change in mean monthly flow"])
    dates = [day_date(day, 2001) for day in range(1, 366)]
    curves = []
    for table, name, color, shade in [(first, first_name, "#fdbf6f", "rgba(253,191,111,0.22)"),
                                      (second, second_name, "#74c2ff", "rgba(116,194,255,0.22)")]:
        smooth = table.quantile([0.25, 0.5, 0.75], axis=1).T.rolling(15, center=True, min_periods=1).mean()
        curves.append(smooth)
        for q in (0.25, 0.75):
            fig.add_trace(go.Scatter(x=dates, y=smooth[q].clip(lower=1e-3), mode="lines", line=dict(width=0), hoverinfo="skip",
                                     fill="tonexty" if q == 0.75 else None, fillcolor=shade, showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=dates, y=smooth[0.5].clip(lower=1e-3), mode="lines", name=name, line=dict(color=color, width=2.4),
                                 hovertemplate="%{y:,.4~r} cfs<extra>" + name + "</extra>"), row=1, col=1)
    shown = np.concatenate([c.to_numpy().ravel() for c in curves])
    shown = shown[shown > 0]
    if shown.size and shown.max() / shown.min() >= 20:
        fig.update_yaxes(type="log", range=[np.log10(shown.min() / 1.4), np.log10(shown.max() * 1.3)],
                         **_log_ticks(shown.min(), shown.max()), row=1, col=1)
    change = monthly_change(first, second)
    fig.add_trace(go.Bar(
        x=change.index, y=change, marker_color=np.where(change >= 0, "#74c2ff", "#e8651a"), showlegend=False,
        hovertemplate="%{x}: %{y:+.0%}<extra></extra>"), row=2, col=1)
    fig.update_yaxes(tickformat="+.0%", zeroline=True, row=2, col=1)
    fig.update_xaxes(tickformat="%b", dtick="M2", tickangle=0, hoverformat="%b %d", row=1, col=1)
    fig.update_layout(height=600, hovermode="x unified")
    fig = apply_hydro_theme(fig)
    fig.update_layout(legend=dict(orientation="h", y=-0.08, x=0, yanchor="top"), margin=dict(l=52, r=12, t=40, b=10))
    return fig


def monthly_change(first: pd.DataFrame, second: pd.DataFrame) -> pd.Series:
    """Mean flow of each month in the second period over the first, minus 1, October first."""
    from ..analysis.seasonal_context import day_date

    months = [day_date(day, 2001).strftime("%b") for day in first.index]
    means = [table.mean(axis=1).groupby(months, sort=False).mean() for table in (first, second)]
    return (means[1] / means[0].where(means[0] > 0) - 1).replace([np.inf, -np.inf], np.nan)


def interactive_reach(upstream: pd.Series, downstream: pd.Series, upstream_name: str, downstream_name: str) -> go.Figure:
    """Flow at both ends of a reach, and the gain or loss between them on the same days."""
    paired = pd.concat({"up": upstream, "down": downstream}, axis=1).dropna().resample("D").mean()
    gain = paired["down"] - paired["up"]
    smooth = gain.rolling(30, center=True, min_periods=15).mean()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[0.55, 0.45],
                        subplot_titles=["Daily flow (cfs)", "Gain or loss, 30-day average (cfs)"])
    for column, name, color in [("up", upstream_name, "#74c2ff"), ("down", downstream_name, "#fdbf6f")]:
        fig.add_trace(go.Scatter(x=paired.index, y=paired[column].where(paired[column] > 0), mode="lines", name=name,
                                 line=dict(color=color, width=1.4),
                                 hovertemplate="%{y:,.4~r} cfs<extra></extra>"), row=1, col=1)
    for part, name, color in [(smooth.clip(lower=0), "Gain", "rgba(116,194,255,0.55)"),
                              (smooth.clip(upper=0), "Loss", "rgba(232,101,26,0.65)")]:
        fig.add_trace(go.Scatter(x=smooth.index, y=part, mode="lines", line=dict(width=0), fill="tozeroy",
                                 fillcolor=color, name=name, hoverinfo="skip"), row=2, col=1)
    fig.add_trace(go.Scatter(x=smooth.index, y=smooth, mode="lines", line=dict(color="#e7eef7", width=0.8),
                             showlegend=False, hovertemplate="%{y:+,.0f} cfs<extra></extra>"), row=2, col=1)
    flowing = paired.to_numpy()[paired.to_numpy() > 0]
    if flowing.size:
        fig.update_yaxes(type="log", **_log_ticks(flowing.min(), flowing.max()), row=1, col=1)
    fig.update_yaxes(tickformat=",", row=2, col=1)
    fig.update_xaxes(hoverformat="%b %d, %Y")
    fig.update_layout(height=600, hovermode="x unified")
    fig = apply_hydro_theme(fig)
    fig.update_layout(legend=dict(orientation="h", y=-0.08, x=0, yanchor="top"), margin=dict(l=52, r=12, t=40, b=10))
    return fig


def _trimmed(series: pd.Series) -> pd.Series:
    """Without the empty start and end. Gaps inside stay gaps."""
    return series.loc[series.first_valid_index():series.last_valid_index()]


def drought_figure(runoff: pd.Series, precip: Optional[pd.Series], months: int) -> go.Figure:
    """Standardized precipitation above standardized flow, so a delay between them is visible."""
    panels = [] if precip is None else [(_trimmed(precip), "Precipitation (SPI)")]
    panels.append((_trimmed(runoff), "River flow (SRI)"))
    fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=[f"{name}, {months}-month" for _, name in panels])
    for row, (index, _) in enumerate(panels, start=1):
        for part, color, name in [(index.clip(lower=0), "rgba(116,194,255,0.6)", "Wetter than usual"),
                                  (index.clip(upper=0), "rgba(232,101,26,0.7)", "Drier than usual")]:
            fig.add_trace(go.Scatter(x=index.index, y=part, mode="lines", line=dict(width=0), fill="tozeroy",
                                     fillcolor=color, name=name, showlegend=row == 1, hoverinfo="skip"), row=row, col=1)
        fig.add_trace(go.Scatter(x=index.index, y=index, mode="lines", line=dict(color="#e7eef7", width=0.8),
                                 showlegend=False, hovertemplate="%{y:+.1f}<extra></extra>"), row=row, col=1)
        fig.add_hline(y=-1.3, line=dict(color="#fdbf6f", width=1, dash="dot"), row=row, col=1)
        fig.update_yaxes(range=[-3.2, 3.2], tickvals=[-2, -1, 0, 1, 2], row=row, col=1)
    fig.update_xaxes(hoverformat="%b %Y")
    fig.update_layout(height=290 * len(panels) + 60, hovermode="x unified")
    fig = apply_hydro_theme(fig)
    fig.update_layout(legend=dict(orientation="h", y=-0.08, x=0, yanchor="top"), margin=dict(l=52, r=12, t=40, b=10))
    return fig


def peaks_figure(peaks: pd.DataFrame, used) -> go.Figure:
    """Every annual peak by water year. Peaks left out of the fit are gray."""
    from ..core import columns

    fig = go.Figure()
    peaks = peaks[peaks[columns.PEAK_DISCHARGE] > 0].sort_values("water_year")
    is_used = peaks["water_year"].isin(set(used))
    for part, name, color in [(peaks[is_used], "In the estimate", "#74c2ff"), (peaks[~is_used], "Left out", "#5d7185")]:
        if len(part):
            fig.add_trace(go.Bar(x=part["water_year"], y=part[columns.PEAK_DISCHARGE], name=name, marker_color=color,
                                 hovertemplate="%{x}: %{y:,.0f} cfs<extra>" + name + "</extra>"))
    fig.update_layout(height=230, barmode="overlay", bargap=0.15)
    fig.update_yaxes(title="Annual peak (cfs)", tickformat="~s")
    fig = apply_hydro_theme(fig)
    fig.update_layout(legend=dict(orientation="h", y=-0.16, x=0, yanchor="top"), margin=dict(l=52, r=12, t=10, b=10))
    return fig


def interactive_return_period(
    observed: pd.DataFrame,
    fitted: dict,
    return_period_table: pd.DataFrame = None,
    title: str = "Flood Frequency Analysis",
) -> go.Figure:
    """
    Interactive return period plot showing observed data and fitted distributions.

    Args:
        observed: DataFrame from get_plotting_positions() with return_period and flow_cfs
        fitted: Dict from fit_flood_frequency() mapping dist name to DistributionFit
        return_period_table: Optional DataFrame from estimate_return_periods() with CIs
        title: Plot title

    Returns:
        Plotly Figure with readable return period axis
    """
    fig = go.Figure()

    # Plot observed data (plotting positions)
    if observed is not None and not observed.empty:
        fig.add_trace(go.Scatter(
            x=observed['return_period'], y=observed['flow_cfs'],
            mode='markers', name='Observed',
            marker=dict(color='#e7eef7', size=6, symbol='circle', line=dict(color='#8b9cb0', width=1)),
            hovertemplate='T=%{x:.1f} yr<br>Q=%{y:,.0f} cfs<extra>Observed</extra>',
        ))

    # Plot fitted distribution curves
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    rp_range = np.linspace(1.01, 500, 300)

    for i, (name, fit) in enumerate(fitted.items()):
        quantiles = flood_quantile(fit, 1 / rp_range)

        color = colors[i % len(colors)]
        aic_label = f" (AIC={fit.aic:.0f})" if np.isfinite(fit.aic) else ""
        fig.add_trace(go.Scatter(
            x=rp_range, y=quantiles,
            mode='lines', name=f'{fit.display_name}{aic_label}',
            line=dict(color=color, width=2),
            hovertemplate=f'{fit.display_name}<br>T=%{{x:.1f}} yr<br>Q=%{{y:,.0f}} cfs<extra></extra>',
        ))

    # Confidence interval band for best distribution
    if return_period_table is not None and not return_period_table.empty:
        rp_ci = return_period_table.dropna(subset=['lower_ci', 'upper_ci'])
        if not rp_ci.empty:
            fig.add_trace(go.Scatter(
                x=list(rp_ci['return_period']) + list(rp_ci['return_period'][::-1]),
                y=list(rp_ci['upper_ci']) + list(rp_ci['lower_ci'][::-1]),
                mode='lines', fill='toself', fillcolor='rgba(116, 194, 255, 0.18)',
                line=dict(width=0), name='95% range of the best fit',
                hoverinfo='skip',
            ))

    fig.update_layout(
        title=title,
        xaxis_title="Return Period (years)",
        yaxis_title="Peak Discharge (cfs)",
        yaxis_type="log",
        xaxis=dict(
            type="linear", range=[0, 105], tickmode="array",
            tickvals=[2, 5, 10, 25, 50, 100], ticktext=["2", "5", "10", "25", "50", "100"],
        ),
        height=500,
        hovermode='closest',
    )
    if observed is not None and not observed.empty:
        # The fitted curves plunge below the smallest peak, which hides the rest
        low = float(observed["flow_cfs"].min()) * 0.7
        high = max(float(observed["flow_cfs"].max()), *(float(flood_quantile(fit, 0.01)) for fit in fitted.values())) * 1.5
        fig.update_yaxes(range=[np.log10(low), np.log10(high)], **_log_ticks(low, high))

    return apply_hydro_theme(fig)


def _lyne_hollick(Q: np.ndarray, alpha: float = 0.925) -> np.ndarray:
    """Apply Lyne-Hollick recursive digital filter to separate baseflow."""
    Q_f = np.zeros_like(Q, dtype=float)
    for t in range(1, len(Q)):
        Q_f[t] = alpha * Q_f[t - 1] + (1 + alpha) / 2 * (Q[t] - Q[t - 1])
        Q_f[t] = max(0, Q_f[t])
    return np.clip(Q - Q_f, 0, Q)


def baseflow_waterfall(
    df_upstream: pd.DataFrame,
    df_downstream: pd.DataFrame,
    discharge_col: str = 'Discharge_cfs',
    upstream_name: str = 'Upstream',
    downstream_name: str = 'Downstream',
    alpha: float = 0.925,
    title: str = "Baseflow Separation Waterfall",
) -> go.Figure:
    """
    Waterfall chart decomposing reach flow into components.

    Shows how upstream flow transforms into downstream flow through:
    - Upstream baseflow and quickflow
    - Reach gain or loss (the difference)
    - Downstream total

    The reach gain/loss quantifies net aquifer contribution in the reach.
    """
    empty = go.Figure()
    empty.add_annotation(text="Insufficient data for baseflow waterfall",
                         xref="paper", yref="paper", x=0.5, y=0.5,
                         showarrow=False, font=dict(size=14, color="#9bb4c8"))
    apply_hydro_theme(empty)

    if df_upstream is None or df_downstream is None:
        return empty
    if discharge_col not in df_upstream.columns or discharge_col not in df_downstream.columns:
        return empty

    # Align on common dates
    common_idx = df_upstream.index.intersection(df_downstream.index)
    if len(common_idx) < 30:
        return empty

    Q_up = df_upstream.loc[common_idx, discharge_col].dropna().values
    Q_dn = df_downstream.loc[common_idx, discharge_col].dropna().values
    min_len = min(len(Q_up), len(Q_dn))
    if min_len < 30:
        return empty
    Q_up = Q_up[:min_len]
    Q_dn = Q_dn[:min_len]
    dates = common_idx[:min_len]

    # Separate baseflow
    bf_up = _lyne_hollick(Q_up, alpha)
    qf_up = Q_up - bf_up
    bf_dn = _lyne_hollick(Q_dn, alpha)
    qf_dn = Q_dn - bf_dn

    # Compute means
    mean_up_bf = float(np.mean(bf_up))
    mean_up_qf = float(np.mean(qf_up))
    mean_up_total = mean_up_bf + mean_up_qf
    mean_dn_total = float(np.mean(bf_dn)) + float(np.mean(qf_dn))
    reach_delta = mean_dn_total - mean_up_total

    bfi_up = mean_up_bf / mean_up_total if mean_up_total > 0 else 0
    bfi_dn = float(np.mean(bf_dn)) / mean_dn_total if mean_dn_total > 0 else 0

    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.45, 0.55],
        vertical_spacing=0.12,
        subplot_titles=["Flow Component Waterfall (Period Means)", "Monthly Baseflow Index"],
    )

    # --- Row 1: Waterfall ---
    labels = [
        f"{upstream_name[:25]}<br>Baseflow",
        f"{upstream_name[:25]}<br>Quickflow",
        "Reach<br>Gain/Loss",
        f"{downstream_name[:25]}<br>Total",
    ]
    values = [mean_up_bf, mean_up_qf, reach_delta, mean_dn_total]
    measures = ["absolute", "relative", "relative", "total"]

    fig.add_trace(
        go.Waterfall(
            x=labels, y=values, measure=measures,
            connector=dict(line=dict(color="#888", width=1)),
            increasing=dict(marker=dict(color="#2ca02c")),
            decreasing=dict(marker=dict(color="#d62728")),
            totals=dict(marker=dict(color="#ff7f0e")),
            texttemplate="%{y:,.0f}",
            textposition="outside",
            showlegend=False,
            hovertemplate="%{x}<br>%{y:,.0f} cfs<extra></extra>",
        ),
        row=1, col=1,
    )

    # --- Row 2: Monthly BFI time series ---
    df_combined = pd.DataFrame({
        'bf_up': bf_up, 'Q_up': Q_up,
        'bf_dn': bf_dn, 'Q_dn': Q_dn,
    }, index=dates)

    monthly = df_combined.resample('ME').sum()
    monthly = monthly[monthly['Q_up'] > 0]
    monthly['bfi_up'] = (monthly['bf_up'] / monthly['Q_up']).clip(0, 1)
    monthly['bfi_dn'] = (monthly['bf_dn'] / monthly['Q_dn']).clip(0, 1)

    fig.add_trace(
        go.Scatter(
            x=monthly.index, y=monthly['bfi_up'],
            mode='lines', name=f'{upstream_name[:25]} BFI',
            line=dict(color='#1f77b4', width=2),
            hovertemplate='%{x|%b %Y}<br>BFI: %{y:.2f}<extra></extra>',
        ),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=monthly.index, y=monthly['bfi_dn'],
            mode='lines', name=f'{downstream_name[:25]} BFI',
            line=dict(color='#ff7f0e', width=2),
            hovertemplate='%{x|%b %Y}<br>BFI: %{y:.2f}<extra></extra>',
        ),
        row=2, col=1,
    )

    # Shade the gap between BFI curves
    fig.add_trace(
        go.Scatter(
            x=list(monthly.index) + list(monthly.index[::-1]),
            y=list(monthly['bfi_dn']) + list(monthly['bfi_up'][::-1]),
            fill='toself', fillcolor='rgba(44, 160, 44, 0.15)',
            line=dict(width=0), showlegend=False,
            hoverinfo='skip',
        ),
        row=2, col=1,
    )

    gain_loss_label = "gaining" if reach_delta >= 0 else "losing"
    fig.layout.meta = (
        f"Reach is {gain_loss_label} {abs(reach_delta):,.0f} cfs on average. "
        f"BFI: {upstream_name[:20]} = {bfi_up:.2f}, {downstream_name[:20]} = {bfi_dn:.2f}."
    )

    fig.update_layout(
        height=650,
        showlegend=True,
    )
    for ann in fig.layout.annotations or []:
        ann.font.color = "#e7eef7"

    fig.update_yaxes(title_text="Discharge (cfs)", row=1, col=1)
    fig.update_yaxes(title_text="Baseflow Index", range=[0, 1], row=2, col=1)

    return apply_hydro_theme(fig)


MEASUREMENT_YEARS = 20


def rating_check_figure(measurements: pd.DataFrame, rating, fit: Optional[Dict[str, Any]] = None) -> go.Figure:
    """
    Hand-measured flows on today's rating, and how far each lies from it over time.

    Args:
        measurements: Result of data.ratings.field_measurements()
        rating: OfficialRating
        fit: Result of analysis.ratings.fit_recent(), drawn when given
    """
    from ..analysis.ratings import GRADE_ERROR, RECENT, departures, usable
    from ..analysis.stage_discharge import predict_rating_discharge
    from ..core import columns

    shown = measurements[measurements[columns.DISCHARGE] > 0]
    shown = shown[shown.index >= shown.index.max() - pd.DateOffset(years=MEASUREMENT_YEARS)]
    recent = usable(shown).tail(RECENT)
    older = shown[~shown.index.isin(recent.index)]
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.13, row_heights=[0.6, 0.4], subplot_titles=[
        "Stage (ft) and flow (cfs)", "Measured flow against the rating, no shift"])

    def notes(part):
        words = [" · ".join(str(word) for word in pair if pd.notna(word)) for pair in zip(part["quality"], part["condition"])]
        return [f"{day:%b %d, %Y}" + (f"<br>{text}" if text else "") for day, text in zip(part.index, words)]

    table = rating.table[rating.table["flow_cfs"] > 0]
    # The table can run far above anything seen here
    top = shown[columns.STAGE].max() + 0.15 * max(np.ptp(shown[columns.STAGE]), 1)
    table = table[table["stage_ft"] <= top]
    for part, name, color, size in [(older, "Earlier", "#5d7185", 5), (recent, f"Latest {len(recent)}", FLOW_COLOR, 8)]:
        if part.empty:
            continue
        fig.add_trace(go.Scatter(
            x=part[columns.DISCHARGE], y=part[columns.STAGE], mode="markers", name=name, legendgroup=name,
            marker=dict(color=color, size=size), customdata=notes(part),
            hovertemplate="%{customdata}<br>%{y:.2f} ft, %{x:,.4~r} cfs<extra></extra>"), row=1, col=1)
        gap = departures(part, rating)
        error = part["quality"].map(GRADE_ERROR).fillna(GRADE_ERROR["Fair"]) / 100
        fig.add_trace(go.Scatter(
            x=part.index, y=gap, mode="markers", showlegend=False, legendgroup=name, marker=dict(color=color, size=size),
            error_y=dict(array=error, thickness=1, width=0, color=color), customdata=notes(part),
            hovertemplate="%{customdata}<br>%{y:+.0%} from the unshifted rating<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=table["flow_cfs"], y=table["stage_ft"], mode="lines", name=f"USGS rating {rating.number}, shifted for today",
                             line=dict(color="#fdbf6f", width=2.4),
                             hovertemplate="%{y:.2f} ft, %{x:,.4~r} cfs<extra>USGS rating</extra>"), row=1, col=1)
    if fit:
        stage = np.linspace(recent[columns.STAGE].min(), recent[columns.STAGE].max(), 100)
        fig.add_trace(go.Scatter(x=predict_rating_discharge(stage, fit["A"], fit["B"], fit["H0"]), y=stage, mode="lines",
                                 name=f"Curve through the latest {len(recent)}", line=dict(color="#d9b8ff", width=2, dash="dash"),
                                 hovertemplate="%{y:.2f} ft, %{x:,.4~r} cfs<extra>Fitted</extra>"), row=1, col=1)

    low, high = shown[columns.DISCHARGE].min() / 1.4, shown[columns.DISCHARGE].max() * 1.4
    fig.update_xaxes(type="log", range=[np.log10(low), np.log10(high)], **_log_ticks(low, high), row=1, col=1)
    fig.update_yaxes(range=[shown[columns.STAGE].min() - 0.1 * (top - shown[columns.STAGE].min()), top], row=1, col=1)
    fig.add_hline(y=0, line=dict(color="#fdbf6f", width=1.6), row=2, col=1)
    fig.add_vline(x=rating.since, line=dict(color="#aebccb", width=1, dash="dot"), row=2, col=1)
    reach = float(np.nanquantile(departures(shown, rating).abs(), 0.95)) if len(shown) else 0.2
    reach = min(max(1.25 * reach, 0.2), 1.0) if np.isfinite(reach) else 0.2
    fig.update_yaxes(tickformat="+.0%", range=[-reach, reach], row=2, col=1)
    fig.update_layout(height=700, hovermode="closest")
    fig = apply_hydro_theme(fig)
    fig.update_layout(legend=dict(orientation="h", y=-0.07, x=0, yanchor="top"), margin=dict(l=52, r=12, t=40, b=10))
    return fig


def interactive_rating_curve(
    df_q: pd.DataFrame,
    A: float,
    B: float,
    H0: float = 0.0,
    *,
    discharge_col: str = "Discharge_cfs",
    stage_col: str = "Gage_Height_ft",
    title: str = "Stage–discharge rating",
    show_auto_fit: bool = True,
    auto_fit: Optional[Dict[str, Any]] = None,
    show_residuals: bool = True,
    log_q: Optional[bool] = None,
    color_by: str = "season",
    max_points: int = 4000,
) -> go.Figure:
    """
    Interactive stage–discharge scatter with a live adjustable rating curve.

    Points are colored by season (or year). User curve Q = A*(H-H0)^B is solid;
    optional auto-fit reference is dashed. Optional residual subplot underneath.
    """
    from ..analysis.stage_discharge import (
        evaluate_rating_params,
        predict_rating_discharge,
        rating_stage_window,
        season_labels,
        fit_best_rating_curve,
    )

    empty = go.Figure()
    empty.add_annotation(
        text="No stage–discharge pairs available",
        xref="paper", yref="paper", x=0.5, y=0.5,
        showarrow=False, font=dict(size=15, color="#9bb4c8"),
    )
    apply_hydro_theme(empty)
    empty.update_layout(height=420, title=title)

    if df_q is None or df_q.empty:
        return empty
    if discharge_col not in df_q.columns or stage_col not in df_q.columns:
        empty.layout.annotations[0].text = "Need Gage_Height_ft + Discharge_cfs"
        return empty

    pairs = df_q[[stage_col, discharge_col]].dropna().copy()
    pairs = pairs[(pairs[stage_col] > 0) & (pairs[discharge_col] > 0)]
    if len(pairs) < 5:
        empty.layout.annotations[0].text = "Need ≥5 stage–discharge pairs"
        return empty

    # Fixed stage frame from the full record. It must not depend on the current
    # H₀, or dragging zero-flow just rescales the axis and looks like a no-op.
    stage_window = rating_stage_window(pairs[stage_col])

    # Downsample dense records for browser snappiness (keep extremes)
    if len(pairs) > max_points:
        step = max(1, len(pairs) // max_points)
        keep = pairs.iloc[::step]
        # Always include min/max stage and peak Q
        extrema_idx = [
            pairs[stage_col].idxmin(),
            pairs[stage_col].idxmax(),
            pairs[discharge_col].idxmax(),
        ]
        pairs = pd.concat([keep, pairs.loc[extrema_idx]]).sort_index()
        pairs = pairs[~pairs.index.duplicated(keep="first")]

    H = pairs[stage_col].astype(float)
    Q = pairs[discharge_col].astype(float)
    scored = evaluate_rating_params(H, Q, A, B, H0)

    if auto_fit is None and show_auto_fit:
        try:
            auto_fit = fit_best_rating_curve(H, Q, min_points=10)
        except Exception:
            auto_fit = None

    rows = 2 if show_residuals else 1
    row_heights = [0.72, 0.28] if show_residuals else [1.0]
    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        row_heights=row_heights,
        vertical_spacing=0.06 if show_residuals else 0.02,
        subplot_titles=None,
    )

    season_colors = {
        "DJF": "#5b9bd5",
        "MAM": "#70ad47",
        "JJA": "#ed7d31",
        "SON": "#9e7bb5",
        "UNK": "#8a9bb0",
    }

    if color_by == "year":
        years = pd.DatetimeIndex(pairs.index).year
        uniq = sorted(set(int(y) for y in years))
        # Teal→amber ramp
        n = max(len(uniq), 1)
        for i, yr in enumerate(uniq):
            mask = years == yr
            t = i / max(n - 1, 1)
            r = int(78 + t * (237 - 78))
            g = int(205 + t * (125 - 205))
            b = int(196 + t * (49 - 196))
            color = f"rgb({r},{g},{b})"
            fig.add_trace(
                go.Scattergl(
                    x=H.values[mask],
                    y=Q.values[mask],
                    mode="markers",
                    name=str(yr),
                    marker=dict(size=6, color=color, opacity=0.55, line=dict(width=0)),
                    hovertemplate=(
                        f"{yr}<br>H=%{{x:.2f}} ft<br>Q=%{{y:,.1f}} cfs<extra></extra>"
                    ),
                ),
                row=1, col=1,
            )
    else:
        seasons = season_labels(pairs.index)
        for season, color in season_colors.items():
            mask = seasons.values == season
            if not np.any(mask):
                continue
            fig.add_trace(
                go.Scattergl(
                    x=H.values[mask],
                    y=Q.values[mask],
                    mode="markers",
                    name=season,
                    marker=dict(size=7, color=color, opacity=0.55, line=dict(width=0)),
                    hovertemplate=(
                        f"{season}<br>H=%{{x:.2f}} ft<br>Q=%{{y:,.1f}} cfs<extra></extra>"
                    ),
                ),
                row=1, col=1,
            )

    # Draw the curve across the measured stages. Starting at H₀ leaves an empty
    # gap on gages whose stage never reaches zero flow.
    H0f = float(H0)
    h_min = float(stage_window["h_min"])
    H_max = float(stage_window["h_max"])
    H_lo = max(h_min, H0f + 1e-3)
    if H_lo >= H_max:
        H_lo = h_min
    H_line = np.linspace(H_lo, H_max, 250)
    Q_user = predict_rating_discharge(H_line, A, B, H0f)

    eq = scored.get("equation") or f"Q = {A:.4g}·(H−{H0:.3f})^{B:.3f}"
    fig.add_trace(
        go.Scatter(
            x=H_line,
            y=Q_user,
            mode="lines",
            name="Your curve",
            line=dict(color="#ff6b6b", width=3.2),
            hovertemplate=(
                "H=%{x:.2f} ft<br>Q_fit=%{y:,.1f} cfs<br>"
                + eq
                + "<extra>Your curve</extra>"
            ),
        ),
        row=1, col=1,
    )

    if (
        show_auto_fit
        and auto_fit
        and auto_fit.get("model") != "none"
        and np.isfinite(auto_fit.get("A", np.nan))
    ):
        aA, aB, aH0 = auto_fit["A"], auto_fit["B"], float(auto_fit.get("H0") or 0.0)
        a_lo = max(h_min, aH0 + 1e-3)
        if a_lo >= H_max:
            a_lo = h_min
        H_auto = np.linspace(a_lo, H_max, 250)
        Q_auto = predict_rating_discharge(H_auto, aA, aB, aH0)
        fig.add_trace(
            go.Scatter(
                x=H_auto,
                y=Q_auto,
                mode="lines",
                name="Auto-fit",
                line=dict(color="#4ecdc4", width=2.2, dash="dash"),
                hovertemplate="H=%{x:.2f} ft<br>Q_auto=%{y:,.1f} cfs<extra>Auto-fit</extra>",
            ),
            row=1, col=1,
        )

    if show_residuals and scored["n_points"] > 0:
        resid = scored["residuals"]
        fig.add_trace(
            go.Scattergl(
                x=scored["H_clean"],
                y=resid,
                mode="markers",
                name="Residual",
                showlegend=False,
                marker=dict(
                    size=5,
                    color=resid,
                    colorscale=[
                        [0.0, "#6b9fff"],
                        [0.5, "#c4b8a5"],
                        [1.0, "#f0b429"],
                    ],
                    cmid=0,
                    opacity=0.65,
                    line=dict(width=0),
                ),
                hovertemplate="H=%{x:.2f} ft<br>ΔQ=%{y:,.1f} cfs<extra></extra>",
            ),
            row=2, col=1,
        )
        fig.add_hline(
            y=0, line=dict(color="rgba(139,156,176,0.85)", width=1.6),
            row=2, col=1,
        )

    # Frame the panel on the points and the curves drawn through them.
    framed = [Q.to_numpy(dtype=float), np.asarray(Q_user, dtype=float)]
    if (
        show_auto_fit
        and auto_fit
        and auto_fit.get("model") != "none"
        and np.isfinite(auto_fit.get("A", np.nan))
    ):
        framed.append(np.asarray(Q_auto, dtype=float))
    q_frame = np.concatenate(framed)

    use_log = log_q
    if use_log is None:
        q_pos = q_frame[np.isfinite(q_frame) & (q_frame > 0)]
        use_log = bool(q_pos.size and (q_pos.max() / max(q_pos.min(), 1e-9)) >= 40)

    if use_log:
        pos = q_frame[np.isfinite(q_frame) & (q_frame > 0)]
        q_lo = float(pos.min()) if pos.size else 1.0
        q_hi = float(pos.max()) if pos.size else 10.0
        log_lo = float(np.log10(max(q_lo * 0.85, 1e-3)))
        log_hi = float(np.log10(max(q_hi * 1.12, q_lo * 1.5)))
        if log_hi <= log_lo:
            log_hi = log_lo + 0.4
        yaxis_cfg = {
            "title": "Discharge (cfs)",
            "type": "log",
            "range": [log_lo, log_hi],
            "tickformat": "~s",
        }
    else:
        yaxis_cfg = _discharge_yaxis_layout(q_frame, title="Discharge (cfs)")
        yaxis_cfg["type"] = "linear"

    span = max(H_max - h_min, 0.5)
    pad = max(0.05, 0.03 * span)
    x_lo = h_min - pad
    x_hi = H_max + pad

    fig.update_layout(
        # New revision drops any Plotly UI state held from the previous curve.
        uirevision=f"{A:.6g}|{B:.4f}|{H0:.4f}|{show_residuals}|{bool(use_log)}|{color_by}",
        title=dict(text=title, font=dict(size=15)),
        height=640 if show_residuals else 480,
        showlegend=True,
    )
    apply_hydro_theme(fig)
    # The shared theme pins a horizontal legend under the axes. This figure is
    # two panels inside a fixed iframe, so that legend wrapped out of the frame
    # and the station title sat on H₀. Keep one legend row inside the margin.
    n_legend = sum(1 for trace in fig.data if trace.showlegend is not False)
    legend_rows = max(1, (n_legend + 5) // 6)
    top = 52 + legend_rows * 26
    fig.update_layout(
        height=(640 if show_residuals else 480) + (legend_rows - 1) * 26,
        margin=dict(l=64, r=18, t=top, b=46),
        title=dict(
            text=title,
            font=dict(size=15, color="#e7eef7"),
            x=0.0,
            xanchor="left",
            y=1.0,
            yanchor="top",
            yref="container",
            pad=dict(t=4, b=0),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=1.0 - (28 / ((640 if show_residuals else 480) + (legend_rows - 1) * 26)),
            yref="container",
            x=0.0,
            xanchor="left",
            bgcolor="rgba(16,28,46,0)",
            borderwidth=0,
            font=dict(size=11, color="#e7eef7"),
        ),
    )
    fig.update_xaxes(
        title_text="Stage height (ft)" if not show_residuals else None,
        range=[x_lo, x_hi],
        row=1, col=1,
    )
    if show_residuals:
        fig.update_xaxes(title_text="Stage height (ft)", range=[x_lo, x_hi], row=2, col=1)
        fig.update_yaxes(title_text="ΔQ (cfs)", row=2, col=1)
    fig.update_yaxes(row=1, col=1, **yaxis_cfg)

    return fig


def apply_hydro_theme(fig: "go.Figure") -> "go.Figure":
    """Match a Plotly figure to the dark dashboard shell.

    The legend sits under the axes so it does not cover the title.
    """
    try:
        fig.update_layout(
            font=dict(
                family="Sora, system-ui, -apple-system, Segoe UI, Roboto, sans-serif",
                size=12,
                color="#e7eef7",
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.22,
                xanchor="left",
                x=0,
                bgcolor="rgba(0,0,0,0)",
                font=dict(size=11, color="#e7eef7"),
            ),
            margin=dict(l=60, r=24, t=48, b=96),
            hoverlabel=dict(bgcolor="#101c2e", bordercolor="#4ecdc4", font=dict(color="#e7eef7")),
        )
        fig.update_xaxes(
            gridcolor="rgba(118, 169, 192, 0.12)",
            zerolinecolor="rgba(139, 156, 176, 0.55)",
            title_font_color="#e7eef7",
            tickfont_color="#8b9cb0",
        )
        fig.update_yaxes(
            gridcolor="rgba(118, 169, 192, 0.12)",
            zerolinecolor="rgba(139, 156, 176, 0.55)",
            title_font_color="#e7eef7",
            tickfont_color="#8b9cb0",
            automargin=True,
        )
        for ann in fig.layout.annotations or []:
            current = str(ann.font.color).lower() if ann.font and ann.font.color else ""
            if current in ("", "gray", "#666", "#444", "black", "#000", "#000000"):
                ann.font.color = "#e7eef7"
    except Exception:
        pass
    return fig
