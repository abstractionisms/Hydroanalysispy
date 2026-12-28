"""
Individual plot functions for hydrology analysis.

Each plot is self-contained and reusable. Plots take data and an axis,
render to that axis, and return nothing. This makes them composable
into any layout you want.

Available plots (27 total):
- anomaly: Recent decade vs historical monthly averages (Q, T, P)
- hexbin_temp: Discharge vs Temperature hexbin (log scale with counts)
- lagged_precip: Monthly mean flow vs monthly precipitation total
- timeseries: Recent discharge time series (log scale)
- flow_duration: Flow duration curve
- correlation_matrix: Correlation heatmap
- monthly_boxplot: Monthly discharge distribution boxplots
- discharge_heatmap: Discharge density vs day of year
- temporal_heatmap: 4-panel temporal discharge density
- precip_discharge: Discharge with precipitation overlay
- seasonal_scatter: Q vs T colored by season
- low_flow_trend: Annual 7-day low flow trend
- annual_trend: Annual mean discharge trend
- baseflow_separation: Lyne-Hollick baseflow filter
- recession_curves: Recession curve analysis with K estimation
- double_mass_curve: Cumulative P vs Q for consistency check
- rating_curve: Stage-discharge power-law fit
- flood_frequency: Log-Pearson Type III flood frequency
- 7q10_analysis: 7Q10 low flow frequency analysis
- lag_correlation: Days from precipitation to rising flow
- anomaly_detection: Days outside the rolling usual range
- cumulative_departure: Cumulative departure from mean
- spectral_analysis: FFT-based periodicity detection
- reach_comparison: Reach comparison (gaining/losing shading + trend)
- summer_low_flow_trend: Summer 7-day minimum flow trend
- reach_index: Aquifer contribution index
- paired_annual_lows: Paired 7-day lows during low-flow windows
- avista_window_comparison: Downstream hydrographs overlaid by year
- threshold_exceedance: Days below critical flow thresholds
- precip_response_comparison: Precipitation pulse propagation ratio

Usage:
    from hydrology.visualization.plots import plot_anomaly

    fig, ax = plt.subplots()
    plot_anomaly(ax, df_merged, config={})
    plt.show()
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import calendar
from scipy import stats
from typing import Dict, Any

from ..analysis.baseflow import lyne_hollick_filter
from ..analysis.frequency import (
    MIN_DAYS_PER_YEAR,
    annual_n_day_low_flow,
    fit_flood_frequency,
    flood_quantile,
    get_plotting_positions,
    low_flow_fit_is_poor,
    low_flow_frequency,
    n_day_mean_flow,
)
from ..core import columns
from ..core.logging_setup import get_logger
from .registry import PlotSpec, as_legacy_dict, index_specs

logger = get_logger(__name__)

# Default configuration
DEFAULT_CONFIG = {
    'discharge_col': columns.DISCHARGE,
    'stage_col': columns.STAGE,
    'temp_col': columns.TEMPERATURE,
    'precip_col': columns.PRECIPITATION,
    'plot_years': 3,
    'recent_decade_years': 10,
    'hexbin_gridsize': 30,
    'n_scatter_annotations': 10,
    'p_significance_level': 0.05,
    'epsilon': 1e-10,  # Small value for division safety
}

# Plot labels
PLOT_LABELS = {
    'Discharge_cfs': 'Discharge (cfs)',
    'Temp_C': 'Avg Temp (°C)',
    'Precip_mm': 'Precipitation (mm)',
    'Precip_mm_lag1': 'Previous Day Precip (mm)'
}


def _plot_placeholder(ax, message="Plot N/A"):
    """Helper to display placeholder message."""
    ax.text(0.5, 0.5, message, ha='center', va='center', fontsize=10,
            transform=ax.transAxes, wrap=True,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.5))
    ax.set_xticks([])
    ax.set_yticks([])


def _log_flow_axis(ax):
    """Log flow axis labelled in plain numbers (0.05, 1, 20,000)."""
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f'{value:,.10g}'))

    def between_decades(value, _):
        low, high = ax.get_ylim()
        narrow = high / low < 100
        return f'{value:,.10g}' if narrow and f'{value:e}'[0] in '25' else ''

    ax.yaxis.set_minor_formatter(mticker.FuncFormatter(between_decades))


def _number(value: float) -> str:
    """Three significant digits, without 1.41e+03."""
    return f'{value:,.0f}' if abs(value) >= 100 else f'{value:.3g}'


def _flow_line(flow: pd.Series) -> pd.Series:
    """Daily flow for a log axis: the line breaks at missing days and dry days."""
    daily = flow.dropna().resample('D').mean()
    return daily.where(daily > 0)


def _mark_dry_days(ax, flow: pd.Series):
    """Mark days with no flow along the bottom edge, since a log axis cannot show 0."""
    dry = flow.index[flow == 0]
    if len(dry):
        ax.plot(dry, np.full(len(dry), 0.012), '|', color='#c98b4a', markersize=8,
                transform=ax.get_xaxis_transform(), label=f'No flow ({len(dry):,} days)')


def _month_labels(flow: pd.Series) -> list:
    """Month names, with the share of days without flow under months where the river stops."""
    dry = (flow.dropna() == 0).groupby(flow.dropna().index.month).mean()
    return [
        calendar.month_abbr[m] + (f'\n{dry.get(m, 0):.0%}' if dry.get(m, 0) >= 0.005 else '')
        for m in range(1, 13)
    ]


def _month_axis_label(flow: pd.Series) -> str:
    return 'Month, with share of days without flow' if (flow == 0).any() else 'Month'


def _plot_year_trend(ax, years, values, unit: str) -> str:
    """Draw the straight-line trend over years and return a phrase for the title.

    The trend is only called increasing or decreasing when it stands out from
    year-to-year scatter (p < 0.05).
    """
    years, values = np.asarray(years, dtype=float), np.asarray(values, dtype=float)
    if len(years) < 10 or np.mean(values == 0) > 0.5:
        return 'too few years with flow to judge a trend' if len(years) >= 10 else 'under 10 years, no trend drawn'
    fit = stats.linregress(years, values)
    ax.plot(years, fit.intercept + fit.slope * years, 'k--', lw=2,
            label=f"{'+' if fit.slope > 0 else ''}{_number(fit.slope)} {unit} per year (p={fit.pvalue:.2g})".replace('  ', ' '))
    if fit.pvalue >= 0.05:
        return 'no clear trend'
    return 'increasing' if fit.slope > 0 else 'decreasing'


# ============================================================================
# PLOT 1: ANOMALY (Recent Decade vs Historical Monthly Averages)
# ============================================================================

def plot_anomaly(ax, df_merged: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Plot recent decade vs historical monthly averages (Q, T, P).

    Args:
        ax: Matplotlib axis to plot on
        df_merged: DataFrame with Discharge_cfs, Temp_C, Precip_mm columns
        config: Optional configuration dict
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    DISCHARGE_COL = cfg['discharge_col']
    TEMP_COL = cfg['temp_col']
    PRECIP_COL = cfg['precip_col']
    RECENT_DECADE_YEARS = cfg['recent_decade_years']

    plot_title = "Recent Decade vs Historical Monthly Averages"
    required_cols = [DISCHARGE_COL, TEMP_COL, PRECIP_COL]

    if df_merged is None or df_merged.empty or not all(col in df_merged.columns for col in required_cols):
        _plot_placeholder(ax, f"{plot_title}\nData N/A")
        return

    try:
        df_plot = df_merged[required_cols].copy()
        df_plot.index = pd.to_datetime(df_plot.index)
        df_plot['Month'] = df_plot.index.month
        df_plot['Year'] = df_plot.index.year

        hist_start_year = df_plot['Year'].min()
        hist_end_year = df_plot['Year'].max()
        plot_title += f" (Hist: {hist_start_year}-{hist_end_year})"

        # Long-term stats
        monthly_stats_overall = df_plot.groupby('Month').agg(
            q_mean_overall=(DISCHARGE_COL, 'mean'),
            q_std_overall=(DISCHARGE_COL, 'std'),
            t_mean_overall=(TEMP_COL, 'mean'),
            t_std_overall=(TEMP_COL, 'std'),
            p_mean_overall=(PRECIP_COL, 'mean'),
            p_std_overall=(PRECIP_COL, 'std')
        ).reset_index()

        # Recent decade stats
        decade_start_year = hist_end_year - RECENT_DECADE_YEARS + 1
        df_decade = df_plot[df_plot['Year'] >= decade_start_year]
        if not df_decade.empty:
             monthly_stats_decade = df_decade.groupby('Month').agg(
                 q_mean_decade=(DISCHARGE_COL, 'mean'),
                 t_mean_decade=(TEMP_COL, 'mean'),
                 p_mean_decade=(PRECIP_COL, 'mean')
             ).reset_index()
        else:
             monthly_stats_decade = pd.DataFrame(columns=['Month', 'q_mean_decade', 't_mean_decade', 'p_mean_decade'])

        decade_label = f"{decade_start_year}-{hist_end_year} Avg"

        # Ensure all 12 months
        all_months = pd.DataFrame({'Month': range(1, 13)})
        monthly_stats_overall = pd.merge(all_months, monthly_stats_overall, on='Month', how='left')
        monthly_stats_decade = pd.merge(all_months, monthly_stats_decade, on='Month', how='left')
        monthly_stats = pd.merge(monthly_stats_overall, monthly_stats_decade, on='Month', how='left')
        monthly_stats = monthly_stats.set_index('Month')

        # Plotting
        months_num = range(1, 13)
        month_labels = [calendar.month_abbr[i] for i in months_num]

        # Discharge axis
        color_q = 'tab:blue'
        ax.set_xlabel("Month")
        ax.set_ylabel(f"Avg {PLOT_LABELS[DISCHARGE_COL]}", color=color_q)
        ln1 = ax.plot(months_num, monthly_stats['q_mean_overall'], color=color_q, linestyle='--', label='Overall Avg Q')
        q_std_lower = (monthly_stats['q_mean_overall'] - monthly_stats['q_std_overall']).clip(lower=0)
        q_std_upper = monthly_stats['q_mean_overall'] + monthly_stats['q_std_overall']
        ax.fill_between(months_num, q_std_lower, q_std_upper, color=color_q, alpha=0.15)
        ln2 = ax.plot(months_num, monthly_stats['q_mean_decade'], color=color_q, linestyle=':', marker='.', markersize=4, label=f'{decade_label} Q')
        ax.tick_params(axis='y', labelcolor=color_q)
        ax.set_xticks(months_num)
        ax.set_xticklabels(month_labels)
        ax.grid(True, axis='y', linestyle=':', alpha=0.5)
        ax.set_ylim(bottom=0)

        # Temp & Precip axis
        ax2 = ax.twinx()
        color_t = 'tab:red'
        color_p = 'tab:green'

        ax2.set_ylabel(f"{PLOT_LABELS[TEMP_COL]} (red), {PLOT_LABELS[PRECIP_COL]} per day (green)")
        ln4 = ax2.plot(months_num, monthly_stats['t_mean_overall'], color=color_t, linestyle='--', label='Overall Avg T')
        ax2.fill_between(months_num,
                          monthly_stats['t_mean_overall'] - monthly_stats['t_std_overall'],
                          monthly_stats['t_mean_overall'] + monthly_stats['t_std_overall'],
                          color=color_t, alpha=0.15)
        ln5 = ax2.plot(months_num, monthly_stats['t_mean_decade'], color=color_t, linestyle=':', marker='.', markersize=4, label=f'{decade_label} T')

        ln7 = ax2.plot(months_num, monthly_stats['p_mean_overall'], color=color_p, linestyle='--', label='Overall Avg P')
        ln8 = ax2.plot(months_num, monthly_stats['p_mean_decade'], color=color_p, linestyle=':', marker='x', markersize=4, label=f'{decade_label} P')

        ax.set_title(plot_title)

        # Legend
        handles = ln1 + ln2 + ln4 + ln5 + ln7 + ln8
        labels = [h.get_label() for h in handles]
        handles.extend([
            plt.Rectangle((0, 0), 1, 1, fc=color_q, alpha=0.15),
            plt.Rectangle((0, 0), 1, 1, fc=color_t, alpha=0.15),
        ])
        labels.extend(['Overall Q ± 1σ', 'Overall T ± 1σ'])
        ax.legend(handles, labels, loc='best', fontsize='xx-small', ncol=2)

    except Exception as e:
        logger.error(f"Anomaly plot error: {e}")
        _plot_placeholder(ax, f"Error plotting\n{plot_title}")


# ============================================================================
# PLOT 2: HEXBIN (Discharge vs Temperature)
# ============================================================================

def plot_hexbin(ax, df_merged: pd.DataFrame = None, analysis_results: Dict = None,
                x_col: str = 'Temp_C', y_col: str = 'Discharge_cfs',
                use_log_scale: bool = True, add_counts: bool = True,
                config: Dict[str, Any] = None, **kwargs):
    """
    Plot hexbin (discharge vs temperature by default).

    Args:
        ax: Matplotlib axis
        df_merged: Merged data
        analysis_results: Dict with correlation results
        x_col: X-axis column name
        y_col: Y-axis column name
        use_log_scale: Use log scale for color intensity
        add_counts: Add count text to hexagons
        config: Optional configuration
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    y_label = PLOT_LABELS.get(y_col, y_col)
    x_label = PLOT_LABELS.get(x_col, x_col)
    scale_label = "(Log Scale)" if use_log_scale else "(Linear Scale)"
    plot_title = f"Daily {y_label} vs. {x_label} (Density {scale_label})"

    if df_merged is None or df_merged.empty or x_col not in df_merged.columns or y_col not in df_merged.columns:
        _plot_placeholder(ax, f"{plot_title}\nData N/A")
        return

    try:
        df_plot = df_merged[[x_col, y_col]].dropna()
        # Flow spans orders of magnitude, so its axis is logarithmic too
        log_flow = y_col == cfg['discharge_col']
        if log_flow:
            df_plot = df_plot[df_plot[y_col] > 0]

        if not df_plot.empty:
            hexbin_args = {
                'gridsize': cfg['hexbin_gridsize'],
                'cmap': 'viridis',
                'mincnt': 1,
                'alpha': 0.9
            }
            if use_log_scale:
                hexbin_args['bins'] = 'log'
            if log_flow:
                hexbin_args['yscale'] = 'log'

            hb = ax.hexbin(df_plot[x_col], df_plot[y_col], **hexbin_args)
            if log_flow:
                _log_flow_axis(ax)
            ax.set_title(f"Daily {y_label} vs. {x_label}")
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.grid(True, linestyle='--', alpha=0.4)

            cb = plt.colorbar(hb, ax=ax)
            cb.set_label('Number of days')

            if add_counts:
                counts = hb.get_array()
                centers = hb.get_offsets()
                for count, center in zip(counts, centers):
                    if count > 0:
                        ax.text(center[0], center[1], f'{int(count)}',
                                ha='center', va='center', color='white', fontsize=5)

            # Add correlation info
            if analysis_results and analysis_results.get('corr_matrix') is not None:
                corr_matrix = analysis_results['corr_matrix']
                if x_col in corr_matrix.columns and y_col in corr_matrix.index:
                    r_val = corr_matrix.loc[y_col, x_col]
                    corr_info = f"Daily R = {r_val:.2f}"
                    ax.text(0.02, 0.98, corr_info, transform=ax.transAxes, fontsize=9,
                            ha='left', va='top', bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.7))
        else:
            _plot_placeholder(ax, f"{plot_title}\nNo Overlapping Data")

    except Exception as e:
        logger.error(f"Hexbin plot error: {e}")
        _plot_placeholder(ax, f"Error plotting\n{plot_title}")


# ============================================================================
# PLOT 3: MONTHLY LAGGED SCATTER (Q vs Lagged Precip)
# ============================================================================

def plot_monthly_lagged_scatter(ax, df_merged: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Plot each month's mean discharge against that month's total precipitation.

    Months far above the rest at low precipitation are living on snowmelt or
    groundwater rather than rain.

    Args:
        ax: Matplotlib axis
        df_merged: Merged data
        config: Optional configuration
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL, PRECIP_COL = cfg['discharge_col'], cfg['precip_col']
    title = "Monthly Flow vs Monthly Precipitation"

    if df_merged is None or df_merged.empty:
        _plot_placeholder(ax, f"{title}\nData N/A")
        return
    if not all(c in df_merged.columns for c in [DISCHARGE_COL, PRECIP_COL]):
        _plot_placeholder(ax, f"{title}\nRequired columns missing")
        return

    try:
        months = df_merged[[DISCHARGE_COL, PRECIP_COL]].dropna().resample('ME')
        monthly = pd.DataFrame({
            'flow': months[DISCHARGE_COL].mean(), 'precip': months[PRECIP_COL].sum(),
        })[months[PRECIP_COL].count() >= 25]
        monthly = monthly[monthly['flow'] > 0]
        if monthly.empty:
            _plot_placeholder(ax, f"{title}\nNo Complete Months")
            return

        # A cyclic palette keeps December next to January
        points = ax.scatter(monthly['precip'], monthly['flow'], c=monthly.index.month,
                            cmap='twilight_shifted', vmin=0.5, vmax=12.5, s=35,
                            edgecolors='white', linewidths=0.4)
        bar = plt.colorbar(points, ax=ax, ticks=range(1, 13))
        bar.ax.set_yticklabels([calendar.month_abbr[m] for m in range(1, 13)])
        _log_flow_axis(ax)
        ax.set_title(title)
        ax.set_xlabel('Precipitation in the month (mm)')
        ax.set_ylabel(f'Mean {PLOT_LABELS[DISCHARGE_COL]}')
        ax.grid(True, linestyle='--', alpha=0.4)

    except Exception as e:
        logger.error(f"Monthly precipitation scatter plot error: {e}")
        _plot_placeholder(ax, f"Error plotting\n{title}")


# ============================================================================
# PLOT 4: TIMESERIES (Recent Discharge with Log Scale)
# ============================================================================

def plot_timeseries(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Plot recent discharge time series with log scale.

    Args:
        ax: Matplotlib axis
        df_q: Discharge DataFrame
        config: Optional configuration
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    DISCHARGE_COL = cfg['discharge_col']
    PLOT_YEARS = cfg['plot_years']

    if df_q is None or df_q.empty:
         _plot_placeholder(ax, "Time Series Plot N/A (Discharge Missing)")
         return

    try:
        import matplotlib.dates as mdates

        end_plot_date = df_q.index.max()
        start_plot_date = end_plot_date - pd.DateOffset(years=PLOT_YEARS)
        df_plot = df_q.loc[start_plot_date:end_plot_date].copy()
        flow_line = _flow_line(df_plot[DISCHARGE_COL])

        if flow_line.notna().any():
            color1 = 'tab:blue'
            ax.set_xlabel('Date')
            ax.set_ylabel(f"{PLOT_LABELS[DISCHARGE_COL]} (Log Scale)", color=color1)
            ax.plot(flow_line.index, flow_line, color=color1, linewidth=1.5, label='Discharge')
            _mark_dry_days(ax, df_plot[DISCHARGE_COL])
            if (df_plot[DISCHARGE_COL] == 0).any():
                ax.legend(loc='upper right', fontsize=8)
            ax.tick_params(axis='y', labelcolor=color1)
            ax.grid(True, linestyle='--', alpha=0.6)
            _log_flow_axis(ax)
            ax.set_title(f"Recent Discharge - {PLOT_YEARS} Years (Log Scale)")

            # Yearly min/max annotations
            q_series = df_plot[DISCHARGE_COL].dropna()
            q_flowing = q_series[q_series > 0]
            for year in q_series.index.year.unique():
                q_year = q_flowing[q_flowing.index.year == year]
                if len(q_year) >= MIN_DAYS_PER_YEAR:  # the high and low of part of a year mean little
                    try:
                        idx_max, val_max = q_year.idxmax(), q_year.max()
                        idx_min, val_min = q_year.idxmin(), q_year.min()

                        ax.annotate(f'{year} Max: {_number(val_max)}',
                                    xy=(idx_max, val_max), xytext=(0, 10), textcoords='offset points',
                                    arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.2"),
                                    ha='center', va='bottom', fontsize=7, color=color1,
                                    bbox=dict(boxstyle='round,pad=0.1', fc='white', alpha=0.6, ec='none'))

                        ax.annotate(f'{year} Min: {_number(val_min)}',
                                    xy=(idx_min, val_min), xytext=(0, 15), textcoords='offset points',
                                    arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-.2"),
                                    ha='center', va='bottom', fontsize=7, color=color1,
                                    bbox=dict(boxstyle='round,pad=0.1', fc='white', alpha=0.6, ec='none'))
                    except (ValueError, IndexError, TypeError):
                        pass

            # Last point
            if not q_flowing.empty and q_flowing.index[-1] == q_series.index[-1]:
                idx_last, val_last = q_series.index[-1], q_series.iloc[-1]
                ax.annotate(f'Last: {_number(val_last)}\n{idx_last.strftime("%Y-%m-%d")}',
                            xy=(idx_last, val_last), xytext=(-10, 20), textcoords='offset points',
                            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.2"),
                            ha='right', va='bottom', fontsize=8, color=color1,
                            bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.6, ec='none'))

            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
        else:
            _plot_placeholder(ax, "No Positive Recent Discharge for Log Scale")

    except Exception as e:
        logger.error(f"Time series plot error: {e}")
        _plot_placeholder(ax, "Error plotting Time Series")


# ============================================================================
# PLOT 5: FLOW DURATION CURVE
# ============================================================================

def plot_flow_duration(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Plot flow duration curve.

    Args:
        ax: Matplotlib axis
        df_q: Discharge DataFrame
        config: Optional configuration
    """
    from ..analysis.stage_discharge import flow_duration_curve

    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']

    if df_q is None or df_q.empty or DISCHARGE_COL not in df_q.columns:
        _plot_placeholder(ax, "Flow Duration Curve N/A")
        return

    try:
        fdc = flow_duration_curve(df_q[DISCHARGE_COL])

        if not fdc.empty:
            ax.semilogy(fdc['exceedance_pct'], fdc['discharge'], linewidth=2, color='tab:blue')
            ax.set_xlabel('Exceedance Probability (%)')
            ax.set_ylabel(f'{PLOT_LABELS[DISCHARGE_COL]} (Log Scale)')
            _log_flow_axis(ax)
            ax.set_title('Flow Duration Curve')
            ax.grid(True, alpha=0.3, which='both')
            ax.set_xlim(0, 100)

            # Add percentile markers
            for pct in [1, 10, 50, 90, 99]:
                q_val = fdc[fdc['exceedance_pct'] == pct]['discharge'].values
                if len(q_val) > 0:
                    ax.axvline(pct, color='gray', linestyle='--', alpha=0.3)
                    ax.text(pct, q_val[0], f'Q{pct}', fontsize=8, ha='center', va='bottom')
        else:
            _plot_placeholder(ax, "No Data for Flow Duration Curve")

    except Exception as e:
        logger.error(f"Flow duration curve error: {e}")
        _plot_placeholder(ax, "Error plotting Flow Duration Curve")


# ============================================================================
# PLOT 6: CORRELATION MATRIX HEATMAP
# ============================================================================

def plot_correlation_matrix(ax, df_merged: pd.DataFrame = None, analysis_results: Dict = None,
                            config: Dict[str, Any] = None, **kwargs):
    """
    Plot correlation matrix heatmap.

    Args:
        ax: Matplotlib axis
        df_merged: Merged data
        analysis_results: Dict with correlation results
        config: Optional configuration
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    if analysis_results is None or analysis_results.get('corr_matrix') is None:
        _plot_placeholder(ax, "Correlation Matrix N/A")
        return

    try:
        corr_matrix = analysis_results['corr_matrix']
        # No significance stars: one day's flow is close to the day before, so
        # thousands of daily values make even r = 0.05 look significant.
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu', center=0,
                    vmin=-1, vmax=1, ax=ax, cbar_kws={'label': 'Correlation'})
        ax.set_title('Correlation of Daily Values')

    except Exception as e:
        logger.error(f"Correlation matrix plot error: {e}")
        _plot_placeholder(ax, "Error plotting Correlation Matrix")


# ============================================================================
# PLOT 7: MONTHLY BOXPLOT
# ============================================================================

def plot_monthly_boxplot(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Plot monthly discharge distribution boxplots (log scale).

    Args:
        ax: Matplotlib axis
        df_q: Discharge DataFrame with datetime index
        config: Optional configuration
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    if df_q is None or df_q.empty:
        _plot_placeholder(ax, "Monthly Boxplots\nN/A - No discharge data")
        return

    try:

        # Prepare data - filter zeros before log scale
        df_copy = df_q[df_q['Discharge_cfs'] > 0].copy()
        if df_copy.empty:
            _plot_placeholder(ax, "Monthly Boxplots\nNo positive discharge values")
            return
        df_copy['Month'] = df_copy.index.month

        # Create boxplot
        month_order = range(1, 13)
        month_labels = _month_labels(df_q['Discharge_cfs'])

        sns.boxplot(
            x='Month',
            y='Discharge_cfs',
            data=df_copy,
            ax=ax,
            order=month_order,
            showfliers=False,
            color='#4c8fbd'
        )

        # Formatting
        data_range = f"{df_q.index.min().year} - {df_q.index.max().year}"
        ax.set_title(f'Monthly Discharge Distribution\nData: {data_range}')
        ax.set_xlabel(_month_axis_label(df_q['Discharge_cfs']))
        ax.set_ylabel('Discharge on days with flow (cfs) [Log Scale]'
                      if (df_q['Discharge_cfs'] == 0).any() else 'Discharge (cfs) [Log Scale]')
        ax.set_xticks(range(12), month_labels)
        _log_flow_axis(ax)
        ax.grid(True, axis='y', which='both', linestyle='--', alpha=0.6)

    except Exception as e:
        logger.error(f"Monthly boxplot error: {e}")
        _plot_placeholder(ax, "Error plotting Monthly Boxplots")


# ============================================================================
# PLOT 8: DISCHARGE DENSITY HEATMAP (Single Panel)
# ============================================================================

def plot_discharge_heatmap(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Plot discharge density heatmap vs day of year (single panel).

    Args:
        ax: Matplotlib axis
        df_q: Discharge DataFrame
        config: Optional configuration
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    if df_q is None or df_q.empty:
        _plot_placeholder(ax, "Discharge Heatmap\nN/A - No discharge data")
        return

    try:
        # Filter zeros before log scale
        df_pos = df_q[df_q['Discharge_cfs'] > 0]
        if df_pos.empty:
            _plot_placeholder(ax, "Discharge Heatmap\nNo positive discharge values")
            return
        discharge_vals = df_pos['Discharge_cfs'].values
        day_of_year = df_pos.index.dayofyear.values

        # Calculate log bins
        min_q = np.floor(np.log10(discharge_vals.min()))
        max_q = np.ceil(np.log10(discharge_vals.max()))
        log_bins_q = np.logspace(min_q, max_q, 75)

        # Create 2D histogram
        counts, _, _, im = ax.hist2d(
            day_of_year,
            discharge_vals,
            bins=[75, log_bins_q],
            cmap='viridis',
            cmin=1
        )

        # Formatting
        data_range = f"{df_q.index.min().year} - {df_q.index.max().year}"
        _log_flow_axis(ax)
        ax.set_title(f'Discharge Density Heatmap\nData: {data_range}')
        ax.set_xticks([pd.Timestamp(2001, m, 15).dayofyear for m in range(1, 13)],
                      _month_labels(df_q['Discharge_cfs']))
        ax.set_xlabel(_month_axis_label(df_q['Discharge_cfs']))
        ax.set_ylabel('Discharge (cfs) [Log Scale]')
        ax.set_xlim(1, 366)

        # Colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Number of Days')


    except Exception as e:
        logger.error(f"Discharge heatmap error: {e}")
        _plot_placeholder(ax, "Error plotting Discharge Heatmap")


# ============================================================================
# PLOT 9: TEMPORAL DISCHARGE HEATMAP (4-Panel)
# ============================================================================

def plot_temporal_heatmap(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Plot 4-panel temporal discharge density heatmap.

    Shows discharge density for: Last 5 years, Last 10 years, Last 20 years, Total record.
    This function expects ax to be a single axis but creates subplots internally.

    NOTE: This plot works differently - it needs to create its own figure.
    When used in composer, it will appear in one subplot but contain 4 mini-panels.

    Args:
        ax: Matplotlib axis (will be replaced with 2x2 subplots)
        df_q: Discharge DataFrame
        config: Optional configuration
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    if df_q is None or df_q.empty:
        _plot_placeholder(ax, "Temporal Heatmap\nN/A - No discharge data")
        return

    try:
        # Clear the provided axis and use its figure
        fig = ax.get_figure()
        ax.set_visible(False)  # Hide the original axis

        # Split the original axis cell in four, so it keeps its place in a grid
        gs = ax.get_subplotspec().subgridspec(2, 2, hspace=0.4, wspace=0.35)
        axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]

        # Define time windows
        scenarios = [
            ("Last 5 Years", 5),
            ("Last 10 Years", 10),
            ("Last 20 Years", 20),
            ("Total Record", None)
        ]

        last_date = df_q.index.max()

        # Filter zeros before log scale
        df_q = df_q[df_q['Discharge_cfs'] > 0]
        if df_q.empty:
            _plot_placeholder(ax, "Temporal Heatmap\nNo positive discharge values")
            return

        # Global min/max for consistent Y-axis
        global_min_q = df_q['Discharge_cfs'].min()
        global_max_q = df_q['Discharge_cfs'].max()

        # Calculate log bins
        log_min = np.floor(np.log10(global_min_q))
        log_max = np.ceil(np.log10(global_max_q))
        log_bins = np.logspace(log_min, log_max, 60)

        for i, (label, years) in enumerate(scenarios):
            ax_sub = axes[i]

            # Slice data
            if years:
                start_date = last_date - pd.DateOffset(years=years)
                subset = df_q.loc[start_date:last_date]
                date_range_str = f"({start_date.year} - {last_date.year})"
            else:
                subset = df_q
                start_year = df_q.index.min().year
                date_range_str = f"({start_year} - {last_date.year})"

            if subset.empty:
                ax_sub.text(0.5, 0.5, "No Data", ha='center', va='center')
                continue

            # Prepare data
            q_vals = subset['Discharge_cfs'].values
            doy = subset.index.dayofyear.values

            # Plot 2D histogram
            counts, _, _, im = ax_sub.hist2d(
                doy, q_vals,
                bins=[60, log_bins],
                cmap='viridis',
                cmin=1
            )

            # Formatting
            ax_sub.set_title(f"{label} {date_range_str}", fontsize=10, fontweight='bold')
            _log_flow_axis(ax_sub)
            ax_sub.set_xlim(1, 366)
            ax_sub.set_ylim(global_min_q, global_max_q * 1.5)

            if i >= 2:  # Bottom plots
                ax_sub.set_xlabel("Day of Year", fontsize=9)
            if i % 2 == 0:  # Left plots
                ax_sub.set_ylabel("Discharge (cfs) [Log]", fontsize=9)

            ax_sub.grid(True, which='both', linestyle='--', alpha=0.3)
            ax_sub.tick_params(labelsize=8)

            # Add colorbar
            cbar = plt.colorbar(im, ax=ax_sub)
            cbar.set_label('Days Count', fontsize=8)
            cbar.ax.tick_params(labelsize=7)

    except Exception as e:
        logger.error(f"Temporal heatmap error: {e}")
        _plot_placeholder(ax, "Error plotting Temporal Heatmap")


# ============================================================================
# PLOT 10: PRECIPITATION-DISCHARGE OVERLAY
# ============================================================================

def plot_precip_discharge_overlay(ax, df_merged: pd.DataFrame = None, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Plot discharge with precipitation overlay (dual y-axis) and cumulative precipitation.

    Shows:
    - Discharge (left y-axis, blue line)
    - Daily precipitation (right y-axis, blue bars) - if available
    - Cumulative precipitation (right y-axis, orange line) - if available

    Falls back to discharge-only plot if precipitation data is unavailable.

    Args:
        ax: Matplotlib axis
        df_merged: Merged DataFrame with Discharge_cfs and Precip_mm columns
        df_q: Discharge-only DataFrame (fallback if df_merged unavailable)
        config: Optional configuration
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    # Determine which data source to use
    has_merged = df_merged is not None and not df_merged.empty
    has_precip = has_merged and 'Precip_mm' in df_merged.columns
    has_discharge_only = df_q is not None and not df_q.empty

    if not has_merged and not has_discharge_only:
        _plot_placeholder(ax, "Precip-Discharge Overlay\nN/A - No data available")
        return

    try:
        # Use merged data if available, otherwise fall back to discharge-only
        if has_merged and 'Discharge_cfs' in df_merged.columns:
            df_source = df_merged
        elif has_discharge_only and 'Discharge_cfs' in df_q.columns:
            df_source = df_q
            has_precip = False  # No precip in discharge-only data
        else:
            _plot_placeholder(ax, "Precip-Discharge Overlay\nN/A - No discharge data")
            return

        # Use full data range (user selected dates, not hardcoded last 2 years)
        df_plot = df_source.copy()

        if df_plot.empty:
            _plot_placeholder(ax, "Precip-Discharge Overlay\nNo data in range")
            return

        flow_line = _flow_line(df_plot['Discharge_cfs'])
        ax.plot(flow_line.index, flow_line, color='steelblue', linewidth=1.2, label='Discharge')
        _log_flow_axis(ax)
        ax.set_ylabel('Discharge (cfs) [Log Scale]', color='steelblue', fontweight='bold')
        ax.tick_params(axis='y', labelcolor='steelblue')
        _mark_dry_days(ax, df_plot['Discharge_cfs'])

        if has_precip:
            # Daily bars are too thin to see over many years, so total by month then
            by_month = (df_plot.index.max() - df_plot.index.min()).days > 3 * 366
            precip = df_plot['Precip_mm'].dropna()
            if by_month:
                precip = precip.resample('MS').sum()
            ax2 = ax.twinx()
            ax2.bar(precip.index, precip, width=25 if by_month else 1, align='edge',
                    color='#5fb3a1', alpha=0.8,
                    label='Monthly precipitation' if by_month else 'Daily precipitation')
            # Hung from the top, with the lower half left to the flow line
            ax2.set_ylim(max(precip.max(), 1) * 2.2, 0)
            ax2.set_ylabel(f"Precipitation (mm per {'month' if by_month else 'day'})", fontweight='bold')
            low, high = flow_line.min(), flow_line.max()
            ax.set_ylim(low / 1.5, high * (high / low) ** 0.6 * 1.5)
            handles, labels = ax.get_legend_handles_labels()
            more, more_labels = ax2.get_legend_handles_labels()
            ax.legend(handles + more, labels + more_labels, loc='lower right', fontsize=8)
            title_suffix = "Discharge and Precipitation"
        else:
            ax.legend(loc='upper left', framealpha=0.9)
            title_suffix = "Discharge Only (No Climate Data)"

        # Formatting - show actual data range
        data_range = f"{df_plot.index.min().strftime('%Y-%m-%d')} to {df_plot.index.max().strftime('%Y-%m-%d')}"
        n_days = len(df_plot)
        ax.set_title(f'{title_suffix}\n{data_range} ({n_days:,} days)', fontweight='bold')
        ax.set_xlabel('Date')
        ax.grid(True, alpha=0.3)

        # Rotate x-axis labels
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    except Exception as e:
        logger.error(f"Precip-discharge overlay error: {e}")
        _plot_placeholder(ax, "Error plotting Precip-Discharge Overlay")




# ============================================================================
# PLOT 11: SEASONAL SCATTER (Q vs T colored by season)
# ============================================================================

def plot_seasonal_scatter(ax, df_merged: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """Scatter plot of Discharge vs Temperature colored by season."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']
    TEMP_COL = cfg['temp_col']

    if df_merged is None or df_merged.empty:
        _plot_placeholder(ax, "Seasonal Scatter\nData N/A")
        return

    required_cols = [DISCHARGE_COL, TEMP_COL]
    if not all(col in df_merged.columns for col in required_cols):
        _plot_placeholder(ax, "Seasonal Scatter\nMissing columns")
        return

    try:
        df = df_merged[[DISCHARGE_COL, TEMP_COL]].dropna().copy()
        # Filter zeros before log scale
        df = df[df[DISCHARGE_COL] > 0]
        if df.empty:
            _plot_placeholder(ax, "Seasonal Scatter\nNo valid positive data")
            return

        df['month'] = df.index.month
        summer_mask = (df['month'] >= 5) & (df['month'] <= 9)
        winter_mask = ~summer_mask

        ax.scatter(df.loc[winter_mask, TEMP_COL], df.loc[winter_mask, DISCHARGE_COL],
                  alpha=0.4, s=15, color='#1f77b4', label='Winter (Oct-Apr)')
        ax.scatter(df.loc[summer_mask, TEMP_COL], df.loc[summer_mask, DISCHARGE_COL],
                  alpha=0.4, s=15, color='#2ca02c', label='Summer (May-Sep)')

        _log_flow_axis(ax)
        ax.set_xlabel(PLOT_LABELS.get(TEMP_COL, TEMP_COL))
        ax.set_ylabel(f'{PLOT_LABELS.get(DISCHARGE_COL, DISCHARGE_COL)} [Log]')

        date_range = f"{df.index.min().strftime('%Y')} - {df.index.max().strftime('%Y')}"
        ax.set_title(f'Seasonal Discharge vs Temperature\n{date_range}', fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

    except Exception as e:
        logger.error(f"Seasonal scatter error: {e}")
        _plot_placeholder(ax, "Error plotting Seasonal Scatter")


# ============================================================================
# PLOT 12: 7-DAY LOW FLOW TREND
# ============================================================================

def plot_low_flow_trend(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """Annual 7-day low flow with linear trend line."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']

    if df_q is None or df_q.empty:
        _plot_placeholder(ax, "7-Day Low Flow Trend\nData N/A")
        return

    if DISCHARGE_COL not in df_q.columns:
        _plot_placeholder(ax, "7-Day Low Flow\nMissing column")
        return

    try:
        df = df_q[[DISCHARGE_COL]].dropna().copy()
        if len(df) < 365:
            _plot_placeholder(ax, "7-Day Low Flow\nNeed 1+ year data")
            return

        annual_lows = annual_n_day_low_flow(df[DISCHARGE_COL], days=7)
        # A year without its summer has no low flow to compare
        days_per_year = df[DISCHARGE_COL].groupby(df.index.year).size()
        annual_lows = annual_lows[days_per_year.reindex(annual_lows.index) >= MIN_DAYS_PER_YEAR]

        if len(annual_lows) < 3:
            _plot_placeholder(ax, "7-Day Low Flow\nNeed 3+ years")
            return

        x_years = annual_lows.index.values
        y_vals = annual_lows.values
        ax.bar(x_years, y_vals, color='#d62728', alpha=0.7, width=0.7, label='Annual 7-Day Low')
        trend = _plot_year_trend(ax, x_years, y_vals, 'cfs')
        ax.set_xlabel('Year')
        ax.set_ylabel('7-Day Low Flow (cfs)')
        ax.set_title(f'Annual 7-Day Low Flow\n{x_years.min()}-{x_years.max()}: {trend}', fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

    except Exception as e:
        logger.error(f"Low flow trend error: {e}")
        _plot_placeholder(ax, "Error plotting Low Flow Trend")


# ============================================================================
# PLOT 13: ANNUAL MEAN TREND
# ============================================================================

def plot_annual_trend(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """Annual mean discharge with linear trend."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']

    if df_q is None or df_q.empty:
        _plot_placeholder(ax, "Annual Trend\nData N/A")
        return

    if DISCHARGE_COL not in df_q.columns:
        _plot_placeholder(ax, "Annual Trend\nMissing column")
        return

    try:
        df = df_q[[DISCHARGE_COL]].dropna().copy()
        # A year with months missing is not comparable with a whole one
        yearly = df[DISCHARGE_COL].resample('YE')
        annual_means = yearly.mean()[yearly.count() >= 350]

        if len(annual_means) < 5:
            _plot_placeholder(ax, "Annual Trend\nNeed 5+ complete years")
            return

        x_years = annual_means.index.year.values
        y_vals = annual_means.values
        ax.plot(x_years, y_vals, 'o-', color='steelblue', markersize=5, linewidth=1, label='Annual Mean')
        trend = _plot_year_trend(ax, x_years, y_vals, 'cfs')
        ax.set_ylim(bottom=0)
        ax.set_xlabel('Year')
        ax.set_ylabel('Mean Annual Discharge (cfs)')
        ax.set_title(f'Annual Mean Discharge\n{x_years.min()}-{x_years.max()}, complete years: {trend}', fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)

    except Exception as e:
        logger.error(f"Annual trend error: {e}")
        _plot_placeholder(ax, "Error plotting Annual Trend")

# ============================================================================
# PLOT 14: BASEFLOW SEPARATION (Lyne-Hollick Filter)
# ============================================================================

def plot_baseflow_separation(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Plot baseflow separation using Lyne-Hollick digital filter.

    The Lyne-Hollick filter separates baseflow from total streamflow using
    a recursive digital filter: Q_f(t) = alpha * Q_f(t-1) + (1+alpha)/2 * (Q(t) - Q(t-1))
    where Q_f is quickflow, and baseflow = Q - Q_f.

    Args:
        ax: Matplotlib axis to plot on
        df_q: DataFrame with Discharge_cfs column and datetime index
        config: Optional configuration dict with 'alpha' parameter (default 0.925)
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']
    alpha = cfg.get('baseflow_alpha', 0.925)

    if df_q is None or df_q.empty:
        _plot_placeholder(ax, "Baseflow Separation\nData N/A")
        return

    if DISCHARGE_COL not in df_q.columns:
        _plot_placeholder(ax, "Baseflow Separation\nMissing discharge column")
        return

    try:
        # Use full data range (user selected dates)
        df_plot = df_q.copy()

        separation = lyne_hollick_filter(df_plot[DISCHARGE_COL], alpha=alpha)
        Q = separation.components['total_flow'].to_numpy()
        if len(Q) < 10:
            _plot_placeholder(ax, "Baseflow Separation\nInsufficient data")
            return

        baseflow = separation.components['baseflow'].to_numpy()
        bfi = separation.bfi
        dates = separation.components.index

        # Clip floor for log scale (replace zeros with small positive value)
        Q_plot = np.where(Q > 0, Q, np.nan)
        baseflow_plot = np.where(baseflow > 0, baseflow, np.nan)

        # Fill down to just under the lowest usual flow, so the shape stays visible
        floor = np.nanquantile(Q_plot, 0.005) / 2
        ax.fill_between(dates, floor, baseflow_plot, where=baseflow_plot > floor,
                        color='darkorange', alpha=0.7, label='Baseflow')
        ax.plot(dates, Q_plot, color='steelblue', linewidth=0.8, label='Total Flow')

        # Formatting
        _log_flow_axis(ax)
        ax.set_ylim(floor, np.nanmax(Q_plot) * 1.5)
        ax.set_xlabel('Date')
        ax.set_ylabel('Discharge (cfs) [Log Scale]')
        ax.set_title(f'Baseflow Separation (Lyne-Hollick, alpha={alpha})\nBaseflow Index = {bfi:.2f}', fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3, which='both')

        # Rotate x labels
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    except Exception as e:
        logger.error(f"Baseflow separation error: {e}")
        _plot_placeholder(ax, "Error plotting Baseflow Separation")


# ============================================================================
# PLOT 15: RECESSION CURVES
# ============================================================================

def plot_recession_curves(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Plot recession curve analysis showing Q(t) = Q0 * exp(-t/K).

    Identifies periods of consecutive decline in streamflow and fits
    exponential decay curves to estimate recession constants.

    Args:
        ax: Matplotlib axis to plot on
        df_q: DataFrame with Discharge_cfs column and datetime index
        config: Optional configuration dict with 'min_recession_days' (default 5)
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']
    min_days = cfg.get('min_recession_days', 5)

    if df_q is None or df_q.empty:
        _plot_placeholder(ax, "Recession Curves\nData N/A")
        return

    if DISCHARGE_COL not in df_q.columns:
        _plot_placeholder(ax, "Recession Curves\nMissing discharge column")
        return

    try:
        Q = df_q[DISCHARGE_COL].dropna()
        if len(Q) < 30:
            _plot_placeholder(ax, "Recession Curves\nInsufficient data")
            return

        # Find recession periods (consecutive decline)
        Q_vals = Q.values
        dQ = np.diff(Q_vals)
        declining = dQ < 0

        # Find start and end of recession periods
        recessions = []
        in_recession = False
        start_idx = 0

        for i, dec in enumerate(declining):
            if dec and not in_recession:
                in_recession = True
                start_idx = i
            elif not dec and in_recession:
                in_recession = False
                if i - start_idx >= min_days:
                    recessions.append((start_idx, i))

        # Handle case where recession continues to end
        if in_recession and len(declining) - start_idx >= min_days:
            recessions.append((start_idx, len(declining)))

        if not recessions:
            _plot_placeholder(ax, "Recession Curves\nNo recession periods found")
            return

        # Fit recession curves and plot
        K_values = []
        colors = plt.cm.viridis(np.linspace(0, 1, min(len(recessions), 20)))

        for idx, (start, end) in enumerate(recessions[:20]):  # Limit to 20 curves
            t = np.arange(end - start + 1)
            Q_rec = Q_vals[start:end+1]
            Q0 = Q_rec[0]

            if Q0 <= 0 or np.any(Q_rec <= 0):
                continue

            # Fit exponential: ln(Q/Q0) = -t/K -> linear regression
            log_ratio = np.log(Q_rec / Q0)
            try:
                slope, _, r_value, _, _ = stats.linregress(t, log_ratio)
                if slope < 0:
                    K = -1 / slope
                    K_values.append(K)

                    # Normalize and plot
                    ax.plot(t, Q_rec / Q0, color=colors[idx % len(colors)],
                           alpha=0.5, linewidth=1)
            except (ValueError, RuntimeError):
                continue

        if not K_values:
            _plot_placeholder(ax, "Recession Curves\nCould not fit any curves")
            return

        # Plot mean recession curve
        K_mean = np.mean(K_values)
        K_std = np.std(K_values)
        t_plot = np.linspace(0, 30, 100)
        Q_mean = np.exp(-t_plot / K_mean)
        ax.plot(t_plot, Q_mean, 'r-', linewidth=2.5,
               label=f'Mean K = {K_mean:.1f} days (n={len(K_values)})')

        # Formatting
        ax.set_xlabel('Days since recession start')
        ax.set_ylabel('Q/Q0 (Normalized Discharge)')
        ax.set_title(f'Recession Curve Analysis\nK = {K_mean:.1f} +/- {K_std:.1f} days', fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.1)
        ax.set_xlim(0, 30)

    except Exception as e:
        logger.error(f"Recession curves error: {e}")
        _plot_placeholder(ax, "Error plotting Recession Curves")


# ============================================================================
# PLOT 16: DOUBLE MASS CURVE
# ============================================================================

def plot_double_mass_curve(ax, df_merged: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Plot double mass curve of cumulative precipitation vs cumulative discharge.

    Double mass curves are used to check consistency of hydrometeorological data
    and detect changes in the rainfall-runoff relationship over time.
    Points are colored by time to show temporal evolution.

    Args:
        ax: Matplotlib axis to plot on
        df_merged: DataFrame with Discharge_cfs and Precip_mm columns
        config: Optional configuration dict
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']
    PRECIP_COL = cfg['precip_col']

    if df_merged is None or df_merged.empty:
        _plot_placeholder(ax, "Double Mass Curve\nData N/A")
        return

    required_cols = [DISCHARGE_COL, PRECIP_COL]
    if not all(col in df_merged.columns for col in required_cols):
        _plot_placeholder(ax, "Double Mass Curve\nMissing columns")
        return

    try:
        df = df_merged[[DISCHARGE_COL, PRECIP_COL]].dropna().copy()
        if len(df) < 30:
            _plot_placeholder(ax, "Double Mass Curve\nInsufficient data")
            return

        # Calculate cumulative values
        cum_precip = df[PRECIP_COL].cumsum()
        cum_discharge = df[DISCHARGE_COL].cumsum()

        # Color by time (year)
        years = df.index.year
        year_range = years.max() - years.min()
        if year_range > 0:
            colors = (years - years.min()) / year_range
        else:
            colors = np.zeros(len(years))

        # Create scatter plot colored by time
        scatter = ax.scatter(cum_precip, cum_discharge, c=colors, cmap='viridis',
                            s=3, alpha=0.6)

        # Add colorbar for years
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Year')
        # Set colorbar ticks to actual years
        tick_positions = np.linspace(0, 1, min(5, year_range + 1) if year_range > 0 else 1)
        tick_labels = [str(int(years.min() + t * year_range)) for t in tick_positions]
        cbar.set_ticks(tick_positions)
        cbar.set_ticklabels(tick_labels)

        # Fit overall linear trend
        slope, intercept, *_ = stats.linregress(cum_precip, cum_discharge)
        x_fit = np.array([cum_precip.min(), cum_precip.max()])
        y_fit = slope * x_fit + intercept
        ax.plot(x_fit, y_fit, 'r--', linewidth=2, label='Constant rain-to-flow ratio')

        # Formatting
        ax.set_xlabel('Cumulative Precipitation (mm)')
        ax.set_ylabel('Cumulative Discharge (cfs-days)')
        ax.set_title('Double Mass Curve\nA lasting bend means the rain-to-flow relation changed', fontweight='bold')
        ax.legend(loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3)

    except Exception as e:
        logger.error(f"Double mass curve error: {e}")
        _plot_placeholder(ax, "Error plotting Double Mass Curve")


# ============================================================================
# PLOT 17: RATING CURVE (Stage-Discharge)
# ============================================================================

def _plot_rating_check(ax, measurements: pd.DataFrame, rating) -> None:
    """Hand-measured flows of the past 20 years on the rating in use."""
    from ..analysis.ratings import RECENT, usable

    recent = usable(measurements)
    recent = recent[recent.index >= recent.index.max() - pd.DateOffset(years=20)]
    latest, older = recent.tail(RECENT), recent.iloc[:-RECENT]
    ax.scatter(older[columns.DISCHARGE], older[columns.STAGE], s=16, c="#b0b8bf", label="Earlier measurements")
    ax.scatter(latest[columns.DISCHARGE], latest[columns.STAGE], s=40, c="steelblue", edgecolors="black",
               linewidths=0.5, zorder=3, label=f"Latest {len(latest)} measurements")
    low, high = recent[columns.STAGE].min(), recent[columns.STAGE].max()
    table = rating.table[(rating.table["flow_cfs"] > 0) & (rating.table["stage_ft"] <= high + 0.15 * (high - low))]
    ax.plot(table["flow_cfs"], table["stage_ft"], c="#d62728", linewidth=2, label=f"USGS rating {rating.number}")
    ax.set_xscale("log")
    ax.set_xlim(recent[columns.DISCHARGE].min() / 1.4, recent[columns.DISCHARGE].max() * 1.6)
    ax.set_xlabel("Discharge (cfs)")
    ax.set_ylabel("Stage (ft)")
    ax.set_title(f"Field measurements and the rating in use since {rating.since:%b %Y}", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3, which="both")


def plot_rating_curve(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None,
                      measurements: pd.DataFrame = None, rating=None, **kwargs):
    """
    Plot stage-discharge rating curve with best power-law / offset-power fit.

    Given field ``measurements`` and the ``rating`` in use, draws those instead of daily values.

    Points are colored by meteorological season (DJF/MAM/JJA/SON). The fit
    prefers Q = A*(H-H0)^B when a simple Q = A*H^B is a poor model (common when
    gage zero is not the zero-flow stage — e.g. USGS 14018500).

    Daily mean Q (00060) is paired with daily mean stage (00065) by date.
    Note: for continuous gages, published Q is often already rating-derived from
    stage, so this is an empirical consistency / hysteresis diagnostic.
    """
    from ..analysis.stage_discharge import fit_best_rating_curve, season_labels

    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']
    STAGE_COL = cfg['stage_col']

    if measurements is not None and rating is not None:
        _plot_rating_check(ax, measurements, rating)
        return

    if df_q is None or df_q.empty:
        _plot_placeholder(ax, "Rating Curve\nData N/A")
        return

    if DISCHARGE_COL not in df_q.columns:
        _plot_placeholder(ax, "Rating Curve\nMissing discharge column")
        return

    if STAGE_COL not in df_q.columns:
        _plot_placeholder(ax, "Rating Curve\nMissing stage column (Gage_Height_ft)")
        return

    try:
        df = df_q[[STAGE_COL, DISCHARGE_COL]].dropna().copy()
        df = df[(df[STAGE_COL] > 0) & (df[DISCHARGE_COL] > 0)]

        if len(df) < 10:
            _plot_placeholder(ax, "Rating Curve\nInsufficient data (need 10+ points)")
            return

        fit = fit_best_rating_curve(df[STAGE_COL], df[DISCHARGE_COL], min_points=10)
        if fit["model"] == "none" or not np.isfinite(fit.get("A", np.nan)):
            _plot_placeholder(ax, "Rating Curve\nCould not fit curve")
            return

        # Season colors (cool → warm year cycle)
        seasons = season_labels(df.index)
        season_colors = {
            "DJF": "#4C78A8",  # winter blue
            "MAM": "#59A14F",  # spring green
            "JJA": "#F28E2B",  # summer orange
            "SON": "#B07AA1",  # fall purple
            "UNK": "#9E9E9E",
        }
        for season, color in season_colors.items():
            mask = seasons.values == season
            if not np.any(mask):
                continue
            ax.scatter(
                df.loc[mask, STAGE_COL],
                df.loc[mask, DISCHARGE_COL],
                c=color,
                s=14,
                alpha=0.45,
                edgecolors="none",
                label=season,
                zorder=2,
            )

        # Fitted curve
        H0 = float(fit.get("H0") or 0.0)
        H_min = float(df[STAGE_COL].min())
        H_max = float(df[STAGE_COL].max())
        H_lo = max(H_min, H0 + 1e-3) if fit["model"] == "offset_powerlaw" else H_min
        H_range = np.linspace(H_lo, H_max, 200)
        if fit["model"] == "offset_powerlaw":
            Q_fit = fit["A"] * np.maximum(H_range - H0, 1e-10) ** fit["B"]
        else:
            Q_fit = fit["A"] * H_range ** fit["B"]

        ax.plot(
            H_range,
            Q_fit,
            color="#E15759",
            linewidth=2.4,
            zorder=3,
            label=f'{fit["equation"]}  (R²={fit["R2"]:.3f}, n={fit["n_points"]:,})',
        )

        # Axes: stage linear (physically natural); Q log only if multi-order span
        ax.set_xlabel("Stage height (ft)")
        ax.set_ylabel("Discharge (cfs)")
        q_pos = df[DISCHARGE_COL][df[DISCHARGE_COL] > 0]
        if len(q_pos) and (q_pos.max() / max(q_pos.min(), 1e-9)) >= 40:
            _log_flow_axis(ax)
        else:
            ax.set_yscale("linear")
            y0 = 0.0
            y1 = float(df[DISCHARGE_COL].max()) * 1.08
            ax.set_ylim(y0, y1)

        ax.set_xscale("linear")
        ax.set_title(
            "Stage–discharge rating curve"
            + ("" if fit["R2"] >= 0.9 else "\nThe rating has shifted over time, so one curve does not fit"),
            fontweight="bold")
        ax.legend(loc="upper left", fontsize=7, framealpha=0.92)
        ax.grid(True, alpha=0.3, which="both")
        # Caption-like note
        model_note = (
            "Offset power-law (H₀ stage correction)"
            if fit["model"] == "offset_powerlaw"
            else "Simple power-law"
        )
        ax.text(
            0.98,
            0.02,
            f"{model_note} · daily mean Q (00060) vs stage (00065)",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7,
            color="#666666",
        )

    except Exception as e:
        logger.error(f"Rating curve error: {e}")
        _plot_placeholder(ax, "Error plotting Rating Curve")


# ============================================================================
# PLOT 18: FLOOD FREQUENCY ANALYSIS
# ============================================================================

def plot_flood_frequency(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, peaks: pd.DataFrame = None, **kwargs):
    """
    Plot flood frequency analysis using Log-Pearson Type III distribution.

    Fits the published annual peaks in ``peaks`` when given, else the highest
    daily mean of each water year, to a Log-Pearson Type III distribution and
    plots with Weibull plotting positions. Shows return period estimates.

    Args:
        ax: Matplotlib axis to plot on
        df_q: DataFrame with Discharge_cfs column and datetime index
        config: Optional configuration dict
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']

    if df_q is None or df_q.empty:
        _plot_placeholder(ax, "Flood Frequency\nData N/A")
        return

    if DISCHARGE_COL not in df_q.columns:
        _plot_placeholder(ax, "Flood Frequency\nMissing discharge column")
        return

    try:
        # Get annual maximum flows
        if peaks is not None:
            annual_max = peaks[columns.PEAK_DISCHARGE]
            source = f"{peaks['group'].iloc[0].lower()}, {peaks['water_year'].min():.0f}-{peaks['water_year'].max():.0f}"
        else:
            annual_max = df_q[DISCHARGE_COL].resample('YE-SEP').max().dropna()
            source = "highest daily mean of each water year"

        if len(annual_max) < 10:
            _plot_placeholder(ax, "Flood Frequency\nNeed 10+ years of data")
            return

        n = len(annual_max)
        observed = get_plotting_positions(annual_max.to_numpy())
        fit = fit_flood_frequency(annual_max.to_numpy(), distributions=['lp3']).get('lp3')
        if fit is None:
            _plot_placeholder(ax, "Flood Frequency\nCould not fit Log-Pearson III")
            return
        skew = fit.params[0]

        # Generate fitted curve
        prob_fit = np.linspace(0.01, 0.99, 100)
        T_fit = 1 / prob_fit
        Q_fit = flood_quantile(fit, prob_fit)

        # Plot observed data
        ax.scatter(observed['return_period'], observed['flow_cfs'], c='steelblue', s=50, zorder=5,
                  edgecolors='black', linewidths=0.5, label='Annual Maximum')

        # Plot fitted curve
        ax.plot(T_fit, Q_fit, 'r-', linewidth=2, label='Log-Pearson III fit')

        # Add key return period annotations
        estimates = []
        for T in [2, 10, 25, 50, 100]:
            if T <= T_fit.max() + 1e-6:
                Q_T = flood_quantile(fit, 1 / T)
                ax.axvline(T, color='gray', linestyle=':', alpha=0.5)
                estimates.append(f'Q{T} = {Q_T:,.0f} cfs')
        ax.text(0.03, 0.97, '\n'.join(estimates), transform=ax.transAxes, fontsize=9,
                ha='left', va='top', bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

        # Formatting
        ax.set_xscale('log')
        _log_flow_axis(ax)
        ax.set_xlabel('Return Period (years)')
        ax.set_ylabel('Discharge (cfs)')
        ax.set_title(f'Flood Frequency Analysis (Log-Pearson Type III)\n{n} peaks ({source}), skew {skew:.2f}', fontweight='bold')
        ax.legend(loc='lower right', fontsize=8)
        ax.grid(True, alpha=0.3, which='both')

    except Exception as e:
        logger.error(f"Flood frequency error: {e}")
        _plot_placeholder(ax, "Error plotting Flood Frequency")


# ============================================================================
# PLOT 19: 7Q10 LOW FLOW ANALYSIS
# ============================================================================

def plot_7q10_analysis(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Plot 7Q10 low flow frequency analysis using low_flow_frequency().

    Takes the lowest 7-day average flow of each October-September year and fits
    a Log-Pearson Type III distribution to estimate the 7Q10 (7-day, 10-year low flow) and other low flow statistics.

    Args:
        ax: Matplotlib axis to plot on
        df_q: DataFrame with Discharge_cfs column and datetime index
        config: Optional configuration dict
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']

    if df_q is None or df_q.empty:
        _plot_placeholder(ax, "7Q10 Analysis\nData N/A")
        return

    if DISCHARGE_COL not in df_q.columns:
        _plot_placeholder(ax, "7Q10 Analysis\nMissing discharge column")
        return

    try:
        T_fit = 1 / np.linspace(0.01, 0.5, 100)
        result = low_flow_frequency(
            df_q[DISCHARGE_COL], durations=[7], return_periods=[2, 5, 10, *T_fit]
        )
        annual_lows = result['annual_mins']['7d_min'] if result else pd.Series(dtype=float)
        if len(annual_lows) < 10 or len(result['estimates']) != 3 + len(T_fit):
            _plot_placeholder(ax, "7Q10 Analysis\nNeed 10+ years, with flow in at least 5")
            return

        n = len(annual_lows)
        Q_sorted = np.sort(annual_lows.to_numpy())  # Ascending for low flows
        return_period = (n + 1) / np.arange(1, n + 1)  # Weibull, non-exceedance

        Q7_2, Q7_5, Q7_10, *Q_fit = result['estimates']['flow_cfs']

        # Plot observed data
        ax.scatter(return_period, Q_sorted, c='darkorange', s=50, zorder=5,
                  edgecolors='black', linewidths=0.5, label='Annual 7-day Minimum')

        # Plot fitted curve
        ax.plot(T_fit, Q_fit, 'r-', linewidth=2, label='Log-Pearson III fit')

        # Add 7Q10 line
        ax.axhline(Q7_10, color='red', linestyle='--', linewidth=2, alpha=0.7)
        ax.axvline(10, color='gray', linestyle=':', alpha=0.5)

        # Add annotations
        ax.text(0.98, 0.95, f'7Q10 = {Q7_10:.1f} cfs\n7Q5 = {Q7_5:.1f} cfs\n7Q2 = {Q7_2:.1f} cfs',
               transform=ax.transAxes, fontsize=9, ha='right', va='top',
               bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

        # Formatting
        ax.set_xscale('log')
        ax.set_xlabel('Return Period (years)')
        ax.set_ylabel('7-Day Low Flow (cfs)')
        caution = '. Fits poorly: a few years are unlike the rest' if low_flow_fit_is_poor(result) else ''
        ax.set_title(f'7Q10 Low Flow Analysis (Log-Pearson Type III)\nn={n} years{caution}', fontweight='bold')
        ax.legend(loc='lower left', fontsize=8)
        ax.grid(True, alpha=0.3, which='both')
        ax.set_ylim(bottom=0)

    except Exception as e:
        logger.error(f"7Q10 analysis error: {e}")
        _plot_placeholder(ax, "Error plotting 7Q10 Analysis")


# ============================================================================
# PLOT 20: LAG CORRELATION
# ============================================================================

def plot_lag_correlation(ax, df_merged: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Plot how many days after precipitation the river rises.

    Correlates daily precipitation with the day's proportional change in flow
    (the change in log flow). Using flow itself mostly measures that both have a
    season: snowmelt rivers peak in the dry months, which hides the response to
    rain and can turn every correlation negative.

    Args:
        ax: Matplotlib axis to plot on
        df_merged: DataFrame with Discharge_cfs and Precip_mm columns
        config: Optional configuration dict with 'max_lag_days' (default 10)
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']
    PRECIP_COL = cfg['precip_col']
    max_lag = cfg.get('max_lag_days', 10)

    if df_merged is None or df_merged.empty:
        _plot_placeholder(ax, "Lag Correlation\nData N/A")
        return

    if not all(col in df_merged.columns for col in [DISCHARGE_COL, PRECIP_COL]):
        _plot_placeholder(ax, "Lag Correlation\nMissing columns")
        return

    try:
        daily = df_merged[[DISCHARGE_COL, PRECIP_COL]].resample('D').mean()
        rise = np.log(daily[DISCHARGE_COL].where(daily[DISCHARGE_COL] > 0)).diff()
        precip = daily[PRECIP_COL]
        if (rise.notna() & precip.notna()).sum() < 365:
            _plot_placeholder(ax, "Lag Correlation\nNeed 1+ year of flow and precipitation")
            return

        lags = np.arange(max_lag + 1)
        correlations = np.array([precip.shift(lag).corr(rise) for lag in lags])
        peak = int(np.nanargmax(correlations))
        if correlations[peak] < 0.1:
            finding = 'no clear response of flow to precipitation'
        else:
            when = {0: 'the same day', 1: 'the next day'}.get(peak, f'{peak} days later')
            finding = f'the river rises most {when} (r = {correlations[peak]:.2f})'

        colors = ['darkorange' if lag == peak and correlations[peak] >= 0.1 else 'steelblue'
                  for lag in lags]
        ax.bar(lags, correlations, color=colors, alpha=0.85)
        ax.axhline(0, color='black', linestyle='-', linewidth=0.8)
        ax.set_xticks(lags)
        ax.set_xlabel('Days after precipitation')
        ax.set_ylabel('Correlation with the daily rise in flow')
        ax.set_title(f'Response to Precipitation\n{finding[0].upper()}{finding[1:]}', fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

    except Exception as e:
        logger.error(f"Lag correlation error: {e}")
        _plot_placeholder(ax, "Error plotting Lag Correlation")


# ============================================================================
# PLOT 21: ANOMALY DETECTION (Visual Highlighting)
# ============================================================================

def plot_anomaly_detection(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Plot discharge with anomaly detection using rolling mean +/- 2 standard deviations.

    Identifies and highlights outliers that fall outside the rolling window
    envelope defined by mean +/- 2 sigma.

    Args:
        ax: Matplotlib axis to plot on
        df_q: DataFrame with Discharge_cfs column and datetime index
        config: Optional configuration dict with 'anomaly_window_days' (default 30)
                and 'anomaly_sigma' (default 2)
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']
    window = cfg.get('anomaly_window_days', 30)
    sigma = cfg.get('anomaly_sigma', 2)

    if df_q is None or df_q.empty:
        _plot_placeholder(ax, "Anomaly Detection\nData N/A")
        return

    if DISCHARGE_COL not in df_q.columns:
        _plot_placeholder(ax, "Anomaly Detection\nMissing discharge column")
        return

    try:
        # Get recent 3 years for clearer visualization
        end_date = df_q.index.max()
        start_date = end_date - pd.DateOffset(years=3)
        df = df_q.loc[start_date:end_date][[DISCHARGE_COL]].dropna().copy()

        if len(df) < window + 10:
            _plot_placeholder(ax, "Anomaly Detection\nInsufficient data")
            return

        # Work in log flow: a flood is a multiple of normal flow, and a band of
        # mean - 2 sigma in cfs falls below zero after every storm.
        Q = _flow_line(df[DISCHARGE_COL])
        if Q.notna().sum() < window + 10:
            _plot_placeholder(ax, "Anomaly Detection\nInsufficient days with flow")
            return
        rolling = np.log(Q).rolling(window=window, center=True, min_periods=window // 2)
        rolling_mean = np.exp(rolling.mean())
        spread = np.exp(sigma * rolling.std())
        upper_bound = rolling_mean * spread
        lower_bound = rolling_mean / spread

        anomalies_high = Q > upper_bound
        anomalies_low = Q < lower_bound
        n_anomalies = (anomalies_high | anomalies_low).sum()
        pct_anomalies = 100 * n_anomalies / Q.notna().sum()

        # Plot
        ax.fill_between(Q.index, lower_bound, upper_bound, color='lightblue', alpha=0.3,
                        label=f'Usual range (±{sigma}σ of log flow)')
        ax.plot(Q.index, Q, color='steelblue', linewidth=0.9, label='Discharge')
        ax.plot(Q.index, rolling_mean, color='#e0b050', linewidth=1.3, label=f'{window}-day average')
        _mark_dry_days(ax, df[DISCHARGE_COL])

        # Highlight anomalies
        if n_anomalies > 0:
            ax.scatter(Q.index[anomalies_high], Q[anomalies_high], color='red', s=20,
                      zorder=5, label=f'High Anomalies ({anomalies_high.sum()})')
            ax.scatter(Q.index[anomalies_low], Q[anomalies_low], color='orange', s=20,
                      zorder=5, label=f'Low Anomalies ({anomalies_low.sum()})')

        # Formatting
        _log_flow_axis(ax)
        ax.set_xlabel('Date')
        ax.set_ylabel('Discharge (cfs) [Log Scale]')
        ax.set_title(f'Anomaly Detection ({window}-day window, {sigma}sigma)\n{n_anomalies} anomalies ({pct_anomalies:.1f}%)', fontweight='bold')
        ax.legend(loc='upper right', fontsize=7)
        ax.grid(True, alpha=0.3, which='both')

        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    except Exception as e:
        logger.error(f"Anomaly detection error: {e}")
        _plot_placeholder(ax, "Error plotting Anomaly Detection")


# ============================================================================
# PLOT 22: CUMULATIVE DEPARTURE
# ============================================================================

def plot_cumulative_departure(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Plot cumulative departure from mean discharge.

    Calculates the cumulative sum of (Q - mean(Q)) to show periods of
    above-normal and below-normal flow. Positive slopes indicate above-normal
    periods, negative slopes indicate below-normal periods.

    Args:
        ax: Matplotlib axis to plot on
        df_q: DataFrame with Discharge_cfs column and datetime index
        config: Optional configuration dict
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']

    if df_q is None or df_q.empty:
        _plot_placeholder(ax, "Cumulative Departure\nData N/A")
        return

    if DISCHARGE_COL not in df_q.columns:
        _plot_placeholder(ax, "Cumulative Departure\nMissing discharge column")
        return

    try:
        Q = df_q[DISCHARGE_COL].dropna()

        if len(Q) < 365:
            _plot_placeholder(ax, "Cumulative Departure\nNeed 1+ year of data")
            return

        # Calculate departure from mean
        Q_mean = Q.mean()
        departure = Q - Q_mean
        cum_departure = departure.cumsum()

        # Normalize by mean for interpretability (in units of "mean flow days")
        # Use epsilon to avoid division by zero
        epsilon = cfg.get("epsilon", 1e-10)
        cum_departure_norm = cum_departure / max(Q_mean, epsilon)

        # Find periods of positive and negative departure
        positive_mask = cum_departure_norm >= 0

        # Plot
        ax.fill_between(Q.index, 0, cum_departure_norm, where=positive_mask,
                       color='steelblue', alpha=0.5, label='Surplus so far')
        ax.fill_between(Q.index, 0, cum_departure_norm, where=~positive_mask,
                       color='darkorange', alpha=0.5, label='Deficit so far')
        ax.plot(Q.index, cum_departure_norm, color='black', linewidth=1)
        ax.axhline(0, color='black', linestyle='-', linewidth=1)

        # Formatting
        ax.set_xlabel('Date')
        ax.set_ylabel('Cumulative Departure (days of mean flow)')
        date_range = f"{Q.index.min().year}-{Q.index.max().year}"
        ax.set_title(f'Cumulative Departure from Mean Discharge\n{date_range}, mean {_number(Q_mean)} cfs. Rising = wetter than average', fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)

        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    except Exception as e:
        logger.error(f"Cumulative departure error: {e}")
        _plot_placeholder(ax, "Error plotting Cumulative Departure")


# ============================================================================
# PLOT 23: SPECTRAL ANALYSIS (FFT-based)
# ============================================================================

def plot_spectral_analysis(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Plot FFT-based spectral analysis of discharge time series.

    Performs Fast Fourier Transform on discharge data to identify
    dominant periodicities (seasonal, annual, etc.) with smoothed power spectrum.

    Args:
        ax: Matplotlib axis to plot on
        df_q: DataFrame with Discharge_cfs column and datetime index
        config: Optional configuration dict with 'spectral_smoothing' window (default 5)
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']
    smoothing_window = cfg.get('spectral_smoothing', 5)

    if df_q is None or df_q.empty:
        _plot_placeholder(ax, "Spectral Analysis\nData N/A")
        return

    if DISCHARGE_COL not in df_q.columns:
        _plot_placeholder(ax, "Spectral Analysis\nMissing discharge column")
        return

    try:
        Q = df_q[DISCHARGE_COL].dropna()

        if len(Q) < 365 * 2:
            _plot_placeholder(ax, "Spectral Analysis\nNeed 2+ years of data")
            return

        # Resample to ensure daily data and interpolate gaps
        Q_daily = Q.resample('D').mean()
        Q_daily = Q_daily.interpolate(method='linear', limit=7)
        Q_daily = Q_daily.dropna()

        if len(Q_daily) < 365:
            _plot_placeholder(ax, "Spectral Analysis\nInsufficient continuous data")
            return

        # Detrend and remove mean
        Q_values = Q_daily.values
        Q_detrended = Q_values - np.mean(Q_values)

        # Apply FFT
        n = len(Q_detrended)
        fft_result = np.fft.fft(Q_detrended)
        power = np.abs(fft_result) ** 2

        # Get frequencies (in cycles per day)
        freq = np.fft.fftfreq(n, d=1)  # d=1 day

        # Only positive frequencies
        positive_mask = freq > 0
        freq_pos = freq[positive_mask]
        power_pos = power[positive_mask]

        # Convert to period in days
        period = 1 / freq_pos

        # Smooth power spectrum
        if smoothing_window > 1:
            power_smooth = pd.Series(power_pos).rolling(window=smoothing_window, center=True).mean().values
        else:
            power_smooth = power_pos

        # Only show periods up to 5 years (1825 days) and above 2 days
        mask = (period >= 2) & (period <= 1825)
        period_plot = period[mask]
        power_plot = power_smooth[mask]

        # Find dominant periods
        # Look for peaks in specific ranges
        annual_mask = (period_plot >= 300) & (period_plot <= 400)
        semiannual_mask = (period_plot >= 150) & (period_plot <= 210)

        if np.any(annual_mask):
            annual_power = np.max(power_plot[annual_mask])
            annual_period = period_plot[annual_mask][np.argmax(power_plot[annual_mask])]
        else:
            annual_power, annual_period = None, None

        if np.any(semiannual_mask):
            semiannual_power = np.max(power_plot[semiannual_mask])
            semiannual_period = period_plot[semiannual_mask][np.argmax(power_plot[semiannual_mask])]
        else:
            semiannual_power, semiannual_period = None, None

        # Plot
        ax.loglog(period_plot, power_plot, color='steelblue', linewidth=1, alpha=0.8)

        # Mark key periods
        key_periods = [(365, 'Annual'), (182.5, 'Semi-annual'), (30, 'Monthly'), (7, 'Weekly')]
        for p, label in key_periods:
            ax.axvline(p, color='gray', linestyle='--', alpha=0.5)
            ax.text(p, 0.02, f' {label}', rotation=90, va='bottom', ha='right',
                    transform=ax.get_xaxis_transform(), fontsize=8, color='gray')

        # Highlight detected peaks
        if annual_period is not None:
            ax.scatter([annual_period], [annual_power], color='red', s=100, zorder=5,
                      marker='*', label=f'Annual ({annual_period:.0f} days)')
        if semiannual_period is not None:
            ax.scatter([semiannual_period], [semiannual_power], color='orange', s=80, zorder=5,
                      marker='*', label=f'Semi-annual ({semiannual_period:.0f} days)')

        # Formatting
        ax.set_xlabel('Period (days)')
        ax.set_ylabel('Power Spectral Density')
        ax.set_title(f'Spectral Analysis (FFT)\n{len(Q_daily)} days of data', fontweight='bold')
        ax.legend(loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3, which='both')
        ax.set_xlim(2, 1825)

    except Exception as e:
        logger.error(f"Spectral analysis error: {e}")
        _plot_placeholder(ax, "Error plotting Spectral Analysis")


# ============================================================================
# PLOT 24: TRANSMISSION LOSS (Two-gage comparison)
# ============================================================================

def plot_reach_comparison(ax, df_upstream: pd.DataFrame = None, df_downstream: pd.DataFrame = None,
                          config: Dict[str, Any] = None, **kwargs):
    """
    Plot reach comparison between upstream and downstream gages.

    Shows upstream Q, downstream Q, with blue shading when gaining
    and red shading when losing. Includes trend line on the gain.

    Args:
        ax: Matplotlib axis
        df_upstream: Discharge DataFrame for upstream gage (DatetimeIndex, Discharge_cfs)
        df_downstream: Discharge DataFrame for downstream gage (DatetimeIndex, Discharge_cfs)
        config: Optional configuration dict
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']

    if df_upstream is None or df_upstream.empty or df_downstream is None or df_downstream.empty:
        _plot_placeholder(ax, "Reach Comparison\nNeed upstream & downstream data")
        return

    if DISCHARGE_COL not in df_upstream.columns or DISCHARGE_COL not in df_downstream.columns:
        _plot_placeholder(ax, "Reach Comparison\nMissing discharge column")
        return

    try:
        # Align on common dates (daily)
        q_up = df_upstream[DISCHARGE_COL].resample('D').mean().dropna()
        q_dn = df_downstream[DISCHARGE_COL].resample('D').mean().dropna()
        common_idx = q_up.index.intersection(q_dn.index)

        if len(common_idx) < 30:
            _plot_placeholder(ax, "Reach Comparison\nInsufficient overlapping data")
            return

        q_up = q_up.loc[common_idx]
        q_dn = q_dn.loc[common_idx]
        gain = q_dn - q_up  # Positive = gaining reach (downstream > upstream)

        # Plot upstream and downstream
        up_name = cfg.get('upstream_name', 'Upstream')
        dn_name = cfg.get('downstream_name', 'Downstream')

        ax.plot(common_idx, q_up, color='steelblue', linewidth=1, alpha=0.8, label=f'{up_name} (upstream)')
        ax.plot(common_idx, q_dn, color='darkorange', linewidth=1, alpha=0.8, label=f'{dn_name} (downstream)')

        # Shade: blue when gaining, red when losing
        ax.fill_between(common_idx, q_up, q_dn,
                        where=q_dn >= q_up,
                        color='steelblue', alpha=0.15, label='Gaining reach')
        ax.fill_between(common_idx, q_up, q_dn,
                        where=q_dn < q_up,
                        color='#d62728', alpha=0.15, label='Losing reach')

        # Judged on yearly means: thousands of daily values are not independent,
        # and a part year would only reflect its season.
        yearly = gain.groupby(gain.index.year)
        whole = yearly.mean()[yearly.count() >= 350]
        gain_note = f'mean gain {gain.mean():+,.0f} cfs'
        if len(whole) >= 10:
            fit = stats.linregress(whole.index, whole)
            gain_note += (', no clear trend' if fit.pvalue >= 0.05
                          else f', {fit.slope:+,.1f} cfs per year')

        # Formatting
        date_range = f"{common_idx.min().strftime('%Y')}-{common_idx.max().strftime('%Y')}"
        ax.set_xlabel('Date')
        ax.set_ylabel('Discharge (cfs)')
        ax.set_title(f'Reach Comparison: {up_name} \u2192 {dn_name}\n{date_range}: {gain_note}', fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    except Exception as e:
        logger.error(f"Reach comparison error: {e}")
        _plot_placeholder(ax, "Error plotting Reach Comparison")


# ============================================================================
# PLOT 25: SUMMER LOW FLOW TREND
# ============================================================================

def plot_summer_low_flow_trend(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Annual summer (Jun-Sep) 7-day minimum flow with trend line.

    More relevant for drought/dry-reach analysis than the annual 7-day min,
    which can be influenced by winter low flows.

    Args:
        ax: Matplotlib axis
        df_q: Discharge DataFrame
        config: Optional configuration dict
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']

    if df_q is None or df_q.empty:
        _plot_placeholder(ax, "Summer Low Flow Trend\nData N/A")
        return

    if DISCHARGE_COL not in df_q.columns:
        _plot_placeholder(ax, "Summer Low Flow Trend\nMissing column")
        return

    try:
        df = df_q[[DISCHARGE_COL]].dropna().copy()

        # Filter to summer months (June-September)
        df_summer = df[df.index.month.isin([6, 7, 8, 9])]
        if len(df_summer) < 90:
            _plot_placeholder(ax, "Summer Low Flow\nNeed 1+ summer of data")
            return

        # Lowest 7-day average flow of each summer
        annual_summer_lows = annual_n_day_low_flow(df_summer[DISCHARGE_COL], days=7)

        if len(annual_summer_lows) < 3:
            _plot_placeholder(ax, "Summer Low Flow\nNeed 3+ years")
            return

        x_years = annual_summer_lows.index.values
        y_vals = annual_summer_lows.values

        y_mean = y_vals.mean()

        # Color bars by value (red for very low)
        colors = ['#d62728' if v < y_mean * 0.5 else '#ff7f0e' if v < y_mean else '#2ca02c'
                  for v in y_vals]

        # Dynamic color legend — only show colors that appear
        from matplotlib.patches import Patch
        ax.bar(x_years, y_vals, color=colors, alpha=0.7, width=0.7)
        trend = _plot_year_trend(ax, x_years, y_vals, 'cfs')

        legend_handles = ax.get_legend_handles_labels()[0]
        if '#2ca02c' in colors:
            legend_handles.append(Patch(facecolor='#2ca02c', alpha=0.7, label='Above avg'))
        if '#ff7f0e' in colors:
            legend_handles.append(Patch(facecolor='#ff7f0e', alpha=0.7, label='Below avg'))
        if '#d62728' in colors:
            legend_handles.append(Patch(facecolor='#d62728', alpha=0.7, label='< 50% of avg'))

        # Label the lowest year above its bar
        min_idx = np.argmin(y_vals)
        if y_vals[min_idx] > 0:
            ax.annotate(f'{_number(y_vals[min_idx])} cfs',
                        xy=(x_years[min_idx], y_vals[min_idx]),
                        xytext=(0, 4), textcoords='offset points',
                        ha='center', fontsize=8, fontweight='bold')

        ax.set_xlabel('Year')
        ax.set_ylabel('Summer 7-Day Low Flow (cfs)')
        ax.set_title(f'Summer (Jun-Sep) 7-Day Minimum Flow\n{x_years.min()}-{x_years.max()}: {trend}',
                     fontweight='bold')
        ax.legend(handles=legend_handles, loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

    except Exception as e:
        logger.error(f"Summer low flow trend error: {e}")
        _plot_placeholder(ax, "Error plotting Summer Low Flow Trend")


# ============================================================================
# PLOT 26: AQUIFER CONTRIBUTION INDEX
# ============================================================================

def plot_reach_index(ax, df_upstream: pd.DataFrame = None, df_downstream: pd.DataFrame = None,
                     config: Dict[str, Any] = None, **kwargs):
    """
    Plot gaining/losing reach index over time.

    Index = (Q_downstream - Q_upstream) / Q_upstream * 100
    Negative = losing reach (transmission loss).
    Trend shows if loss is accelerating.

    Args:
        ax: Matplotlib axis
        df_upstream: Discharge DataFrame for upstream gage
        df_downstream: Discharge DataFrame for downstream gage
        config: Optional configuration dict
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']

    if df_upstream is None or df_upstream.empty or df_downstream is None or df_downstream.empty:
        _plot_placeholder(ax, "Reach Index\nNeed upstream & downstream data")
        return

    if DISCHARGE_COL not in df_upstream.columns or DISCHARGE_COL not in df_downstream.columns:
        _plot_placeholder(ax, "Reach Index\nMissing discharge column")
        return

    try:
        # Align on common dates (monthly means for cleaner signal)
        q_up = df_upstream[DISCHARGE_COL].resample('ME').mean().dropna()
        q_dn = df_downstream[DISCHARGE_COL].resample('ME').mean().dropna()
        common_idx = q_up.index.intersection(q_dn.index)

        if len(common_idx) < 12:
            _plot_placeholder(ax, "Reach Index\nNeed 1+ year of overlapping data")
            return

        q_up = q_up.loc[common_idx]
        q_dn = q_dn.loc[common_idx]

        # Reach index: % change from upstream to downstream
        # Filter out months with very low upstream flow (avoid division instability)
        epsilon = cfg.get('epsilon', 1e-10)
        reach_idx = ((q_dn - q_up) / q_up.clip(lower=epsilon)) * 100

        # Color by gaining/losing
        gaining = reach_idx >= 0
        losing = reach_idx < 0

        ax.bar(common_idx[gaining], reach_idx[gaining], width=25,
               color='steelblue', alpha=0.7, label='Gaining reach')
        ax.bar(common_idx[losing], reach_idx[losing], width=25,
               color='#d62728', alpha=0.7, label='Losing reach')

        ax.axhline(0, color='black', linewidth=1)

        # Summary stats
        n_losing = losing.sum()
        n_total = len(reach_idx)
        median_idx = reach_idx.median()
        ax.text(0.02, 0.95,
                f'Median: {median_idx:+.1f}%\nLosing: {n_losing}/{n_total} months',
                transform=ax.transAxes, fontsize=9, va='top',
                bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

        date_range = f"{common_idx.min().strftime('%Y')}-{common_idx.max().strftime('%Y')}"
        ax.set_xlabel('Date')
        ax.set_ylabel('Reach Index (%)')
        ax.set_title(f'Gain or Loss Along the Reach, % of Upstream Flow\n{date_range}', fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    except Exception as e:
        logger.error(f"Reach index error: {e}")
        _plot_placeholder(ax, "Error plotting Reach Index")


# ============================================================================
# PLOT 27: PAIRED ANNUAL LOWS (Avista Window)
# ============================================================================

def _find_avista_windows(q_up, threshold=550):
    """
    Identify Avista low-flow windows: contiguous periods where upstream
    daily discharge stays below threshold (cfs). Returns list of
    (year, start_date, end_date) tuples for windows >= 7 days in summer.
    """
    below = q_up < threshold
    windows = []
    in_window = False
    start = None

    for date, val in below.items():
        if val and date.month in [7, 8, 9, 10]:  # Summer/early fall
            if not in_window:
                in_window = True
                start = date
        else:
            if in_window:
                duration = (date - start).days
                if duration >= 7:
                    windows.append((start.year, start, date - pd.Timedelta(days=1)))
                in_window = False
                start = None

    # Close any trailing window
    if in_window and start is not None:
        last_date = q_up.index[-1]
        duration = (last_date - start).days
        if duration >= 7:
            windows.append((start.year, start, last_date))

    return windows


def plot_paired_annual_lows(ax, df_upstream: pd.DataFrame = None, df_downstream: pd.DataFrame = None,
                            config: Dict[str, Any] = None, **kwargs):
    """
    Paired bar chart of 7-day minimum flow during Avista low-flow windows.

    During each year's Avista window (Post Falls < 550 cfs):
    - Blue bars: Post Falls 7-day min (flat, ~500 cfs)
    - Orange bars: Greene St 7-day min (declining year over year)
    - Trend line on Greene St
    - Annotation: gap = aquifer contribution

    Args:
        ax: Matplotlib axis
        df_upstream: Post Falls discharge (DatetimeIndex, Discharge_cfs)
        df_downstream: Greene St discharge (DatetimeIndex, Discharge_cfs)
        config: Optional configuration dict
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']
    up_name = cfg.get('upstream_name', 'Upstream')
    dn_name = cfg.get('downstream_name', 'Downstream')

    if df_upstream is None or df_upstream.empty or df_downstream is None or df_downstream.empty:
        _plot_placeholder(ax, "Paired Annual Lows\nNeed upstream & downstream data")
        return

    if DISCHARGE_COL not in df_upstream.columns or DISCHARGE_COL not in df_downstream.columns:
        _plot_placeholder(ax, "Paired Annual Lows\nMissing discharge column")
        return

    try:
        q_up = df_upstream[DISCHARGE_COL].resample('D').mean().dropna()
        q_dn = df_downstream[DISCHARGE_COL].resample('D').mean().dropna()

        # Find low-flow windows
        windows = _find_avista_windows(q_up)
        if len(windows) < 2:
            _plot_placeholder(ax, "Paired Annual Lows\nNeed 2+ low-flow windows")
            return

        # Compute 7-day min for each gage during each window
        years = []
        pf_mins = []
        gs_mins = []

        for year, w_start, w_end in windows:
            up_window = q_up.loc[w_start:w_end]
            dn_window = q_dn.loc[w_start:w_end]

            if len(up_window) < 7 or len(dn_window) < 7:
                continue

            pf_7d = n_day_mean_flow(up_window, 7).min()
            gs_7d = n_day_mean_flow(dn_window, 7).min()

            if pd.notna(pf_7d) and pd.notna(gs_7d):
                years.append(year)
                pf_mins.append(pf_7d)
                gs_mins.append(gs_7d)

        if len(years) < 2:
            _plot_placeholder(ax, "Paired Annual Lows\nInsufficient window data")
            return

        # A year can hold several windows; keep its lowest flows
        yearly = pd.DataFrame({'up': pf_mins, 'dn': gs_mins}).groupby(years).min()
        if len(yearly) < 2:
            _plot_placeholder(ax, "Paired Annual Lows\nNeed low-flow windows in 2+ years")
            return
        years, pf_mins, gs_mins = yearly.index.to_numpy(), yearly['up'].to_numpy(), yearly['dn'].to_numpy()

        # Grouped bars
        bar_width = 0.35
        x = np.arange(len(years))

        bars_pf = ax.bar(x - bar_width/2, pf_mins, bar_width, color='steelblue',
                         alpha=0.8, label=f'{up_name} 7d min', edgecolor='white')
        bars_gs = ax.bar(x + bar_width/2, gs_mins, bar_width, color='darkorange',
                         alpha=0.8, label=f'{dn_name} 7d min', edgecolor='white')

        # The trend is over calendar years, not over window number
        gap_trend = stats.linregress(years, gs_mins - pf_mins)
        gap_note = ('no clear trend' if gap_trend.pvalue >= 0.05
                    else f'{gap_trend.slope:+.1f} cfs per year')

        # Annotate aquifer contribution (gap between bars)
        for i in range(len(years)):
            gap = gs_mins[i] - pf_mins[i]
            mid_y = pf_mins[i] + gap / 2
            ax.annotate(f'{gap:+.0f}', xy=(x[i] + bar_width / 2, mid_y),
                        ha='center', va='center', fontsize=7, color='white',
                        fontweight='bold')

        # Value labels on bars
        for i, (pf, gs) in enumerate(zip(pf_mins, gs_mins)):
            ax.text(x[i] - bar_width/2, pf + 10, f'{pf:.0f}', ha='center', va='bottom',
                    fontsize=7, color='steelblue', fontweight='bold')
            ax.text(x[i] + bar_width/2, gs + 10, f'{gs:.0f}', ha='center', va='bottom',
                    fontsize=7, color='darkorange', fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(years)
        ax.set_xlabel('Year')
        ax.set_ylabel('7-Day Minimum Flow (cfs)')
        ax.set_title(f'Lowest 7-Day Flow in Low-Flow Windows\nGain from {up_name} to {dn_name}: {gap_note}',
                     fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(bottom=0)
        ax.set_ylim(top=gs_mins.max() * 1.2)

    except Exception as e:
        logger.error(f"Paired annual lows error: {e}")
        _plot_placeholder(ax, "Error plotting Paired Annual Lows")


# ============================================================================
# PLOT 28: AVISTA WINDOW COMPARISON
# ============================================================================

def plot_avista_window_comparison(ax, df_upstream: pd.DataFrame = None, df_downstream: pd.DataFrame = None,
                                  config: Dict[str, Any] = None, **kwargs):
    """
    Overlaid hydrographs of Greene St during Avista low-flow windows.

    X-axis: days since start of window (normalized).
    One line per year, colored from blue (oldest) to red (newest).
    Shows the annual low getting lower each year.

    Args:
        ax: Matplotlib axis
        df_upstream: Post Falls discharge (for window detection)
        df_downstream: Greene St discharge (plotted)
        config: Optional configuration dict
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']
    up_name = cfg.get('upstream_name', 'Upstream')
    dn_name = cfg.get('downstream_name', 'Downstream')

    if df_upstream is None or df_upstream.empty or df_downstream is None or df_downstream.empty:
        _plot_placeholder(ax, "Low-Flow Window Comparison\nNeed upstream & downstream data")
        return

    if DISCHARGE_COL not in df_upstream.columns or DISCHARGE_COL not in df_downstream.columns:
        _plot_placeholder(ax, "Low-Flow Window Comparison\nMissing discharge column")
        return

    try:
        q_up = df_upstream[DISCHARGE_COL].resample('D').mean().dropna()
        q_dn = df_downstream[DISCHARGE_COL].resample('D').mean().dropna()

        windows = _find_avista_windows(q_up)
        if len(windows) < 2:
            _plot_placeholder(ax, "Low-Flow Window Comparison\nNeed 2+ low-flow windows")
            return

        # Fixed comparison length: first 14 days of each window
        COMPARE_DAYS = 14

        # Color map: blue (oldest) → red (newest)
        n_windows = len(windows)
        cmap = plt.cm.viridis
        colors = [cmap(i / max(n_windows - 1, 1)) for i in range(n_windows)]

        for i, (year, w_start, w_end) in enumerate(windows):
            # Take exactly COMPARE_DAYS from start of window
            window_end = w_start + pd.Timedelta(days=COMPARE_DAYS - 1)
            dn_window = q_dn.loc[w_start:window_end]
            if len(dn_window) < 7:
                continue

            days = (dn_window.index - w_start).days
            min_q = dn_window.min()

            ax.plot(days, dn_window.values, color=colors[i], linewidth=2.2,
                    alpha=0.85, label=f'{year} (min={min_q:.0f})')

            # Mark the minimum point
            min_day = days[dn_window.values.argmin()]
            ax.plot(min_day, min_q, 'o', color=colors[i], markersize=5, zorder=5)

        ax.set_xlabel('Days Since Start of Low-Flow Window')
        ax.set_ylabel(f'{dn_name} Discharge (cfs)')
        ax.set_title(f'{dn_name} During First {COMPARE_DAYS} Days of Low-Flow Window\nEach year compared on equal footing',
                     fontweight='bold')
        ax.legend(loc='upper right', fontsize=7, ncol=1 + n_windows // 10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-0.5, COMPARE_DAYS - 0.5 + 5 * (1 + n_windows // 10))

        # Reference line at 1000 cfs
        ax.axhline(1000, color='gray', linestyle=':', linewidth=1, alpha=0.7)
        ax.text(COMPARE_DAYS - 1, 1005, '1,000 cfs', ha='right', fontsize=7, color='gray')

    except Exception as e:
        logger.error(f"Avista window comparison error: {e}")
        _plot_placeholder(ax, "Error plotting Low-Flow Window Comparison")


# ============================================================================
# PLOT 29: THRESHOLD EXCEEDANCE
# ============================================================================

def plot_threshold_exceedance(ax, df_q: pd.DataFrame = None, config: Dict[str, Any] = None, **kwargs):
    """
    Days below critical flow thresholds by year.

    Stacked bars showing summer days below configured thresholds, or
    site-specific low-flow quantiles when thresholds are not configured.
    Demonstrates worsening low-flow conditions over time without assuming
    a Greene St-specific threshold set.

    Args:
        ax: Matplotlib axis
        df_q: Discharge DataFrame (single gage)
        config: Optional configuration dict
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']
    threshold_colors = cfg.get('threshold_colors', ['#ffc107', '#ff9800', '#d62728'])

    if df_q is None or df_q.empty:
        _plot_placeholder(ax, "Threshold Exceedance\nData N/A")
        return

    if DISCHARGE_COL not in df_q.columns:
        _plot_placeholder(ax, "Threshold Exceedance\nMissing discharge column")
        return

    try:
        df = df_q[[DISCHARGE_COL]].dropna().copy()
        df['year'] = df.index.year

        # Only count summer months (Jun-Sep) for relevance
        df_summer = df[df.index.month.isin([6, 7, 8, 9])]
        if df_summer.empty:
            _plot_placeholder(ax, "Threshold Exceedance\nNo summer data")
            return

        years = sorted(df_summer['year'].unique())
        if len(years) < 2:
            _plot_placeholder(ax, "Threshold Exceedance\nNeed 2+ years")
            return

        if cfg.get('flow_thresholds'):
            thresholds = sorted([float(t) for t in cfg['flow_thresholds']], reverse=True)
            threshold_source = "configured"
        else:
            quantiles = df_summer[DISCHARGE_COL].quantile([0.25, 0.10, 0.05]).dropna()
            thresholds = sorted(quantiles.unique(), reverse=True)
            threshold_source = "summer flow quantiles"

        if len(thresholds) < 2:
            _plot_placeholder(ax, "Threshold Exceedance\nNeed variable summer flows")
            return

        if len(threshold_colors) < len(thresholds):
            threshold_colors = list(plt.cm.YlOrRd(np.linspace(0.35, 0.9, len(thresholds))))

        # Count days below each threshold per year
        data = {t: [] for t in thresholds}
        for year in years:
            yr_data = df_summer[df_summer['year'] == year][DISCHARGE_COL]
            for t in thresholds:
                data[t].append((yr_data < t).sum())

        x = np.arange(len(years))
        bar_width = 0.6
        lower_counts = np.zeros(len(years))
        bottom = np.zeros(len(years))

        for idx, threshold in enumerate(reversed(thresholds)):
            counts = np.array(data[threshold])
            band = counts - lower_counts
            color = threshold_colors[len(thresholds) - idx - 1]
            if idx == 0:
                label = f"< {threshold:,.0f} cfs"
            else:
                lower = list(reversed(thresholds))[idx - 1]
                label = f"{lower:,.0f}-{threshold:,.0f} cfs"
            ax.bar(x, band, bar_width, bottom=bottom, color=color, label=label)
            bottom += band
            lower_counts = counts

        # Total label on top
        totals = np.array(data[thresholds[0]])
        for i, total in enumerate(totals):
            if total > 0:
                ax.text(x[i], total + 1, str(total), ha='center', va='bottom',
                        fontsize=7, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(years, rotation=45, ha='right')
        ax.set_xlabel('Year')
        ax.set_ylabel('Summer Days Below Threshold (Jun-Sep)')
        ax.set_title(f'Days Below Low-Flow Thresholds\nSummer months only, {threshold_source}',
                     fontweight='bold')
        ax.legend(loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(bottom=0)

    except Exception as e:
        logger.error(f"Threshold exceedance error: {e}")
        _plot_placeholder(ax, "Error plotting Threshold Exceedance")


# ============================================================================
# PLOT 30: PRECIPITATION-DISCHARGE RESPONSE COMPARISON
# ============================================================================

def plot_precip_response_comparison(ax, df_upstream: pd.DataFrame = None,
                                    df_downstream: pd.DataFrame = None,
                                    df_climate: pd.DataFrame = None,
                                    config: Dict[str, Any] = None, **kwargs):
    """
    Summer pulse propagation ratio by year.

    For each summer (Jun-Sep) precip event (>=2mm/day), compute the ratio of
    downstream discharge response to upstream discharge response.
    Declining ratio = aquifer contributing less to baseflow recovery.

    Args:
        ax: Matplotlib axis
        df_upstream: Post Falls discharge
        df_downstream: Greene St discharge
        df_climate: Climate DataFrame with Precip_mm column (basin average)
        config: Optional configuration dict
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']
    PRECIP_COL = cfg.get('precip_col', 'Precip_mm')

    if df_upstream is None or df_downstream is None:
        _plot_placeholder(ax, "Precip Response\nNeed upstream & downstream data")
        return

    if df_climate is None or df_climate.empty or PRECIP_COL not in df_climate.columns:
        _plot_placeholder(ax, "Precip Response\nNeed climate data (Precip_mm)")
        return

    try:
        q_up = df_upstream[DISCHARGE_COL].resample('D').mean().dropna()
        q_dn = df_downstream[DISCHARGE_COL].resample('D').mean().dropna()
        precip = df_climate[PRECIP_COL].resample('D').sum().dropna()

        # Normalize timezones — climate can be tz-naive, USGS is tz-aware UTC
        if precip.index.tz is None and q_up.index.tz is not None:
            precip.index = precip.index.tz_localize(q_up.index.tz)
        elif precip.index.tz is not None and q_up.index.tz is None:
            precip.index = precip.index.tz_localize(None)

        # Common index across all three datasets
        common_idx = q_up.index.intersection(q_dn.index).intersection(precip.index)
        q_up = q_up.loc[common_idx]
        q_dn = q_dn.loc[common_idx]
        precip = precip.loc[common_idx]

        # Filter to extended summer (May-Sep) for more precip events
        summer_mask = precip.index.month.isin([5, 6, 7, 8, 9])
        precip_summer = precip[summer_mask]
        q_up_summer = q_up[summer_mask]
        q_dn_summer = q_dn[summer_mask]

        avail_years = sorted(precip_summer.index.year.unique())
        if len(avail_years) < 2:
            _plot_placeholder(ax, "Precip Response\nNeed 2+ summers of data")
            return

        years = []
        ratios = []
        n_events_list = []

        for year in avail_years:
            yr_mask = precip_summer.index.year == year
            p_yr = precip_summer[yr_mask]
            up_yr = q_up_summer[yr_mask]
            dn_yr = q_dn_summer[yr_mask]

            if len(p_yr) < 30:
                continue

            # Find precip events (>= 2mm/day)
            event_days = p_yr[p_yr >= 2.0].index
            if len(event_days) < 2:
                continue

            # For each event, measure 1-3 day discharge response at both gages
            event_ratios = []
            for event_date in event_days:
                response_start = event_date + pd.Timedelta(days=1)
                response_end = event_date + pd.Timedelta(days=3)

                # Get pre-event discharge
                pre_dates = up_yr.loc[:event_date]
                if len(pre_dates) == 0:
                    continue
                up_before = pre_dates.iloc[-1]

                pre_dates_dn = dn_yr.loc[:event_date]
                if len(pre_dates_dn) == 0:
                    continue
                dn_before = pre_dates_dn.iloc[-1]

                # Get post-event peak (look in full dataset, not just summer filter)
                up_after = q_up.loc[response_start:response_end]
                dn_after = q_dn.loc[response_start:response_end]

                if len(up_after) == 0 or len(dn_after) == 0:
                    continue

                up_rise = up_after.max() - up_before
                dn_rise = dn_after.max() - dn_before

                # Only count meaningful upstream pulses (> 20 cfs rise)
                if abs(up_rise) > 20:
                    event_ratios.append(dn_rise / up_rise)

            if len(event_ratios) >= 1:
                years.append(year)
                ratios.append(np.median(event_ratios))
                n_events_list.append(len(event_ratios))

        if len(years) < 2:
            _plot_placeholder(ax, "Precip Response\nInsufficient summer precip events")
            return

        years = np.array(years)
        ratios = np.array(ratios)

        # Bar chart
        colors = ['#2ca02c' if r > 0.7 else '#ff7f0e' if r > 0.5 else '#d62728' for r in ratios]
        ax.bar(years, ratios, color=colors, alpha=0.8, width=0.6, edgecolor='white')

        # Trend line
        trend = _plot_year_trend(ax, years, ratios, '')

        # Value labels
        for yr, r, n in zip(years, ratios, n_events_list):
            ax.text(yr, max(r, 0) + 0.02, f'{r:.2f}\n({n})', ha='center', va='bottom',
                    fontsize=7, fontweight='bold')

        # Reference line at 1.0
        ax.axhline(1.0, color='gray', linestyle=':', linewidth=1, alpha=0.5)

        ax.set_xlabel('Year')
        ax.set_ylabel('Downstream rise ÷ upstream rise')
        ax.set_title(f'Summer (May-Sep) Rise After Rain, Downstream ÷ Upstream\n{years.min()}-{years.max()}: {trend}',
                     fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(min(ratios.min(), 0) * 1.1, max(ratios.max(), 1) * 1.3)
        ax.set_xlabel('Year. In brackets: number of days with 2 mm of rain or more')

    except Exception as e:
        logger.error(f"Precip response comparison error: {e}")
        _plot_placeholder(ax, "Error plotting Precip Response")


# ============================================================================
# PLOT 31: SUMMER CLIMATE CONTEXT
# ============================================================================

def plot_summer_climate_context(ax, df_climate: pd.DataFrame = None,
                                config: Dict[str, Any] = None, **kwargs):
    """
    Summer precipitation totals and mean temperature by year.

    Dual-axis: bars for precip (mm), line for temp (°C).
    Contextualizes flow declines with climate drivers.

    Args:
        ax: Matplotlib axis
        df_climate: Climate DataFrame with Precip_mm and Temp_C columns
        config: Optional configuration dict
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    PRECIP_COL = cfg.get('precip_col', 'Precip_mm')
    TEMP_COL = cfg.get('temp_col', 'Temp_C')

    if df_climate is None or df_climate.empty:
        _plot_placeholder(ax, "Summer Climate Context\nNeed climate data")
        return

    if PRECIP_COL not in df_climate.columns or TEMP_COL not in df_climate.columns:
        _plot_placeholder(ax, "Summer Climate Context\nNeed Precip_mm and Temp_C")
        return

    try:
        df = df_climate[[PRECIP_COL, TEMP_COL]].copy()
        df.index = pd.to_datetime(df.index)

        # Filter to summer (Jun-Sep)
        df_summer = df[df.index.month.isin([6, 7, 8, 9])]
        if len(df_summer) < 60:
            _plot_placeholder(ax, "Summer Climate\nInsufficient data")
            return

        # Annual summer totals/means
        summer_precip = df_summer[PRECIP_COL].resample('YE').sum()
        summer_temp = df_summer[TEMP_COL].resample('YE').mean()

        # Align
        years = summer_precip.index.year.values
        precip_vals = summer_precip.values
        temp_vals = summer_temp.values

        if len(years) < 2:
            _plot_placeholder(ax, "Summer Climate\nNeed 2+ years")
            return

        # Convert to inches and Fahrenheit
        precip_in = precip_vals / 25.4  # mm → inches
        temp_f = temp_vals * 9 / 5 + 32  # °C → °F

        # Precip bars
        precip_mean_in = precip_in.mean()
        bar_colors = ['#d62728' if p < precip_mean_in * 0.5 else '#ff7f0e' if p < precip_mean_in else '#2196F3'
                      for p in precip_in]
        ax.bar(years, precip_in, color=bar_colors, alpha=0.7, width=0.6)

        # Value labels on bars
        for yr, p in zip(years, precip_in):
            ax.text(yr, p + 0.03, f'{p:.1f}"', ha='center', va='bottom', fontsize=7, fontweight='bold')

        ax.set_xlabel('Year')
        ax.set_ylabel('Summer Precipitation Total (in)', color='#2196F3')
        ax.tick_params(axis='y', labelcolor='#2196F3')
        ax.set_ylim(bottom=0)

        # Precip mean reference
        ax.axhline(precip_mean_in, color='#2196F3', linestyle=':', linewidth=1, alpha=0.5)

        # Temp line on secondary axis
        ax2 = ax.twinx()
        ax2.plot(years, temp_f, 'o-', color='#d62728', linewidth=2, markersize=6,
                 label='Mean Summer Temp')

        ax2.set_ylabel('Mean Summer Temperature (°F)', color='#d62728')
        ax2.tick_params(axis='y', labelcolor='#d62728')

        # Temp mean reference
        temp_mean_f = temp_f.mean()
        ax2.axhline(temp_mean_f, color='#d62728', linestyle=':', linewidth=1, alpha=0.3)

        ax.set_title('Summer Climate Context (Jun-Sep)\nPrecipitation & Temperature by Year',
                     fontweight='bold')
        ax.grid(True, alpha=0.2, axis='y')

        # Dynamic legend for precip colors
        from matplotlib.patches import Patch
        legend_handles = []
        if '#2196F3' in bar_colors:
            legend_handles.append(Patch(facecolor='#2196F3', alpha=0.7, label='Precip ≥ avg'))
        if '#ff7f0e' in bar_colors:
            legend_handles.append(Patch(facecolor='#ff7f0e', alpha=0.7, label='Precip below avg'))
        if '#d62728' in bar_colors:
            legend_handles.append(Patch(facecolor='#d62728', alpha=0.7, label='Precip < 50% avg'))
        legend_handles.append(plt.Line2D([], [], color='#d62728', marker='o', linewidth=2,
                                         markersize=6, label='Mean temp'))
        ax.legend(handles=legend_handles, loc='upper left', fontsize=7)

    except Exception as e:
        logger.error(f"Summer climate context error: {e}")
        _plot_placeholder(ax, "Error plotting Summer Climate Context")


# ============================================================================
# PLOT 32: SEASONAL GAIN/LOSS COMPARISON
# ============================================================================

def plot_seasonal_gain_loss(ax, df_upstream: pd.DataFrame = None,
                            df_downstream: pd.DataFrame = None,
                            config: Dict[str, Any] = None, **kwargs):
    """
    Average reach gain/loss by season, comparing early vs recent years.

    Grouped bars: early period vs recent period for each season.
    Shows summer losses worsening while other seasons stay stable.

    Args:
        ax: Matplotlib axis
        df_upstream: Post Falls discharge
        df_downstream: Greene St discharge
        config: Optional configuration dict
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']

    if df_upstream is None or df_upstream.empty or df_downstream is None or df_downstream.empty:
        _plot_placeholder(ax, "Seasonal Gain/Loss\nNeed upstream & downstream data")
        return

    if DISCHARGE_COL not in df_upstream.columns or DISCHARGE_COL not in df_downstream.columns:
        _plot_placeholder(ax, "Seasonal Gain/Loss\nMissing discharge column")
        return

    try:
        q_up = df_upstream[DISCHARGE_COL].resample('D').mean().dropna()
        q_dn = df_downstream[DISCHARGE_COL].resample('D').mean().dropna()
        common_idx = q_up.index.intersection(q_dn.index)

        if len(common_idx) < 365 * 2:
            _plot_placeholder(ax, "Seasonal Gain/Loss\nNeed 2+ years of overlap")
            return

        q_up = q_up.loc[common_idx]
        q_dn = q_dn.loc[common_idx]
        gain = q_dn - q_up  # Positive = gaining

        # Assign seasons
        month = gain.index.month
        seasons = pd.Series('', index=gain.index)
        seasons[month.isin([12, 1, 2])] = 'Winter'
        seasons[month.isin([3, 4, 5])] = 'Spring'
        seasons[month.isin([6, 7, 8, 9])] = 'Summer'
        seasons[month.isin([10, 11])] = 'Fall'

        # Split into early and recent halves
        all_years = sorted(gain.index.year.unique())
        mid_year = all_years[len(all_years) // 2]
        early_label = f'{all_years[0]}-{mid_year - 1}'
        recent_label = f'{mid_year}-{all_years[-1]}'

        early_mask = gain.index.year < mid_year
        recent_mask = gain.index.year >= mid_year

        season_order = ['Winter', 'Spring', 'Summer', 'Fall']
        early_means = []
        recent_means = []

        for s in season_order:
            s_mask = seasons == s
            early_vals = gain[early_mask & s_mask]
            recent_vals = gain[recent_mask & s_mask]
            early_means.append(early_vals.mean() if len(early_vals) > 0 else 0)
            recent_means.append(recent_vals.mean() if len(recent_vals) > 0 else 0)

        early_means = np.array(early_means)
        recent_means = np.array(recent_means)

        # Grouped bars
        x = np.arange(len(season_order))
        bar_width = 0.35

        bars_early = ax.bar(x - bar_width/2, early_means, bar_width,
                            color='steelblue', alpha=0.8, label=early_label, edgecolor='white')
        bars_recent = ax.bar(x + bar_width/2, recent_means, bar_width,
                             color='darkorange', alpha=0.8, label=recent_label, edgecolor='white')

        # Value labels
        for i in range(len(season_order)):
            ax.text(x[i] - bar_width/2, early_means[i] + (10 if early_means[i] >= 0 else -25),
                    f'{early_means[i]:+.0f}', ha='center', va='bottom', fontsize=8, fontweight='bold',
                    color='steelblue')
            ax.text(x[i] + bar_width/2, recent_means[i] + (10 if recent_means[i] >= 0 else -25),
                    f'{recent_means[i]:+.0f}', ha='center', va='bottom', fontsize=8, fontweight='bold',
                    color='darkorange')

        ax.axhline(0, color='black', linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(season_order, fontsize=10)
        ax.set_xlabel('Season')
        ax.set_ylabel('Mean Reach Gain (cfs)\n(Downstream − Upstream)')
        ax.set_title('Seasonal Reach Gain: Early vs Recent Years\nPositive = gaining, Negative = losing',
                     fontweight='bold')
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')

    except Exception as e:
        logger.error(f"Seasonal gain/loss error: {e}")
        _plot_placeholder(ax, "Error plotting Seasonal Gain/Loss")


# ============================================================================
# PLOT 33: SEASONAL GAIN/LOSS BY WATER-YEAR PERIOD (2-YEAR CHUNKS)
# ============================================================================

def plot_seasonal_gain_loss_annual(ax, df_upstream: pd.DataFrame = None,
                                   df_downstream: pd.DataFrame = None,
                                   config: Dict[str, Any] = None, **kwargs):
    """
    Seasonal reach gain/loss evolution using 2-water-year periods.

    Water years (Oct-Sep) respect the snowpack-driven hydrology.
    Each Avista regulation window falls cleanly within one water year.
    8 years of data → 4 periods of 2 water years each, stacked vertically
    as grouped bars by season, showing the progressive summer decline.

    Args:
        ax: Matplotlib axis
        df_upstream: Post Falls discharge
        df_downstream: Greene St discharge
        config: Optional configuration dict
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    DISCHARGE_COL = cfg['discharge_col']
    up_name = cfg.get('upstream_name', 'Upstream')
    dn_name = cfg.get('downstream_name', 'Downstream')

    if df_upstream is None or df_upstream.empty or df_downstream is None or df_downstream.empty:
        _plot_placeholder(ax, "Seasonal Gain/Loss by Period\nNeed upstream & downstream data")
        return

    if DISCHARGE_COL not in df_upstream.columns or DISCHARGE_COL not in df_downstream.columns:
        _plot_placeholder(ax, "Seasonal Gain/Loss by Period\nMissing discharge column")
        return

    try:
        q_up = df_upstream[DISCHARGE_COL].resample('D').mean().dropna()
        q_dn = df_downstream[DISCHARGE_COL].resample('D').mean().dropna()
        common_idx = q_up.index.intersection(q_dn.index)

        if len(common_idx) < 365 * 2:
            _plot_placeholder(ax, "Seasonal Gain/Loss by Period\nNeed 2+ years of overlap")
            return

        q_up = q_up.loc[common_idx]
        q_dn = q_dn.loc[common_idx]
        gain = q_dn - q_up  # Positive = gaining reach

        # Assign water year (Oct-Sep): Oct 2017 → WY 2018, Sep 2018 → WY 2018
        water_year = gain.index.year.where(gain.index.month >= 10, gain.index.year - 1) + 1
        # So WY = calendar year of the January in that water year

        # Assign seasons within water year
        month = gain.index.month
        seasons = pd.Series('', index=gain.index)
        seasons[month.isin([10, 11, 12])] = 'Fall'       # Oct-Dec (start of WY)
        seasons[month.isin([1, 2, 3])] = 'Winter'         # Jan-Mar
        seasons[month.isin([4, 5])] = 'Spring'            # Apr-May (snowmelt)
        seasons[month.isin([6, 7, 8, 9])] = 'Summer'      # Jun-Sep (low flow + Avista)

        # Get complete water years only (need Oct through Sep)
        wy_counts = water_year.value_counts()
        complete_wys = sorted(wy_counts[wy_counts >= 300].index)

        if len(complete_wys) < 4:
            _plot_placeholder(ax, "Seasonal Gain/Loss by Period\nNeed 4+ complete water years")
            return

        # Build 2-water-year chunks
        n_periods = len(complete_wys) // 2
        if n_periods < 2:
            _plot_placeholder(ax, "Seasonal Gain/Loss by Period\nNeed 4+ water years for periods")
            return

        periods = []
        for i in range(n_periods):
            wy1 = complete_wys[i * 2]
            wy2 = complete_wys[i * 2 + 1]
            label = f'WY {wy1}-{wy2}'
            mask = water_year.isin([wy1, wy2])
            periods.append((label, mask))

        # Season order: follow the water year flow
        season_order = ['Fall', 'Winter', 'Spring', 'Summer']

        # Compute means per period per season
        period_means = []
        for label, mask in periods:
            means = []
            for s in season_order:
                s_mask = seasons == s
                vals = gain[mask & s_mask]
                means.append(vals.mean() if len(vals) > 0 else 0)
            period_means.append(np.array(means))

        # Color palette: blue → orange → red progression (early → recent)
        colors = ['#4a90d9', '#7cb342', '#f9a825', '#e53935']
        if len(periods) > len(colors):
            colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(periods)))

        # Grouped bars
        x = np.arange(len(season_order))
        n_bars = len(periods)
        total_width = 0.75
        bar_width = total_width / n_bars

        for i, ((label, _), means) in enumerate(zip(periods, period_means)):
            offset = (i - (n_bars - 1) / 2) * bar_width
            color = colors[i] if i < len(colors) else colors[-1]
            bars = ax.bar(x + offset, means, bar_width * 0.9,
                          color=color, alpha=0.85, label=label, edgecolor='white', linewidth=0.5)

        # Value labels on summer bars only (the key story)
        summer_idx = season_order.index('Summer')
        for i, means in enumerate(period_means):
            offset = (i - (n_bars - 1) / 2) * bar_width
            val = means[summer_idx]
            color = colors[i] if i < len(colors) else colors[-1]
            ax.text(x[summer_idx] + offset, val - 15 if val < 0 else val + 8,
                    f'{val:+.0f}', ha='center', va='top' if val < 0 else 'bottom',
                    fontsize=7, fontweight='bold', color=color)

        ax.axhline(0, color='black', linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(season_order, fontsize=10)
        ax.set_xlabel('Season (Water Year: Oct → Sep)')
        ax.set_ylabel(f'Mean Reach Gain (cfs)\n({dn_name} \u2212 {up_name})')
        ax.set_title('Seasonal Reach Gain by Water-Year Period\nPositive = gaining, Negative = losing',
                     fontweight='bold')
        ax.legend(loc='upper left', fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3, axis='y')

    except Exception as e:
        logger.error(f"Seasonal gain/loss annual error: {e}")
        _plot_placeholder(ax, "Error plotting Seasonal Gain/Loss by Period")


# ============================================================================
# PLOT REGISTRY - to add a plot, write its function and add one PlotSpec here
# ============================================================================

def _plot_temperature_hexbin(ax, **kwargs):
    plot_hexbin(ax, x_col=columns.TEMPERATURE, y_col=columns.DISCHARGE,
                use_log_scale=True, add_counts=False, **kwargs)


PLOTS = index_specs([
    PlotSpec(
        key='timeseries',
        name='Recent Time Series',
        function=plot_timeseries,
        description='Recent discharge time series (log scale)',
        requires=('df_q',),
        category='discharge',
        purposes=('Flow behavior',),
        default_size=(10, 5),
    ),
    PlotSpec(
        key='flow_duration',
        name='Flow Duration Curve',
        function=plot_flow_duration,
        description='Flow duration curve',
        requires=('df_q',),
        category='discharge',
        purposes=('Flow behavior',),
        default_size=(8, 6),
    ),
    PlotSpec(
        key='monthly_boxplot',
        name='Monthly Distribution',
        function=plot_monthly_boxplot,
        description='Monthly discharge distribution boxplots',
        requires=('df_q',),
        category='discharge',
        purposes=('Flow behavior', 'Seasonality'),
        default_size=(10, 6),
    ),
    PlotSpec(
        key='discharge_heatmap',
        name='Discharge Density Heatmap',
        function=plot_discharge_heatmap,
        description='Discharge density vs day of year heatmap',
        requires=('df_q',),
        category='discharge',
        purposes=('Flow behavior',),
        default_size=(10, 6),
        min_years=3,
    ),
    PlotSpec(
        key='temporal_heatmap',
        name='Multi-Period Heatmaps',
        function=plot_temporal_heatmap,
        description='4-panel temporal discharge density (5/10/20yr + total)',
        requires=('df_q',),
        category='discharge',
        purposes=('Flow behavior', 'Seasonality'),
        default_size=(16, 12),
        min_years=5,
    ),
    PlotSpec(
        key='low_flow_trend',
        name='7-Day Low Flow Trend',
        function=plot_low_flow_trend,
        description='Annual 7-day low flow with trend line',
        requires=('df_q',),
        category='discharge',
        purposes=('Extremes / frequency',),
        default_size=(12, 6),
        min_years=4,
    ),
    PlotSpec(
        key='summer_low_flow_trend',
        name='Summer 7-Day Low Flow Trend',
        function=plot_summer_low_flow_trend,
        description='Summer (Jun-Sep) 7-day minimum flow trend',
        requires=('df_q',),
        category='discharge',
        purposes=('Extremes / frequency',),
        default_size=(12, 6),
        min_years=4,
    ),
    PlotSpec(
        key='annual_trend',
        name='Annual Mean Trend',
        function=plot_annual_trend,
        description='Annual mean discharge trend analysis',
        requires=('df_q',),
        category='discharge',
        purposes=('Flow behavior',),
        default_size=(12, 6),
        min_years=6,
    ),
    PlotSpec(
        key='baseflow_separation',
        name='Baseflow Separation',
        function=plot_baseflow_separation,
        description='Baseflow separation using Lyne-Hollick digital filter',
        requires=('df_q',),
        category='discharge',
        purposes=('Advanced diagnostics',),
        default_size=(14, 6),
    ),
    PlotSpec(
        key='recession_curves',
        name='Recession Curve Analysis',
        function=plot_recession_curves,
        description='Recession curve analysis with exponential decay fit',
        requires=('df_q',),
        category='discharge',
        purposes=('Advanced diagnostics',),
        default_size=(10, 6),
    ),
    PlotSpec(
        key='flood_frequency',
        name='Flood Frequency (Log-Pearson III)',
        function=plot_flood_frequency,
        description='Flood frequency analysis (Log-Pearson Type III)',
        requires=('df_q',),
        category='discharge',
        purposes=('Extremes / frequency',),
        default_size=(10, 8),
        min_years=12,
    ),
    PlotSpec(
        key='7q10_analysis',
        name='7Q10 Low Flow Analysis',
        function=plot_7q10_analysis,
        description='7Q10 low flow frequency analysis (Log-Pearson Type III)',
        requires=('df_q',),
        category='discharge',
        purposes=('Extremes / frequency',),
        default_size=(10, 8),
        min_years=12,
    ),
    PlotSpec(
        key='anomaly_detection',
        name='Anomaly Detection',
        function=plot_anomaly_detection,
        description='Days far outside the rolling 30-day range',
        requires=('df_q',),
        category='discharge',
        purposes=('Extremes / frequency',),
        default_size=(14, 6),
    ),
    PlotSpec(
        key='cumulative_departure',
        name='Cumulative Departure',
        function=plot_cumulative_departure,
        description='Cumulative departure from mean discharge',
        requires=('df_q',),
        category='discharge',
        purposes=('Flow behavior',),
        default_size=(14, 6),
        min_years=3,
    ),
    PlotSpec(
        key='spectral_analysis',
        name='Spectral Analysis (FFT)',
        function=plot_spectral_analysis,
        description='FFT-based spectral analysis of discharge',
        requires=('df_q',),
        category='discharge',
        purposes=('Advanced diagnostics',),
        default_size=(12, 8),
        min_years=3,
    ),
    PlotSpec(
        key='anomaly',
        name='Monthly Anomaly Analysis',
        function=plot_anomaly,
        description='Recent decade vs historical monthly averages (Q, T, P)',
        requires=('df_merged',),
        category='climate',
        purposes=('Climate linkage',),
        default_size=(10, 6),
    ),
    PlotSpec(
        key='hexbin_temp',
        name='Discharge vs Temperature',
        function=_plot_temperature_hexbin,
        description='Discharge vs Temperature hexbin (log scale)',
        requires=('df_merged', 'analysis_results'),
        category='climate',
        purposes=('Climate linkage',),
        default_size=(8, 6),
    ),
    PlotSpec(
        key='lagged_precip',
        name='Monthly Flow vs Precipitation',
        function=plot_monthly_lagged_scatter,
        description='Monthly mean flow vs monthly precipitation total',
        requires=('df_merged', 'analysis_results'),
        category='climate',
        purposes=('Climate linkage',),
        default_size=(8, 6),
    ),
    PlotSpec(
        key='correlation_matrix',
        name='Correlation Matrix',
        function=plot_correlation_matrix,
        description='Correlation heatmap with significance',
        requires=('df_merged', 'analysis_results'),
        category='climate',
        purposes=('Climate linkage',),
        default_size=(6, 5),
    ),
    PlotSpec(
        key='precip_discharge',
        name='Precipitation & Discharge Overlay',
        function=plot_precip_discharge_overlay,
        description='Discharge with precipitation overlay (dual y-axis)',
        requires=('df_q',),
        category='climate',
        purposes=('Climate linkage',),
        default_size=(14, 6),
    ),
    PlotSpec(
        key='seasonal_scatter',
        name='Seasonal Discharge Pattern',
        function=plot_seasonal_scatter,
        description='Discharge vs Temperature colored by season (winter/summer)',
        requires=('df_merged',),
        category='climate',
        purposes=('Seasonality',),
        default_size=(10, 6),
    ),
    PlotSpec(
        key='double_mass_curve',
        name='Double Mass Curve',
        function=plot_double_mass_curve,
        description='Cumulative precipitation vs cumulative discharge',
        requires=('df_merged',),
        category='climate',
        purposes=('Climate linkage',),
        default_size=(10, 8),
        min_years=3,
    ),
    PlotSpec(
        key='lag_correlation',
        name='Response to Precipitation',
        function=plot_lag_correlation,
        description='How many days after precipitation the river rises',
        requires=('df_merged',),
        category='climate',
        purposes=('Climate linkage',),
        default_size=(12, 6),
        min_years=2,
    ),
    PlotSpec(
        key='rating_curve',
        name='Stage-Discharge Rating Curve',
        function=plot_rating_curve,
        description='Stage-discharge rating curve with power-law fit',
        requires=('df_q',),
        category='stage',
        purposes=('Stage / rating',),
        default_size=(10, 8),
    ),
    PlotSpec(
        key='reach_comparison',
        name='Reach Comparison',
        function=plot_reach_comparison,
        description='Reach comparison: upstream vs downstream (gaining/losing)',
        requires=('df_upstream', 'df_downstream'),
        category='reach',
        purposes=('Multi-site / reach',),
        default_size=(14, 6),
    ),
    PlotSpec(
        key='reach_index',
        name='Gain or Loss, % of Flow',
        function=plot_reach_index,
        description='Gain or loss along the reach as a share of upstream flow',
        requires=('df_upstream', 'df_downstream'),
        category='reach',
        purposes=('Multi-site / reach',),
        default_size=(14, 6),
    ),
    PlotSpec(
        key='paired_annual_lows',
        name='Paired Annual Lows (Low-Flow Window)',
        function=plot_paired_annual_lows,
        description='Paired 7-day lows during low-flow windows (upstream flat, downstream declining)',
        requires=('df_upstream', 'df_downstream'),
        category='reach',
        purposes=('Multi-site / reach',),
        default_size=(12, 7),
    ),
    PlotSpec(
        key='avista_window_comparison',
        name='Low-Flow Window Hydrograph Overlay',
        function=plot_avista_window_comparison,
        description='Downstream hydrographs overlaid across low-flow windows by year',
        requires=('df_upstream', 'df_downstream'),
        category='reach',
        purposes=('Multi-site / reach',),
        default_size=(12, 7),
    ),
    PlotSpec(
        key='threshold_exceedance',
        name='Days Below Critical Thresholds',
        function=plot_threshold_exceedance,
        description='Days below critical flow thresholds by year (stacked bars)',
        requires=('df_q',),
        category='reach',
        purposes=('Extremes / frequency',),
        default_size=(12, 6),
    ),
    PlotSpec(
        key='precip_response_comparison',
        name='Precipitation Response Comparison',
        function=plot_precip_response_comparison,
        description='Precipitation pulse propagation ratio by year (requires climate data)',
        requires=('df_upstream', 'df_downstream', 'df_climate'),
        category='reach',
        purposes=('Climate linkage',),
        default_size=(12, 7),
    ),
    PlotSpec(
        key='summer_climate_context',
        name='Summer Climate Context',
        function=plot_summer_climate_context,
        description='Summer precip totals and mean temperature by year',
        requires=('df_climate',),
        category='reach',
        purposes=('Climate linkage',),
        default_size=(12, 6),
    ),
    PlotSpec(
        key='seasonal_gain_loss',
        name='Seasonal Reach Gain/Loss',
        function=plot_seasonal_gain_loss,
        description='Seasonal reach gain/loss: early vs recent years',
        requires=('df_upstream', 'df_downstream'),
        category='reach',
        purposes=('Seasonality',),
        default_size=(10, 7),
    ),
    PlotSpec(
        key='seasonal_gain_loss_annual',
        name='Seasonal Gain/Loss by Water-Year Period',
        function=plot_seasonal_gain_loss_annual,
        description='Seasonal reach gain/loss by 2-water-year periods (Oct-Sep)',
        requires=('df_upstream', 'df_downstream'),
        category='reach',
        purposes=('Seasonality',),
        default_size=(12, 7),
    ),
])

# Kept for callers that use the older dict-of-dicts shape
AVAILABLE_PLOTS = as_legacy_dict(PLOTS)
