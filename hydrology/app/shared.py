"""
Shared utilities for the Hydrology Dashboard multipage app.

Contains cached data functions, UI components, and processing helpers
used across multiple pages.
"""

import sys
from pathlib import Path

# Ensure the hydrology package is importable
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
from datetime import date
import matplotlib.pyplot as plt
import io

from hydrology.core import columns
from hydrology.data.basins import area_km2, basin_outline, dams_in_basin, upstream_rivers
from hydrology.data.gages import find_gage, gage_label, load_gages
from hydrology.data.usgs import (
    fetch_instantaneous_values, DEFAULT_PARAM_DISCHARGE,
    fetch_current_conditions, fetch_daily_percentiles, classify_condition
)
from hydrology.data.usgs_api import KEY_VARIABLE, rate_limited
from hydrology.data.climate import climate_area, load_climate, merge_discharge_climate
from hydrology.data.snow import SNOW_WATER, describe_stations, load_snow, stations_for_gage
from hydrology.data.records import is_ecology, load_annual_peaks, load_daily_values, load_station
from hydrology.visualization import palette
from hydrology.visualization.plots import AVAILABLE_PLOTS, PLOTS
from hydrology.scripts.analyze_sites import analyze_correlation
from hydrology.core.logging_setup import get_logger
from hydrology.core.timezone import ensure_utc
from hydrology.app.state import DEFAULT_GAGE, GAGE_KEY, current_gage

logger = get_logger(__name__)


# =============================================================================
# CACHED DATA FUNCTIONS
# =============================================================================

@st.cache_data(ttl=86400, show_spinner=False)
def get_gages() -> pd.DataFrame:
    """Every USGS and Ecology gage the app offers."""
    return load_gages()


@st.cache_data(ttl=86400, show_spinner=False)
def get_basin_shapes(site_id: str, lat: float, lon: float) -> dict:
    """Outline, rivers, and dams upstream of a gage, with a note for the reader."""
    outline, rivers, dams, note = None, [], [], ""
    try:
        outline = basin_outline(site_id, lat, lon)
        rivers = upstream_rivers(site_id, lat, lon) if outline is not None else []
        dams = dams_in_basin(outline) if outline is not None else []
    except Exception as e:
        logger.warning(f"Basin layers incomplete for {site_id}: {e}")
        note = " Some layers did not load."
    if outline is None:
        note = "No reliable basin outline was found for this gage." + note
    else:
        note = f"Upstream basin {area_km2(outline):,.0f} km², {len(dams):,} dams.{note}"
    return {"outline": outline, "rivers": rivers, "dams": dams, "note": note}


@st.cache_data(ttl=86400, show_spinner=False)
def _seasonal_thresholds(site_ids: tuple, month_day: str) -> dict:
    """Percentile flows for one day of the year. They change once a day."""
    return fetch_daily_percentiles(list(site_ids), month_day)


@st.cache_data(ttl=3600, show_spinner="Loading live flow for the map...")
def get_site_condition_details(site_ids: list) -> dict:
    """
    Latest flow of each gage and how it ranks for the season.

    A gage without a USGS comparison has percentile None. It is never ranked
    against other gages, which would only show which rivers are big.
    """
    current = fetch_current_conditions(site_ids)
    thresholds = _seasonal_thresholds(tuple(site_ids), date.today().strftime("%m-%d"))
    return {
        site: {"flow_cfs": flow,
               "percentile": classify_condition(flow, thresholds[site]) if site in thresholds else None}
        for site, flow in current.items()
    }


def seasonal_thresholds(site_id: str, history: pd.DataFrame, today: date) -> dict:
    """
    Flows that mark dry and wet for this time of year: p10, p25, p50, p75, p90.

    USGS publishes them from the full record. Otherwise they come from the days
    within two weeks of today in ``history``.
    """
    if not is_ecology(site_id):
        published = _seasonal_thresholds((site_id,), today.strftime("%m-%d")).get(site_id)
        if published:
            return published
    if history is None or history.empty:
        return {}
    apart = abs(history.index.dayofyear - today.timetuple().tm_yday)
    nearby = history.loc[np.minimum(apart, 365 - apart) <= 15, columns.DISCHARGE].dropna()
    if len(nearby) < 60:
        return {}
    return {f"p{p}": float(nearby.quantile(p / 100)) for p in (10, 25, 50, 75, 90)}


@st.cache_data(ttl=86400, show_spinner=False)
def get_cached_site_info(site_id: str):
    """One gage from the shared list as a dict, or None."""
    return find_gage(site_id, get_gages())


def analyze_data_coverage(df: pd.DataFrame, start_date: str, end_date: str):
    """
    Analyze actual data coverage and detect gaps.
    Returns dict with coverage info and any significant gaps.
    """
    if df is None or df.empty:
        return None

    req_start = pd.Timestamp(start_date)
    req_end = pd.Timestamp(end_date)
    requested_days = (req_end - req_start).days + 1

    actual_start = df.index.min()
    actual_end = df.index.max()
    actual_days = len(df)

    coverage_pct = (actual_days / requested_days) * 100 if requested_days > 0 else 0

    gaps = []
    if len(df) > 1:
        sorted_idx = df.index.sort_values()
        diffs = sorted_idx.to_series().diff()
        gap_threshold = pd.Timedelta(days=30)
        large_gaps = diffs[diffs > gap_threshold]

        for gap_end, gap_size in large_gaps.items():
            gap_start = gap_end - gap_size
            gaps.append({
                'start': gap_start.strftime('%Y-%m-%d'),
                'end': gap_end.strftime('%Y-%m-%d'),
                'days': gap_size.days
            })

    windows = []
    if len(df) > 0:
        sorted_idx = df.index.sort_values()
        window_start = sorted_idx[0]
        prev_date = sorted_idx[0]

        for curr_date in sorted_idx[1:]:
            gap = (curr_date - prev_date).days
            if gap > 365:
                windows.append((window_start.year, prev_date.year))
                window_start = curr_date
            prev_date = curr_date

        current_year = date.today().year
        if prev_date.year >= current_year - 1:
            windows.append((window_start.year, "present"))
        else:
            windows.append((window_start.year, prev_date.year))

    return {
        'actual_start': actual_start.strftime('%Y-%m-%d') if pd.notna(actual_start) else None,
        'actual_end': actual_end.strftime('%Y-%m-%d') if pd.notna(actual_end) else None,
        'actual_days': actual_days,
        'requested_days': requested_days,
        'coverage_pct': coverage_pct,
        'gaps': gaps,
        'windows': windows
    }


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_discharge_result(site_id: str, param_cd: str, start_str: str, end_str: str):
    """Fetch daily mean discharge and any date ranges that failed to load.

    Zero (dry) and negative (tidal) days are real measurements and are kept.
    Calculations that need a logarithm leave them out themselves.
    """
    result = load_daily_values(site_id, start_str, end_str, param_cd)
    df = result.data[['value']].rename(columns={'value': columns.DISCHARGE})
    return (None if df.empty else df), result.failed_ranges


def fetch_discharge_data(site_id: str, param_cd: str, start_str: str, end_str: str):
    """Fetch daily mean discharge, or None when there is none."""
    return fetch_discharge_result(site_id, param_cd, start_str, end_str)[0]


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_station(station_id: str, start_str: str, end_str: str):
    """Daily record of a USGS or Ecology gage, and ranges that failed to load."""
    result = load_station(station_id, start_str, end_str)
    return (None if result.data.empty else result.data), result.failed_ranges


def warn_no_flow(site_id: str, otherwise: str = "No daily discharge could be loaded for this gage.") -> None:
    """Say why a gage shows nothing: USGS refusing requests, or no record."""
    if rate_limited() and not is_ecology(site_id):
        st.warning("USGS has reached its hourly request limit for this app. Gages opened before still work. "
                   "Try this one again in about an hour.")
    else:
        st.warning(otherwise)


def warn_about_missing_ranges(
    site_id: str, param_cd: str, start_str: str, end_str: str, key: str = ""
) -> bool:
    """Tell the user when part of a discharge record failed to download.

    ``key`` separates warnings when one page can load the same record twice.
    """
    if is_ecology(site_id):
        agency, (_, failed) = "Ecology", fetch_station(site_id, start_str, end_str)
    else:
        agency, (_, failed) = "USGS", fetch_discharge_result(site_id, param_cd, start_str, end_str)
    if not failed:
        return False
    ranges = ", ".join(f"{start} to {end}" for start, end in failed)
    st.warning(
        f"{agency} did not return part of the record for {site_id}: {ranges}. "
        "Results below leave out those dates."
        + (f" If this keeps happening, set a free USGS key as {KEY_VARIABLE} (see the README)."
           if agency == "USGS" else "")
    )
    if st.button("Try again", key=f"btn_retry_{key}_{site_id}_{start_str}_{end_str}"):
        st.cache_data.clear()
        st.rerun()
    return True


@st.cache_data(ttl=900, show_spinner=False)
def fetch_recent_readings(site_id: str, start_str: str, end_str: str) -> pd.DataFrame:
    """Latest 15-minute discharge readings, refreshed every 15 minutes."""
    return fetch_instantaneous_values(
        site_id, param_cd=DEFAULT_PARAM_DISCHARGE,
        start_date=start_str, end_date=end_str, aggregate_to_daily=False,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_climate(station_id: str, lat: float, lon: float, start_str: str, end_str: str):
    """
    Basin climate for a gage as (daily frame or None, note for the reader).

    The note says what area the climate stands for, or why there is none.
    """
    try:
        result = load_climate(station_id, lat, lon, start_str, end_str)
        note = climate_area(station_id, lat, lon).describe()
    except Exception as e:
        logger.warning(f"Climate unavailable for {station_id}: {e}")
        return None, f"Climate could not be loaded: {e}"
    if result.data.empty:
        reason = "The climate service did not respond." if result.failed_ranges else "PRISM starts in 1981."
        return None, f"No climate for this period. {reason}"
    return ensure_utc(result.data), note


@st.cache_data(ttl=3600, show_spinner=False)
def load_peaks(site_id: str):
    """Annual peak flows of a gage, with the USGS codes where there are any."""
    return load_annual_peaks(site_id)


def fetch_snow(station_id: str, lat: float, lon: float, start_str: str, end_str: str):
    """
    Snow water in the mountains above a gage as (daily series or None, note for the reader).

    The note is empty where there are no snow stations, because most lowland rivers have none.
    """
    try:
        stations = stations_for_gage(station_id, lat, lon)
        if stations.empty:
            return None, ""
        result = load_snow(station_id, lat, lon, start_str, end_str)
    except Exception as e:
        logger.warning(f"Snow unavailable for {station_id}: {e}")
        return None, "Mountain snow could not be loaded."
    if result.data.empty:
        return None, "The snow service did not respond." if result.failed_ranges else ""
    return result.data[SNOW_WATER], describe_stations(stations)


# =============================================================================
# UI COMPONENTS
# =============================================================================

def gage_picker(label="Gage", key=GAGE_KEY, usgs_only=False) -> str:
    """
    One searchable list of gages. Type a river name or number to find one.

    With the default key the choice is shared by every page.
    """
    gages = get_gages()
    if usgs_only:
        gages = gages[gages["agency"] == "USGS"]
    names = {gage["site_id"]: gage_label(gage) for gage in gages.to_dict("records")}
    options = sorted(names, key=names.get)
    if usgs_only and st.session_state.get(GAGE_KEY, DEFAULT_GAGE) not in options:
        key = "site_usgs"  # leave the shared Ecology gage alone
    if key == GAGE_KEY:
        st.session_state[key] = current_gage(options)
    elif st.session_state.get(key) not in options:
        st.session_state[key] = current_gage(options) if GAGE_KEY in st.session_state else DEFAULT_GAGE
    site_id = st.selectbox(label, options, format_func=names.get, key=key,
                           help="Type a river name or gage number. USGS and Washington Ecology gages.")
    if key == GAGE_KEY:
        st.query_params["site"] = site_id
    return site_id


def gages_picker(label: str, key: str, max_selections: int) -> list:
    """Pick several gages from the same list, starting with the current one."""
    names = {gage["site_id"]: gage_label(gage) for gage in get_gages().to_dict("records")}
    options = sorted(names, key=names.get)
    if key not in st.session_state:
        st.session_state[key] = [current_gage(options)]
    return st.multiselect(label, options, format_func=names.get, key=key, max_selections=max_selections,
                          placeholder="Type a river name or gage number")


# =============================================================================
# PROCESSING FUNCTIONS
# =============================================================================

def process_site_data(
    site_id: str, lat: float, lon: float, start_str: str, end_str: str, with_climate: bool = False
):
    """
    Fetch and process data for a single gage.

    Climate takes several requests, so ask for it only when a figure needs it.
    Returns None when there is no discharge.
    """
    df_q, _ = fetch_station(site_id, start_str, end_str)
    if df_q is None or df_q.empty:
        return None
    df_q = ensure_utc(df_q)
    stage = df_q[[columns.STAGE]].dropna() if columns.STAGE in df_q else None
    data = {
        'df_q': df_q,
        'df_merged': None,
        'analysis_results': None,
        'climate_note': None,
        'discharge_count': len(df_q),
        'merged_count': 0,
        'discharge_coverage': analyze_data_coverage(df_q, start_str, end_str),
        'stage_coverage': analyze_data_coverage(stage, start_str, end_str) if stage is not None else None,
    }
    return add_climate(data, site_id, lat, lon, start_str, end_str) if with_climate else data


def add_climate(data: dict, site_id: str, lat: float, lon: float, start_str: str, end_str: str) -> dict:
    """Return the gage data with basin climate merged in, where available."""
    climate, note = fetch_climate(site_id, lat, lon, start_str, end_str)
    merged = merge_discharge_climate(data['df_q'], climate)
    if merged.empty:
        return {**data, 'climate_note': note}
    return {
        **data,
        'df_merged': merged,
        'analysis_results': analyze_correlation(merged),
        'climate_note': note,
        'merged_count': len(merged),
    }


def plots_need_climate(plot_keys) -> bool:
    """Whether any of these plots uses temperature or precipitation."""
    return any(
        PLOTS[key].category == 'climate' or {'df_merged', 'df_climate'} & set(PLOTS[key].requires)
        for key in plot_keys if key in PLOTS
    )


# Figures whose axes are quantities, not dates, so equal axes make them comparable
SAME_AXES = {"flow_duration", "monthly_boxplot", "hexbin_temp", "seasonal_scatter", "lagged_precip", "lag_correlation"}


def create_comparison_figure(plot_name, data_list, titles, nrows, ncols, dpi=150, same_axes=False):
    """
    Create a comparison figure with multiple subplots.

    With ``same_axes`` the panels share their limits where the figure allows it.
    """
    fig, axes = plt.subplots(nrows, ncols, figsize=(6*ncols, 5*nrows), dpi=dpi, squeeze=False)

    plot_info = AVAILABLE_PLOTS.get(plot_name)
    plot_func = plot_info['function'] if plot_info else None

    for idx, (data, title) in enumerate(zip(data_list, titles)):
        row = idx // ncols
        col = idx % ncols
        ax = axes[row, col]

        if plot_func and data is not None:
            try:
                plot_requires = plot_info.get('requires', [])
                df_q = data.get('df_q')
                df_merged = data.get('df_merged')

                has_discharge = df_q is not None and not df_q.empty
                has_merged = df_merged is not None and not df_merged.empty
                has_gage = has_discharge and 'Gage_Height_ft' in df_q.columns and df_q['Gage_Height_ft'].notna().any()
                has_climate = has_merged and 'Precip_mm' in df_merged.columns

                missing = []
                if 'df_q' in plot_requires and not has_discharge:
                    missing.append("Discharge")
                if 'df_merged' in plot_requires and not has_merged:
                    if not has_discharge:
                        missing.append("Discharge")
                    if not has_climate:
                        missing.append("Climate")

                if missing:
                    msg = f"Missing: {', '.join(missing)}"
                    ax.text(0.5, 0.5, msg, ha='center', va='center',
                           transform=ax.transAxes, fontsize=11, color='red')
                    ax.text(0.5, 0.35, f"Q: {'✓' if has_discharge else '✗'}  Gage: {'✓' if has_gage else '✗'}  Climate: {'✓' if has_climate else '✗'}",
                           ha='center', va='center', transform=ax.transAxes, fontsize=9, color='gray')
                else:
                    plot_func(ax, **data, config={})
                ax.set_title(title, fontsize=10)
            except Exception as e:
                logger.error(f"Plot error for {title}: {e}")
                ax.text(0.5, 0.5, f"Plot Error:\n{str(e)[:50]}",
                       ha='center', va='center', transform=ax.transAxes, fontsize=10)
                ax.set_title(title, fontsize=10)
        else:
            ax.text(0.5, 0.5, "No Data", ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title, fontsize=10)

    if same_axes and plot_name in SAME_AXES:
        drawn = [axes[i // ncols, i % ncols] for i, data in enumerate(data_list) if data is not None]
        if drawn:
            for get, set_ in (("get_xlim", "set_xlim"), ("get_ylim", "set_ylim")):
                low, high = zip(*(getattr(ax, get)() for ax in drawn))
                for ax in drawn:
                    getattr(ax, set_)(min(low), max(high))

    total_plots = len(data_list)
    for idx in range(total_plots, nrows * ncols):
        row = idx // ncols
        col = idx % ncols
        axes[row, col].set_visible(False)

    fig.suptitle(PLOTS[plot_name].name if plot_name in PLOTS else plot_name, fontsize=12, fontweight='bold')
    fig.tight_layout()
    return fig


def render_data_download(df: pd.DataFrame, filename_prefix: str = "discharge"):
    """Render a CSV download button for raw discharge data."""
    if df is None or df.empty:
        return
    csv_data = df.to_csv()
    st.download_button(
        label="Download CSV",
        data=csv_data,
        file_name=f"{filename_prefix}_data.csv",
        mime="text/csv",
        key=f"btn_csv_{filename_prefix}",
    )


def show_chart(fig, key: str, **config) -> None:
    """A Plotly chart in the reader's colors."""
    st.plotly_chart(palette.themed(fig), width="stretch", key=key, theme=None,
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d"], **config})


def figure_files(fig) -> dict:
    """
    A finished figure as files: 'png' and 'pdf' on white, 'screen' for this app.

    The white copies are saved before the dark colors go on, so their text stays
    dark.
    """
    from hydrology.visualization.composer import style_matplotlib_dark

    def save(kind, **options):
        buffer = io.BytesIO()
        fig.savefig(buffer, format=kind, bbox_inches="tight", facecolor=fig.get_facecolor(), **options)
        return buffer.getvalue()

    files = {"png": save("png"), "pdf": save("pdf")}
    style_matplotlib_dark(fig)
    files["screen"] = save("png")
    plt.close(fig)
    return files


def show_figure(files: dict, filename: str) -> None:
    """Show a saved figure with its downloads."""
    st.image(files["png"] if palette.current().name == "light" else files["screen"], width="stretch")
    png, pdf = st.columns(2)
    png.download_button("Download PNG", files["png"], f"{filename}.png", "image/png",
                        width="stretch", key=f"btn_png_{filename}")
    pdf.download_button("Download PDF", files["pdf"], f"{filename}.pdf", "application/pdf",
                        width="stretch", key=f"btn_pdf_{filename}")
