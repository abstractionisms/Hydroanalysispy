"""
Stations page: pick a gage from the list or the map and see how it is doing now.
"""

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from hydrology.analysis.seasonal_context import by_water_year, compare_year, day_date, usual_flow
from hydrology.app.maps import gage_map
from hydrology.app.shared import (
    fetch_climate, fetch_recent_readings, fetch_snow, gage_picker, get_basin_shapes, get_cached_site_info, get_gages,
    logger, seasonal_thresholds, warn_no_flow)
from hydrology.app.styles import hero_html, share_html
from hydrology.app.water_years import best_period, full_record, yearly_summary
from hydrology.core import columns
from hydrology.data.gages import record_label
from hydrology.data.records import is_ecology
from hydrology.data.usgs import classify_condition
from hydrology.data.usgs_api import UsgsRequestError
from hydrology.visualization.map_utils import get_condition_label
from hydrology.visualization.year_wheel import basin_svg, year_wheel_svg


def show():
    """Render the Stations page."""
    site_id = gage_picker("Find a gage")
    gage = get_cached_site_info(site_id)
    with st.spinner("Reading the record (longer the first time)..."):
        record = full_record(site_id)
        readings = None
        if not is_ecology(site_id):
            today = date.today()
            try:
                readings = fetch_recent_readings(site_id, (today - timedelta(days=7)).isoformat(), today.isoformat())
            except UsgsRequestError as error:  # the daily record can still be shown
                logger.warning(f"No recent readings for {site_id}: {error}")
    if record.empty:
        warn_no_flow(site_id)
    else:
        rain = _render_gage(gage, record, readings)

    pages = st.session_state.get("_pages", {})
    analyze, compare = st.columns(2)
    if analyze.button("Analyze this gage", type="primary", width="stretch", key="btn_open_analysis"):
        st.switch_page(pages["analysis"])
    if compare.button("Compare it", width="stretch", key="btn_open_compare"):
        st.session_state["compare_view"] = "Gages"
        chosen = st.session_state.get("compare_gages", [])
        if site_id not in chosen:
            st.session_state["compare_gages"] = [site_id, *chosen][:4]
        st.switch_page(pages["compare"])

    st.caption("Tap a gage on the map to select it.")
    gage_map(get_gages(), gage)

    # Precipitation is the slow part, so the page is usable while it loads
    if not record.empty:
        _fill_precipitation(rain, gage, record)


def _recent_years(record: pd.DataFrame) -> pd.DataFrame:
    """Flow by day for the latest water years, the same ones Site Analysis opens on."""
    period = best_period([yearly_summary(record[columns.DISCHARGE])])
    table = by_water_year(record[columns.DISCHARGE])
    return table.loc[:, table.columns >= period.first]


def _render_gage(gage: dict, record: pd.DataFrame, readings):
    """Wheel, river map, and the numbers of now. Returns the slot for precipitation."""
    table = _recent_years(record)
    year = int(table.columns.max())
    flow, change, when = _latest_flow(readings, record)
    thresholds = seasonal_thresholds(gage["site_id"], record, date.today())
    is_recent = (pd.Timestamp.now() - when.tz_localize(None)).days <= 7

    shapes = get_basin_shapes(gage["site_id"], gage["latitude"], gage["longitude"])
    place = (gage["longitude"], gage["latitude"])
    last_day = day_date(int(table[year].last_valid_index()), year)
    usual = usual_flow(table, year)
    note = f"Water year {year}, October to {last_day:%B}. " + (
        "Blue: wetter than usual. Orange: drier." if usual is not None else "Too few years to show the usual range.")
    wheel = year_wheel_svg(table[year], usual, shapes["outline"], shapes["rivers"], place,
                           label=f"Flow through water year {year} drawn as a ring against the usual range",
                           middle=f"{flow:,.0f}|cfs")
    basin = basin_svg(shapes["outline"], shapes["rivers"], place, "Upstream basin and rivers") if shapes["outline"] is not None else ""

    pictures, numbers = st.columns([1.7, 1], vertical_alignment="center", gap="large")
    pictures.markdown(hero_html(wheel, note, basin, shapes["note"]), unsafe_allow_html=True)
    with numbers:
        season, usual_now = "", ""
        if is_recent and thresholds:
            label = get_condition_label(classify_condition(flow, thresholds))
            season = f'<b class="{"dry" if "Below" in label else ""}">{label}</b><br>'
            usual_now = f"usual is {thresholds['p50']:,.0f}" if "p50" in thresholds else ""
        st.markdown(f'<div class="now"><div><span class="flow">{flow:,.0f}</span><span class="unit">cfs</span></div>'
                    f'<div class="season">{season}{usual_now}</div></div>', unsafe_allow_html=True)
        is_reading = readings is not None and not readings.empty
        st.caption((f"{when:%b %d, %Y at %H:%M}" if is_reading else f"Daily mean for {when:%b %d, %Y}")
                   + (f", {change}" if change else ""))
        so_far = compare_year(table, None, year)
        st.markdown(share_html("River volume since October", so_far and so_far.flow_share, "now",
                               "usually dry by now" if so_far and so_far.usually_dry else "not available"),
                    unsafe_allow_html=True)
        rain = st.empty()
        rain.caption("Loading basin rain and snow...")
        st.caption(f"Record {record_label(gage)}, " + ("flow and stage." if gage["has_stage"] else "flow only."))
    return rain


def _fill_precipitation(slot, gage: dict, record: pd.DataFrame):
    """Precipitation over the basin since October 1, once it has loaded."""
    table = _recent_years(record)
    year = int(table.columns.max())
    start = f"{max(int(table.columns.min()), 1982) - 1}-10-01"
    climate, note = fetch_climate(gage["site_id"], gage["latitude"], gage["longitude"], start,
                                  pd.Timestamp.now().strftime("%Y-%m-%d"))
    precip = None if climate is None else by_water_year(climate[columns.PRECIPITATION])
    rain = share_html("Basin rain and snow", compare_year(table, precip, year).precip_share, "rain")
    slot.markdown(rain, unsafe_allow_html=True)
    snow, _ = fetch_snow(gage["site_id"], gage["latitude"], gage["longitude"], start, pd.Timestamp.now().strftime("%Y-%m-%d"))
    held = None if snow is None else compare_year(table, None, year, by_water_year(snow)).snow_share
    if held is not None:  # no bar for lowland rivers, or in summer
        slot.markdown(rain + share_html("Water held in mountain snow", held, "snow"), unsafe_allow_html=True)


def _latest_flow(readings, record):
    """(flow, 24-hour change, time) from the newest reading, else the newest daily mean."""
    if readings is not None and not readings.empty:
        flow, when = float(readings["value"].iloc[-1]), readings.index[-1]
        earlier = readings["value"].asof(when - pd.Timedelta(hours=24))
        change = f"{flow / earlier - 1:+.1%} in 24 h" if pd.notna(earlier) and earlier > 0 else None
        return flow, change, when
    return float(record[columns.DISCHARGE].iloc[-1]), None, record.index[-1]
