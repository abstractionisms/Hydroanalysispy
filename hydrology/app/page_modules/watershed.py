"""Watershed page: the basin above the current gage, and gages across the country."""

import streamlit as st
import pandas as pd

from hydrology.app.maps import basin_map, gages_only_map
from hydrology.app.shared import gage_picker, get_basin_shapes, get_cached_site_info
from hydrology.core.huc_regions import HUC2_REGIONS
from hydrology.data.basins import area_km2
from hydrology.data.climate import climate_area
from hydrology.data.national_inventory import get_national_inventory

STATES = {
    "01": "Alabama", "02": "Alaska", "04": "Arizona", "05": "Arkansas", "06": "California", "08": "Colorado",
    "09": "Connecticut", "10": "Delaware", "11": "District of Columbia", "12": "Florida", "13": "Georgia",
    "15": "Hawaii", "16": "Idaho", "17": "Illinois", "18": "Indiana", "19": "Iowa", "20": "Kansas",
    "21": "Kentucky", "22": "Louisiana", "23": "Maine", "24": "Maryland", "25": "Massachusetts",
    "26": "Michigan", "27": "Minnesota", "28": "Mississippi", "29": "Missouri", "30": "Montana",
    "31": "Nebraska", "32": "Nevada", "33": "New Hampshire", "34": "New Jersey", "35": "New Mexico",
    "36": "New York", "37": "North Carolina", "38": "North Dakota", "39": "Ohio", "40": "Oklahoma",
    "41": "Oregon", "42": "Pennsylvania", "44": "Rhode Island", "45": "South Carolina", "46": "South Dakota",
    "47": "Tennessee", "48": "Texas", "49": "Utah", "50": "Vermont", "51": "Virginia", "53": "Washington",
    "54": "West Virginia", "55": "Wisconsin", "56": "Wyoming", "72": "Puerto Rico",
}


def show():
    """Render the Watershed page."""
    view = st.pills("Show", ["Basin above a gage", "Gages across the US"], default="Basin above a gage",
                    key="watershed_view", required=True, label_visibility="collapsed")
    if view == "Basin above a gage":
        _basin()
    else:
        _national()


def _basin():
    site_id = gage_picker("Gage")
    gage = get_cached_site_info(site_id)
    with st.spinner("Loading the upstream basin..."):
        shapes = get_basin_shapes(site_id, gage["latitude"], gage["longitude"])
    outline, dams = shapes["outline"], shapes["dams"]
    if outline is None:
        st.warning(shapes["note"])
        return

    area, elevation, count, storage = st.columns(4)
    area.metric("Drainage area", f"{area_km2(outline):,.0f} km²")
    try:
        climate = climate_area(site_id, gage["latitude"], gage["longitude"])
        elevation.metric("Mean elevation", f"{climate.mean_elevation_m:,.0f} m",
                         delta=f"gage at {climate.gage_elevation_m:,.0f} m", delta_color="off", delta_arrow="off")
    except Exception:
        elevation.metric("Mean elevation", "N/A")
    count.metric("Dams", f"{len(dams):,}")
    storage.metric("Dam storage", f"{sum(d['storage_acre_ft'] or 0 for d in dams):,.0f} acre-ft")

    basin_map(gage, shapes)
    if dams:
        with st.expander("Largest dams"):
            table = pd.DataFrame(dams).head(25)
            st.dataframe(table[["name", "storage_acre_ft", "height_ft", "year", "purpose"]].rename(columns={
                "name": "Dam", "storage_acre_ft": "Storage (acre-ft)", "height_ft": "Height (ft)",
                "year": "Built", "purpose": "Purpose"}), width="stretch", hide_index=True)


def _national():
    level, place = st.columns(2)
    regions = {code: info["name"] for code, info in sorted(HUC2_REGIONS.items())}
    by = level.selectbox("By", ["River region", "State"], key="national_by")
    if by == "State":
        code = place.selectbox("State", list(STATES), format_func=STATES.get, key="national_state")
    else:
        code = place.selectbox("Region", list(regions), format_func=regions.get, key="national_region")

    with st.spinner("Loading the national gage list (a minute the first time)..."):
        sites = get_national_inventory()
    if sites.empty:
        st.warning("The national gage list could not be loaded. Try again later.")
        return
    sites = sites[sites["state_cd" if by == "State" else "huc2"].astype(str) == code]
    if sites.empty:
        st.info("No gages listed here.")
        return
    st.caption(f"{len(sites):,} USGS gages with recent daily discharge. Tap one for its name.")
    gages_only_map(sites.rename(columns={"site_name": "description"}))
    columns = [c for c in ["site_id", "site_name", "drainage_area", "begin_date"] if c in sites]
    st.dataframe(sites[columns].rename(columns={
        "site_id": "Gage", "site_name": "Name", "drainage_area": "Drainage area (sq mi)", "begin_date": "Record starts",
    }), width="stretch", hide_index=True)
