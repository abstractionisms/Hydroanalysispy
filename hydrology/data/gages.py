"""
One list of running gages for the app: USGS and Washington Ecology together.

Every page picks from this list, so both agencies work the same way.
"""

from pathlib import Path
from typing import Optional

import pandas as pd

from ..core.logging_setup import get_logger
from .ecology import load_ecology_stations
from .inventory import load_inventory
from .records import is_ecology
from .usgs import fetch_daily_spans
from .usgs_api import UsgsRequestError

logger = get_logger(__name__)

ECOLOGY_RECORDS = Path(__file__).parent / "catalogs" / "ecology_record_periods.csv"

_WASHINGTON = "53"


SPAN_COLUMNS = ["discharge_begin", "discharge_end", "stage_begin", "stage_end"]
RUNNING_WITHIN = pd.Timedelta(days=365)  # some gages run only in the irrigation or snowmelt season


def load_gages() -> pd.DataFrame:
    """
    Running gages with their agency and what they have.

    A gage is running when it published daily discharge in the past year.
    ``first_year`` is the water year discharge starts, and ``has_stage`` says
    whether there is daily stage.
    """
    usgs = load_inventory()
    if not usgs.empty:
        usgs = usgs.assign(agency="USGS", state_cd=usgs["state_cd"].astype(str))
        try:
            usgs = usgs.join(fetch_daily_spans(usgs["site_id"].astype(str).tolist()), on="site_id")
        except UsgsRequestError as error:
            # Fall back to the inventory's own start date, and assume it still reports
            logger.warning(f"Record periods unavailable, using inventory dates: {error}")
            usgs = usgs.assign(discharge_begin=usgs["begin_date"], discharge_end=str(pd.Timestamp.now().date()),
                               stage_begin=None, stage_end=None)
    stations = load_ecology_stations()
    ecology = pd.DataFrame({
        "site_id": stations["station_code"], "description": stations["station_name"],
        "latitude": stations["latitude"], "longitude": stations["longitude"],
        "agency": "WA Ecology", "state_cd": _WASHINGTON,
    }).merge(pd.read_csv(ECOLOGY_RECORDS, dtype=str), left_on="site_id", right_on="station_code", how="left")

    gages = pd.concat([usgs, ecology.drop(columns="station_code")], ignore_index=True)
    gages["site_id"] = gages["site_id"].astype(str)
    gages[["latitude", "longitude"]] = gages[["latitude", "longitude"]].apply(pd.to_numeric, errors="coerce")
    begin, end = (pd.to_datetime(gages[name], errors="coerce") for name in SPAN_COLUMNS[:2])
    # Ecology's dates are a saved copy, so count back from the day it was made
    is_saved = gages["agency"] != "USGS"
    checked = pd.Series(pd.Timestamp.now(), index=gages.index).where(~is_saved, end[is_saved].max())
    gages["first_year"] = begin.dt.year + (begin.dt.month >= 10)
    gages["has_stage"] = gages["stage_begin"].notna()
    gages = gages[end >= checked - RUNNING_WITHIN]
    gages = gages.dropna(subset=["latitude", "longitude", "first_year"]).drop_duplicates("site_id")
    return gages.astype({"first_year": int}).reset_index(drop=True)


def record_label(gage: dict) -> str:
    """Water years with discharge, such as '1910-now'."""
    return f"{gage['first_year']}-now"


def gage_label(gage: dict) -> str:
    """Name first, because people look for a river and not for a number."""
    agency = ", WA Ecology" if is_ecology(gage["site_id"]) else ""
    return f"{gage['description']} · {gage['site_id']} ({record_label(gage)}{agency})"


def find_gage(site_id: str, gages: Optional[pd.DataFrame] = None) -> Optional[dict]:
    """One gage as a dict, or None when it is not in the list."""
    gages = load_gages() if gages is None else gages
    match = gages[gages["site_id"] == str(site_id)]
    return None if match.empty else match.iloc[0].to_dict()
