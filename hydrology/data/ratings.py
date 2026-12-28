"""
What the hydrographer knows at a USGS gage: flows measured by hand, and the
rating the agency uses today to turn stage into flow.

Ecology publishes neither, only written technical notes.
"""

import io
import re
import time
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import requests

from ..core import columns
from .usgs_api import UsgsRequestError, get_items

RATING_URL = "https://api.waterdata.usgs.gov/stac-files/ratings/USGS.{site}.exsa.rdb"
STAGE_CHOICE = {"MeanGageHeight": 0, "ReferencePrimary": 1}  # mean stage during the measurement first


@dataclass
class OfficialRating:
    """The rating in use, with its current shift applied."""

    number: str
    since: pd.Timestamp
    table: pd.DataFrame  # stage_ft, flow_cfs, shift_ft
    note: str            # the hydrographer's comment on the current shift


def field_measurements(site_id: str) -> pd.DataFrame:
    """
    Flows measured at a gage with the stage at the time, oldest first.

    Columns: Gage_Height_ft, Discharge_cfs, quality (Excellent to Poor), and
    condition of the channel (Clear, Vegetation - Light, ...). Indexed by date.
    """
    records = pd.DataFrame(get_items(
        "field-measurements", monitoring_location_id=f"USGS-{site_id}", parameter_code="00060,00065",
        properties="field_visit_id,parameter_code,reading_type,value,time,measurement_rated,control_condition"))
    if records.empty:
        return pd.DataFrame(columns=[columns.STAGE, columns.DISCHARGE, "quality", "condition"], index=pd.DatetimeIndex([], name="date"))
    records["value"] = pd.to_numeric(records["value"], errors="coerce")
    flow = records[records["parameter_code"] == "00060"].groupby("field_visit_id").agg(
        **{columns.DISCHARGE: ("value", "mean")}, date=("time", "first"),
        quality=("measurement_rated", "first"), condition=("control_condition", "first"))
    stage = records[records["parameter_code"] == "00065"].assign(order=lambda r: r["reading_type"].map(STAGE_CHOICE))
    stage = stage.dropna(subset=["value"]).sort_values("order", kind="stable").groupby("field_visit_id")["value"].first()
    both = flow.join(stage.rename(columns.STAGE)).dropna(subset=[columns.DISCHARGE, columns.STAGE])
    both.index = pd.DatetimeIndex(pd.to_datetime(both.pop("date").astype(str).str[:10]), name="date")
    for name in ("quality", "condition"):
        both[name] = both[name].astype("string").replace(["None", "Unspecified", "Unspecifed", "Unknown"], pd.NA)
    return both[[columns.STAGE, columns.DISCHARGE, "quality", "condition"]].sort_index(kind="stable")


def official_rating(site_id: str) -> Optional[OfficialRating]:
    """The rating USGS uses today, or None where it publishes none."""
    for pause in (3, 10, 0):
        try:
            response = requests.get(RATING_URL.format(site=site_id), timeout=60)
        except requests.RequestException as error:
            raise UsgsRequestError(f"USGS rating could not be loaded: {error}") from error
        if response.status_code != 429:
            break
        time.sleep(pause)
    if response.status_code == 404:
        return None
    if response.status_code != 200:
        raise UsgsRequestError(f"USGS rating could not be loaded: HTTP {response.status_code}")
    return parse_rating(response.text)


def parse_rating(text: str) -> OfficialRating:
    """Read a USGS expanded, shift-adjusted rating file."""
    lines = text.splitlines()
    rows = pd.read_csv(io.StringIO("\n".join(line for line in lines if line and not line.startswith("#"))),
                       sep="\t", dtype=str).iloc[1:]  # the first row holds column widths
    table = pd.DataFrame({"stage_ft": rows["INDEP"], "flow_cfs": rows["DEP"], "shift_ft": rows["SHIFT"]})
    table = table.apply(pd.to_numeric, errors="coerce").dropna(subset=["stage_ft", "flow_cfs"]).reset_index(drop=True)
    header = "\n".join(line for line in lines if line.startswith("#"))
    comments = re.findall(r'SHIFT_PREV COMMENT="([^"]*)"', header)
    return OfficialRating(
        number=re.search(r'RATING ID="([^"]*)"', header).group(1).strip(),
        since=pd.to_datetime(re.findall(r"RATING_DATETIME BEGIN=(\d{8})", header)[-1]),
        table=table, note=" ".join(comments[-1].split()) if comments else "",
    )
