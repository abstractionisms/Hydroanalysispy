"""
Daily temperature and precipitation for the area that feeds a gage.

Rain and snow over the whole basin make the flow, and mountain basins are much
wetter than their outlets. Climate at the gage alone put less water into some
rivers than they carry out: on the Skagit, half as much.

One source: PRISM, a 4 km grid for the contiguous United States, served without
a key by the Regional Climate Centers (https://www.rcc-acis.org). A few cells
spread from the driest to the wettest part of the basin are averaged. Six match
the average of every cell within about 1% for precipitation.

PRISM days end at 12:00 UTC, about 4 a.m. Pacific, so most of the rain on a
given date fell the day before. Rain-to-flow lags can read a day short.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import shapely

from ..core import columns
from ..core.logging_setup import get_logger
from .basins import BASIN_DIR, area_km2, basin_outline
from .series_store import load_series
from .usgs import DailyValuesResult

logger = get_logger(__name__)

GRID_URL = "https://data.rcc-acis.org/GridData"
PRISM = "21"
RECORD_START = "1981-01-01"
CELLS_PER_BASIN = 6
MAX_PARALLEL_REQUESTS = 3
CELL_DEGREES = 1 / 24
METERS_PER_FOOT = 0.3048


@dataclass(frozen=True)
class ClimateArea:
    """The grid cells that stand for a gage's basin."""

    cells: List[Tuple[float, float]]  # longitude, latitude
    is_basin: bool
    area_km2: float
    mean_elevation_m: float
    gage_elevation_m: float
    share_covered: float  # part of the basin inside the contiguous US

    def describe(self) -> str:
        if not self.is_basin:
            return (
                "PRISM climate at the gage. No reliable basin outline was found, "
                "so it may not represent rain and snow upstream."
            )
        text = (
            f"PRISM climate averaged over the {self.area_km2:,.0f} km² upstream basin. "
            f"Basin mean elevation {self.mean_elevation_m:,.0f} m, gage {self.gage_elevation_m:,.0f} m."
        )
        if self.share_covered < 0.95:
            text += f" Covers {self.share_covered:.0%} of the basin; PRISM stops at the US border."
        return text


def climate_area(station_id: str, lat: float, lon: float) -> ClimateArea:
    """Choose and remember the grid cells for a gage."""
    path = BASIN_DIR / f"{station_id}_climate.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        return ClimateArea(**{**saved, "cells": [tuple(cell) for cell in saved["cells"]]})
    area = _choose_cells(basin_outline(station_id, lat, lon), lat, lon)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(area)), encoding="utf-8")
    return area


def load_climate(station_id: str, lat: float, lon: float, start: str, end: str) -> DailyValuesResult:
    """
    Daily basin climate with Temp_C and Precip_mm, reusing the local copy.

    Days PRISM has not published yet are missing, never zero.
    """
    area = climate_area(station_id, lat, lon)
    start = max(str(start)[:10], RECORD_START)
    if start > str(end)[:10]:
        return DailyValuesResult(_empty())
    return load_series(
        f"prism_{station_id}", start, end,
        lambda first, last: _fetch_mean(area.cells, first, last),
    )


def _choose_cells(outline, lat: float, lon: float) -> ClimateArea:
    margin = CELL_DEGREES
    west, south, east, north = outline.bounds if outline is not None else (lon, lat, lon, lat)
    grid = _post({
        "bbox": f"{west - margin:.4f},{south - margin:.4f},{east + margin:.4f},{north + margin:.4f}",
        "sdate": "2015", "edate": "2024", "meta": "ll,elev",
        "elems": [{"name": "pcpn", "units": "mm", "interval": "yly", "duration": "yly", "reduce": "sum"}],
    })
    lats, lons = np.array(grid["meta"]["lat"], float), np.array(grid["meta"]["lon"], float)
    elevation = np.array(grid["meta"]["elev"], float) * METERS_PER_FOOT
    wetness = np.array([year[1] for year in grid["data"]], float).mean(axis=0)
    has_data = wetness >= 0
    if not has_data.any():
        raise ValueError("PRISM climate covers only the contiguous United States.")

    distance = np.where(has_data, np.hypot(lats - lat, lons - lon), np.inf)
    at_gage = np.unravel_index(np.argmin(distance), distance.shape)
    inside = shapely.contains_xy(outline, lons, lats) if outline is not None else np.zeros_like(has_data)
    usable = inside & has_data
    if not usable.any():  # no outline, or a basin smaller than one cell
        usable = np.zeros_like(has_data)
        usable[at_gage] = True

    # Even steps through the cells sorted from driest to wettest
    order = np.argsort(wetness[usable])
    count = min(CELLS_PER_BASIN, len(order))
    chosen = order[((np.arange(count) + 0.5) / count * len(order)).astype(int)]
    return ClimateArea(
        cells=[(round(float(x), 5), round(float(y), 5))
               for x, y in zip(lons[usable][chosen], lats[usable][chosen])],
        is_basin=outline is not None,
        area_km2=area_km2(outline) if outline is not None else 0.0,
        mean_elevation_m=float(elevation[usable].mean()),
        gage_elevation_m=float(elevation[at_gage]),
        share_covered=float(usable.sum() / max(inside.sum(), 1)) if inside.any() else 1.0,
    )


def _fetch_mean(cells: List[Tuple[float, float]], start: str, end: str) -> DailyValuesResult:
    try:
        with ThreadPoolExecutor(max_workers=MAX_PARALLEL_REQUESTS) as pool:
            frames = list(pool.map(lambda cell: _fetch_cell(cell, start, end), cells))
    except (requests.RequestException, ValueError) as error:
        logger.warning(f"PRISM climate failed for {start} to {end}: {error}")
        return DailyValuesResult(_empty(), [(start, end)])
    return DailyValuesResult(pd.concat(frames).groupby(level=0).mean().dropna(how="all"))


def _fetch_cell(cell: Tuple[float, float], start: str, end: str) -> pd.DataFrame:
    reply = _post({
        "loc": f"{cell[0]},{cell[1]}", "sdate": start, "edate": end,
        "elems": [{"name": "avgt", "units": "degreeC"}, {"name": "pcpn", "units": "mm"}],
    })
    frame = pd.DataFrame(reply["data"], columns=["date", columns.TEMPERATURE, columns.PRECIPITATION])
    frame = frame.set_index(pd.to_datetime(frame.pop("date"))).apply(pd.to_numeric, errors="coerce")
    return frame.where(frame > -900)  # -999 marks missing days


def _post(request: dict) -> dict:
    response = requests.post(GRID_URL, json={"grid": PRISM, **request}, timeout=180)
    response.raise_for_status()
    reply = response.json()
    if "error" in reply:
        raise ValueError(f"PRISM service: {reply['error']}")
    return reply


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=[columns.TEMPERATURE, columns.PRECIPITATION])


def merge_discharge_climate(discharge: Optional[pd.DataFrame], climate: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Days that have both discharge and climate."""
    if discharge is None or discharge.empty or climate is None or climate.empty:
        return pd.DataFrame()
    return discharge.join(climate, how="inner")
