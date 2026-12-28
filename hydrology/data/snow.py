"""
Snow water in the mountains that feed a gage, from NRCS SNOTEL stations.

Snow water is the depth of water the snowpack would leave if it melted. The
stations are points, mostly at middle elevations, so their average says how a
winter compares with others. It is not the volume of snow in the basin.

The station list is a saved copy (scripts/update_snow_stations.py). Readings
come from https://wcc.sc.egov.usda.gov/awdbRestApi without a key.
"""

import time
import zlib
from functools import lru_cache
from pathlib import Path

import pandas as pd
import requests
import shapely

from ..core.logging_setup import get_logger
from .basins import basin_outline
from .series_store import load_series
from .usgs import DailyValuesResult

logger = get_logger(__name__)

SERVICE_URL = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1"
STATIONS_CSV = Path(__file__).parent / "catalogs" / "snow_stations.csv"
SNOW_WATER = "Snow_Water_mm"
MM_PER_INCH = 25.4

LONG_RECORD_START = 1990  # used alone where there are any: one late station would shorten the average
MIN_RECORD_YEARS = 20   # shorter records cannot say what is usual
MAX_STATIONS = 8
NEARBY_DEGREES = 0.1    # about 10 km, used when no station is inside the basin
LONGEST_GAP_DAYS = 7
SILENT_DAYS = 10        # a station quiet for longer is left out, so it does not stop the average
ATTEMPTS = 5            # one of the service's servers refuses about a quarter of requests


@lru_cache(maxsize=1)
def snow_stations() -> pd.DataFrame:
    """Active SNOTEL stations: station, name, latitude, longitude, elevation_m, first_year."""
    return pd.read_csv(STATIONS_CSV)


def stations_for_gage(station_id: str, lat: float, lon: float) -> pd.DataFrame:
    """
    Long-running snow stations in a gage's basin, spread from lowest to highest.

    Falls back to stations within about 10 km of the basin. Empty when there
    are none, as for lowland and most eastern rivers.
    """
    outline = basin_outline(station_id, lat, lon)
    stations = snow_stations()
    stations = stations[stations["first_year"] <= pd.Timestamp.now().year - MIN_RECORD_YEARS]
    if outline is None:
        return stations.iloc[:0]
    for area in (outline, outline.buffer(NEARBY_DEGREES)):
        inside = stations[shapely.contains_xy(area, stations["longitude"], stations["latitude"])]
        if len(inside):
            break
    long = inside[inside["first_year"] <= LONG_RECORD_START]
    inside = long if len(long) else inside
    inside = inside.sort_values("elevation_m")
    count = min(MAX_STATIONS, len(inside))
    return _still_reporting(inside.iloc[[int((i + 0.5) / count * len(inside)) for i in range(count)]])


def load_snow(station_id: str, lat: float, lon: float, start: str, end: str) -> DailyValuesResult:
    """
    Daily snow water averaged over a gage's snow stations, reusing the local copy.

    A day counts only when every station reports, so a station that starts
    later or drops out cannot look like a change in snow.
    """
    stations = stations_for_gage(station_id, lat, lon)
    if stations.empty:
        return DailyValuesResult(_empty())
    codes = sorted(stations["station"])
    start = max(str(start)[:10], f"{stations['first_year'].max()}-10-01")
    if start > str(end)[:10]:
        return DailyValuesResult(_empty())
    # Another set of stations is another series, so one that stops does not mix two averages
    key = f"snow_{station_id}_{zlib.crc32(','.join(codes).encode()):08x}"
    return load_series(key, start, end, lambda first, last: _fetch_mean(codes, first, last))


def _still_reporting(stations: pd.DataFrame) -> pd.DataFrame:
    """The stations with a reading in the past days. All of them when none has, or nobody can say."""
    if len(stations) < 2:
        return stations
    today = pd.Timestamp.now().date().isoformat()
    talking = stations["station"].isin(_reporting_on(tuple(sorted(stations["station"])), today))
    return stations[talking] if talking.any() else stations


@lru_cache(maxsize=512)
def _reporting_on(codes: tuple, day: str) -> frozenset:
    since = (pd.Timestamp(day) - pd.Timedelta(days=SILENT_DAYS)).date().isoformat()
    try:
        reply = _get("data", stationTriplets=",".join(codes), elements="WTEQ", duration="DAILY", beginDate=since, endDate=day)
    except (requests.RequestException, ValueError) as error:
        logger.warning(f"Could not ask which snow stations report: {error}")
        return frozenset()
    return frozenset(
        station["stationTriplet"] for station in reply
        if station.get("data") and any(row.get("value") is not None for row in station["data"][0]["values"]))


def _fetch_mean(codes, start: str, end: str) -> DailyValuesResult:
    try:
        reply = _get("data", stationTriplets=",".join(codes), elements="WTEQ", duration="DAILY",
                     beginDate=start, endDate=end)
    except (requests.RequestException, ValueError) as error:
        logger.warning(f"Snow stations failed for {start} to {end}: {error}")
        return DailyValuesResult(_empty(), [(start, end)])
    readings = {
        station["stationTriplet"]: {row["date"]: row.get("value") for row in station["data"][0]["values"]}
        for station in reply if station.get("data")
    }
    table = pd.DataFrame(readings, dtype=float).reindex(columns=codes)
    table.index = pd.to_datetime(table.index)
    table = table.sort_index().asfreq("D").interpolate(limit=LONGEST_GAP_DAYS, limit_area="inside")
    mean = table.dropna().mean(axis=1) * MM_PER_INCH
    return DailyValuesResult(mean.to_frame(SNOW_WATER))


def _get(path: str, **params) -> list:
    for attempt in range(ATTEMPTS):
        response = requests.get(f"{SERVICE_URL}/{path}", params=params, timeout=90)
        if response.status_code != 403:
            break
        time.sleep(1 + attempt)
    response.raise_for_status()
    return response.json()


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=[SNOW_WATER])


def describe_stations(stations: pd.DataFrame) -> str:
    """Where the snow readings come from."""
    names = ", ".join(stations["name"].iloc[:3]) + (f" and {len(stations) - 3} more" if len(stations) > 3 else "")
    low, high = stations["elevation_m"].min(), stations["elevation_m"].max()
    where = f"{low:,} m" if low == high else f"{low:,} to {high:,} m"
    return f"Snow: {len(stations)} SNOTEL station{'s' if len(stations) > 1 else ''} at {where} ({names})."
