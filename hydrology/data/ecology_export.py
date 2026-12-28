"""
Ecology Freshwater DataStream records, through the site's own export service.

DataStream moved to a new data system in December 2026. Its "Export Station Data"
button calls a service that returns any parameters and dates in one zip file.
That is the current source: the older daily text files (ecology_datastream.py)
had stopped updating when this was written.

The service is not documented as a public API, so it may change without notice.
Requests go out one at a time, identify this app, and are saved locally.
Readings are 15-minute values in Pacific Standard Time all year.
"""

from __future__ import annotations

import io
import json
import re
import time
import zipfile
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

from ..core import columns
from ..core.logging_setup import get_logger
from . import ecology_datastream as archive
from .ecology_datastream import USER_AGENT, EcologyDataError, require_catalog_station
from .series_store import load_series
from .usgs import DailyValuesResult

logger = get_logger(__name__)

STATION_URL = "https://apps.ecology.wa.gov/ContinuousFlowAndWQ/StationDetails"
EXPORT_URL = f"{STATION_URL}/ExportDataV2"
PARAMETERS = {"Discharge": columns.DISCHARGE, "Gage Height": columns.STAGE}
DAILY_MAXIMUM = "Discharge_max_cfs"
DAILY_COLUMNS = [*PARAMETERS.values(), DAILY_MAXIMUM, columns.STATUS]

YEARS_PER_REQUEST = 3
PAUSE_SECONDS = 1.0
SERIES_LIST_DAYS = 30
RECORD_START = "2000-10-01"  # before the first continuous Ecology records
MIN_DAYS_PER_YEAR = 330

# A day needs nearly all its readings. High flows above the rating are withheld,
# so averaging what is left of such a day would understate it.
FULL_DAY_SHARE = 0.95

_LEAST_CERTAIN_LAST = [columns.APPROVED, columns.PROVISIONAL, columns.ESTIMATED]

_SERIES_LABEL = re.compile(
    r'<label for="chkParam-(?P<id>[0-9a-f-]{36})"[^>]*>\s*(?P<name>[^<]+?)\s*</label>'
)


def parse_series_ids(html: str) -> dict[str, str]:
    """Series ids for the parameters offered in a station page's export form."""
    return {match["name"]: match["id"] for match in _SERIES_LABEL.finditer(html)}


def station_series(station_code: str, get=None) -> dict[str, str]:
    """Exportable series of one station by parameter name, looked up monthly."""
    code = require_catalog_station(station_code)
    path = archive.CACHE_DIR / code / "export_series.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        age = datetime.now(timezone.utc).date() - date.fromisoformat(saved["checked_on"])
        if age <= timedelta(days=SERIES_LIST_DAYS):
            return saved["series"]
    for pause in (5, 0):  # a busy site can answer with the page but not the list
        series = parse_series_ids((get or _get)(STATION_URL, {"sta": code}).text)
        if series:
            break
        time.sleep(pause)
    if not series:
        raise EcologyDataError(f"DataStream lists no exportable data for {code}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "checked_on": datetime.now(timezone.utc).date().isoformat(), "series": series,
    }, indent=2), encoding="utf-8")
    return series


def parse_export(payload: bytes) -> pd.DataFrame:
    """15-minute readings from an export zip: parameter, time, value, qualifier."""
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive_file:
            tables = [
                pd.read_csv(archive_file.open(name),
                            usecols=["Parameter", "Date/Time", "Result Value", "Qualifier"])
                for name in archive_file.namelist() if name.lower().endswith(".csv")
            ]
    except (zipfile.BadZipFile, ValueError) as error:
        raise EcologyDataError("DataStream export was not in the expected format.") from error
    if not tables:
        return pd.DataFrame(columns=["parameter", "time", "value", "qualifier"])
    readings = pd.concat(tables, ignore_index=True)
    readings.columns = ["parameter", "time", "value", "qualifier"]
    readings["time"] = pd.to_datetime(readings["time"], format="%m/%d/%Y %I:%M:%S %p")
    readings["value"] = pd.to_numeric(readings["value"], errors="coerce")
    # Drop internal notes after the first phrase: "Estimated data; Secondary ..."
    readings["qualifier"] = readings["qualifier"].fillna("").str.split(";").str[0]
    return readings.dropna(subset=["value"])


def _status(qualifier: str) -> str:
    """Common status for an Ecology quality note. Unlabelled data are provisional."""
    note = qualifier.lower()
    if "estimate" in note or "interpolation" in note:
        return columns.ESTIMATED
    return columns.APPROVED if "reviewed" in note else columns.PROVISIONAL


def _worst_status(qualifiers: pd.Series) -> str:
    """The least certain status among a day's readings, since the mean uses them all."""
    return max({_status(note) for note in qualifiers.unique()}, key=_LEAST_CERTAIN_LAST.index)


def daily_means(readings: pd.DataFrame) -> pd.DataFrame:
    """Daily mean discharge and stage from full days of readings."""
    result = {}
    for name, column in PARAMETERS.items():
        series = readings[readings["parameter"] == name]
        if series.empty:
            continue
        by_day = series.groupby(series["time"].dt.normalize())
        # Stations record every 15 or 30 minutes, and can change over the years
        per_day = by_day["time"].agg(lambda times: round(pd.Timedelta(days=1) / times.diff().median())
                                     if len(times) > 1 else 96)
        full = by_day.size() >= FULL_DAY_SHARE * per_day
        result[column] = by_day["value"].mean()[full]
        if column == columns.DISCHARGE:
            result[DAILY_MAXIMUM] = by_day["value"].max()[full]
            result[columns.STATUS] = by_day["qualifier"].agg(_worst_status)[full]
    if not result:
        return pd.DataFrame(columns=DAILY_COLUMNS)
    frame = pd.DataFrame(result)
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    return frame


def fetch_daily_means(station_code: str, start: str, end: str, get=None, sleep=time.sleep) -> DailyValuesResult:
    """Download and average readings, a few years per request."""
    get = get or _get
    series = station_series(station_code, get)
    wanted = [series[name] for name in PARAMETERS if name in series]
    if "Discharge" not in series:
        raise EcologyDataError(f"DataStream has no discharge to export for {station_code}.")
    frames, failed = [], []
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    while first <= last:
        piece_end = min(last, first + timedelta(days=365 * YEARS_PER_REQUEST))
        if frames or failed:
            sleep(PAUSE_SECONDS)
        try:
            frames.append(daily_means(parse_export(get(EXPORT_URL, {
                "stationCD": station_code, "isAllYears": "false", "isAllParams": "false",
                "startYear": 0, "endYear": 0,
                "periodStart": first.isoformat(), "periodEnd": piece_end.isoformat(),
                "paramArray": wanted, "includeTechNotes": "false", "SplitWaterYears": "false",
            }).content)))
        except EcologyDataError as error:
            logger.warning(f"Ecology export failed for {station_code} {first} to {piece_end}: {error}")
            failed.append((first.isoformat(), piece_end.isoformat()))
        first = piece_end + timedelta(days=1)
    filled = [frame for frame in frames if not frame.empty]
    data = pd.concat(filled) if filled else pd.DataFrame(columns=DAILY_COLUMNS)
    return DailyValuesResult(data, failed)


def load_ecology_daily(station_code: str, start: str, end: str) -> DailyValuesResult:
    """Daily discharge and stage for an Ecology gage, reusing the local copy."""
    code = require_catalog_station(station_code)
    start = max(start, RECORD_START)
    return load_series(
        f"ecology_{code}_daily", start, end,
        lambda first, last: fetch_daily_means(code, first, last),
    )


def annual_peaks(station_code: str) -> pd.DataFrame:
    """
    Highest 15-minute reading of each nearly whole water year.

    Ecology publishes no peak-flow file. Days with flow above the rating are
    withheld, so the largest floods can be missing or understated.
    """
    daily = load_ecology_daily(station_code, RECORD_START, date.today().isoformat()).data
    flow = daily[DAILY_MAXIMUM].dropna()
    water_year = flow.index.year + (flow.index.month >= 10)
    by_year = flow.groupby(water_year)
    whole = by_year.size() >= MIN_DAYS_PER_YEAR
    return pd.DataFrame({
        columns.PEAK_DATE: by_year.idxmax()[whole],
        columns.PEAK_DISCHARGE: by_year.max()[whole],
        "water_year": whole.index[whole],
    }).reset_index(drop=True)


def _get(url: str, params: dict):
    try:
        response = requests.get(url, params=params, timeout=180, headers={"User-Agent": USER_AGENT})
    except requests.RequestException as error:
        raise EcologyDataError("DataStream could not be reached.") from error
    if response.status_code != 200:
        raise EcologyDataError(f"DataStream returned HTTP {response.status_code}.")
    return response
