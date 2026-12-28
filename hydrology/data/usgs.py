"""
USGS streamflow, stage, and annual peaks.

Daily means, 15-minute readings, annual peaks, current conditions, and normal
ranges from the USGS Water Data APIs. See usgs_api.py for the client.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ..core import columns
from ..core.logging_setup import get_logger
from .usgs_api import UsgsRateLimitError, UsgsRequestError, get_items, get_json

logger = get_logger(__name__)

# Parameter codes
DEFAULT_PARAM_DISCHARGE = "00060"  # Discharge, cubic feet per second
DEFAULT_PARAM_STAGE = "00065"      # Gage height, feet
DEFAULT_PARAM_TEMP = "00010"       # Water temperature, degrees Celsius

# Statistic codes for daily values
STAT_MEAN = "00003"
STAT_MIN = "00002"
STAT_MAX = "00001"

# USGS serves instantaneous values from this date onwards
IV_RECORD_START = pd.Timestamp("2007-10-01")

MAX_PARALLEL_REQUESTS = 4

STATISTICS_URL = "https://api.waterdata.usgs.gov/statistics/v0/observationNormals"
PERCENTILE_BATCH = 30  # the service refuses addresses much longer than this makes

# A latest reading older than this is not a current condition
CURRENT_WITHIN = timedelta(days=2)

# USGS gives a site's zone as an abbreviation plus whether it changes clocks
_ZONES = {
    "PST": "America/Los_Angeles", "MST": "America/Denver", "CST": "America/Chicago",
    "EST": "America/New_York", "AKST": "America/Anchorage",
}
_FIXED_ZONES = {
    "PST": "Etc/GMT+8", "MST": "Etc/GMT+7", "CST": "Etc/GMT+6", "EST": "Etc/GMT+5",
    "AKST": "Etc/GMT+9", "HST": "Etc/GMT+10", "AST": "Etc/GMT+4",
}


def _location(site_id: str) -> str:
    return f"USGS-{site_id}"


@lru_cache(maxsize=1024)
def station_timezone(site_id: str) -> str:
    """Time zone name for a gage's local days."""
    found = get_items("monitoring-locations", id=_location(site_id),
                      properties="time_zone_abbreviation,uses_daylight_savings")
    zone = found[0].get("time_zone_abbreviation") if found else None
    changes_clocks = bool(found) and found[0].get("uses_daylight_savings") == "Y"
    name = (_ZONES if changes_clocks else _FIXED_ZONES).get(zone) or _FIXED_ZONES.get(zone)
    if name is None:
        logger.warning(f"Unknown time zone {zone} for {site_id}; using Pacific time")
        return "America/Los_Angeles"
    return name


def _values_frame(records: List[Dict[str, Any]], utc: bool = False) -> pd.DataFrame:
    """Time-indexed 'value' and 'status' columns from API observations."""
    empty = pd.DataFrame(columns=["value", columns.STATUS])
    if not records:
        return empty
    raw = pd.DataFrame(records)
    raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
    raw = raw.dropna(subset=["value"])
    if raw.empty:
        return empty
    # A gage can publish one parameter from several sensors. Use the longest record.
    raw = raw[raw["time_series_id"] == raw["time_series_id"].value_counts().index[0]]
    frame = pd.DataFrame({
        "value": raw["value"].to_numpy(),
        columns.STATUS: [_status(a, q) for a, q in zip(raw["approval_status"], raw["qualifier"])],
    }, index=pd.to_datetime(raw["time"], format="ISO8601", utc=utc))
    frame.index.name = None
    return frame.sort_index()


def _status(approval: Optional[str], qualifiers: Optional[List[str]]) -> str:
    """Common status from a USGS approval level and qualifier list."""
    if "ESTIMATED" in (qualifiers or []):
        return columns.ESTIMATED
    return columns.APPROVED if approval == "Approved" else columns.PROVISIONAL


@dataclass(frozen=True)
class DailyValuesResult:
    """Daily values plus the date ranges that could not be downloaded."""

    data: pd.DataFrame
    failed_ranges: List[Tuple[str, str]] = field(default_factory=list)


def fetch_daily_values(*args, **kwargs) -> pd.DataFrame:
    """
    Fetch daily values as a DataFrame with a 'value' column.

    Takes the same arguments as fetch_daily_values_result(). Use that function
    when the caller needs to know whether part of the record failed to load.

    Example:
        >>> df = fetch_daily_values('12422500', start_date='2020-01-01', end_date='2023-12-31')
        >>> print(df['value'].mean())
    """
    return fetch_daily_values_result(*args, **kwargs).data[["value"]]


def fetch_daily_values_result(
    site_id: str,
    param_cd: str = DEFAULT_PARAM_DISCHARGE,
    stat_cd: str = STAT_MEAN,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> DailyValuesResult:
    """
    Fetch daily values from USGS NWIS.

    Asks for the whole range at once, and splits it only if that fails.

    Args:
        site_id: USGS site identifier (e.g., '12422500')
        param_cd: Parameter code (default: discharge)
        stat_cd: Statistic code (default: mean)
        start_date: Start date (YYYY-MM-DD or 'today')
        end_date: End date (YYYY-MM-DD or 'today')

    Returns:
        DailyValuesResult with 'value' and 'status' columns. ``failed_ranges`` lists dates that failed to
        download, which is different from dates where USGS has no data.
    """
    # Parse dates
    if end_date is None or end_date == 'today':
        end = pd.Timestamp.today().normalize()
    else:
        end = pd.Timestamp(end_date).normalize()

    if start_date is None:
        start = end - pd.Timedelta(days=40 * 365)  # 40 years default
    else:
        start = pd.Timestamp(start_date).normalize()

    # Validate date order
    if start > end:
        logger.warning(f"Start date ({start.date()}) after end date ({end.date()}) - swapping")
        start, end = end, start

    logger.info(f"Fetching daily values: site={site_id}, param={param_cd}, "
                f"{start.date()} to {end.date()}")

    def request(range_start: str, range_end: str) -> pd.DataFrame:
        return _values_frame(get_items(
            "daily",
            monitoring_location_id=_location(site_id),
            parameter_code=param_cd,
            statistic_id=stat_cd,
            time=f"{range_start}/{range_end}",
            properties="time,value,approval_status,qualifier,time_series_id",
        ))

    result = _fetch_in_pieces(request, start, end, piece_days=None, retry_days=5 * 365)
    logger.info(f"Total rows retrieved for {site_id}: {len(result.data)}")
    return result


def _split_range(
    start: pd.Timestamp, end: pd.Timestamp, days: Optional[int]
) -> List[Tuple[str, str]]:
    """Consecutive (start, end) ISO dates of at most ``days`` days."""
    pieces = []
    while start <= end:
        last = end if days is None else min(start + pd.Timedelta(days=days - 1), end)
        pieces.append((start.date().isoformat(), last.date().isoformat()))
        start = last + pd.Timedelta(days=1)
    return pieces


def _fetch_in_pieces(
    request, start: pd.Timestamp, end: pd.Timestamp, piece_days: Optional[int], retry_days: int
) -> DailyValuesResult:
    """
    Fetch a date range with as few requests as possible.

    Requests are limited per hour, so start with big pieces and only split the
    ones that fail.
    """
    limited: List[Exception] = []

    def attempt(piece):
        if limited:  # more requests would only be refused too
            return None, piece
        try:
            return request(*piece), None
        except UsgsRateLimitError as e:
            limited.append(e)
            return None, piece
        except Exception as e:
            logger.warning(f"USGS request failed for {piece[0]} to {piece[1]}: {e}")
            return None, piece

    pieces = _split_range(start, end, piece_days)
    parts: List[pd.DataFrame] = []
    failed: List[Tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_REQUESTS) as pool:
        for size in (retry_days, None):
            failed = []
            for data, failure in pool.map(attempt, pieces):
                if data is not None and not data.empty:
                    parts.append(data)
                if failure:
                    failed.append(failure)
            if size is None or limited:
                break
            pieces = [
                small for first, last in failed
                for small in _split_range(pd.Timestamp(first), pd.Timestamp(last), size)
            ]
            if not pieces:
                break

    if not parts:
        return DailyValuesResult(pd.DataFrame(columns=["value", columns.STATUS]), failed)
    data = pd.concat(parts).sort_index()
    return DailyValuesResult(data[~data.index.duplicated(keep="last")], failed)


def fetch_instantaneous_values(*args, **kwargs) -> pd.DataFrame:
    """
    Fetch instantaneous values as a DataFrame with a 'value' column.

    Takes the same arguments as fetch_instantaneous_result().
    """
    return fetch_instantaneous_result(*args, **kwargs).data


def fetch_instantaneous_result(
    site_id: str,
    param_cd: str = DEFAULT_PARAM_DISCHARGE,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    aggregate_to_daily: bool = True,
    chunk_days: int = 500,
    utc: bool = False
) -> DailyValuesResult:
    """
    Fetch instantaneous values (IV) from USGS NWIS and optionally aggregate to daily.

    IV data is typically recorded at 15-minute intervals. This function fetches
    the raw IV data and can aggregate it to daily means for compatibility with
    daily value workflows.

    Args:
        site_id: USGS site identifier (e.g., '12422500')
        param_cd: Parameter code (default: discharge)
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD or 'today')
        aggregate_to_daily: If True, aggregate to daily means (default: True)
        chunk_days: Days per request; 500 days of 15-minute data fit one page
        utc: If True, index readings in UTC instead of local station time.
            Leave False when aggregating so days match USGS daily values.

    Returns:
        DailyValuesResult with a datetime index and 'value' column
    """
    # Parse dates
    if end_date is None or end_date == 'today':
        end = pd.Timestamp.today().normalize()
    else:
        end = pd.Timestamp(end_date).normalize()

    if start_date is None:
        start = end - pd.Timedelta(days=365)  # Default 1 year for IV
    else:
        start = pd.Timestamp(start_date).normalize()

    logger.info(f"Fetching instantaneous values: site={site_id}, param={param_cd}, "
                f"{start.date()} to {end.date()}")

    start = max(start, IV_RECORD_START)
    if start > end:
        return DailyValuesResult(pd.DataFrame(columns=["value"]))

    zone = station_timezone(site_id)

    def request(range_start: str, range_end: str) -> pd.DataFrame:
        first = pd.Timestamp(range_start).tz_localize(zone)
        last = (pd.Timestamp(range_end) + pd.Timedelta(days=1)).tz_localize(zone) - pd.Timedelta(seconds=1)
        frame = _values_frame(get_items(
            "continuous",
            monitoring_location_id=_location(site_id),
            parameter_code=param_cd,
            time=f"{first.tz_convert('UTC'):%Y-%m-%dT%H:%M:%SZ}/{last.tz_convert('UTC'):%Y-%m-%dT%H:%M:%SZ}",
            properties="time,value,approval_status,qualifier,time_series_id",
        ), utc=True)
        if not utc and not frame.empty:
            frame.index = frame.index.tz_convert(zone).tz_localize(None)
        return frame[["value"]]

    fetched = _fetch_in_pieces(request, start, end, piece_days=chunk_days, retry_days=120)
    result = fetched.data
    if result.empty:
        logger.warning(f"No IV data retrieved for site {site_id}")
        return fetched

    # Aggregate to daily means if requested
    if aggregate_to_daily and not result.empty:
        result = result.resample('D').mean().dropna()
        logger.info(f"Aggregated to {len(result)} daily values")

    return DailyValuesResult(result, fetched.failed_ranges)


def fetch_daily_spans(site_ids: List[str]) -> pd.DataFrame:
    """
    First and last day with daily discharge and stage, for many gages at once.

    Returns columns discharge_begin, discharge_end, stage_begin, stage_end,
    indexed by site id. A gage without a parameter has empty dates for it.
    """
    # Stage is often published only as 15-minute readings, which the app averages
    wanted = [
        {"parameter_code": DEFAULT_PARAM_DISCHARGE, "computation_period_identifier": "Daily", "statistic_id": STAT_MEAN},
        {"parameter_code": DEFAULT_PARAM_STAGE, "computation_period_identifier": "Daily,Points"},
    ]
    records = []
    for i in range(0, len(site_ids), 100):
        gages = ",".join(_location(site) for site in site_ids[i:i + 100])
        for series in wanted:
            records += get_items("time-series-metadata", monitoring_location_id=gages,
                                 properties="monitoring_location_id,parameter_code,begin,end", **series)
    spans: Dict[str, Dict[str, str]] = {}
    names = {DEFAULT_PARAM_DISCHARGE: "discharge", DEFAULT_PARAM_STAGE: "stage"}
    for record in records:
        gage = spans.setdefault(record["monitoring_location_id"].removeprefix("USGS-"), {})
        name = names[record["parameter_code"]]
        begin, end = str(record["begin"])[:10], str(record["end"])[:10]
        gage[f"{name}_begin"] = min(begin, gage.get(f"{name}_begin", begin))
        gage[f"{name}_end"] = max(end, gage.get(f"{name}_end", end))
    return pd.DataFrame.from_dict(spans, orient="index").reindex(
        columns=["discharge_begin", "discharge_end", "stage_begin", "stage_end"])


def fetch_discharge_data(
    site_id: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    positive_only: bool = False
) -> Optional[pd.DataFrame]:
    """
    Convenience function to fetch discharge data.

    Args:
        site_id: USGS site identifier
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD or 'today')
        positive_only: Drop zero (dry) and negative (tidal) days

    Returns:
        DataFrame with 'Discharge_cfs' column or None if fetch failed

    Example:
        >>> df = fetch_discharge_data('12422500', '2020-01-01', '2023-12-31')
        >>> print(df['Discharge_cfs'].describe())
    """
    df = fetch_daily_values(
        site_id,
        param_cd=DEFAULT_PARAM_DISCHARGE,
        stat_cd=STAT_MEAN,
        start_date=start_date,
        end_date=end_date
    )

    if df.empty:
        return None

    df = df.rename(columns={"value": columns.DISCHARGE})

    if positive_only:
        df = df[df[columns.DISCHARGE] > 0]

    return df


def fetch_stage_result(site_id: str, start_date=None, end_date=None) -> DailyValuesResult:
    """
    Daily mean gage height, from daily values or else averaged 15-minute values.

    Many gages only publish stage as 15-minute readings.
    """
    window = {"param_cd": DEFAULT_PARAM_STAGE, "start_date": start_date, "end_date": end_date}
    daily = fetch_daily_values_result(site_id, **window)
    if not daily.data.empty or daily.failed_ranges:
        return daily
    logger.info(f"No daily stage data, trying instantaneous values for {site_id}")
    return fetch_instantaneous_result(site_id, **window)


def fetch_peak_streamflow(
    site_id: str,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    top_n: Optional[int] = None
) -> pd.DataFrame:
    """
    Fetch annual peak streamflow data from USGS Peak Streamflow Service.

    Peak streamflow represents the highest instantaneous discharge recorded
    each water year (Oct 1 - Sep 30). This data is essential for flood
    frequency analysis and return period estimation.

    Args:
        site_id: USGS site identifier (e.g., '12422500')
        start_year: Starting water year (optional)
        end_year: Ending water year (optional)
        top_n: If provided, return only the top N peaks by discharge

    Returns:
        DataFrame with columns:
        - peak_date: Date of peak (datetime)
        - peak_discharge_cfs: Peak discharge in cubic feet per second
        - peak_gage_height_ft: Gage height at peak (if available)
        - water_year: Water year of the peak

    Example:
        >>> df = fetch_peak_streamflow('12422500', top_n=10)
        >>> print(df[['peak_date', 'peak_discharge_cfs']].head())
    """
    logger.info(f"Fetching peak streamflow for site {site_id}")

    try:
        records = get_items("peaks", monitoring_location_id=_location(site_id))
    except Exception as e:
        logger.error(f"Failed to fetch peak streamflow for {site_id}: {e}")
        return pd.DataFrame()

    df = _peaks_frame(records)
    if df.empty:
        logger.warning(f"No peak streamflow data found for {site_id}")
        return df
    if start_year:
        df = df[df["water_year"] >= start_year]
    if end_year:
        df = df[df["water_year"] <= end_year]

    df = df.sort_values(columns.PEAK_DISCHARGE, ascending=False)
    if top_n:
        df = df.head(top_n)
    return df.reset_index(drop=True)


def _peaks_frame(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """One row per annual peak flow, with the stage measured for the same peak."""
    raw = pd.DataFrame(records)
    if raw.empty:
        return pd.DataFrame()
    raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
    same_peak = ["water_year", "time"]
    flow = raw[raw["parameter_code"] == DEFAULT_PARAM_DISCHARGE].dropna(subset=["value"])
    stage = raw[raw["parameter_code"] == DEFAULT_PARAM_STAGE].drop_duplicates(same_peak)
    peaks = flow.merge(stage[[*same_peak, "value"]], on=same_peak, how="left", suffixes=("", "_stage"))
    # Historic peaks can have an unknown month or day; keep the flow and its year
    full_date = peaks["month"].notna() & peaks["day"].notna()
    return pd.DataFrame({
        columns.PEAK_DATE: pd.to_datetime(peaks["time"].where(full_date), errors="coerce"),
        columns.PEAK_DISCHARGE: peaks["value"],
        columns.PEAK_STAGE: peaks["value_stage"],
        "water_year": peaks["water_year"],
        "qualifier": peaks["qualifier"].map(lambda codes: ", ".join(codes or [])),
    })


def fetch_current_conditions(site_ids: List[str]) -> Dict[str, float]:
    """
    Fetch current instantaneous discharge for multiple sites in bulk.

    Uses the USGS IV service with batches of up to 100 sites per request.

    Args:
        site_ids: List of USGS site identifiers

    Returns:
        Dict mapping site_id to current discharge in cfs
    """
    results = {}
    batch_size = 100
    oldest = datetime.now(timezone.utc) - CURRENT_WITHIN

    for i in range(0, len(site_ids), batch_size):
        batch = site_ids[i:i + batch_size]
        try:
            readings = get_items(
                "latest-continuous",
                monitoring_location_id=",".join(_location(site) for site in batch),
                parameter_code=DEFAULT_PARAM_DISCHARGE,
                properties="monitoring_location_id,time,value",
            )
        except Exception as e:
            logger.warning(f"Current conditions failed for batch starting at {i}: {e}")
            continue
        for reading in readings:
            if reading["value"] is not None and pd.Timestamp(reading["time"]) >= oldest:
                site = reading["monitoring_location_id"].removeprefix("USGS-")
                results[site] = float(reading["value"])

    logger.info(f"Fetched current conditions for {len(results)}/{len(site_ids)} sites")
    return results


def fetch_daily_percentiles(site_ids: List[str], month_day: str = None) -> Dict[str, Dict[str, float]]:
    """
    Fetch day-of-year percentile thresholds from the USGS Statistics API.

    Args:
        site_ids: List of USGS site identifiers
        month_day: Day of year as 'MM-DD' (defaults to today)

    Returns:
        Dict mapping site_id to thresholds such as {'p10': 1824.0, 'p50': 4100.0}
    """
    month_day = month_day or datetime.now().strftime('%m-%d')

    def fetch(batch):
        # One id per parameter: a comma-separated list matches nothing here
        params = {
            'monitoring_location_id': [_location(site) for site in batch],
            'parameter_code': DEFAULT_PARAM_DISCHARGE, 'computation_type': 'percentile',
            'start_date': month_day, 'end_date': month_day,
            'mime_type': 'application/json', 'page_size': 10000,
        }
        try:
            return get_json(STATISTICS_URL, params).get('features', [])
        except UsgsRequestError as error:
            logger.warning(f"Percentiles failed for {batch[0]} to {batch[-1]}: {error}")
            return []

    batches = [site_ids[i:i + PERCENTILE_BATCH] for i in range(0, len(site_ids), PERCENTILE_BATCH)]
    results = {}
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_REQUESTS) as pool:
        for feature in (f for features in pool.map(fetch, batches) for f in features):
            site = feature['properties']['monitoring_location_id'].removeprefix('USGS-')
            for series in feature['properties'].get('data', []):
                for day in series.get('values', []):
                    pairs = zip(day.get('percentiles') or [], day.get('values') or [])
                    thresholds = {f'p{p}': float(v) for p, v in pairs if v not in (None, '', 'nan')}
                    if thresholds:
                        results[site] = thresholds

    logger.info(f"Fetched percentile thresholds for {len(results)}/{len(site_ids)} sites")
    return results


def classify_condition(current_flow: float, percentiles: Dict[str, float]) -> Optional[float]:
    """
    Classify current flow into a percentile estimate using threshold brackets.

    Args:
        current_flow: Current discharge in cfs
        percentiles: Dict with keys like 'p10', 'p25', 'p50', 'p75', 'p90'

    Returns:
        Approximate percentile (0-100) or None
    """
    p10 = percentiles.get('p10')
    p25 = percentiles.get('p25')
    p50 = percentiles.get('p50')
    p75 = percentiles.get('p75')
    p90 = percentiles.get('p90')

    if p50 is None:
        return None

    if p90 is not None and current_flow > p90:
        return 95.0
    elif p75 is not None and current_flow > p75:
        return 82.5
    elif p25 is not None and current_flow > p25:
        return 50.0
    elif p10 is not None and current_flow > p10:
        return 17.5
    elif p10 is not None:
        return 5.0

    return 50.0
