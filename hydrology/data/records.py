"""
Station records for the app and scripts, in one format for every agency.

load_station() returns daily rows indexed by plain local dates with:

- Discharge_cfs, and Gage_Height_ft where the gage has stage
- status: Approved, Provisional, or Estimated

This is the one place that combines downloading with the local series store.
Use the fetch_* functions in usgs.py and climate.py only when a fresh, unsaved
download is wanted.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import pandas as pd

from ..core import columns
from ..core.logging_setup import get_logger
from . import ecology_export, usgs
from .series_store import load_series
from .usgs import DEFAULT_PARAM_DISCHARGE, STAT_MEAN, DailyValuesResult

logger = get_logger(__name__)


def is_ecology(station_id: str) -> bool:
    """Ecology codes contain letters (35B150); USGS numbers do not (12422500)."""
    return not str(station_id).strip().isdigit()


def load_station(station_id: str, start: str, end: str) -> DailyValuesResult:
    """Daily discharge, stage, and status for a USGS or Ecology gage."""
    if is_ecology(station_id):
        result = ecology_export.load_ecology_daily(station_id, start, end)
        frame = result.data.drop(columns=ecology_export.DAILY_MAXIMUM, errors="ignore")
        if columns.DISCHARGE in frame:
            frame = frame.dropna(subset=[columns.DISCHARGE])
        if columns.STAGE in frame and frame[columns.STAGE].isna().all():
            frame = frame.drop(columns=columns.STAGE)
        return DailyValuesResult(frame, result.failed_ranges)

    with ThreadPoolExecutor(max_workers=1) as pool:
        stage_job = pool.submit(load_stage, station_id, start, end)
        result = load_daily_values(station_id, start, end)
        frame = result.data.rename(columns={"value": columns.DISCHARGE})
        try:
            stage = stage_job.result()
        except Exception as error:
            logger.warning(f"Stage not available for {station_id}: {error}")
            stage = None
    if stage is not None and not frame.empty:
        frame = frame.join(stage, how="left")
    return DailyValuesResult(frame, result.failed_ranges)


def load_annual_peaks(station_id: str) -> pd.DataFrame:
    """Annual peak flows with peak_date, peak_discharge_cfs, and water_year."""
    if is_ecology(station_id):
        return ecology_export.annual_peaks(station_id)
    return usgs.fetch_peak_streamflow(station_id)


def load_daily_values(
    site_id: str, start: str, end: str, param_cd: str = DEFAULT_PARAM_DISCHARGE
) -> DailyValuesResult:
    """Daily means for one USGS parameter, with 'value' and 'status' columns."""
    return load_series(
        f"usgs_{site_id}_{param_cd}_{STAT_MEAN}", start, end,
        lambda first, last: usgs.fetch_daily_values_result(
            site_id, param_cd=param_cd, start_date=first, end_date=last),
    )


def load_stage(site_id: str, start: str, end: str) -> Optional[pd.DataFrame]:
    """Daily mean stage for a USGS gage, or None when it has none."""
    stage = load_series(
        f"usgs_{site_id}_stage", start, end,
        lambda first, last: usgs.fetch_stage_result(site_id, first, last),
    ).data
    return None if stage.empty else stage[["value"]].rename(columns={"value": columns.STAGE})
