"""
Local copies of downloaded time series, shared by every page and script.

Each series is one Parquet file holding the data and the date range it covers.
A request only downloads what the file does not already cover:

- dates before or after the covered range
- the recent, still-provisional tail, at most once per ``RECHECK_AFTER``
- the whole series, once per ``REFRESH_AFTER``, because agencies revise records

A download that fails is never saved, so it is tried again next time, and a
failed recheck falls back to the saved copy.
"""

import json
import re
import threading
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..core.logging_setup import get_logger
from ..core.paths import CACHE_DIR
from .usgs import DailyValuesResult

logger = get_logger(__name__)

STORE_DIR = CACHE_DIR / "series"
RECHECK_AFTER = timedelta(hours=1)
REFRESH_AFTER = timedelta(days=30)
PROVISIONAL_DAYS = 120

_META_KEY = b"hydrology_series"
_DAY = pd.Timedelta(days=1)
_locks = defaultdict(threading.Lock)

Fetch = Callable[[str, str], DailyValuesResult]


def load_series(key: str, start: str, end: str, fetch: Fetch) -> DailyValuesResult:
    """
    Return a series for ``start`` to ``end``, downloading only missing dates.

    Args:
        key: Unique name of the series, such as 'usgs_12422500_00060'
        start, end: ISO dates, inclusive
        fetch: Called as ``fetch(start, end)`` for each missing range
    """
    first, last = sorted((pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()))
    now = datetime.now(timezone.utc)
    path = STORE_DIR / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', key)}.parquet"
    with _locks[str(path)]:
        saved = _read(path)
        data, meta = saved if saved else (None, None)
        missing = _ranges_to_fetch(meta, first, last, now)
        failed: List[Tuple[str, str]] = []
        for range_start, range_end in missing:
            fetched = fetch(range_start.date().isoformat(), range_end.date().isoformat())
            failed += fetched.failed_ranges
            data = _replace_range(data, fetched, range_start, range_end)
        if missing and not failed:
            _write(path, data, _updated_meta(meta, missing, first, last, now))

    if meta:  # a failed recheck of saved dates is not a gap
        covered = pd.Timestamp(meta["start"]), pd.Timestamp(meta["end"])
        failed = [piece for piece in failed
                  if pd.Timestamp(piece[0]) < covered[0] or pd.Timestamp(piece[1]) > covered[1]]
    dates = _dates(data)
    return DailyValuesResult(data[(dates >= first) & (dates < last + _DAY)], failed)


def _dates(data: pd.DataFrame) -> pd.DatetimeIndex:
    """The index without a timezone; an empty download may have no date index."""
    if data.empty:
        return pd.DatetimeIndex([])
    return data.index.tz_localize(None)


def _ranges_to_fetch(
    meta: Optional[dict], first: pd.Timestamp, last: pd.Timestamp, now: datetime
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    if meta is None:
        return [(first, last)]
    covered_start, covered_end = pd.Timestamp(meta["start"]), pd.Timestamp(meta["end"])
    if now - datetime.fromisoformat(meta["refreshed"]) > REFRESH_AFTER:
        return [(min(first, covered_start), max(last, covered_end))]

    ranges = []
    if first < covered_start:
        ranges.append((first, covered_start - _DAY))
    tail_start = covered_end + _DAY if last > covered_end else None
    provisional = pd.Timestamp(now.date()) - pd.Timedelta(days=PROVISIONAL_DAYS)
    recheck_due = now - datetime.fromisoformat(meta["checked"]) > RECHECK_AFTER
    if recheck_due and last >= provisional and covered_end >= provisional:
        tail_start = max(provisional, covered_start)
    if tail_start is not None:
        ranges.append((tail_start, max(last, covered_end)))
    return ranges


def _updated_meta(meta, fetched, first, last, now) -> dict:
    stamp = now.isoformat()
    if meta is None:
        return {"start": first.isoformat(), "end": last.isoformat(), "checked": stamp, "refreshed": stamp}
    start = min(first, pd.Timestamp(meta["start"]))
    end = max(last, pd.Timestamp(meta["end"]))
    return {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "checked": stamp if fetched[-1][1] == end else meta["checked"],
        "refreshed": stamp if fetched == [(start, end)] else meta["refreshed"],
    }


def _replace_range(data, fetched: DailyValuesResult, start, end) -> pd.DataFrame:
    """Put newly fetched rows in place of saved ones, except where the fetch failed."""
    if data is None or data.empty:
        return fetched.data
    dates = _dates(data)
    keep = (dates < start) | (dates >= end + _DAY)
    for piece_start, piece_end in fetched.failed_ranges:
        keep |= (dates >= pd.Timestamp(piece_start)) & (dates < pd.Timestamp(piece_end) + _DAY)
    pieces = [piece for piece in (data[keep], fetched.data) if not piece.empty]
    return pd.concat(pieces).sort_index() if pieces else fetched.data


def _read(path: Path) -> Optional[Tuple[pd.DataFrame, dict]]:
    if not path.exists():
        return None
    try:
        table = pq.read_table(path)
        return table.to_pandas(), json.loads(table.schema.metadata[_META_KEY])
    except Exception as error:
        logger.warning(f"Ignoring unreadable saved series {path.name}: {error}")
        return None


def _write(path: Path, data: pd.DataFrame, meta: dict) -> None:
    table = pa.Table.from_pandas(data)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), _META_KEY: json.dumps(meta).encode()}
    )
    partial = path.with_suffix(f".{threading.get_ident()}.part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, partial)
        partial.replace(path)
    except OSError as error:
        logger.warning(f"Could not save {path.name}: {error}")
