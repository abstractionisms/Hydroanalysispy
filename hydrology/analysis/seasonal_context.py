"""
One water year against the others, day by day.

Days are numbered 1 (October 1) to 365 (September 30). February 29 is left out
so that the same number is always the same date.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd

PERCENTILES = (10, 25, 50, 75, 90)
MIN_YEARS = 10
HALF_WINDOW_DAYS = 7
SNOW_SEASON_MM = 25  # with less snow water than this in a usual year, a share means nothing


def water_year(index: pd.DatetimeIndex) -> np.ndarray:
    """Water year of each day: October 2025 to September 2026 is 2026."""
    return np.asarray(index.year + (index.month >= 10))


def by_water_year(series: pd.Series) -> pd.DataFrame:
    """Table with one row per day of the water year and one column per year."""
    series = series.dropna()
    days = pd.DatetimeIndex(series.index).tz_localize(None).normalize()
    keep = ~((days.month == 2) & (days.day == 29))
    days, values = days[keep], series.to_numpy(dtype=float)[keep]
    leap_shift = days.is_leap_year & (days.month > 2)
    day = (days.dayofyear - leap_shift - 274) % 365 + 1
    table = pd.DataFrame({"day": day, "year": water_year(days), "value": values})
    return table.pivot_table(index="day", columns="year", values="value").reindex(range(1, 366))


def day_date(day: int, year: int) -> pd.Timestamp:
    """Calendar date of a day number in a water year."""
    plain = pd.Timestamp(2000, 10, 1) + pd.Timedelta(days=int(day) - 1)  # no leap day in this one
    return pd.Timestamp(year - 1 if plain.month >= 10 else year, plain.month, plain.day)


def usual_flow(table: pd.DataFrame, year: int) -> Optional[pd.DataFrame]:
    """
    Percentiles of flow for each day from the other years.

    Each day pools the days within a week of it, so one storm does not shape
    the range. Returns None with fewer than ten other years.
    """
    others = table.drop(columns=year, errors="ignore")
    others = others.loc[:, others.notna().sum() >= 300]
    if others.shape[1] < MIN_YEARS:
        return None
    values = others.to_numpy()
    rows = {
        day: np.nanpercentile(
            values[np.arange(day - 1 - HALF_WINDOW_DAYS, day + HALF_WINDOW_DAYS) % 365], PERCENTILES)
        for day in range(1, 366)
    }
    return pd.DataFrame.from_dict(rows, orient="index", columns=[f"p{p}" for p in PERCENTILES])


def usual_total(table: pd.DataFrame, year: int) -> Optional[pd.DataFrame]:
    """
    Percentiles of the running total since October 1, from complete other years.
    """
    others = table.drop(columns=year, errors="ignore")
    others = others.loc[:, others.notna().sum() == 365]
    if others.shape[1] < MIN_YEARS:
        return None
    totals = np.nanpercentile(others.cumsum().to_numpy(), PERCENTILES, axis=1).T
    return pd.DataFrame(totals, index=others.index, columns=[f"p{p}" for p in PERCENTILES])


@dataclass
class YearSoFar:
    """How one water year compares up to its last day with data."""

    day: int
    flow_share: Optional[float]    # volume since October 1 over the median of other years
    precip_share: Optional[float]  # precipitation since October 1 over the median of other years
    usually_dry: bool = False      # most other years had no flow by this day, so a share means nothing
    snow_share: Optional[float] = None  # snow water on the day over the median of other years


def compare_year(flow: pd.DataFrame, precip: Optional[pd.DataFrame], year: int,
                 snow: Optional[pd.DataFrame] = None) -> Optional[YearSoFar]:
    """Totals since October 1, and snow on the day, as a share of the usual by the same day."""
    if year not in flow or flow[year].notna().sum() == 0:
        return None
    day = int(flow[year].last_valid_index())
    share, usual = _share(flow, year, day)
    return YearSoFar(day, share, None if precip is None else _share(precip, year, day)[0], usual == 0,
                     None if snow is None else _snow_share(snow, year, day))


def snow_on(snow: pd.DataFrame, day: int) -> pd.Series:
    """Snow water of each year on a day, or up to three days before when it is late."""
    return snow.loc[max(1, day - 3):day].ffill().iloc[-1]


def _snow_share(snow: pd.DataFrame, year: int, day: int) -> Optional[float]:
    depth = snow_on(snow, day).dropna()
    others = depth.drop(year, errors="ignore")
    if year not in depth or len(others) < MIN_YEARS or others.median() < SNOW_SEASON_MM:
        return None
    return float(depth[year] / others.median())


def _share(table: pd.DataFrame, year: int, day: int) -> Tuple[Optional[float], Optional[float]]:
    """(share, usual total) up to a day, using only the days this year has."""
    if year not in table:
        return None, None
    present = table[year].loc[:day].dropna().index
    if len(present) < 0.9 * day or len(present) == 0:
        return None, None
    others = table.drop(columns=year).loc[present].dropna(axis=1)
    if others.shape[1] < MIN_YEARS:
        return None, None
    usual = float(others.sum().median())
    return (float(table.loc[present, year].sum()) / usual if usual > 0 else None), usual


def describe_year(so_far: YearSoFar, year: int) -> str:
    """Flow and precipitation since October 1, and mountain snow, in plain words."""
    flow, precip, snow = so_far.flow_share, so_far.precip_share, so_far.snow_share
    held = "" if snow is None else f" Mountain snow holds **{snow:.0%}** of its usual water for the date."
    if so_far.usually_dry:
        rain = "" if precip is None else f" Its basin received **{precip:.0%}** of its usual precipitation since October 1."
        return "In most years this river has carried no water by this date, so a share of usual means nothing here." + rain + held
    if flow is None:
        return "There are too few complete years to say what is usual here." + held
    upto = day_date(so_far.day, year)
    text = f"From October 1 to {upto:%B} {upto.day}, {upto.year} the river carried **{flow:.0%}** of its usual volume"
    if precip is None:
        return text + "." + held
    text += f", and its basin received **{precip:.0%}** of its usual precipitation." + held
    if flow < 0.75 and precip > 0.9:
        text += " That is less flow than the precipitation suggests. "
        if snow is not None and snow >= 1:
            text += "Snow is a likely reason: the water is still in the mountains and would come as it melts."
        else:
            text += "Common reasons: " + ("it is still held as snow, " if snow is None else "") + (
                "it is refilling dry ground, or water is stored or diverted upstream.")
    elif flow > 1.25 and precip < 1.1:
        text += " That is more flow than the precipitation suggests. "
        if snow is not None and snow < 0.75:
            text += "Snow is a likely reason: more than usual fell as rain or has already melted."
        else:
            text += "Common reasons: snowmelt, warm storms, wet ground from the year before, or releases upstream."
    elif flow < 0.75:
        text += " The low flow goes with a dry season."
    elif flow > 1.25:
        text += " The high flow goes with a wet season."
    return text
