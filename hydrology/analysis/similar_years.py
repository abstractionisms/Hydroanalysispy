"""
Past water years that stood where this one stands now, and how they ended.

Years are matched on what is known on the day: recent flow, flow and
precipitation since October 1, and mountain snow. Each is compared by rank, and
counts for more where it has gone with the flow that followed on this river.

Every past year is also put through the same steps, picking from the others. That shows
whether similar years came closer than simply expecting the usual, which
depends on the river and the date: often not in fall, clearly in spring where
snow feeds the river.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from .seasonal_context import SNOW_SEASON_MM, day_date, snow_on

COUNT = 7
MIN_YEARS = 20
FIRST_YEAR = 1982       # basin precipitation starts in 1981
RECENT_DAYS = 14
HELPS, HELPS_A_LOT = 0.12, 0.25  # with random numbers, luck alone reaches 0.05 to 0.13 one time in twenty
WHOLE = 0.95           # part of the days a total needs
FIRST_DAY, LAST_DAY = 32, 305  # November 1 to August 1

SIGNALS = {
    "recent": "2 weeks",
    "volume": "Flow",
    "precip": "Precip",
    "snow": "Snow",
}


@dataclass
class SimilarYears:
    """The closest years on one day, best match first, and what followed."""

    year: int
    day: int
    years: List[int]
    rest: pd.Series           # flow volume after the day as a share of usual, by year, for ``years``
    actual: Optional[float]   # the same for the year itself, once it is over
    signals: pd.DataFrame     # share of usual on the day, by year, for ``years`` and the year itself
    pool: int                 # past years searched
    gain: float               # how much closer than the usual the picks came in past years


def find_similar(flow: pd.DataFrame, precip: Optional[pd.DataFrame], snow: Optional[pd.DataFrame],
                 year: int, day: int) -> Optional[SimilarYears]:
    """
    The seven past years most like ``year`` on a day of the water year.

    Tables come from seasonal_context.by_water_year(). Returns None when fewer
    than twenty whole years can be compared, or the river is usually dry after the day.
    """
    known = _signals(flow, precip, snow, day)
    if year not in known.index:
        return None
    known = known[known.columns[known.loc[year].notna()]]
    after = _total(flow.loc[day + 1:])
    pool = known.dropna().index.intersection(after.dropna().index).drop(year, errors="ignore")
    if known.empty or len(pool) < MIN_YEARS or not after[pool].median() > 0:
        return None

    ranks = known.loc[[*pool, year]].rank(pct=True).to_numpy()
    outcome = after[pool].to_numpy()
    nearest = _nearest(ranks[:-1], outcome, ranks[-1])
    picks = [int(y) for y in pool[nearest]]
    usual = np.median(outcome)
    return SimilarYears(
        year=year, day=day, years=picks, rest=after[picks] / usual,
        actual=float(after[year] / usual) if pd.notna(after.get(year)) else None,
        signals=known.loc[[year, *picks]] / known.loc[pool].median().replace(0, np.nan),
        pool=len(pool), gain=_gain(ranks[:-1], outcome),
    )


def describe_similar(found: SimilarYears) -> str:
    """The answer in plain words, then how far to trust it."""
    when = day_date(found.day, found.year)
    low, middle, high = found.rest.quantile([0.0, 0.5, 1.0])
    text = (f"The {len(found.years)} years most like {found.year} on {when:%B} {when.day} went on to carry "
            f"**{low:.0%} to {high:.0%}** of the usual flow from there to the end of September. "
            f"The middle one carried **{middle:.0%}**.")
    if found.actual is not None:
        text += f" {found.year} itself carried **{found.actual:.0%}**."
    return text


def describe_trust(found: SimilarYears) -> str:
    """What the same steps would have done in past years."""
    when = day_date(found.day, found.year)
    tested = f"Tested on {found.pool} past years from {when:%B} {when.day}"
    if found.gain >= HELPS_A_LOT:
        return f"**Worth watching.** {tested}, similar years came {found.gain:.0%} closer to what happened than expecting a usual year."
    if found.gain >= HELPS:
        return f"**A small help.** {tested}, similar years came {found.gain:.0%} closer to what happened than expecting a usual year."
    return (f"**Not a forecast on this date.** {tested}, similar years were not clearly closer to what happened than "
            "expecting a usual year. Read them as history.")


def _signals(flow, precip, snow, day: int) -> pd.DataFrame:
    """What is known on the day, one row per year. A missing signal is NaN."""
    table = pd.DataFrame({
        "recent": _total(flow.loc[max(1, day - RECENT_DAYS + 1):day]),
        "volume": _total(flow.loc[:day]),
    })
    if precip is not None:
        table["precip"] = _total(precip.loc[:day])
    if snow is not None:
        depth = snow_on(snow, day)
        if depth.median() >= SNOW_SEASON_MM:
            table["snow"] = depth
    return table


def _total(part: pd.DataFrame) -> pd.Series:
    """Total per year, scaled for the few days a year may miss."""
    return (part.mean() * len(part)).where(part.notna().mean() >= WHOLE - 1 / len(part))


def _nearest(ranks: np.ndarray, outcome: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Positions of the closest years, best first."""
    order = pd.Series(outcome).rank().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        link = [np.corrcoef(column, order)[0, 1] for column in ranks.T]
    weight = np.nan_to_num(np.square(link)) + 0.01
    distance = np.square(ranks - target) @ weight
    return np.argsort(distance, kind="stable")[:COUNT]


def _gain(ranks: np.ndarray, outcome: np.ndarray) -> float:
    """Leave each year out: 1 minus the picks' error over the error of the median year."""
    picked = usual = 0.0
    for i in range(len(outcome)):
        others = np.arange(len(outcome)) != i
        nearest = _nearest(ranks[others], outcome[others], ranks[i])
        picked += abs(np.median(outcome[others][nearest]) - outcome[i])
        usual += abs(np.median(outcome[others]) - outcome[i])
    return 1 - picked / usual if usual > 0 else 0.0
