"""
How well a gage's rating holds, judged by flows measured by hand.

Channels scour, fill, and grow weeds, so a rating drifts. On 13 Northwest gages
one curve through every measurement since 1995 missed the next measurement by
23% on average; a curve through the latest 20 missed it by 10%. Fitting two
segments did not improve on that, so there is one.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ..core import columns
from ..data.ratings import OfficialRating
from .stage_discharge import evaluate_rating_params

RECENT = 20             # measurements a curve is fitted to
MIN_MEASUREMENTS = 10
DAILY_CURVE_DAYS = 365  # without measurements; on 58 Ecology gages one curve missed by 7.5% over a year, 20% over ten
LARGEST_MISS = 15       # percent; beyond this the channel moved too much for one curve
POWERS = (0.5, 5)        # a fit that ends on either limit has no physical meaning
OUTLIER = 0.06          # misses beyond about 6% count for less and less
# What USGS means by each grade
GRADE_ERROR = {"Excellent": 2, "Good": 5, "Fair": 8, "Poor": 12}


def fit_recent(measurements: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """
    Q = A (H - H0)^B through the latest measurements, in percent and resistant to outliers.

    Returns the same keys as fit_best_rating_curve(), or None with too
    few measurements, or when the channel moved so much that one curve does not fit.
    """
    recent = usable(measurements).tail(RECENT)
    if len(recent) < MIN_MEASUREMENTS:
        return None
    stage, flow = recent[columns.STAGE].to_numpy(), np.log(recent[columns.DISCHARGE].to_numpy())
    low, span = stage.min(), max(np.ptp(stage), 0.3)
    best = None
    for depth in (0.05, 0.3, 1, 3):
        start = low - 0.5 * depth * span - 0.01
        height = np.log(stage - start)
        slope = np.clip(np.polyfit(height, flow, 1)[0], 0.6, 4.5)
        level = np.clip(np.mean(flow - slope * height), -59, 59)
        found = least_squares(
            lambda p: p[0] + p[1] * np.log(stage - p[2]) - flow, [level, slope, start],
            bounds=([-60, POWERS[0], low - 6 * span - 3], [60, POWERS[1], low - 1e-3]), loss="soft_l1", f_scale=OUTLIER, x_scale="jac")
        if best is None or found.cost < best.cost:
            best = found
    scale, power, zero = float(np.exp(best.x[0])), float(best.x[1]), float(best.x[2])
    scored = evaluate_rating_params(recent[columns.STAGE], recent[columns.DISCHARGE], scale, power, zero)
    if scored["mdape"] > LARGEST_MISS or min(abs(power - limit) for limit in POWERS) < 0.01:
        return None
    return {**scored, "model": "offset_powerlaw", "equation": scored["equation"].replace("− -", "+ ")}


def usable(measurements: pd.DataFrame) -> pd.DataFrame:
    """Measurements a rating applies to: flowing water, no ice."""
    ice = measurements["condition"].fillna("").str.startswith("Ice")
    return measurements[(measurements[columns.DISCHARGE] > 0) & ~ice]


def departures(measurements: pd.DataFrame, rating: OfficialRating) -> pd.Series:
    """
    Each measured flow against the base rating at the same stage, as a share: 0.1 is 10% more.

    The base rating leaves out today's shift. The shift is set from the newest
    measurements, so with it they would agree by design, and older ones would
    carry a shift that was never theirs.
    """
    table = rating.table[rating.table["flow_cfs"] > 0]
    rated = np.interp(measurements[columns.STAGE], table["stage_ft"] + table["shift_ft"], table["flow_cfs"],
                      left=np.nan, right=np.nan)
    return pd.Series(measurements[columns.DISCHARGE].to_numpy() / rated - 1, index=measurements.index)


@dataclass
class RatingHealth:
    """The state of a rating in a few numbers."""

    checked: int               # latest measurements compared, up to ten
    typical: Optional[float]   # their median distance from the rating, as a share
    within: int                # how many agree within the measurement's own error
    latest: Optional[float]    # the newest one's departure
    latest_date: Optional[pd.Timestamp]
    highest: float             # largest flow ever measured
    highest_date: pd.Timestamp


def rating_health(measurements: pd.DataFrame, rating: OfficialRating) -> RatingHealth:
    """Compare the latest measurements since the rating began with the rating."""
    flowing = usable(measurements)
    since = flowing[flowing.index >= rating.since].tail(10)
    gap = departures(since, rating)
    known = gap.notna().to_numpy()
    since, gap = since[known], gap[known]
    error = since["quality"].map(GRADE_ERROR).fillna(GRADE_ERROR["Fair"]).to_numpy(dtype=float) / 100
    top = int(np.argmax(measurements[columns.DISCHARGE].to_numpy()))
    return RatingHealth(
        checked=len(gap), typical=float(gap.abs().median()) if len(gap) else None,
        within=int((gap.abs().to_numpy() <= error).sum()),
        latest=float(gap.iloc[-1]) if len(gap) else None, latest_date=gap.index[-1] if len(gap) else None,
        highest=float(measurements[columns.DISCHARGE].iloc[top]), highest_date=measurements.index[top],
    )


def describe_health(health: RatingHealth, rating: OfficialRating, peaks: Optional[pd.Series] = None) -> str:
    """The rating's state in plain words. ``peaks`` are annual peak flows."""
    text = f"**Rating {rating.number}**, in use since {_date(rating.since)}. "
    if health.checked == 0:
        text += "It has not been checked by a measurement yet."
    else:
        many = f"the latest {health.checked} measurements were" if health.checked > 1 else "the one measurement was"
        text += (f"Since then, {many} typically **{health.typical:.0%}** from it before any shift, and {health.within} of {health.checked} "
                 f"agreed within the measurement's own error. The newest, on {_date(health.latest_date)}, was {health.latest:+.0%}.")
        if health.typical > 0.1:
            text += (" So this site leans on shifts: weeds, debris, scour, or fill move the rating, and the hydrographer corrects "
                     "for it. Low flows show the largest percentages.")
    text += f"\n\nThe highest flow ever measured by hand is **{health.highest:,.0f} cfs**, on {_date(health.highest_date)}."
    if peaks is not None and len(peaks):
        above = int((peaks > health.highest * 1.05).sum())
        if above:
            text += (f" **{above} of {len(peaks)} annual peaks {'is' if above == 1 else 'are'} higher.** Flows that high come from extending the rating or from indirect "
                     "methods, so the largest floods here are less certain.")
        else:
            text += " That covers the annual peaks on record, so its floods rest on real measurements."
    return text


def _date(day: pd.Timestamp) -> str:
    return f"{day:%B} {day.day}, {day.year}"
