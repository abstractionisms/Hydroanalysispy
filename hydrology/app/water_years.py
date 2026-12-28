"""
The one way to choose a period: water years, from what the gage really has.

A strip shows every water year of the record. The slider under it only reaches
over those years, and starts on a sensible period, so most people never touch it.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd
import streamlit as st

from hydrology.analysis.seasonal_context import water_year
from hydrology.app.shared import fetch_station, get_cached_site_info, show_chart
from hydrology.core import columns
from hydrology.visualization.interactive import record_strip

DEFAULT_YEARS = 30  # the span climate normals use
WHOLE_YEAR = 0.9
LONGEST_GAP = 2  # missing years that a period may still span


@dataclass(frozen=True)
class Period:
    """A run of water years. Water year 2026 is October 2025 to September 2026."""

    first: int
    last: int

    @property
    def start(self) -> str:
        return f"{self.first - 1}-10-01"

    @property
    def end(self) -> str:
        return min(pd.Timestamp(self.last, 9, 30), pd.Timestamp.now()).strftime("%Y-%m-%d")

    @property
    def years(self) -> int:
        return self.last - self.first + 1

    def __str__(self) -> str:
        return str(self.first) if self.first == self.last else f"{self.first} to {self.last}"


def full_record(site_id: str) -> pd.DataFrame:
    """Every day of a gage's record. Saved after the first load."""
    gage = get_cached_site_info(site_id)
    record, _ = fetch_station(site_id, f"{gage['first_year'] - 1}-10-01", pd.Timestamp.now().strftime("%Y-%m-%d"))
    return pd.DataFrame(columns=[columns.DISCHARGE]) if record is None else record


def yearly_summary(flow: pd.Series) -> pd.DataFrame:
    """
    Mean flow and share of days with data for each water year of a record.

    This year's share is of the days so far, but it is not complete until it ends.
    """
    flow = flow.dropna()
    if flow.empty:
        return pd.DataFrame(columns=["mean", "share", "complete"])
    groups = flow.groupby(water_year(flow.index))
    summary = pd.DataFrame({"mean": groups.mean(), "days": groups.size()})
    summary = summary.reindex(range(summary.index.min(), summary.index.max() + 1))
    this_year = pd.Timestamp.now().year + (pd.Timestamp.now().month >= 10)
    length = pd.Series(365.0, index=summary.index)
    if this_year in length.index:
        length[this_year] = max((pd.Timestamp.now() - pd.Timestamp(this_year - 1, 10, 1)).days, 1)
    days = summary.pop("days").fillna(0)
    summary["share"] = (days / length).clip(upper=1)
    summary["complete"] = days >= WHOLE_YEAR * 365
    return summary


def best_period(summaries: List[pd.DataFrame], years: int = DEFAULT_YEARS) -> Period:
    """
    The period to open on: the latest years that every gage has, up to ``years``.

    It does not reach back across a long gap, so a few shared years long ago do
    not stretch it.

    Gages that never overlap fall back to the years any of them has.
    """
    shared = pd.concat([s["share"] for s in summaries], axis=1).min(axis=1, skipna=False)
    good = shared.index[shared >= WHOLE_YEAR]
    if len(good) == 0:
        every = pd.concat([s["share"] for s in summaries], axis=1).max(axis=1)
        good = every.index[every > 0]
    first = last = int(good.max())
    for year in sorted((int(y) for y in good), reverse=True):
        if first - year > LONGEST_GAP + 1 or last - year >= years:
            break
        first = year
    return Period(first, last)


def limits(summaries: List[pd.DataFrame]) -> Tuple[int, int]:
    """First and last water year with any data at any of the gages."""
    present = [s.index[s["share"] > 0] for s in summaries]
    return int(min(p.min() for p in present)), int(max(p.max() for p in present))


def period_picker(site_ids: List[str], label: str = "Water years", key: str = "years", years: int = DEFAULT_YEARS,
                  default: Period = None, strip: bool = True) -> Period:
    """
    Strip of the record with a slider under it. Each gage keeps its own choice.

    Stops the page with a message when there is no discharge at all.
    """
    with st.spinner("Reading the record (longer the first time)..."):
        summaries = summaries_of(site_ids)
    if not summaries:
        st.warning("No daily discharge could be loaded for this gage.")
        st.stop()
    first, last = limits(list(summaries.values()))
    if first == last:
        return Period(first, last)

    key = f"{key}_{'_'.join(site_ids)}"
    opening = default or best_period(list(summaries.values()), years)
    low, high = st.session_state.get(key, (opening.first, opening.last))
    chosen = (min(max(low, first), last), max(min(high, last), first))
    st.session_state[key] = chosen
    if strip:
        names = {site: get_cached_site_info(site)["description"][:28] for site in summaries}
        show_chart(record_strip({names[site]: s for site, s in summaries.items()}, chosen), key=f"chart_strip_{key}", displayModeBar=False)
    low, high = st.slider(label, first, last, key=key, help="A water year runs from October to September and is "
                          "named after the year it ends in.")
    return Period(low, high)


def summaries_of(site_ids: List[str]) -> Dict[str, pd.DataFrame]:
    """Yearly summary of each gage that has discharge."""
    summaries = {site: yearly_summary(full_record(site)[columns.DISCHARGE]) for site in site_ids}
    return {site: summary for site, summary in summaries.items() if not summary.empty}
