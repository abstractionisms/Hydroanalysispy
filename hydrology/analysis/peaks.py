"""
Which annual peaks belong in one flood estimate.

A dam or diversion changes a river's floods, so peaks from before and after it
do not describe the same river. USGS marks each peak. As in its PeakFQ program:

- dam failures are always left out
- peaks known to be affected by regulation, diversion, or urban growth are left
  out unless asked for
- peaks affected "to unknown degree" stay in, and are counted for the reader
"""

from dataclasses import dataclass
from typing import Dict

import pandas as pd

from ..core import columns

MIN_PEAKS = 10
CHANGED = {"REGULATED", "URBAN"}
NEVER = {"DAMFAILURE"}
UNKNOWN = "UNKNOWNREGULATION"

NATURAL, REGULATED, ALL = "Not regulated", "Regulated", "All peaks"


@dataclass
class PeakGroups:
    """Annual peaks split by what USGS says about them."""

    groups: Dict[str, pd.DataFrame]  # by NATURAL, REGULATED, ALL; only those large enough to fit
    default: str                     # NATURAL when it is large enough
    unknown: int                     # peaks affected to an unknown degree
    dam_failures: int                # peaks never used


def split_peaks(peaks: pd.DataFrame) -> PeakGroups:
    """Sort the peaks with flow into groups. ``groups`` is empty with fewer than ten."""
    if peaks is None or peaks.empty:
        return PeakGroups({}, ALL, 0, 0)
    peaks = peaks[peaks[columns.PEAK_DISCHARGE] > 0]
    codes = peaks["qualifier"].fillna("") if "qualifier" in peaks else pd.Series("", index=peaks.index)
    codes = codes.map(lambda text: set(text.split(", ")))
    failed = codes.map(lambda found: bool(found & NEVER))
    changed = codes.map(lambda found: bool(found & CHANGED))
    usable = peaks[~failed]
    parts = {NATURAL: peaks[~failed & ~changed], REGULATED: peaks[~failed & changed], ALL: usable}
    if parts[NATURAL].empty or parts[REGULATED].empty:  # nothing to choose between
        parts = {ALL if parts[REGULATED].empty else REGULATED: usable}
    groups = {name: part for name, part in parts.items() if len(part) >= MIN_PEAKS}
    default = next(iter(groups), ALL)
    if NATURAL not in groups and ALL in groups and REGULATED in groups:
        default = REGULATED
    return PeakGroups(groups, default, int(codes.map(lambda found: UNKNOWN in found).sum()), int(failed.sum()))


def describe_group(split: PeakGroups, name: str) -> str:
    """What a flood estimate from one group stands for."""
    part = split.groups[name]
    years = f"{len(part)} annual peaks, {int(part['water_year'].min())} to {int(part['water_year'].max())}"
    if name == NATURAL:
        after = split.groups.get(REGULATED)
        last = int(part["water_year"].max())
        text = f"**The river without dams.** {years}. Peaks changed by dams, diversions, or urban growth are left out."
        if after is not None and int(after["water_year"].max()) > last:
            text += f" The river has been regulated since, so this is not today's flood risk. See \"{REGULATED}\" for that."
    elif name == REGULATED:
        text = (f"**The river as people run it.** {years}, all changed by dams, diversions, or urban growth. "
                "The estimate holds only while operations stay the same.")
    elif REGULATED in split.groups or NATURAL in split.groups:
        text = f"**Two rivers in one.** {years}, from before and after regulation. Mixing them can mislead."
    else:
        text = f"{years}." + (" USGS marks none as changed by dams or diversions." if "qualifier" in part else "")
    if split.unknown and name != REGULATED:
        count = int(part["qualifier"].fillna("").str.contains(UNKNOWN).sum())
        if count:
            text += f" For {count} of them, USGS notes an unknown degree of regulation."
    if split.dam_failures:
        text += f" {split.dam_failures} dam-failure peak{'s' if split.dam_failures > 1 else ''} left out."
    return text
