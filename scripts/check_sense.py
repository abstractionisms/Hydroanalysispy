"""
Look for numbers that cannot be right, on many gages.

    python -m scripts.check_sense               # about 14 gages, spread over the list
    python -m scripts.check_sense --every 7     # about 120, an hour or two the first time
    python -m scripts.check_sense 12422500

A wrong number raises no error. These checks compare each result with a bound it
must obey, or with the same thing worked out another way. Every figure is drawn
too. "Look" marks something unusual that can be true, such as a spring that
carries more water than falls on its basin.
"""

import argparse
import logging
import sys
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydrology.analysis import baseflow, frequency, indicators, similar_years
from hydrology.analysis.peaks import split_peaks
from hydrology.analysis.seasonal_context import by_water_year, compare_year, usual_flow
from hydrology.app.plot_config import FIGURE_SETS, supported_plots
from hydrology.app.shared import process_site_data
from hydrology.app.water_years import yearly_summary
from hydrology.core import columns
from hydrology.data.basins import basin_outline, dams_in_basin
from hydrology.data.climate import climate_area
from hydrology.data.gages import load_gages
from hydrology.data.records import load_annual_peaks
from hydrology.data.snow import SNOW_WATER, load_snow
from hydrology.visualization.plots import PLOTS

EVERY = 60
START = "1981-10-01"
MM_PER_YEAR = 0.0283168 * 86400 * 365.25 / 1000  # cfs over km2 to mm a year


class DrawErrors(logging.Handler):
    """Plots log their errors and draw a placeholder, so listen for those."""

    def __init__(self):
        super().__init__(logging.ERROR)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def check_flow(flow: pd.Series):
    """(name, ok, detail) for statistics of daily flow."""
    by_year = flow.groupby(flow.index.year)
    whole = by_year.size() >= frequency.MIN_DAYS_PER_YEAR
    lows = frequency.annual_n_day_low_flow(flow)
    lows = lows[whole.reindex(lows.index)]
    # A week in early January reaches back into December
    floor = pd.concat([by_year.min(), flow.groupby((flow.index + pd.Timedelta(days=6)).year).min()], axis=1).min(axis=1)
    yield "7-day low lies between the day and the median", bool(
        ((lows >= floor[lows.index] - 1e-6) & (lows <= by_year.median()[lows.index] + 1e-6)).all()), ""

    result = frequency.low_flow_frequency(flow)
    if result and np.isfinite(result.get("7q10", np.nan)) and len(lows) >= 20:
        q10 = result["7q10"]
        yield "7Q10 is between zero and the median", 0 <= q10 <= flow.median() + 1e-6, f"{q10:.1f}"
        yield "look: 7Q10 is near the lowest tenth of years", not frequency.low_flow_fit_is_poor(result), (
            f"{q10:.1f} against {result['annual_mins']['7d_min'].quantile(0.1):.1f}")

    if (flow > 0).mean() > 0.95:
        parts = baseflow.lyne_hollick_filter(flow.clip(lower=0)).components["baseflow"].dropna()
        most = flow.reindex(parts.index).clip(lower=0)
        yield "baseflow never exceeds flow", bool((parts <= most + 1e-6).all() and (parts >= -1e-6).all()), ""

    index = indicators.calculate_sri(flow, [3]).iloc[:, 0].replace([np.inf, -np.inf], np.nan).dropna()
    if len(index) >= 120 and (flow > 0).mean() > 0.95:
        yield "look: runoff index is centered", abs(index.median()) < 0.4 and 0.5 < index.std() < 1.6, f"median {index.median():.2f}, sd {index.std():.2f}"

    table = by_water_year(flow)
    year = int(table.columns.max())
    usual = usual_flow(table, year)
    if usual is not None:
        yield "usual range is in order", bool((np.diff(usual.to_numpy(), axis=1) >= -1e-6).all()), ""
    summary = yearly_summary(flow)
    yield "yearly shares are shares", bool(summary["share"].between(0, 1).all()), ""


def check_peaks(site_id: str, flow: pd.Series):
    split = split_peaks(load_annual_peaks(site_id))
    for name, peaks in split.groups.items():
        values = peaks[columns.PEAK_DISCHARGE].to_numpy(float)
        table = frequency.estimate_return_periods(values)
        if table.empty:
            continue
        q = table.set_index("return_period")["flow_cfs"]
        rises = q.is_monotonic_increasing and values.min() <= q[2] <= values.max()
        yield f"floods rise with return period, {name}", rises, ""
        yield f"look: 100-year flood against the largest, {name}", 0.5 * values.max() <= q[100] <= 4 * values.max(), (
            f"{q[100]:,.0f} against {values.max():,.0f} in {len(values)} years")
        yield f"range holds the estimate, {name}", bool(
            ((table["lower_ci"] <= table["flow_cfs"] * 1.001) & (table["upper_ci"] >= table["flow_cfs"] * 0.999)).all()), ""
        largest_day = flow.groupby(flow.index.year + (flow.index.month >= 10)).max()
        both = pd.concat([peaks.set_index("water_year")[columns.PEAK_DISCHARGE].groupby(level=0).max(), largest_day], axis=1, keys=["peak", "day"]).dropna()
        if len(both):
            fits = (both["peak"] >= 0.9 * both["day"]).mean()
            yield f"look: annual peak is at least the highest day, {name}", fits > 0.9, f"{fits:.0%} of {len(both)} years"


def check_basin(site_id: str, lat: float, lon: float, flow: pd.Series, climate: pd.DataFrame):
    if climate is not None and not climate.empty:
        rain = climate[columns.PRECIPITATION].groupby(climate.index.year).sum()[climate.groupby(climate.index.year).size() >= 360]
        warmth = climate[columns.TEMPERATURE].mean()
        yield "precipitation is possible", rain.between(80, 7000).all(), f"{rain.min():,.0f} to {rain.max():,.0f} mm a year"
        yield "temperature is possible", -8 < warmth < 16, f"{warmth:.1f} C"
        area = climate_area(site_id, lat, lon)
        if area.is_basin and len(rain):
            both = flow.index.intersection(climate.index)
            runoff = flow[both].mean() * MM_PER_YEAR / (area.area_km2 * area.share_covered) * 1000 / 1000
            yield "look: runoff is less than precipitation", runoff < rain.mean(), f"{runoff:,.0f} of {rain.mean():,.0f} mm a year"
    outline = basin_outline(site_id, lat, lon)
    if outline is not None:
        large = [dam["storage_acre_ft"] for dam in dams_in_basin(outline) if (dam["storage_acre_ft"] or 0) >= 1000]
        repeated = len(large) - len(set(large))
        yield "look: no two large dams store exactly the same", repeated == 0, f"{repeated} repeated of {len(large)}"
    today = pd.Timestamp.now().date().isoformat()
    snow = load_snow(site_id, lat, lon, START, today).data
    precip = None if climate is None or climate.empty else by_water_year(climate[columns.PRECIPITATION])
    table = by_water_year(flow)
    depth = None
    if len(snow):
        depth = by_water_year(snow[SNOW_WATER])
        yield "snow water is possible", snow[SNOW_WATER].between(0, 5000).all(), f"up to {snow[SNOW_WATER].max():,.0f} mm"
        age = (pd.Timestamp.now().normalize() - snow.index[-1]).days
        yield "snow is up to date", age <= 7, f"{age} days old"
    year = int(table.columns.max())
    so_far = compare_year(table, precip, year, depth)
    if so_far:
        shares = [s for s in (so_far.flow_share, so_far.precip_share, so_far.snow_share) if s is not None]
        yield "look: this year's shares", all(0 <= s < 6 for s in shares), ", ".join(f"{s:.0%}" for s in shares)
    for when in (year - 3, year - 1):
        found = similar_years.find_similar(table, precip, depth, when, 183) if when in table else None
        if found:
            good = when not in found.years and len(set(found.years)) == similar_years.COUNT and (found.rest >= 0).all() and found.gain <= 1
            yield f"similar years for {when}", good, f"{found.rest.min():.0%} to {found.rest.max():.0%}"


def check_figures(site_id: str, data: dict):
    frame = data["df_q"]
    years = int(yearly_summary(frame[columns.DISCHARGE])["complete"].sum())
    listener = DrawErrors()
    loggers = [logging.getLogger(n) for n in logging.root.manager.loggerDict if n.startswith("hydrology")]
    for logger in loggers:
        logger.addHandler(listener)
    keys = supported_plots([k for keys in FIGURE_SETS.values() for k in keys], years, columns.STAGE in frame)
    empty = []
    for key in keys:
        if data["df_merged"] is None and "df_merged" in PLOTS[key].requires:
            continue
        fig, ax = plt.subplots()
        PLOTS[key].function(ax, **{k: data[k] for k in ("df_q", "df_merged", "analysis_results")}, config={})
        fig.canvas.draw()
        words = " ".join(t.get_text() for a in fig.axes for t in a.texts)
        if any(sign in words for sign in ("Data N/A", "Error", "Insufficient", "Need ", "Missing", "Could not")):
            empty.append(f"{key}: {' '.join(words.split())[:60]}")
        plt.close(fig)
    for logger in loggers:
        logger.removeHandler(listener)
    yield f"all {len(keys)} offered figures draw", not (empty or listener.messages), "; ".join(empty + listener.messages)[:300]


def check(gage: dict):
    site_id, lat, lon = gage["site_id"], gage["latitude"], gage["longitude"]
    data = process_site_data(site_id, lat, lon, START, pd.Timestamp.now().date().isoformat(), with_climate=True)
    if data is None:
        yield "has flow since 1981", False, ""
        return
    flow = data["df_q"][columns.DISCHARGE].dropna().tz_localize(None)
    merged = data["df_merged"]
    climate = None if merged is None else merged[[columns.PRECIPITATION, columns.TEMPERATURE]].tz_localize(None)
    yield from check_flow(flow)
    yield from check_peaks(site_id, flow)
    yield from check_basin(site_id, lat, lon, flow, climate)
    yield from check_figures(site_id, data)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gages", nargs="*")
    parser.add_argument("--every", type=int, default=EVERY, help="check one gage in this many")
    parser.add_argument("--first", type=int, default=3, help="where in the list to start")
    options = parser.parse_args()
    gages = load_gages()
    gages = gages[gages["site_id"].isin(options.gages)] if options.gages else gages.iloc[options.first::options.every]
    failed = looks = 0
    for gage in gages.to_dict("records"):
        name, started = f"{gage['site_id']} {gage['description'][:40]}", time.time()
        lines = []
        try:
            for what, good, detail in check(gage):
                if not good:
                    odd = what.startswith("look: ")
                    failed, looks = failed + (not odd), looks + odd
                    lines.append(f"{'Look' if odd else 'FAIL'}  {name}: {what.removeprefix('look: ')}\n      {detail}")
        except Exception as error:
            failed += 1
            lines.append(f"FAIL  {name}: stopped\n      {type(error).__name__}: {error}")
        print("\n".join(lines) or f"Pass  {name}", f"({time.time() - started:.0f} s)", flush=True)
    print(f"{len(gages)} gages, {failed} failed, {looks} to look at")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
