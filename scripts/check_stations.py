"""
Check the analysis code against real gages with very different behaviour.

Unit tests use small made-up series. This script downloads real records and
compares results with values recomputed here by a separate, simpler route.
It needs the network and takes a few minutes, so it is not part of pytest.

    python -m scripts.check_stations                  # every station
    python -m scripts.check_stations 12422500 35B150  # chosen stations
    python -m scripts.check_stations --report docs/validation/station-checks.md

Exit code 1 means at least one check failed.
"""

import argparse
import io
import logging
import os
import sys
import time
import warnings
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy import stats

from hydrology.analysis import baseflow, frequency
from hydrology.analysis.seasonal_context import by_water_year
from hydrology.core import columns
from hydrology.data import ecology_datastream as ecology
from hydrology.data import usgs
from hydrology.data.ecology_export import load_ecology_daily
from hydrology.data.records import load_daily_values, load_stage
from hydrology.visualization import interactive
from hydrology.visualization.plots import PLOTS

USGS_STATIONS = {
    "12422500": "Spokane River: long record, regulated",
    "12424000": "Hangman Creek: flashy, very low summers",
    "14105700": "Columbia at The Dalles: very large",
    "14211720": "Willamette at Portland: tidal, reverses",
    "14091500": "Metolius: spring-fed, steady",
    "12041200": "Hoh: coastal rain and snow",
    "13317000": "Salmon at White Bird: free-flowing snowmelt",
    "13132500": "Big Lost near Arco: dries up",
    "12465000": "Crab Creek at Irby: semi-arid, near zero",
    "14206900": "Fanno Creek: small urban basin",
    "12438905": "Ninemile Creek: short record",
    "10396000": "Donner und Blitzen: high desert",
}

ECOLOGY_STATIONS = {
    "35B150": "Tucannon near Marengo: active, long record",
    "18A050": "Dungeness near mouth: snowmelt",
    "32A090": "Walla Walla at McDonald Rd: years missing",
    "45J070": "Nason Creek: ice-affected winters",
    "23C070": "NF Newaukum: missing days stored as 0.00",
    "35M100": "Deadman Creek: small, idle since 2025",
    "01A140": "Nooksack above Middle Fork: retired 2010",
}

# Checked by hand and accepted. These still print, so they are not forgotten.
KNOWN_LIMITS = {
    ("12465000", "flood models plausible"):
        "GEV is a correct best fit but unstable on this heavy-tailed record; prefer LP3",
    ("14091500", "runoff is less than basin precipitation"):
        "The Metolius is fed by springs that drain land outside its surface basin",
    ("32A090", "matches Ecology yearly files"):
        "The export and the November 2026 files differ here; the export is the newer source",
}

START, END = "1990-01-01", "2025-12-31"


class ErrorLog(logging.Handler):
    """Plot functions log errors and draw a placeholder; collect them here."""

    def __init__(self):
        super().__init__(logging.ERROR)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def usgs_csv(collection, site_id, **filters):
    """USGS data as CSV. The app reads JSON, so this is a separate route."""
    reply = requests.get(
        f"https://api.waterdata.usgs.gov/ogcapi/v1/collections/{collection}/items", timeout=120,
        params={"f": "csv", "limit": 50000, "monitoring_location_id": f"USGS-{site_id}",
                "skipGeometry": "true", **filters},
        headers={"X-Api-Key": os.environ["API_USGS_PAT"]} if os.environ.get("API_USGS_PAT") else {},
    )
    reply.raise_for_status()
    return pd.read_csv(io.StringIO(reply.text))


def reference_usgs_daily(site_id):
    table = usgs_csv("daily", site_id, parameter_code="00060", statistic_id="00003", time=f"{START}/{END}")
    return table.dropna(subset=["value"]).set_index(pd.to_datetime(table["time"]))["value"].sort_index()


def reference_seven_day_lows(flow):
    """Lowest 7-day average per calendar year, one explicit window at a time."""
    by_day = {stamp.date(): value for stamp, value in flow.dropna().items()}
    lows = {}
    for day in by_day:
        window = [by_day.get(day - timedelta(days=back)) for back in range(7)]
        if None not in window:
            lows[day.year] = min(lows.get(day.year, np.inf), sum(window) / 7)
    return pd.Series(lows).sort_index()


def check_analysis(flow):
    """Checks that apply to any daily discharge series."""
    results = []
    lows = frequency.annual_n_day_low_flow(flow, 7).sort_index()
    reference = reference_seven_day_lows(flow)
    results.append(("7-day lows match", len(lows) == len(reference) and np.allclose(lows, reference),
                    f"{len(lows)} years, lowest {lows.min():,.1f} cfs" if len(lows) else "no full weeks"))

    whole_years = frequency.low_flow_frequency(flow)
    if whole_years and len(whole_years["annual_mins"]) >= 10:
        yearly = whole_years["annual_mins"]["7d_min"]
        observed, estimate = yearly.quantile(0.1), whole_years["7q10"]
        close = estimate == 0 if (yearly <= 0).mean() >= 0.1 else 0.3 * observed < estimate < 3 * observed
        results.append(("7Q10 near the observed 1-in-10 low", close,
                        f"{estimate:.2f} against {observed:.2f} cfs"))

    annual_peaks = flow.resample("YE").max().dropna()
    annual_peaks = annual_peaks[annual_peaks > 0].to_numpy()
    if len(annual_peaks) >= 10:
        logs = np.log10(annual_peaks)
        expected = 10 ** (logs.mean() + logs.std(ddof=1)
                          * stats.pearson3.ppf(0.99, stats.skew(logs, bias=False)))
        fits = frequency.fit_flood_frequency(annual_peaks)
        q100 = {name: fit.quantiles[100] for name, fit in fits.items()}
        results.append(("LP3 matches", np.isclose(q100.get("lp3", np.nan), expected), f"{expected:,.0f} cfs"))
        sane = len(q100) == 3 and all(0.5 < q / annual_peaks.max() < 6 for q in q100.values())
        results.append(("flood models plausible", sane,
                        ", ".join(f"{name} {q:,.0f}" for name, q in q100.items())))

    if (flow.dropna() > 0).any():
        bfi = [baseflow.lyne_hollick_filter(flow, passes=n).bfi for n in (1, 3)]
        results.append(("baseflow index valid", 0 <= bfi[1] <= bfi[0] <= 1, f"{bfi[1]:.2f}"))
    return results


def check_plots(frame, climate=None):
    """Draw every single-site plot and interactive chart; none may error."""
    log = ErrorLog()
    loggers = [logging.getLogger(name) for name in logging.root.manager.loggerDict
               if name.startswith("hydrology")]
    for logger in loggers:
        logger.addHandler(log)
    failures = []
    data = {"df_q": frame}
    if climate is not None:
        data["df_merged"] = pd.merge(frame, climate, left_index=True, right_index=True)
    drawn = 0
    for key, spec in PLOTS.items():
        if spec.category == "reach" or not set(spec.requires) <= {*data, "analysis_results"}:
            continue
        fig, ax = plt.subplots()
        try:
            spec.function(ax, **data, config={})
            fig.canvas.draw()
            drawn += 1
        except Exception as error:
            failures.append(f"{key}: {error}")
        plt.close(fig)
    for chart in (interactive.interactive_hydrograph, interactive.interactive_fdc,
                  interactive.raster_hydrograph):
        try:
            chart(frame, discharge_col=columns.DISCHARGE)
            drawn += 1
        except Exception as error:
            failures.append(f"{chart.__name__}: {error}")
    try:
        flow = by_water_year(frame[columns.DISCHARGE])
        precip = None if climate is None else by_water_year(climate[columns.PRECIPITATION])
        interactive.water_year_figure(flow, precip, flow.columns[-1])
        drawn += 1
    except Exception as error:
        failures.append(f"water_year_figure: {error}")
    for logger in loggers:
        logger.removeHandler(log)
    failures += log.messages
    return [("plots draw", not failures, "; ".join(failures)[:300] or f"{drawn} drawn")]


def check_usgs(site_id):
    from hydrology.core.timezone import ensure_utc
    from hydrology.data.climate import climate_area, load_climate
    from hydrology.data.inventory import get_site_info

    result = load_daily_values(site_id, START, END)
    loaded = result.data.rename(columns={"value": columns.DISCHARGE})  # keeps the status column
    reference = reference_usgs_daily(site_id)
    results = [("nothing failed to load", not result.failed_ranges, str(result.failed_ranges or "complete"))]
    same = loaded is not None and loaded.index.equals(reference.index) and np.allclose(
        loaded[columns.DISCHARGE], reference)
    lost = len(reference) - (0 if loaded is None else len(loaded))
    results.append(("matches USGS daily values", same,
                    f"{len(reference):,} days" + (f", {lost:,} dropped" if lost else "")))
    if loaded is None or loaded.empty:
        return results

    peaks = usgs.fetch_peak_streamflow(site_id)
    raw = usgs_csv("peaks", site_id)
    with_flow = raw[(raw["parameter_code"].astype(int) == 60) & raw["value"].notna()]
    years_known = peaks.empty or peaks["water_year"].notna().all()
    results.append(("annual peaks match", len(peaks) == len(with_flow) and years_known,
                    f"{len(peaks)} of {len(with_flow)} peaks"))

    first = date.today() - timedelta(days=25)
    window = {"start_date": first.isoformat(), "end_date": (first + timedelta(days=6)).isoformat()}
    means = usgs.fetch_instantaneous_values(site_id, **window)["value"]
    official = usgs.fetch_daily_values(site_id, **window)["value"]
    both = pd.concat([means, official], axis=1, keys=["iv", "dv"]).dropna()
    if len(both):
        gap = ((both.iv - both.dv).abs() / both.dv.abs().clip(lower=1)).median()
        results.append(("15-minute data averages to USGS daily", gap < 0.03, f"median gap {gap:.1%}"))

    info = get_site_info(site_id)
    place = site_id, float(info["latitude"]), float(info["longitude"])
    climate = load_climate(*place, "2015-01-01", END).data
    area = climate_area(*place)
    if area.is_basin:
        flow = loaded.loc["2015":, columns.DISCHARGE].mean()
        runoff = flow * 0.0283168 * 86400 * 365.25 / (area.area_km2 * area.share_covered * 1e6) * 1000
        rain = climate[columns.PRECIPITATION].mean() * 365.25
        results.append(("runoff is less than basin precipitation", runoff < rain,
                        f"{runoff:,.0f} of {rain:,.0f} mm a year"))
    stage = load_stage(site_id, "2023-01-01", END)
    frame = loaded if stage is None else loaded.join(stage)
    results += check_analysis(loaded[columns.DISCHARGE])
    results += check_plots(ensure_utc(frame), ensure_utc(climate))
    return results


def check_ecology(code):
    """Compare the export service with Ecology's own yearly daily files."""
    start, end = "2003-10-01", date.today().isoformat()
    index = ecology.read_index(code) or ecology.refresh_published_years(code)
    years = index["discharge_years"][-8:]
    queue = ecology.pending_downloads(code, years, ecology.DISCHARGE_SUFFIX)
    ecology.download_queue(code, queue, limit=len(queue), pause_seconds=1)
    files = ecology.load_cached_series(code, date(years[0] - 1, 10, 1), date.today())
    files = files[columns.DISCHARGE].dropna().tz_localize(None)

    try:
        result = load_ecology_daily(code, start, end)
    except ecology.EcologyDataError:  # not in the export; the app uses the files too
        frame = files.to_frame().tz_localize(None)
        results = [("yearly files used, no export", len(frame) > 0, f"{len(frame):,} days")]
        return results + check_analysis(frame[columns.DISCHARGE]) + check_plots(frame)
    frame = result.data
    results = [("nothing failed to load", not result.failed_ranges, str(result.failed_ranges or "complete"))]
    both = pd.concat([frame[columns.DISCHARGE], files], axis=1, keys=["export", "files"]).dropna()
    gap = ((both.export - both.files).abs() / both.files.clip(lower=1)).median()
    results.append(("matches Ecology yearly files", len(both) > 0 and gap < 0.01,
                    f"{len(both):,} shared days, median gap {gap:.1%}"))
    found = len(both) / len(files)
    results.append(("covers the yearly files", found > 0.95, f"{found:.0%} of {len(files):,} file days"))
    return results + check_analysis(frame[columns.DISCHARGE].dropna()) + check_plots(frame)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stations", nargs="*", help="USGS or Ecology station ids")
    parser.add_argument("--report", type=Path, help="write a Markdown report here")
    options = parser.parse_args(arguments)
    warnings.simplefilter("ignore")
    for name in list(logging.root.manager.loggerDict):
        if name.startswith("hydrology"):
            for handler in logging.getLogger(name).handlers:
                handler.setLevel(logging.CRITICAL)

    stations = {**USGS_STATIONS, **ECOLOGY_STATIONS}
    chosen = options.stations or list(stations)
    lines, failed = [], 0
    for station in chosen:
        started = time.time()
        check = check_usgs if station.isdigit() and len(station) >= 8 else check_ecology
        try:
            results = check(station)
        except Exception as error:
            results = [("ran to the end", False, f"{type(error).__name__}: {error}")]
        print(f"\n{station}  {stations.get(station, '')}  ({time.time() - started:.0f} s)")
        lines += [f"\n### {station}: {stations.get(station, '')}\n", "| Check | Result | Detail |", "|---|---|---|"]
        for name, passed, detail in results:
            outcome = "Pass" if passed else "**Fail**"
            if not passed and (station, name) in KNOWN_LIMITS:
                outcome, detail = "Known limit", f"{detail}. {KNOWN_LIMITS[station, name]}"
            failed += outcome == "**Fail**"
            print(f"  {outcome.strip('*'):<12}{name}: {detail}")
            lines.append(f"| {name} | {outcome} | {detail} |")
    summary = f"{len(chosen)} stations, {failed} failed checks"
    print(f"\n{summary}")
    if options.report:
        options.report.parent.mkdir(parents=True, exist_ok=True)
        options.report.write_text(
            f"# Station checks\n\nRun {date.today()} with `python -m scripts.check_stations`: {summary}.\n"
            f"Daily values cover {START} to {END} for USGS, and October 2003 onwards for Ecology.\n"
            + "\n".join(lines) + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
