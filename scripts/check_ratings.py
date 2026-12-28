"""
Test the Rating view on many gages at once.

    python -m scripts.check_ratings                  # about 40 gages, spread over the list
    python -m scripts.check_ratings --every 1        # every gage, 30 to 60 minutes
    python -m scripts.check_ratings 12451000 35B150

For each USGS gage: measurements and rating load, the summary and chart draw,
and the fitted curve is tested by predicting each of the latest measurements
from the ones before it. For each Ecology gage: the daily-value curve fits.
"""

import argparse
import sys
import time

import numpy as np
import pandas as pd

from hydrology.analysis.ratings import (
    DAILY_CURVE_DAYS, MIN_MEASUREMENTS, RECENT, describe_health, fit_recent, rating_health, usable)
from hydrology.analysis.stage_discharge import evaluate_rating_params, fit_best_rating_curve, predict_rating_discharge
from hydrology.core import columns
from hydrology.data.gages import load_gages
from hydrology.data.ratings import field_measurements, official_rating
from hydrology.data.records import is_ecology, load_station
from hydrology.visualization.interactive import interactive_rating_curve, rating_check_figure

EVERY = 21             # one gage in this many
TESTED = 12            # latest measurements predicted at each gage
WORST_TYPICAL_MISS = 10  # percent, for the median gage; it was 6.2 on 647 gages in December 2026


def predicted_misses(measurements: pd.DataFrame) -> list:
    """Percent miss of the fitted curve on each of the latest measurements, seen only from earlier ones."""
    flowing, misses = usable(measurements), []
    for k in range(max(RECENT, len(flowing) - TESTED), len(flowing)):
        fit = fit_recent(flowing.iloc[:k])
        if fit:
            stage, flow = flowing.iloc[k][columns.STAGE], flowing.iloc[k][columns.DISCHARGE]
            misses.append(abs(predict_rating_discharge(np.array([stage]), fit["A"], fit["B"], fit["H0"])[0] / flow - 1) * 100)
    return misses


def check_usgs(site_id: str) -> tuple:
    """(what was found, median miss or None)."""
    measured, rating = field_measurements(site_id), official_rating(site_id)
    if len(usable(measured)) < MIN_MEASUREMENTS:
        return f"{len(measured)} measurements, too few; the page uses daily values", None
    fit, text = fit_recent(measured), "no published rating"
    if rating is not None:
        if not rating.table["flow_cfs"].is_monotonic_increasing:
            raise ValueError(f"rating {rating.number} does not rise with stage")
        health = rating_health(measured, rating)
        describe_health(health, rating)
        rating_check_figure(measured, rating, fit)
        text = f"rating {rating.number}, {health.within} of {health.checked} within error"
    misses = predicted_misses(measured)
    miss = float(np.median(misses)) if misses else None
    return (f"{len(measured)} measurements, {text}, " + ("curve drawn" if fit else "no curve, channel moved")
            + (f", next measurement missed by {miss:.0f}%" if miss is not None else "")), miss


def check_ecology(code: str) -> tuple:
    start = pd.Timestamp.now() - pd.Timedelta(days=DAILY_CURVE_DAYS)
    frame = load_station(code, start.date().isoformat(), pd.Timestamp.now().date().isoformat()).data
    if columns.STAGE not in frame:
        return "no stage, so no Rating view", None
    pairs = frame[[columns.STAGE, columns.DISCHARGE]].dropna()
    fit = fit_best_rating_curve(pairs[columns.STAGE], pairs[columns.DISCHARGE])
    if fit["model"] == "none":
        return f"{len(pairs)} days, too few to fit", None
    interactive_rating_curve(pairs, fit["A"], fit["B"], fit["H0"], auto_fit=fit)
    score = evaluate_rating_params(pairs[columns.STAGE], pairs[columns.DISCHARGE], fit["A"], fit["B"], fit["H0"])
    return f"{len(pairs)} days, daily flow within {score['mdape']:.0f}% of one curve", None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gages", nargs="*")
    parser.add_argument("--every", type=int, default=EVERY, help="check one gage in this many")
    options = parser.parse_args()
    gages = options.gages or load_gages()["site_id"].tolist()[::options.every]
    failed, misses = 0, []
    for gage in gages:
        try:
            found, miss = check_ecology(gage) if is_ecology(gage) else check_usgs(gage)
            print(f"Pass  {gage}: {found}", flush=True)
            misses += [] if miss is None else [miss]
        except Exception as error:
            failed += 1
            print(f"FAIL  {gage}\n      {type(error).__name__}: {error}", flush=True)
        time.sleep(0.5)
    if len(misses) >= 10:
        typical = float(np.median(misses))
        good = typical <= WORST_TYPICAL_MISS
        failed += not good
        print(f"{'Pass' if good else 'FAIL'}  typical miss on the next measurement is {typical:.1f}%, limit {WORST_TYPICAL_MISS}%")
    print(f"{len(gages)} gages, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
