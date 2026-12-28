"""Flood-frequency inputs, quantiles, and model comparison."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from hydrology.analysis import frequency

PEAKS_12422500 = [
    12800, 21800, 37500, 49000, 17100, 21400, 33900, 27200, 28900, 17000, 22200, 24800,
    23900, 27900, 9510, 18400, 21400, 21700, 17700, 28100, 17200, 21200, 33600, 19600,
    11500, 28400, 41900, 39600, 24600, 18200, 26200, 26300, 22000, 17800, 31700, 15800,
    28200, 26600, 14700, 12900, 15800, 33500, 28500, 47800, 25400, 33700, 22100, 32700,
    23300, 16500, 16100, 18400, 32400, 11400, 22800, 28400, 25000, 39600, 34200, 32700,
    28200, 32100, 22400, 31000, 27000, 37800, 35600, 24400, 26500, 27400, 28200, 27600,
    18900, 31800, 33200, 20700, 25600, 23000, 30400, 23600, 34000, 34400, 12300, 45600,
    32300, 31400, 7610, 23000, 31200, 19500, 26600, 38400, 19800, 20900, 26400, 23700,
    17300, 19200, 27000, 23900, 22100, 10800, 21600, 16200, 23900, 36500, 42600, 16500,
    23000, 29000, 16800, 31400, 17700, 15300, 14000, 21000, 23100, 40800, 22200, 17000,
    33700, 36600, 19400, 26600, 22500, 18200, 42900, 27800, 21100, 19600, 13600, 24600,
    24100, 11500,
]


def test_frequency_view_uses_peak_discharge_not_dates():
    from hydrology.analysis.peaks import split_peaks

    flows = [*range(100, 110), np.nan, 0.0]
    years = range(1990, 2002)
    peaks = pd.DataFrame({"peak_date": pd.to_datetime([f"{y}-05-01" for y in years]),
                          "peak_discharge_cfs": flows, "water_year": years})

    assert split_peaks(peaks).groups["All peaks"]["peak_discharge_cfs"].tolist() == flows[:10]


@pytest.mark.parametrize("skew", [-1.0, -0.3, 0.0, 0.3, 1.0])
@pytest.mark.parametrize("exceedance", [0.5, 0.1, 0.01])
def test_lp3_quantile_matches_pearson3(skew, exceedance):
    expected = 10 ** (4 + 0.3 * stats.pearson3.ppf(1 - exceedance, skew))

    assert frequency._lp3_quantile((skew, 4.0, 0.3), exceedance) == pytest.approx(expected)


def test_lp3_quantile_matches_published_frequency_factor():
    # Bulletin 17B appendix 3: K = 3.02256 for skew 1.0 at 1% exceedance.
    k = np.log10(frequency._lp3_quantile((1.0, 0.0, 1.0), 0.01))

    assert k == pytest.approx(3.02256, abs=1e-3)


def test_lp3_fit_is_available():
    peaks = np.exp(np.random.default_rng(1).normal(9, 0.5, 40))

    assert "lp3" in frequency.fit_flood_frequency(peaks)


def test_lp3_aic_is_on_the_same_scale_as_other_models():
    # Near-zero log skew makes LP3 and log-normal almost the same model, so
    # their AIC values can only differ by the extra parameter and fit method.
    peaks = np.exp(np.random.default_rng(3).normal(9, 0.5, 400))

    fits = frequency.fit_flood_frequency(peaks, distributions=["lp3", "lognormal"])

    assert fits["lp3"].aic == pytest.approx(fits["lognormal"].aic, abs=6)


def test_gev_fit_stays_finite_when_the_default_start_diverges():
    # Real annual peaks, Spokane River at Spokane (USGS 12422500).
    peaks = np.array(PEAKS_12422500, dtype=float)

    fit = frequency.fit_flood_frequency(peaks, distributions=["gev"])["gev"]

    assert peaks.max() * 0.8 < fit.quantiles[100] < peaks.max() * 2


def test_peaks_pair_flow_with_stage_and_keep_undated_floods():
    from hydrology.data.usgs import _peaks_frame

    def peak(code, value, year, month=None, day=None, time=None, qualifier=None):
        return {"parameter_code": code, "value": value, "water_year": year, "month": month,
                "day": day, "time": time, "qualifier": qualifier}

    peaks = _peaks_frame([
        peak("00060", "700", 1858, time="1858-01-01"),
        peak("00060", "800", 2024, 12, 5, "2023-12-05", ["REGULATED"]),
        peak("00065", "9.1", 2024, 12, 5, "2023-12-05"),
        peak("00065", "20", 1933, 12, 26, "1932-12-26"),
    ])

    assert peaks["peak_discharge_cfs"].tolist() == [700, 800]
    assert peaks["water_year"].tolist() == [1858, 2024]
    assert pd.isna(peaks["peak_date"].iloc[0])
    assert peaks["peak_gage_height_ft"].iloc[1] == 9.1
    assert peaks["qualifier"].iloc[1] == "REGULATED"


@pytest.mark.parametrize("shape", [-0.3, -0.1, 0.0, 0.2])
def test_fast_gev_fit_matches_scipy(shape):
    peaks = stats.genextreme.rvs(shape, loc=20000, scale=6000, size=90, random_state=4)
    start = stats.gumbel_r.fit(peaks)
    slow = stats.genextreme.fit(peaks, 0.0, loc=start[0], scale=start[1])

    fast = frequency._gev_fit(peaks)

    assert stats.genextreme.ppf(0.99, *fast) == pytest.approx(stats.genextreme.ppf(0.99, *slow), rel=2e-3)
    assert stats.genextreme.nnlf(fast, peaks) <= stats.genextreme.nnlf(slow, peaks) + 1e-3


def test_the_range_is_the_same_on_every_visit():
    first, second = (frequency.estimate_return_periods(np.array(PEAKS_12422500, float)) for _ in range(2))

    pd.testing.assert_frame_equal(first, second)
