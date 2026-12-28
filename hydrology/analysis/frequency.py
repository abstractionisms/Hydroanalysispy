"""
Flood and low-flow frequency analysis with multi-distribution fitting.

Provides multi-distribution fitting (GEV, Gumbel, LP3), return period estimation
with confidence intervals, and low-flow frequency analysis (7Q10). Builds on
the existing LP3 fit in plots.py with proper model selection via AIC/BIC.

References:
    - Bulletin 17C (USGS): Guidelines for flood frequency analysis
    - Hosking & Wallis (1997): Regional Frequency Analysis

Example:
    >>> from hydrology.analysis.frequency import fit_flood_frequency, estimate_return_periods
    >>> from hydrology.data.usgs import fetch_peak_streamflow
    >>> peaks = fetch_peak_streamflow('12422500')
    >>> results = fit_flood_frequency(peaks['peak_va'].dropna().values)
    >>> rp = estimate_return_periods(peaks['peak_va'].dropna().values)
    >>> print(rp)
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.optimize import minimize
from dataclasses import dataclass

from ..core.logging_setup import get_logger

logger = get_logger(__name__)


@dataclass
class DistributionFit:
    """Results from fitting a single distribution to peak flow data."""
    name: str
    display_name: str
    params: Tuple
    aic: float
    bic: float
    ks_statistic: float
    ks_pvalue: float
    quantiles: Dict[float, float]  # return period -> estimated flow


# Years with fewer daily values than this are left out of low-flow frequency
MIN_DAYS_PER_YEAR = 330


def _log_pearson_type3_fit(data: np.ndarray) -> Optional[Tuple]:
    """
    Fit Log-Pearson Type III distribution per Bulletin 17C.

    LP3 fits a Pearson Type III (gamma) distribution to log-transformed data.
    """
    log_data = np.log10(data[data > 0])
    if len(log_data) < 10:
        return None

    mean_log = np.mean(log_data)
    std_log = np.std(log_data, ddof=1)
    skew_log = sp_stats.skew(log_data, bias=False)

    return (skew_log, mean_log, std_log)


def _lp3_quantile(params: Tuple, exceedance_prob):
    """Compute LP3 quantiles for one or more exceedance probabilities."""
    skew, mean_log, std_log = params
    # isf keeps precision for rare floods, where 1 - p would round.
    freq_factor = sp_stats.pearson3.isf(exceedance_prob, skew)
    return 10 ** (mean_log + freq_factor * std_log)


_SCIPY_DISTRIBUTIONS = {
    'gev': sp_stats.genextreme,
    'gumbel': sp_stats.gumbel_r,
    'lognormal': sp_stats.lognorm,
    'pearson3': sp_stats.pearson3,
}


def flood_quantile(fit: DistributionFit, exceedance_prob):
    """Flow with the given annual exceedance probability under a fitted model."""
    if fit.name == 'lp3':
        return _lp3_quantile(fit.params, exceedance_prob)
    return _SCIPY_DISTRIBUTIONS[fit.name].isf(exceedance_prob, *fit.params)


def fit_flood_frequency(
    peaks: np.ndarray,
    distributions: List[str] = None,
    return_periods: List[float] = None,
) -> Dict[str, DistributionFit]:
    """
    Fit multiple distributions to annual peak flow data with model selection.

    Args:
        peaks: Array of annual peak discharge values (cfs)
        distributions: List of distributions to fit.
            Options: 'gev', 'gumbel', 'lp3', 'pearson3', 'lognormal'
            Default: ['gev', 'gumbel', 'lp3']
        return_periods: Return periods (years) for quantile estimation.
            Default: [2, 5, 10, 25, 50, 100]

    Returns:
        Dict mapping distribution name to DistributionFit results,
        ordered by AIC (best first)
    """
    if distributions is None:
        distributions = ['gev', 'gumbel', 'lp3']
    if return_periods is None:
        return_periods = [2, 5, 10, 25, 50, 100]

    peaks = np.asarray(peaks, dtype=float)
    peaks = peaks[np.isfinite(peaks) & (peaks > 0)]

    if len(peaks) < 10:
        logger.warning(f"Insufficient peaks for frequency analysis ({len(peaks)} < 10)")
        return {}

    n = len(peaks)
    results = {}

    for dist_name in distributions:
        try:
            fit = _fit_single_distribution(peaks, dist_name, return_periods, n)
            if fit is not None:
                results[dist_name] = fit
        except Exception as e:
            logger.warning(f"Failed to fit {dist_name}: {e}")

    # Sort by AIC
    results = dict(sorted(results.items(), key=lambda x: x[1].aic))

    return results


def _gev_fit(peaks: np.ndarray) -> Tuple[float, float, float]:
    """
    Maximum likelihood GEV as SciPy's (shape, loc, scale).

    The same search as scipy.stats.genextreme.fit, about 15 times faster, which
    matters because the confidence range repeats it 500 times. It starts from
    the Gumbel fit (zero shape); SciPy's own start can diverge on long records.
    """
    loc, scale = sp_stats.gumbel_r.fit(peaks)

    def cost(params):
        shape, location, log_width = params
        z = (peaks - location) / np.exp(log_width)
        if abs(shape) < 1e-8:
            return len(peaks) * log_width + np.sum(z + np.exp(-z))
        inside = 1 - shape * z
        if inside.min() <= 0:
            return np.inf
        y = -np.log(inside) / shape
        return len(peaks) * log_width + np.sum((1 - shape) * y + np.exp(-y))

    found = minimize(cost, [0.0, loc, np.log(scale)], method="Nelder-Mead",
                     options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 2000,
                              "initial_simplex": [[0, loc, np.log(scale)], [0.1, loc, np.log(scale)],
                                                  [0, loc + 0.1 * scale, np.log(scale)], [0, loc, np.log(scale) + 0.1]]})
    shape, location, log_width = found.x
    return float(shape), float(location), float(np.exp(log_width))


def _fit_single_distribution(
    peaks: np.ndarray,
    dist_name: str,
    return_periods: List[float],
    n: int,
) -> Optional[DistributionFit]:
    """Fit a single distribution and compute diagnostics."""

    display_names = {
        'gev': 'Generalized Extreme Value',
        'gumbel': 'Gumbel (EV Type I)',
        'lp3': 'Log-Pearson Type III',
        'pearson3': 'Pearson Type III',
        'lognormal': 'Log-Normal',
    }

    if dist_name == 'gev':
        params = _gev_fit(peaks)
        log_likelihood = np.sum(sp_stats.genextreme.logpdf(peaks, *params))
        k = 3
        ks_stat, ks_p = sp_stats.kstest(peaks, 'genextreme', args=params)
        quantiles = {}
        for rp in return_periods:
            p = 1 - 1/rp
            quantiles[rp] = float(sp_stats.genextreme.ppf(p, *params))

    elif dist_name == 'gumbel':
        params = sp_stats.gumbel_r.fit(peaks)
        log_likelihood = np.sum(sp_stats.gumbel_r.logpdf(peaks, *params))
        k = 2
        ks_stat, ks_p = sp_stats.kstest(peaks, 'gumbel_r', args=params)
        quantiles = {}
        for rp in return_periods:
            p = 1 - 1/rp
            quantiles[rp] = float(sp_stats.gumbel_r.ppf(p, *params))

    elif dist_name == 'lp3':
        lp3_params = _log_pearson_type3_fit(peaks)
        if lp3_params is None:
            return None
        params = lp3_params

        log_peaks = np.log10(peaks[peaks > 0])
        skew, mean_log, std_log = params
        # Convert the log10-space density to flow units so AIC is comparable
        # with the models fitted to raw flows.
        log_likelihood = np.sum(
            sp_stats.pearson3.logpdf(log_peaks, skew, loc=mean_log, scale=std_log)
            - np.log(peaks * np.log(10))
        )
        k = 3

        # KS test on log-transformed data
        ks_stat, ks_p = sp_stats.kstest(
            log_peaks, sp_stats.pearson3(skew, loc=mean_log, scale=std_log).cdf
        )

        exceedance = 1 / np.asarray(return_periods, dtype=float)
        quantiles = dict(zip(return_periods, _lp3_quantile(params, exceedance).tolist()))

    elif dist_name == 'pearson3':
        params = sp_stats.pearson3.fit(peaks)
        log_likelihood = np.sum(sp_stats.pearson3.logpdf(peaks, *params))
        k = 3
        ks_stat, ks_p = sp_stats.kstest(peaks, 'pearson3', args=params)
        quantiles = {}
        for rp in return_periods:
            p = 1 - 1/rp
            quantiles[rp] = float(sp_stats.pearson3.ppf(p, *params))

    elif dist_name == 'lognormal':
        params = sp_stats.lognorm.fit(peaks, floc=0)
        log_likelihood = np.sum(sp_stats.lognorm.logpdf(peaks, *params))
        k = 2  # shape + scale (loc fixed at 0)
        ks_stat, ks_p = sp_stats.kstest(peaks, 'lognorm', args=params)
        quantiles = {}
        for rp in return_periods:
            p = 1 - 1/rp
            quantiles[rp] = float(sp_stats.lognorm.ppf(p, *params))

    else:
        logger.warning(f"Unknown distribution: {dist_name}")
        return None

    # AIC and BIC
    aic = 2 * k - 2 * log_likelihood
    bic = k * np.log(n) - 2 * log_likelihood

    return DistributionFit(
        name=dist_name,
        display_name=display_names.get(dist_name, dist_name),
        params=params,
        aic=aic,
        bic=bic,
        ks_statistic=ks_stat,
        ks_pvalue=ks_p,
        quantiles=quantiles,
    )


def estimate_return_periods(
    peaks: np.ndarray,
    periods: List[float] = None,
    distribution: str = 'best',
    confidence_level: float = 0.95,
    random_seed: Optional[int] = 0,
) -> pd.DataFrame:
    """
    Estimate return period flows with confidence intervals.

    Args:
        peaks: Array of annual peak discharge values
        periods: Return periods to estimate (years). Default: [2, 5, 10, 25, 50, 100]
        distribution: Distribution to use. 'best' selects by AIC.
        confidence_level: Confidence level for intervals (default 0.95)
        random_seed: Fixed, so that the same peaks always give the same range

    Returns:
        DataFrame with columns: return_period, flow_cfs, lower_ci, upper_ci, distribution
    """
    if periods is None:
        periods = [2, 5, 10, 25, 50, 100]

    peaks = np.asarray(peaks, dtype=float)
    peaks = peaks[np.isfinite(peaks) & (peaks > 0)]
    n = len(peaks)

    if n < 10:
        return pd.DataFrame()

    # Fit distributions
    if distribution == 'best':
        fits = fit_flood_frequency(peaks, return_periods=periods)
        if not fits:
            return pd.DataFrame()
        best_name = next(iter(fits))
        best_fit = fits[best_name]
    else:
        fits = fit_flood_frequency(peaks, distributions=[distribution], return_periods=periods)
        if not fits:
            return pd.DataFrame()
        best_name = distribution
        best_fit = fits[best_name]

    # Bootstrap confidence intervals
    n_bootstrap = 500
    alpha = 1 - confidence_level
    bootstrap_quantiles = {rp: [] for rp in periods}

    rng = np.random.default_rng(random_seed)
    for _ in range(n_bootstrap):
        boot_sample = rng.choice(peaks, size=n, replace=True)
        boot_fits = fit_flood_frequency(boot_sample, distributions=[best_name], return_periods=periods)
        if best_name in boot_fits:
            for rp in periods:
                if rp in boot_fits[best_name].quantiles:
                    bootstrap_quantiles[rp].append(boot_fits[best_name].quantiles[rp])

    rows = []
    for rp in periods:
        flow = best_fit.quantiles.get(rp, np.nan)
        boot_vals = bootstrap_quantiles[rp]
        if len(boot_vals) > 10:
            lower = np.percentile(boot_vals, 100 * alpha / 2)
            upper = np.percentile(boot_vals, 100 * (1 - alpha / 2))
        else:
            lower = np.nan
            upper = np.nan

        rows.append({
            'return_period': rp,
            'flow_cfs': flow,
            'lower_ci': lower,
            'upper_ci': upper,
            'distribution': best_fit.display_name,
        })

    return pd.DataFrame(rows)


def flood_frequency_diagnostics(peaks: np.ndarray, distribution: str = "lp3") -> pd.DataFrame:
    """
    Build observed-vs-fitted table for flood-frequency diagnostic plots.

    Args:
        peaks: Annual peak discharge values
        distribution: Distribution to fit for diagnostic quantiles

    Returns:
        DataFrame with observed flows, fitted flows, exceedance probability,
        return period, and distribution name.
    """
    peaks = np.asarray(peaks, dtype=float)
    peaks = peaks[np.isfinite(peaks) & (peaks > 0)]
    if len(peaks) < 10:
        return pd.DataFrame()

    positions = get_plotting_positions(peaks)
    periods = positions["return_period"].astype(float).tolist()
    fits = fit_flood_frequency(peaks, distributions=[distribution], return_periods=periods)
    if distribution not in fits:
        return pd.DataFrame()

    fit = fits[distribution]
    rows = []
    for _, row in positions.iterrows():
        return_period = float(row["return_period"])
        rows.append({
            "observed_flow_cfs": float(row["flow_cfs"]),
            "fitted_flow_cfs": float(fit.quantiles.get(return_period, np.nan)),
            "exceedance_prob": float(row["exceedance_prob"]),
            "return_period": return_period,
            "distribution": fit.display_name,
        })

    return pd.DataFrame(rows)


def n_day_mean_flow(daily_q: pd.Series, days: int = 7) -> pd.Series:
    """
    Trailing N-day average flow, only where all N calendar days are present.

    Days on either side of a gap, or of a filtered-out season, are never
    averaged together.
    """
    q = daily_q.dropna().sort_index()
    q = q[~q.index.duplicated(keep="last")]
    # Count calendar days, not 24-hour steps: local days are 23 or 25 hours long
    # when daylight saving changes.
    dates = q.index.tz_localize(None).normalize()
    means = q.set_axis(dates).rolling(f"{days}D", min_periods=days).mean()
    return means.set_axis(q.index)


def _start_year(index: pd.DatetimeIndex, start_month: int) -> pd.Index:
    """Calendar year in which each date's 12-month period starts."""
    return index.year.where(index.month >= start_month, index.year - 1)


def annual_n_day_low_flow(
    daily_q: pd.Series,
    days: int = 7,
    months: Optional[List[int]] = None,
    year_start_month: int = 1,
) -> pd.Series:
    """
    Lowest N-day average flow in each year.

    Args:
        daily_q: Daily discharge series with a datetime index
        days: Averaging duration in days
        months: Restrict to these months; the whole window must fall inside them
        year_start_month: 1 for calendar years, 10 for October-September years.
            Years are labelled by the calendar year in which they start.
    """
    q = daily_q
    if months is not None:
        q = q[q.index.month.isin(months)]
    means = n_day_mean_flow(q, days)
    return means.groupby(_start_year(means.index, year_start_month)).min().dropna()


def low_flow_frequency(
    daily_q: pd.Series,
    durations: List[int] = None,
    return_periods: List[float] = None,
) -> Dict[str, Any]:
    """
    Low-flow frequency analysis (7Q10 and similar).

    Computes N-day minimum flows for each year and fits a frequency distribution
    to estimate low-flow return periods.

    Args:
        daily_q: Daily discharge series (datetime index, values in cfs)
        durations: Averaging durations in days. Default: [1, 7, 30]
        return_periods: Return periods for estimation. Default: [2, 5, 10, 20, 50]

    Returns:
        Dict with:
        - annual_mins: DataFrame of annual minimum flows by duration
        - estimates: DataFrame of low-flow estimates by duration and return period
        - 7q10: The 7-day, 10-year low flow (most commonly used)
    """
    if durations is None:
        durations = [1, 7, 30]
    if return_periods is None:
        return_periods = [2, 5, 10, 20, 50]

    daily_q = daily_q.dropna()
    if len(daily_q) < 365 * 3:
        logger.warning("Insufficient data for low-flow frequency (need 3+ years)")
        return {}

    # A partial year can miss the low-flow season, so only use nearly whole ones
    days_per_year = daily_q.groupby(_start_year(daily_q.index, 10)).size()
    whole_years = days_per_year.index[days_per_year >= MIN_DAYS_PER_YEAR]

    # Calculate N-day rolling minimums by water year (Oct-Sep)
    annual_mins = {}
    for dur in durations:
        yearly_min = annual_n_day_low_flow(daily_q, dur, year_start_month=10)
        yearly_min = yearly_min[yearly_min.index.isin(whole_years)]

        if len(yearly_min) >= 5:
            annual_mins[f'{dur}d_min'] = yearly_min

    if not annual_mins:
        return {}

    annual_mins_df = pd.DataFrame(annual_mins)

    # Fit LP3 to each duration and estimate return period flows
    estimates_rows = []
    q7_10 = None

    for dur in durations:
        col = f'{dur}d_min'
        if col not in annual_mins_df.columns:
            continue

        vals = annual_mins_df[col].dropna().values
        if len(vals) < 5:
            continue

        # Years that reach zero cannot enter a log fit. Fit the flowing years, then
        # adjust for the share of dry years (conditional probability adjustment).
        log_vals = np.log10(vals[vals > 0])
        dry_share = float(np.mean(vals <= 0))
        if len(log_vals) >= 5:
            lp3_params = (sp_stats.skew(log_vals, bias=False), np.mean(log_vals), np.std(log_vals, ddof=1))
        else:
            lp3_params = None

        for rp in return_periods:
            # Low flows: the chance of a year falling below the estimate is 1/T
            below = 1 / rp
            if below <= dry_share:
                q_est = 0.0
            elif lp3_params is None:
                continue
            else:
                below_if_flowing = (below - dry_share) / (1 - dry_share)
                q_est = float(_lp3_quantile(lp3_params, 1 - below_if_flowing))

            estimates_rows.append({
                'duration_days': dur,
                'return_period': rp,
                'flow_cfs': q_est,
            })

            if dur == 7 and rp == 10:
                q7_10 = q_est

    return {
        'annual_mins': annual_mins_df,
        'estimates': pd.DataFrame(estimates_rows) if estimates_rows else pd.DataFrame(),
        '7q10': q7_10,
    }


def low_flow_fit_is_poor(result: Dict[str, Any]) -> bool:
    """
    Whether the 7Q10 lies far from the lowest tenth of the years it came from.

    That happens when a few years belong to another regime, such as before a
    minimum flow was required below a dam. Needs 20 years to tell.
    """
    lows = result["annual_mins"].get("7d_min", pd.Series(dtype=float)).dropna()
    if len(lows) < 20 or not result.get("7q10"):
        return False
    tenth = float(lows.quantile(0.1))
    return abs(result["7q10"] - tenth) > max(0.5 * tenth, 1)


def get_plotting_positions(peaks: np.ndarray) -> pd.DataFrame:
    """
    Compute Weibull plotting positions for observed peaks.

    Args:
        peaks: Annual peak discharge values

    Returns:
        DataFrame with return_period and flow_cfs for plotting observed data
    """
    peaks = np.sort(peaks)[::-1]  # Descending
    n = len(peaks)
    ranks = np.arange(1, n + 1)

    # Weibull plotting position: P = m / (n + 1)
    exceedance_prob = ranks / (n + 1)
    return_period = 1 / exceedance_prob

    return pd.DataFrame({
        'return_period': return_period,
        'flow_cfs': peaks,
        'exceedance_prob': exceedance_prob,
        'rank': ranks,
    })
