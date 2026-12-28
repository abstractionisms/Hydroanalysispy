"""
Single Analysis page — one gage and one plot workspace.

Hydrograph, duration, raster, percentiles, frequency, rating, indicators,
and static export figures are views in that workspace. Heavy views load
only when they are selected.
"""

import math
from html import escape

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd

from hydrology.app.shared import (
    add_climate, get_cached_site_info, load_peaks, plots_need_climate, process_site_data,
    fetch_climate, fetch_snow, figure_files, gage_picker,
    render_data_download, show_chart, show_figure, warn_about_missing_ranges, warn_no_flow)
from hydrology.app.state import remember
from hydrology.app.water_years import full_record, period_picker, yearly_summary
from hydrology.app.styles import (
    render_metric_cards, render_insight_board
)
from hydrology.app.interpretation import (
    summarize_flow_context,
    summarize_recommendations,
    build_plot_analysis_report,
    summarize_seasonal_pattern,
)
from hydrology.app.plot_config import figure_set_picker
from hydrology.app.page_modules.indicators import render_baseflow, render_drought
from hydrology.visualization import create_multi_plot, palette, PlotLayout
from hydrology.visualization.interactive import (
    interactive_hydrograph, interactive_fdc, interactive_rating_curve,
    peaks_figure, raster_hydrograph, rating_check_figure, similar_years_figure, water_year_figure)
from hydrology.core import DEFAULT_DISCHARGE_CODE, columns
from hydrology.data.ratings import field_measurements, official_rating
from hydrology.data.records import is_ecology
from hydrology.data.usgs_api import UsgsRequestError
from hydrology.analysis import similar_years
from hydrology.analysis.peaks import MIN_PEAKS, describe_group, split_peaks
from hydrology.analysis.ratings import (
    DAILY_CURVE_DAYS, MIN_MEASUREMENTS, RECENT, describe_health, fit_recent, rating_health, usable)
from hydrology.analysis.seasonal_context import MIN_YEARS, by_water_year, compare_year, day_date, describe_year
from hydrology.analysis.stage_discharge import (
    fit_best_rating_curve,
    evaluate_rating_params,
    rating_stage_window,
)


def _show_rating_chart(fig) -> None:
    """Draw the workshop chart in an iframe.

    Streamlit 1.37 mounts ``st.plotly_chart`` once and then only recolors that
    first figure. An iframe reads the new HTML on every rerun.
    """
    height = int(getattr(fig.layout, "height", None) or 560)
    snippet = palette.themed(fig).to_html(
        include_plotlyjs="cdn",
        full_html=False,
        config={"responsive": True, "displaylogo": False},
        default_width="100%",
        default_height=f"{height}px",
    )
    page = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'></head>"
        "<body style='margin:0;background:transparent;'>"
        f"{snippet}</body></html>"
    )
    components.html(page, height=height + 12, scrolling=False)


@st.cache_data(ttl=86400, show_spinner=False)
def _load_measurements(site_id: str):
    """(field measurements, official rating or None), kept for a day."""
    return field_measurements(site_id), official_rating(site_id)


def _render_rating_view(df_q: pd.DataFrame, site_id: str, desc: str) -> None:
    """Hand measurements against today's rating, then a curve of the reader's own."""
    measured, rating = None, None
    if not is_ecology(site_id):
        try:
            with st.spinner("Loading field measurements and the official rating..."):
                measured, rating = _load_measurements(site_id)
        except UsgsRequestError as error:
            st.warning(f"Field measurements could not be loaded, so this uses daily values. {error}")
    enough = measured is not None and len(usable(measured)) >= MIN_MEASUREMENTS
    if not enough:
        if is_ecology(site_id):
            st.info("Ecology does not publish its field measurements or ratings, so this compares its daily flow with its daily stage. "
                    "That flow was calculated from stage, so a good fit is expected and does not test the rating.")
        # Ratings change, so more than a year mixes several curves
        latest = df_q[df_q.index > df_q.index.max() - pd.Timedelta(days=DAILY_CURVE_DAYS)]
        _render_rating_curve_workshop(latest, site_id=site_id, site_desc=desc)
        return

    fit = fit_recent(measured)
    if rating is not None:
        peaks = load_peaks(site_id)
        flows = None if peaks is None or peaks.empty else peaks[columns.PEAK_DISCHARGE].dropna()
        st.markdown(describe_health(rating_health(measured, rating), rating, flows))
        if rating.note:
            st.markdown(f"Hydrographer's note on the current shift: *{escape(rating.note)}*")
        show_chart(rating_check_figure(measured, rating, fit), key="chart_rating_check")
        st.caption("Bars show the error USGS expects for each grade of measurement: 2% excellent, 5% good, 8% fair, more for poor. "
                   "The dotted line is when this rating began. Older points lie away from it because the channel has moved since.")
    else:
        st.info("USGS publishes no stage rating here. Backwater or dam releases often mean stage alone does not set the flow.")
    if fit is None:
        st.caption(f"The latest {RECENT} measurements do not follow one curve, so none is fitted. The channel moved, or something "
                   "other than stage sets the flow.")
        return
    with st.expander("Fit your own curve", expanded=rating is None):
        pairs = usable(measured).tail(RECENT)
        _render_rating_curve_workshop(pairs, site_id=f"{site_id}_measured", site_desc=desc, auto=fit, measured=True)


def _snap_slider(value: float, lo: float, hi: float, step: float) -> float:
    """Place a value on the slider grid.

    Streamlit 1.37 builds the slider identity from ``value`` and drops a drag
    when ``(value - min) / step`` is not a whole number. The thumb moves and
    then snaps back, so the curve and the equation never see the new number.
    """
    lo = float(lo)
    hi = float(hi)
    step = float(step)
    if not math.isfinite(lo) or not math.isfinite(hi) or not math.isfinite(step):
        return float(value)
    if hi < lo:
        lo, hi = hi, lo
    if step <= 0 or hi == lo:
        return lo
    span_steps = int(math.floor((hi - lo) / step + 1e-8))
    span_steps = max(span_steps, 1)
    n = int(round((float(value) - lo) / step))
    n = max(0, min(span_steps, n))
    return lo + n * step


@st.cache_data(ttl=3600, show_spinner=False)
def _load_site_data(site_id, lat, lon, start_str, end_str):
    """Cached wrapper around process_site_data."""
    return process_site_data(site_id, lat, lon, start_str, end_str)


def _render_rating_curve_workshop(
    df_q: pd.DataFrame,
    *,
    site_id: str,
    site_desc: str,
    auto: dict = None,
    measured: bool = False,
) -> None:
    """Sleek interactive stage–discharge fit: adjust A, B, H0 and see the curve update."""
    if (
        df_q is None
        or df_q.empty
        or "Gage_Height_ft" not in df_q.columns
        or "Discharge_cfs" not in df_q.columns
    ):
        st.info("This period does not have stage and discharge for a rating curve.")
        return

    pairs = df_q[["Gage_Height_ft", "Discharge_cfs"]].dropna()
    pairs = pairs[(pairs["Gage_Height_ft"] > 0) & (pairs["Discharge_cfs"] > 0)]
    if len(pairs) < 10:
        st.info("Need at least 10 positive stage–discharge pairs in this period.")
        return

    st.subheader("Rating curve workshop")
    st.caption(
        "Red is your curve. Teal is the auto-fit. The points are "
        + (f"the latest {len(pairs)} flows measured by hand." if measured else
           f"daily values of the latest {DAILY_CURVE_DAYS} days in the chosen years. Daily flow is usually calculated from stage, so this is a consistency check, not an independent rating.")
    )

    stage = pairs["Gage_Height_ft"]
    discharge = pairs["Discharge_cfs"]
    auto = auto or fit_best_rating_curve(stage, discharge, min_points=10)
    if auto.get("model") == "none" or not pd.notna(auto.get("A")):
        st.info("Could not auto-fit a rating curve for this period.")
        return

    try:
        period = (
            f"{pd.Timestamp(pairs.index.min()).date()}_"
            f"{pd.Timestamp(pairs.index.max()).date()}_{len(pairs)}"
        )
    except Exception:
        period = str(len(pairs))
    # ws3 reseeds sliders after the stage axis was tightened. A saved H₀ below
    # the new minimum makes Streamlit reject the slider.
    state_key = f"rating_ws3_{site_id}_{period}"
    window = rating_stage_window(stage)
    auto_A = float(auto["A"])
    auto_B = float(auto["B"])
    auto_H0 = float(auto.get("H0") or 0.0)
    auto_eq = auto.get("equation", "")
    use_offset_auto = abs(auto_H0) > 1e-6 or auto.get("model") == "offset_powerlaw"

    # Bounds are fixed for the period. Values are seeded once, then the widgets
    # own them. Passing value= on every rerun changes the Streamlit 1.37 widget
    # id (it hashes value) and throws away the drag.
    log_step = 0.01
    log_lo = math.log10(max(auto_A, 1e-9)) - 2.0
    log_hi = log_lo + 4.0
    b_lo, b_hi, b_step = 0.15, 4.0, 0.01
    h0_lo = float(window["h0_lo"])
    h0_hi = float(window["h0_hi"])
    h0_step = 0.01
    h0_steps = max(1, int(math.floor((h0_hi - h0_lo) / h0_step + 1e-8)))
    h0_hi = h0_lo + h0_steps * h0_step

    log_key = f"{state_key}_logA"
    b_key = f"{state_key}_B"
    h0_key = f"{state_key}_H0"
    offset_key = f"{state_key}_offset"

    if state_key not in st.session_state:
        st.session_state[state_key] = {}
    ws = st.session_state[state_key]
    # Auto-fit sets this flag and reruns. Apply it before the widgets exist.
    reset = bool(ws.pop("pending_reset", False))
    if reset or log_key not in st.session_state:
        st.session_state[log_key] = _snap_slider(
            math.log10(max(auto_A, 1e-9)), log_lo, log_hi, log_step
        )
    if reset or b_key not in st.session_state:
        st.session_state[b_key] = _snap_slider(auto_B, b_lo, b_hi, b_step)
    if reset or h0_key not in st.session_state:
        st.session_state[h0_key] = _snap_slider(auto_H0, h0_lo, h0_hi, h0_step)
    if reset or offset_key not in st.session_state:
        st.session_state[offset_key] = bool(use_offset_auto)

    c_left, c_right = st.columns([1, 1.55], gap="large")

    with c_left:
        st.markdown("##### Parameters")
        use_offset = st.toggle(
            "Offset model  Q = A·(H − H₀)ᴮ",
            key=offset_key,
            help="H₀ is the effective zero-flow stage when gage zero ≠ control elevation.",
        )

        log_A = st.slider(
            "A  (scale, log₁₀)",
            min_value=float(log_lo),
            max_value=float(log_hi),
            step=log_step,
            key=log_key,
            help="Coefficient in front of the power law (log scale for wide range).",
        )
        A = 10.0 ** float(log_A)
        st.caption(f"A = **{A:.4g}**")

        B = float(st.slider(
            "B  (exponent)",
            min_value=b_lo,
            max_value=b_hi,
            step=b_step,
            key=b_key,
            help="Control shape. ~1.5–2.5 is common for open channels.",
        ))

        H0 = 0.0
        if use_offset:
            H0 = float(st.slider(
                "H₀  (zero-flow stage, ft)",
                min_value=float(h0_lo),
                max_value=float(h0_hi),
                step=h0_step,
                key=h0_key,
                help=(
                    "Zero-flow stage in Q = A·(H − H₀)^B. Raising H₀ lowers discharge, "
                    "most of all at low stage, and the chart refits around the new curve."
                ),
            ))
            head = float(window["h_ref"]) - H0
            st.caption(
                f"H₀ = **{H0:.2f} ft**. Median stage is **{window['h_ref']:.2f} ft**, "
                f"so the head there is **{head:.2f} ft**."
            )

        b1, b2 = st.columns(2)
        with b1:
            if st.button("↩ Auto-fit", key=f"btn_{state_key}_reset", width="stretch"):
                ws["pending_reset"] = True
                st.rerun()
        with b2:
            st.caption(f"Auto: `{auto_eq}`")

        scored = evaluate_rating_params(stage, discharge, A, B, H0)
        auto_scored = evaluate_rating_params(stage, discharge, auto_A, auto_B, auto_H0)
        mdape = scored.get("mdape")
        r2_log = scored.get("r2_log")
        q_ref = scored.get("q_ref")
        n_excluded = int(scored.get("n_excluded") or 0)
        mdape_txt = f"{mdape:.1f}%" if pd.notna(mdape) else "—"
        r2_txt = f"{r2_log:.3f}" if pd.notna(r2_log) else "—"
        q_txt = f"{q_ref:,.0f}" if pd.notna(q_ref) else "—"
        st.markdown(
            "<div class='rating-scoreboard'>"
            f"<span><b>% error</b>{mdape_txt}</span>"
            f"<span><b>Log R²</b>{r2_txt}</span>"
            f"<span><b>Q at mid stage</b>{q_txt}</span>"
            f"<span><b>Left out</b>{n_excluded:,}</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            "Percent error and log R² score your curve. "
            "Q at mid stage is the equation at the median gage height. "
            "Left out is days at or below H₀."
        )

        auto_mdape = auto_scored.get("mdape")
        auto_excluded = int(auto_scored.get("n_excluded") or 0)
        if pd.notna(mdape) and pd.notna(auto_mdape):
            delta = auto_mdape - mdape
            dropped = n_excluded > auto_excluded + 5
            if dropped and delta >= 0:
                st.warning(
                    f"Percent error looks better (Δ = {delta:+.1f} points) because "
                    f"{n_excluded - auto_excluded:,} more low-stage pairs were left out."
                )
            elif delta >= 0.5:
                st.success(f"Your fit beats auto-fit by **{delta:.1f}** points of % error.")
            elif delta <= -1.0:
                st.warning(f"Auto-fit is tighter (Δ % error = {-delta:.1f}). Try ↩ Auto-fit.")
            else:
                st.info(f"Close to auto-fit (Δ % error = {delta:+.1f} points).")

        st.markdown(f"**Equation:** `{scored.get('equation', '—')}`")
        st.caption(
            f"{scored.get('n_points', 0):,} pairs · "
            + ("Field measurements." if measured else "Daily mean flow and stage.")
        )

    with c_right:
        color_by = st.radio(
            "Color points",
            options=["season", "year"],
            format_func=lambda x: "Season (DJF/MAM/JJA/SON)" if x == "season" else "Year",
            horizontal=True,
            key=f"{state_key}_color",
        )
        show_resid = st.checkbox("Show residuals", value=True, key=f"{state_key}_resid")
        log_q = st.checkbox(
            "Log discharge axis",
            value=True,
            key=f"{state_key}_logq",
            help="Percent error is easiest to see on a log axis. The range stays on the observations.",
        )

        fig = interactive_rating_curve(
            df_q,
            A=A,
            B=B,
            H0=H0,
            title=site_desc,
            show_auto_fit=True,
            auto_fit=auto,
            show_residuals=show_resid,
            log_q=bool(log_q),
            color_by=color_by,
        )
        _show_rating_chart(fig)



def _format_frequency_diagnostics(diagnostics: pd.DataFrame) -> pd.DataFrame:
    """Format flood-frequency diagnostics for dashboard display."""
    display = diagnostics[["observed_flow_cfs", "fitted_flow_cfs", "return_period"]].copy()
    display = display.rename(columns={
        "observed_flow_cfs": "Observed flow",
        "fitted_flow_cfs": "Fitted flow",
        "return_period": "Return period",
    })
    for col in ["Observed flow", "Fitted flow"]:
        display[col] = display[col].apply(lambda value: f"{value:,.0f}" if pd.notna(value) else "N/A")
    display["Return period"] = display["Return period"].apply(lambda value: f"{value:.1f} yr")
    return display


def _peak_group(split, site_id: str) -> str:
    """The peaks to fit, remembered for each gage. A choice shows only when there is one."""
    names = list(split.groups)
    if len(names) == 1:
        return names[0]
    key = f"peak_group_{site_id}"
    if st.session_state.get(key) not in names:
        st.session_state[key] = split.default
    return st.pills("Peaks to use", names, key=key, required=True,
                    format_func=lambda name: f"{name} ({len(split.groups[name])})")


def _plot_views(has_stage: bool, years: int, comparable: int = 0) -> list[str]:
    """
    The views this record can fill, in control order.

    ``years`` are in the chosen period; ``comparable`` are all whole years since precipitation starts.
    """
    views = ["This year", *(["Similar years"] if comparable > similar_years.MIN_YEARS else []), "Hydrograph", "Duration", "Raster"]
    if years >= MIN_YEARS:
        views += ["Floods", "Drought", "Baseflow"]
    if has_stage:
        views.append("Rating")
    return [*views, "Figures"]


def _year_picker(site_id: str, flow: pd.DataFrame, first: int = 0):
    """The year to look at, shared by the views that show one year. None when there is none."""
    years = [int(year) for year in flow.columns[flow.notna().sum() >= 30] if year >= first]
    if not years:
        st.info("This gage has too few days to show a year.")
        return None
    key = f"year_shown_{site_id}"
    if st.session_state.get(key) not in years:
        st.session_state[key] = years[-1]
    return st.select_slider("Year to look at", years, key=key) if len(years) > 1 else years[0]


def _day_picker(site_id: str, flow: pd.DataFrame, year: int):
    """The day to look ahead from: the latest, or the first of a month. None when it is too early in the year."""
    last = int(flow[year].last_valid_index())
    days = [day for day in range(similar_years.FIRST_DAY, similar_years.LAST_DAY + 1)
            if day_date(day, year).day == 1 and day < last]
    if similar_years.FIRST_DAY <= last <= similar_years.LAST_DAY:
        days.append(last)
    if not days:
        return None
    key = f"look_from_{site_id}_{year}"
    if st.session_state.get(key) not in days:
        april = [day for day in days if day_date(day, year).month == 4]
        st.session_state[key] = april[0] if april and last == 365 else days[-1]
    names = {day: f"{day_date(day, year):%b} {day_date(day, year).day}" for day in days}
    return st.select_slider("Looking ahead from", days, format_func=names.get, key=key) if len(days) > 1 else days[0]


def _render_similar_years(site_id: str, site_info: dict) -> None:
    """The past years that stood where this one stands, and how they ended."""
    first = similar_years.FIRST_YEAR
    flow = by_water_year(full_record(site_id)[columns.DISCHARGE])
    flow = flow.loc[:, flow.columns >= first]
    year = _year_picker(site_id, flow, first)
    if year is None:
        return
    day = _day_picker(site_id, flow, year)
    if day is None:
        st.info("The water year has only just begun. Similar years appear from November 1.")
        return

    place = site_info["latitude"], site_info["longitude"], f"{first - 1}-10-01", pd.Timestamp.now().strftime("%Y-%m-%d")
    with st.spinner("Loading basin precipitation and snow (up to a minute the first time)..."):
        climate, climate_note = fetch_climate(site_id, *place)
        snow, snow_note = fetch_snow(site_id, *place)
    precip = None if climate is None else by_water_year(climate[columns.PRECIPITATION])
    found = similar_years.find_similar(flow, precip, None if snow is None else by_water_year(snow), year, day)
    if found is None:
        st.info("Too few whole years to compare from this date, or the river is usually dry after it. Try another date.")
        return
    st.markdown(similar_years.describe_similar(found))
    st.markdown(similar_years.describe_trust(found))
    show_chart(similar_years_figure(flow, found), key="chart_similar")

    st.markdown("**Where each year stood on that day, as a share of usual**")
    table = found.signals.rename(columns=similar_years.SIGNALS)
    table.index = table.index.astype(str).rename("Year")
    st.dataframe((table * 100).round(), column_config={name: st.column_config.NumberColumn(format="%d%%", width="small") for name in table})
    st.caption(f"{year} is on top, then the best match first. \"2 weeks\" is flow just before that day. "
               f"Flow and precipitation are totals since October 1. From {found.pool} whole years since {first}, whatever period is chosen above. "
               f"{climate_note} {snow_note}")


def _render_year_view(site_id: str, site_info: dict, period) -> None:
    """One water year against the chosen period, with the precipitation that fed it."""
    every = by_water_year(full_record(site_id)[columns.DISCHARGE])
    year = _year_picker(site_id, every)
    if year is None:
        return
    others = [y for y in every.columns if period.first <= y <= period.last and y != year]
    flow = every[[*others, year]]

    # Flow shows at once. Precipitation joins it when it arrives.
    summary, chart = st.empty(), st.empty()
    summary.markdown("Loading basin precipitation and snow (up to a minute the first time)...")
    with chart:
        show_chart(water_year_figure(flow, None, year), key="chart_year_flow")
    start = f"{max(min([*others, year]), 1982) - 1}-10-01"
    climate, note = fetch_climate(site_id, site_info["latitude"], site_info["longitude"], start,
                                  pd.Timestamp.now().strftime("%Y-%m-%d"))
    snow, snow_note = fetch_snow(site_id, site_info["latitude"], site_info["longitude"], start,
                                 pd.Timestamp.now().strftime("%Y-%m-%d"))
    if snow is not None:
        snow = by_water_year(snow)
        snow = snow[[y for y in snow.columns if y in flow.columns]]
    precip = None if climate is None else by_water_year(climate[columns.PRECIPITATION])
    if precip is not None:
        precip = precip[[y for y in precip.columns if y in flow.columns]]
        if year not in precip:
            precip = None
    so_far = compare_year(flow, precip, year, snow)
    summary.markdown(describe_year(so_far, year) if so_far else "")
    if precip is not None or snow is not None:
        with chart:
            show_chart(water_year_figure(flow, precip, year, snow), key="chart_year")
    st.caption(f"Compared with {len(others)} other water years, {period}. {note} {snow_note}")


def _render_hydrograph_note(data) -> None:
    note = summarize_seasonal_pattern(data.get("df_q"))
    if note:
        st.caption(note)


def _render_hydrograph_view(data, desc: str, has_stage: bool, site_id: str) -> None:
    """Interactive hydrograph with aggregation, NWM, and optional stage."""
    col_agg, col_nwm, col_stage = st.columns(3)
    with col_agg:
        agg = st.radio(
            "Aggregation",
            ["daily", "weekly", "monthly"],
            horizontal=True,
            key="hydrograph_agg",
            help="Changes the hydrograph time scale without refetching the selected site data.",
        )
    with col_nwm:
        show_nwm = st.checkbox(
            "NWM recent analysis overlay",
            value=False,
            disabled=is_ecology(site_id),
            key="nwm_overlay",
            help="Adds recent NOAA National Water Model analysis/assimilation streamflow when a matching reach is available.",
        )
    with col_stage:
        show_stage = st.checkbox(
            "Show stage (dual axis)",
            value=False,
            disabled=not has_stage,
            key="stage_overlay",
            help="Requires gage-height observations at this site for the selected period.",
        )

    fig_hydro = interactive_hydrograph(
        data['df_q'], discharge_col='Discharge_cfs',
        title="", aggregation=agg)

    if show_nwm and not is_ecology(site_id):
        try:
            from hydrology.data.nwm import compare_nwm_usgs
            from datetime import timedelta
            import plotly.graph_objects as go

            end_dt = data['df_q'].index.max()
            start_dt = end_dt - timedelta(days=30)
            nwm_result = compare_nwm_usgs(
                site_id,
                start_dt.strftime('%Y-%m-%d'),
                end_dt.strftime('%Y-%m-%d')
            )
            if nwm_result and hasattr(nwm_result, 'nwm_data') and nwm_result.nwm_data is not None:
                fig_hydro.add_trace(go.Scatter(
                    x=nwm_result.nwm_data.index,
                    y=nwm_result.nwm_data['streamflow_cfs'],
                    mode='lines', name='NWM Forecast',
                    line=dict(color='#ff7f0e', width=2, dash='dot')))
                st.caption(f"NWM: NSE={nwm_result.nash_sutcliffe:.2f}, RMSE={nwm_result.rmse:.0f} cfs")
            else:
                st.caption("NWM recent analysis was not available for this site/period")
        except Exception as e:
            st.caption(f"NWM overlay unavailable: {str(e)[:60]}")

    if show_stage and has_stage:
        import plotly.graph_objects as go
        stage = data['df_q']['Gage_Height_ft'].dropna()
        if not stage.empty:
            fig_hydro.add_trace(go.Scatter(
                x=stage.index, y=stage.values,
                mode='lines', name='Gage Height (ft)',
                line=dict(color='#2ca02c', width=1.5),
                yaxis='y2',
                hovertemplate='%{x|%Y-%m-%d}<br>%{y:.2f} ft<extra>Stage</extra>'
            ))
            fig_hydro.update_layout(
                yaxis2=dict(
                    title="Gage Height (ft)",
                    overlaying='y', side='right',
                    showgrid=False)
            )

    show_chart(fig_hydro, key="plotly_hydro")


def _render_duration_view(data, desc: str) -> None:
    koehler = st.checkbox(
        "Koehler (2025) dQ/dt coloring",
        value=True,
        key="fdc_koehler",
        help="Colors the flow-duration curve by rate-of-change to separate stable flow states from flashier transitions.",
    )
    fig_fdc = interactive_fdc(
        data['df_q'], discharge_col='Discharge_cfs',
        title="",
        color_by_dqdt=koehler)
    show_chart(fig_fdc, key="plotly_fdc")


def _render_frequency_view(site_id: str, desc: str) -> None:
    """Flood frequency for the selected gage. Runs only while this view is open."""
    from hydrology.analysis.frequency import (
        fit_flood_frequency, estimate_return_periods,
        flood_frequency_diagnostics, get_plotting_positions)
    from hydrology.visualization.interactive import interactive_return_period

    with st.spinner("Fetching peak streamflow data..."):
        peaks_df = load_peaks(site_id)

    if peaks_df is None or peaks_df.empty:
        warn_no_flow(site_id, "No peak streamflow data available for this site")
        return

    split = split_peaks(peaks_df)
    if not split.groups:
        st.warning(f"This gage has fewer than {MIN_PEAKS} annual peaks to fit.")
        return
    group = _peak_group(split, site_id)
    peak_values = split.groups[group][columns.PEAK_DISCHARGE].to_numpy(dtype=float)
    st.markdown(describe_group(split, group))
    if len(split.groups) > 1:
        show_chart(peaks_figure(peaks_df, split.groups[group]["water_year"]), key="chart_peaks")
    if is_ecology(site_id):
        st.warning(
            "These peaks are the highest 15-minute readings of each water year. Ecology "
            "withholds flow above the rating, so large floods can be missing or too low."
        )
    fits = fit_flood_frequency(peak_values)
    observed = get_plotting_positions(peak_values)
    rp_table = estimate_return_periods(peak_values)

    if not fits:
        st.error("Could not fit any distributions")
        return

    fig_rp = interactive_return_period(
        observed, fits, rp_table,
        title="")
    show_chart(fig_rp, key="plotly_rp")

    if not rp_table.empty:
        st.subheader("Return Period Estimates")
        display_rp = rp_table.copy()
        for col in ['flow_cfs', 'lower_ci', 'upper_ci']:
            if col in display_rp.columns:
                display_rp[col] = display_rp[col].apply(
                    lambda x: f"{x:,.0f}" if pd.notna(x) else "N/A"
                )
        st.dataframe(display_rp.rename(columns={
            "return_period": "Years", "flow_cfs": "Flow (cfs)", "lower_ci": "Low", "upper_ci": "High",
            "distribution": "Fit"}), width="stretch", hide_index=True)
        st.caption("Low and High bound the 95% range. A 100-year flood has a 1% chance in any year. "
                   "Peaks come from the whole record, whatever years are chosen above.")

    with st.expander("How well the distributions fit"):
        diagnostics = flood_frequency_diagnostics(peak_values, distribution="lp3")
        if not diagnostics.empty:
            st.subheader("LP3 Diagnostic Table")
            st.dataframe(
                _format_frequency_diagnostics(diagnostics).head(25),
                width="stretch",
                hide_index=True,
            )
            st.caption("Observed plotting positions compared with fitted LP3 quantiles.")

        st.subheader("Distribution Comparison")
        model_rows = []
        for _name, fit in fits.items():
            model_rows.append({
                'Distribution': fit.display_name,
                'AIC': f"{fit.aic:.1f}",
                'BIC': f"{fit.bic:.1f}",
                'KS Statistic': f"{fit.ks_statistic:.4f}",
                'KS p-value': f"{fit.ks_pvalue:.4f}",
            })
        st.dataframe(pd.DataFrame(model_rows), width="stretch", hide_index=True)
        st.caption("Lower AIC/BIC = better fit. Best distribution listed first.")


def _render_figures(data, site_id: str, desc: str, site_info: dict, period, has_stage: bool) -> None:
    """Figures to download. They draw themselves when the choice changes."""
    keys = figure_set_picker(period.years, has_stage)
    if not keys:
        st.info("Tap at least one figure.")
        return

    def make():
        chosen = data
        if plots_need_climate(keys):
            with st.spinner("Loading basin climate (about 10 seconds the first time)..."):
                chosen = add_climate(data, site_id, site_info["latitude"], site_info["longitude"], period.start, period.end)
        if "flood_frequency" in keys:
            split = split_peaks(load_peaks(site_id))
            name = st.session_state.get(f"peak_group_{site_id}", split.default)
            if name in split.groups:  # the same peaks as the Floods view
                chosen = {**chosen, "peaks": split.groups[name].assign(group=name)}
        if "rating_curve" in keys and not is_ecology(site_id):
            try:
                measured, rating = _load_measurements(site_id)
                if rating is not None and len(usable(measured)) >= MIN_MEASUREMENTS:
                    chosen = {**chosen, "measurements": measured, "rating": rating}
            except UsgsRequestError:
                pass  # the figure falls back to daily values and says so
        with st.spinner("Drawing..."):
            fig = create_multi_plot(
                plots=keys, layout=PlotLayout.AUTO, site_id=site_id, title=f"{desc}, water years {period}", dpi=150,
                data={key: chosen[key] for key in ("df_q", "df_merged", "analysis_results", "peaks", "measurements", "rating") if key in chosen}, finish=False,
            )
            return {
                "files": figure_files(fig),
                "climate_note": chosen["climate_note"],
                "report": build_plot_analysis_report(
                    site_id=site_id, site_desc=desc, plot_keys=keys, df_q=chosen["df_q"], df_merged=chosen["df_merged"]),
            }

    result = remember("figures", (site_id, period, tuple(keys), st.session_state.get(f"peak_group_{site_id}")), make)
    if result["climate_note"]:
        st.caption(result["climate_note"])
    show_figure(result["files"], f"{site_id}_{period.first}-{period.last}")
    with st.expander("Written summary of these figures"):
        st.markdown(result["report"])
        st.download_button(
            "Download summary", data=result["report"], file_name=f"{site_id}_plot_analysis.md",
            mime="text/markdown", key="btn_report",
        )


def _render_views(data, site_id: str, desc: str, site_info: dict, period, has_stage: bool) -> None:
    """One view at a time, from the ones this record can fill."""
    record = yearly_summary(full_record(site_id)[columns.DISCHARGE])
    views = _plot_views(has_stage, period.years, int(record.loc[similar_years.FIRST_YEAR:, "complete"].sum()))
    if st.session_state.get("site_view") not in views:
        st.session_state["site_view"] = views[0]
    view = st.pills("View", views, key="site_view", required=True, label_visibility="collapsed")

    if view == "This year":
        _render_year_view(site_id, site_info, period)
    elif view == "Similar years":
        _render_similar_years(site_id, site_info)
    elif view == "Hydrograph":
        _render_hydrograph_view(data, desc, has_stage, site_id)
        _render_hydrograph_note(data)
    elif view == "Duration":
        render_metric_cards(data["df_q"], data.get("df_merged"), section="duration")
        _render_duration_view(data, desc)
    elif view == "Raster":
        show_chart(raster_hydrograph(data["df_q"], discharge_col="Discharge_cfs", title=""), key="plotly_raster")
    elif view == "Floods":
        _render_frequency_view(site_id, desc)
    elif view == "Drought":
        render_drought(data["df_q"][columns.DISCHARGE], site_id, site_info, period.start, period.end)
    elif view == "Baseflow":
        render_baseflow(data["df_q"], desc)
    elif view == "Rating":
        _render_rating_view(data["df_q"], site_id, desc)
    else:
        _render_figures(data, site_id, desc, site_info, period, has_stage)


def show():
    """Render the Site Analysis page."""
    site_id = gage_picker("Gage")
    site_info = get_cached_site_info(site_id)
    render_station(site_id, site_info, period_picker([site_id]))


def _render_status_note(df_q: pd.DataFrame) -> None:
    """Length of the record and how much of it is approved, provisional, or estimated."""
    first, last = df_q.index.min(), df_q.index.max()
    text = f"{len(df_q):,} days of flow, {first:%b %Y} to {last:%b %Y}"
    if columns.STATUS in df_q:
        counts = df_q[columns.STATUS].value_counts()
        text += ": " + ", ".join(f"{days:,} {name.lower()}" for name, days in counts.items())
    st.caption(text + ".")


def render_station(site_id: str, site_info: dict, period) -> None:
    """The analysis page for one gage, whichever agency runs it."""
    desc = site_info["description"]
    with st.spinner("Loading discharge data..."):
        data = _load_site_data(site_id, site_info["latitude"], site_info["longitude"], period.start, period.end)
    warn_about_missing_ranges(site_id, DEFAULT_DISCHARGE_CODE, period.start, period.end)
    if data is None:
        st.info(f"This gage has no discharge in water years {period}. Move the slider to years with bars.")
        return
    has_stage = columns.STAGE in data["df_q"]
    _render_status_note(data["df_q"])
    _render_views(data, site_id, desc, site_info, period, has_stage)
    with st.expander("What this record shows"):
        render_insight_board(summarize_flow_context(data["df_q"]))
        render_insight_board(summarize_recommendations(has_stage, period.years))
    render_data_download(data["df_q"], filename_prefix=site_id)
