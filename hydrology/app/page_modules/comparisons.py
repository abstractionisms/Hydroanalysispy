"""
Compare page: gages against each other, or two periods against each other.
Only the open view runs.
"""

import streamlit as st

from hydrology.analysis.peaks import ALL, MIN_PEAKS, NATURAL, REGULATED, split_peaks
from hydrology.analysis.seasonal_context import by_water_year
from hydrology.app.page_modules.relationships import render_relationships
from hydrology.app.plot_config import compare_plot_picker
from hydrology.app.shared import (
    create_comparison_figure, figure_files, gage_picker, gages_picker, get_cached_site_info, load_peaks,
    plots_need_climate, process_site_data, show_chart, show_figure, warn_about_missing_ranges)
from hydrology.app.state import remember
from hydrology.app.water_years import (
    Period, best_period, full_record, limits, period_picker, summaries_of)
from hydrology.core import DEFAULT_DISCHARGE_CODE, columns
from hydrology.visualization.interactive import interactive_comparison, interactive_hydrograph, period_figure


@st.cache_data(ttl=3600, show_spinner=False)
def _load(site_id, start_str, end_str, with_climate=False):
    """Discharge of one gage, cached so changing the chart does not reload it."""
    gage = get_cached_site_info(site_id)
    return process_site_data(site_id, gage["latitude"], gage["longitude"], start_str, end_str, with_climate)


def show():
    """Render the Compare page."""
    view = st.pills("Compare", ["Gages", "Periods"], default="Gages", key="compare_view", required=True,
                    label_visibility="collapsed")
    if view == "Gages":
        _compare_gages()
    else:
        _compare_periods()


def _short_name(site_id: str) -> str:
    return f"{get_cached_site_info(site_id)['description'][:30]} ({site_id})"


def _has_stage(site_ids) -> bool:
    return all(get_cached_site_info(site)["has_stage"] for site in site_ids)


def _compare_gages():
    """The same water years at 2 to 4 gages."""
    chosen = gages_picker("Gages (2 to 4)", "compare_gages", 4)
    if len(chosen) < 2:
        st.info("Add at least one more gage to compare.")
        return
    period = period_picker(sorted(chosen), key="compare_years")
    with st.spinner("Loading gages..."):
        loaded = {site: _load(site, period.start, period.end) for site in chosen}
    for site in chosen:
        warn_about_missing_ranges(site, DEFAULT_DISCHARGE_CODE, period.start, period.end)
    data = {site: record for site, record in loaded.items() if record}
    if missing := [_short_name(site) for site in chosen if site not in data]:
        st.warning("No discharge in these years: " + ", ".join(missing))
    if not data:
        return
    _describe_overlap(data)

    chart = st.pills("Chart", ["Overlay", "One chart per gage", "Relationships", "Figures"], default="Overlay",
                     key="compare_chart", required=True, label_visibility="collapsed")
    if chart == "Overlay":
        figure = interactive_comparison({_short_name(site): d["df_q"] for site, d in data.items()}, title="")
        show_chart(figure, key="chart_overlay")
    elif chart == "One chart per gage":
        across = st.columns(min(len(data), 2))
        for i, (site, record) in enumerate(data.items()):
            with across[i % len(across)]:
                show_chart(interactive_hydrograph(record["df_q"], discharge_col="Discharge_cfs", title=_short_name(site)),
                           key=f"chart_gage_{i}")
    elif chart == "Relationships":
        render_relationships({site: record["df_q"] for site, record in data.items()})
    else:
        plot = compare_plot_picker("compare_plot", period.years, _has_stage(chosen))
        _draw("gages", [(site, period, _short_name(site)) for site in chosen], plot, rows=1 if len(chosen) == 2 else 2)


def _describe_overlap(data):
    """Say how many days the gages share."""
    if len(data) < 2:
        return
    shared = None
    for record in data.values():
        days = record["df_q"].index
        shared = days if shared is None else shared.intersection(days)
    st.caption(f"{len(shared):,} days with discharge at every gage."
               + (" Short overlap: compare with care." if len(shared) < 365 else ""))


def _compare_periods():
    """An earlier and a later run of water years at one gage."""
    site = gage_picker("Gage")
    summary = summaries_of([site])
    if not summary:
        st.warning("No daily discharge could be loaded for this gage.")
        return
    first, last = limits(list(summary.values()))
    if last - first < 3:
        st.info("This record is too short to compare two periods.")
        return
    best = best_period(list(summary.values()), years=200)
    length = min(max(best.years // 2, 1), 30)
    earlier = period_picker([site], "Earlier period", key="earlier",
                            default=Period(best.first, best.first + length - 1))
    later = period_picker([site], "Later period", key="later", strip=False,
                          default=Period(best.last - length + 1, best.last))
    if earlier.last >= later.first:
        st.caption("The two periods overlap, so they share some years.")

    chart = st.pills("Chart", ["Usual year", "Figures"], default="Usual year", key="period_chart", required=True,
                     label_visibility="collapsed")
    if chart == "Usual year":
        _show_usual_years(site, earlier, later)
    else:
        plot = compare_plot_picker("period_plot", min(earlier.years, later.years), _has_stage([site]))
        _draw("periods", [(site, p, f"{_short_name(site)}\n{p}") for p in (earlier, later)], plot, rows=1, same_axes=True)


def _show_usual_years(site, earlier, later):
    table = by_water_year(full_record(site)[columns.DISCHARGE])
    tables = [table.loc[:, (table.columns >= p.first) & (table.columns <= p.last)] for p in (earlier, later)]
    tables = [t.loc[:, t.notna().sum() >= 330] for t in tables]
    if min(t.shape[1] for t in tables) == 0:
        st.info("One of these periods has no complete water year. Move its slider to years with solid bars.")
        return
    before, after = (t.mean(axis=1).mean() for t in tables)
    change = f"{after / before - 1:+.0%}" if before > 0 else "not comparable"
    st.markdown(f"Mean flow was **{before:,.0f} cfs** in {earlier} and **{after:,.0f} cfs** in {later} (**{change}**).")
    show_chart(period_figure(*tables, str(earlier), str(later)), key="chart_periods")
    st.caption(f"Shading covers the middle half of years. {tables[0].shape[1]} and {tables[1].shape[1]} complete water years. Two short periods can differ "
               "by weather alone; the longer both are, the more a change means.")


def _period_peaks(site: str, period):
    """Published annual peaks in a period, of one kind of river. None with too few."""
    groups = split_peaks(load_peaks(site)).groups
    for name in (NATURAL, REGULATED, ALL):
        if name in groups:
            peaks = groups[name][groups[name]["water_year"].between(period.first, period.last)]
            if len(peaks) >= MIN_PEAKS:
                return peaks.assign(group=name)
    return None


def _draw(slot: str, panels: list, plot: str, rows: int, same_axes: bool = False):
    """The same figure for each (gage, period, title), side by side."""
    def make():
        records, titles = [], []
        with st.spinner("Drawing..."):
            for site, period, title in panels:
                record = _load(site, period.start, period.end, plots_need_climate([plot]))
                record_data = record and {key: record[key] for key in ("df_q", "df_merged", "analysis_results")}
                amount = f"{record['discharge_count']:,} days" if record else "no data"
                peaks = _period_peaks(site, period) if record and plot == "flood_frequency" else None
                if peaks is not None:
                    record_data["peaks"] = peaks
                    amount = f"{len(peaks)} peaks, {peaks['group'].iloc[0].lower()}"
                records.append(record_data)
                titles.append(f"{title}\n{amount}")
            return figure_files(create_comparison_figure(plot, records, titles, rows, -(-len(panels) // rows), same_axes=same_axes))

    show_figure(remember(f"compare_{slot}", (tuple(panels), plot), make), f"comparison_{slot}")
