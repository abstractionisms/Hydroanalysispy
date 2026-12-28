"""
Look of the app: layout, spacing, and the few pieces Streamlit has no part for.

Colors for controls come from .streamlit/config.toml, which follows the
reader's light or dark setting. Colors used here come from palette.py.
"""

from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from hydrology.visualization import palette

def apply_custom_css():
    """Add the app's own styles in the reader's colors."""
    c = palette.current()
    tokens = "".join(f"--{name.replace('_', '-')}:{value};" for name, value in vars(c).items() if isinstance(value, str))
    st.html("<style>:root{" + tokens + "}" + CSS + "</style>")


CSS = """
.stApp { background: var(--ground); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { padding: 2.4rem 1.5rem 3rem; max-width: 1200px; }

.app-title { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0 0.9rem; }
.app-title h1 { margin: 0; padding: 0; font-size: 1.35rem; font-weight: 700; }
.app-title p { margin: 0; color: var(--soft); font-size: 0.88rem; }

[data-testid="stBaseButton-primary"] p { color: var(--on-now); font-weight: 700; }

.st-key-main_nav { margin-top: 0.7rem; gap: 0.25rem; padding: 0.3rem; border: 1px solid var(--track); border-radius: 999px; background: var(--card); }
.st-key-main_nav a { padding: 0.42rem 0.95rem; border-radius: 999px; white-space: nowrap; }
.st-key-main_nav a:hover { background: var(--track); }
.st-key-main_nav a p { font-size: 0.88rem; font-weight: 600; }
.st-key-nav_current a, .st-key-nav_current a:hover { background: var(--now); }
.st-key-nav_current a p { color: var(--on-now); }

[data-testid="stMetric"] { padding: 0.8rem 0.95rem; border-radius: 0.9rem; background: var(--card); height: 100%; }
[data-testid="stMetricLabel"] p { color: var(--soft); font-size: 0.82rem; }
[data-testid="stMetricValue"] { font-size: 1.45rem; font-weight: 700; }

/* The gage at a glance: wheel, rivers, and numbers */
.hero { display: flex; gap: 1rem; overflow-x: auto; scroll-snap-type: x mandatory; scrollbar-width: none; }
.hero::-webkit-scrollbar { display: none; }
.hero figure { flex: 0 0 calc(50% - 0.5rem); margin: 0; scroll-snap-align: center; }
.hero figcaption { text-align: center; color: var(--soft); font-size: 0.82rem; padding: 0.2rem 0.5rem; }
.hero-hint { display: none; text-align: center; color: var(--soft); font-size: 0.82rem; margin-top: 0.4rem; }
.now { display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem; }
.now .flow { font-size: 3.1rem; line-height: 0.95; font-weight: 700; }
.now .unit { color: var(--soft); margin-left: 0.45rem; }
.now .season { text-align: right; line-height: 1.35; color: var(--soft); font-size: 0.92rem; }
.now .season b { color: var(--ink); }
.now .season b.dry { color: var(--low); }
.share { margin-top: 0.85rem; font-size: 0.92rem; }
.share div { display: flex; justify-content: space-between; gap: 1rem; }
.share i { display: block; height: 10px; margin-top: 0.35rem; border-radius: 5px; background: var(--track); overflow: hidden; }
.share i::before { content: ""; display: block; height: 100%; width: var(--w); border-radius: 5px; background: var(--fill); }

.map-legend { display: flex; flex-wrap: wrap; gap: 0.25rem 0.9rem; font-size: 0.8rem; color: var(--soft); }
.map-legend i { display: inline-block; width: 0.7rem; height: 0.7rem; margin-right: 0.3rem; border-radius: 50%; border: 1px solid var(--line); }
iframe[title="streamlit_folium.st_folium"] { border-radius: 0.9rem; }

.insight-board { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 0.7rem; margin-bottom: 0.8rem; }
.insight-card { padding: 0.85rem 0.95rem; border-radius: 0.9rem; background: var(--ground); }
.insight-card .label { color: var(--soft); font-size: 0.82rem; }
.insight-card .value { font-size: 1.1rem; font-weight: 700; }
.insight-card .body { font-size: 0.86rem; line-height: 1.45; }

.rating-scoreboard { display: flex; flex-wrap: wrap; gap: 0.5rem 1.4rem; margin: 0.4rem 0; }
.rating-scoreboard b { display: block; color: var(--soft); font-size: 0.78rem; font-weight: 500; }
.footer-info { color: var(--soft); text-align: center; font-size: 0.8rem; margin-top: 2rem; }

@media (max-width: 760px) {
    [data-testid="stMainBlockContainer"] { padding: 2.4rem 0.8rem 3rem; }
    .st-key-main_nav { flex-wrap: nowrap !important; overflow-x: auto; scrollbar-width: none; }
    .app-title p { display: none; }
    .hero figure { flex-basis: 100%; }
    .hero-hint { display: block; }
    /* Two metrics side by side instead of one long stack */
    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) { gap: 0.5rem !important; flex-wrap: wrap; }
    [data-testid="stColumn"]:has([data-testid="stMetric"]) {
        min-width: calc(50% - 0.25rem) !important; flex: 1 1 calc(50% - 0.25rem) !important;
    }
    [data-testid="stMetricValue"] { font-size: 1.15rem; }
    [data-testid="stElementContainer"]:has(.hydro-map-slot) + [data-testid="stElementContainer"] iframe { height: 380px !important; }
}
/* Touch screens show the chart toolbar all the time, on top of the title */
@media (hover: none) { .modebar-container { display: none; } }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
"""


def render_title(title: str, subtitle: str):
    """One line at the top of every page."""
    st.markdown(f'<div class="app-title"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>', unsafe_allow_html=True)


def render_main_nav(pages, current):
    """Links between pages. st.page_link keeps the session; an HTML link would start a new one."""
    with st.container(horizontal=True, key="main_nav"):
        for page in pages:
            if page.title == current.title:
                with st.container(key="nav_current", width="content"):
                    st.page_link(page, label=page.title, icon=None)
            else:
                st.page_link(page, label=page.title, icon=None)


def hero_html(wheel: str, wheel_note: str, basin: str = "", basin_note: str = "") -> str:
    """The wheel with the river map beside it, or one swipe away on a phone."""
    second = f"<figure>{basin}<figcaption>{escape(basin_note)}</figcaption></figure>" if basin else ""
    hint = '<div class="hero-hint">Swipe for the river map</div>' if basin else ""
    return (f'<div class="hero" tabindex="0" aria-label="Water year and river map">'
            f"<figure>{wheel}<figcaption>{escape(wheel_note)}</figcaption></figure>{second}</div>{hint}")


def share_html(label: str, share, color: str, otherwise: str = "not available") -> str:
    """A bar for a part of the usual amount. It is full at 150%."""
    if share is None:
        return f'<div class="share"><div><span>{escape(label)}</span><span>{escape(otherwise)}</span></div></div>'
    return (f'<div class="share"><div><span>{escape(label)}</span><b>{share:.0%} of usual</b></div>'
            f'<i style="--w:{min(share / 1.5, 1):.0%};--fill:var(--{color})"></i></div>')


def mark_folium_slot() -> None:
    """Mark the next Folium iframe so a phone layout can shorten it."""
    st.markdown('<div class="hydro-map-slot"></div>', unsafe_allow_html=True)


def render_insight_board(cards):
    """Render data interpretation cards with optional hover help."""
    if not cards:
        return

    html_cards = []
    for card in cards:
        if isinstance(card, dict):
            state = card.get("state", "ready")
            title = card.get("title", "")
            value = card.get("value", "")
            body = card.get("body", "")
            help_text = card.get("help") or card.get("tip") or ""
        else:
            state = getattr(card, "state", "ready")
            title = getattr(card, "title", "")
            value = getattr(card, "value", "")
            body = getattr(card, "body", "")
            help_text = getattr(card, "help", "") or getattr(card, "tip", "") or ""

        tip = f' title="{escape(str(help_text), quote=True)}"' if help_text else ""
        safe_title = escape(str(title))
        html_cards.append(
            f'<div class="insight-card {escape(str(state))}" role="group" aria-label="{safe_title}"{tip}>'
            f'<div class="label">{safe_title}</div>'
            f'<div class="value">{escape(str(value))}</div>'
            f'<div class="body">{escape(str(body))}</div>'
            "</div>"
        )

    st.markdown(
        '<div class="insight-board">' + "".join(html_cards) + "</div>",
        unsafe_allow_html=True,
    )


def render_metric_cards(
    df_q: pd.DataFrame,
    df_merged: pd.DataFrame = None,
    discharge_col: str = "Discharge_cfs",
    section: str = "all",
):
    """Render key statistics with site-specific help tooltips.

    ``section="duration"`` leaves out the length of the record.
    """
    if df_q is None or df_q.empty:
        return

    from hydrology.app.interpretation import (
        compute_hydrologic_profile,
        dynamic_metric_relevance,
        format_metric_relevance_markdown,
        metric_help_text,
    )

    def _help(key: str) -> str:
        return metric_help_text(key, df_q, df_merged, discharge_col)

    show_record = section in ("all", "record")
    show_duration = section in ("all", "duration")
    profile = (
        compute_hydrologic_profile(df_q, df_merged, discharge_col)
        if show_duration or section == "all"
        else {}
    )

    if show_record:
        if section == "record":
            st.caption("Record coverage for the selected period (hover metrics for tips).")
        col1, col2 = st.columns(2)
        if hasattr(df_q.index, "min") and hasattr(df_q.index, "max"):
            years = (df_q.index.max() - df_q.index.min()).days / 365.25
            with col1:
                st.metric("Record Length", f"{years:.1f} yrs", help=_help("record_length"))
        with col2:
            st.metric("Data Points", f"{len(df_q):,}", help=_help("data_points"))

    if show_duration and discharge_col in df_q.columns:
        series = pd.to_numeric(df_q[discharge_col], errors="coerce").dropna()
        series = series[series >= 0]
        if len(series) == 0:
            return

        if section == "duration":
            st.markdown("##### Duration statistics")
            st.caption(
                "These map to the flow-duration curve below: "
                "**Q10** ≈ high-flow end · **Q50** median · **Q90** low-flow end. "
                "Hover each metric for site-specific context."
            )

        mean_q = float(series.mean())
        max_q = float(series.max())
        median_q = float(series.median())
        col3, col4 = st.columns(2)
        with col3:
            delta = None
            if np.isfinite(mean_q) and np.isfinite(median_q) and median_q > 0:
                skew_pct = (mean_q / median_q - 1.0) * 100
                if abs(skew_pct) >= 15:
                    delta = f"{skew_pct:+.0f}% vs median"
            st.metric(
                "Mean Flow",
                f"{mean_q:,.0f} cfs",
                delta=delta,
                delta_color="off",
                help=_help("mean_flow"),
            )
        with col4:
            st.metric(
                "Peak Flow",
                f"{max_q:,.0f} cfs",
                help=_help("peak_flow"),
            )

        if len(series) >= 30:
            q10 = float(np.percentile(series, 90))
            q50 = float(np.percentile(series, 50))
            q90 = float(np.percentile(series, 10))
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Q10 (high)", f"{q10:,.0f} cfs", help=_help("q10"))
            with c2:
                st.metric("Q50 (median)", f"{q50:,.0f} cfs", help=_help("q50"))
            with c3:
                st.metric("Q90 (low)", f"{q90:,.0f} cfs", help=_help("q90"))

        card_keys = ["mean_flow", "peak_flow", "q10", "q50", "q90"]
        if section == "all":
            card_keys = ["record_length", "data_points"] + card_keys
        regime_label = (
            profile.get("regime_plain", "this period") if profile.get("ok") else "this period"
        )
        expander_title = f"What these duration stats mean — {regime_label}"
        with st.expander(expander_title, expanded=False):
            if profile.get("ok"):
                st.caption(
                    f"Site-specific: Q10/Q90≈{profile['q10_q90']:.1f}, "
                    f"regime **{regime_label}**."
                )
            rows = dynamic_metric_relevance(
                df_q, df_merged, discharge_col=discharge_col, metric_keys=card_keys
            )
            if rows:
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            st.markdown(
                format_metric_relevance_markdown(
                    ["spi_sri", "rating_r2"],
                    df_q=df_q,
                    df_merged=df_merged,
                )
            )


def render_footer():
    """Render footer with app info."""
    st.markdown("""
    <div class="footer-info">
        <p><strong>HydroPlot</strong> · USGS · WA Ecology · PRISM · NLDI · NWM
        · <a href="https://github.com/abstractionisms/Hydroanalysispy" target="_blank">GitHub</a>
        · Built for clean gage-to-reach workflows</p>
    </div>
    """, unsafe_allow_html=True)
