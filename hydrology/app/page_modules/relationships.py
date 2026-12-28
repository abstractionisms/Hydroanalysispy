"""How the flow at several gages moves together: correlation and travel time."""

import pandas as pd
import streamlit as st

from hydrology.analysis.multisite import MultiSiteAnalyzer
from hydrology.app.shared import get_cached_site_info
from hydrology.core import columns

DIRECTIONS = {
    "upstream": "First gage leads", "downstream": "Second gage leads",
    "parallel": "Same day", "unknown": "Unclear",
}


def render_relationships(flows: dict) -> None:
    """Pairwise correlation and lag for daily flow at each gage."""
    if len(flows) < 2:
        st.info("Add at least one more gage with data.")
        return
    names = {site: get_cached_site_info(site)["description"][:40] for site in flows}
    analyzer = MultiSiteAnalyzer()
    for site, frame in flows.items():
        analyzer.add_site(site, name=names[site])
        analyzer.data[site] = frame.rename(columns={columns.DISCHARGE: "value"})[["value"]].dropna()
    days = len(analyzer.get_synchronized_data())
    if days < 60:
        st.warning(f"These gages share only {days} days, too few to compare.")
        return
    st.dataframe(pd.DataFrame([
        {
            "First gage": names[pair.site_a], "Second gage": names[pair.site_b],
            "Correlation": round(pair.correlation, 2), "Best match after (days)": abs(pair.lag_days),
            "Timing": DIRECTIONS.get(pair.relationship, "Unclear"), "Days compared": pair.n_observations,
        }
        for pair in analyzer.analyze_all_pairs()
    ]), width="stretch", hide_index=True)
    st.caption(
        "Correlation is high for most gages in one region because they share a season. "
        "Timing shows which gage changes first, not that water flows from one to the other."
    )
