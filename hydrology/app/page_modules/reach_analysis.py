"""
Reach page: what happens to the flow between two gages on one river.
"""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from hydrology.analysis.reach_gain_loss import summarize_reach_gain_loss
from hydrology.app.maps import reach_map
from hydrology.app.plot_config import REACH_PLOTS
from hydrology.app.shared import (
    fetch_climate, fetch_station, figure_files, gage_picker, get_cached_site_info,
    get_gages, logger, plots_need_climate, show_chart, show_figure, warn_about_missing_ranges)
from hydrology.app.state import remember
from hydrology.app.water_years import period_picker
from hydrology.core import DEFAULT_DISCHARGE_CODE, columns
from hydrology.core.timezone import ensure_utc
from hydrology.data.basins import upstream_rivers
from hydrology.data.nldi import discover_related_sites
from hydrology.visualization.interactive import baseflow_waterfall, interactive_reach
from hydrology.visualization.plots import PLOTS

# A rating good to 5% at both gages cannot tell a smaller difference from zero
MEASUREMENT_ERROR = 0.05
CLASS_NAMES = {"gaining": "Gaining", "losing": "Losing", "neutral": "No clear change", "insufficient_data": "Too little data"}


def _signed_navigation_distance(site_id, related_sites, origin_site_id):
    """Return signed distance from an NLDI anchor; upstream is negative."""
    if site_id == origin_site_id:
        return 0.0
    for site in related_sites:
        if str(site.get("site_id")) != str(site_id):
            continue
        distance = site.get("distance_km")
        direction = str(site.get("direction", "")).lower()
        if distance is None or direction not in {"upstream", "downstream"}:
            return None
        signed = float(distance)
        return -signed if direction == "upstream" else signed
    return None


def _estimate_reach_km(upstream_id, downstream_id, related_sites, origin_site_id):
    """Estimate reach length from navigation distances relative to one anchor."""
    upstream_distance = _signed_navigation_distance(upstream_id, related_sites, origin_site_id)
    downstream_distance = _signed_navigation_distance(downstream_id, related_sites, origin_site_id)
    if upstream_distance is None or downstream_distance is None:
        return None
    reach_km = abs(downstream_distance - upstream_distance)
    return round(reach_km, 2) if reach_km > 0 else None


def _clip_flowlines_between_gages(flowlines, upstream_lat, upstream_lon, downstream_lat, downstream_lon):
    """Clip a flowline layer to the portion between selected upstream/downstream gages."""
    if flowlines is None or getattr(flowlines, "empty", True):
        return None

    try:
        import geopandas as gpd
        from shapely.geometry import Point

        original_crs = flowlines.crs
        work = flowlines
        upstream_point = Point(float(upstream_lon), float(upstream_lat))
        downstream_point = Point(float(downstream_lon), float(downstream_lat))

        if original_crs is not None and getattr(original_crs, "is_geographic", False):
            work = flowlines.to_crs(epsg=3857)
            points = gpd.GeoSeries([upstream_point, downstream_point], crs=original_crs).to_crs(epsg=3857)
            upstream_point = points.iloc[0]
            downstream_point = points.iloc[1]

        path = _trace_flowline_path_between_points(work.geometry, upstream_point, downstream_point)
        if path is None or path.is_empty:
            return None

        clipped_gdf = gpd.GeoDataFrame({"segment": ["selected reach"]}, geometry=[path], crs=work.crs)
        if original_crs is not None and clipped_gdf.crs != original_crs:
            clipped_gdf = clipped_gdf.to_crs(original_crs)
        return clipped_gdf
    except Exception as e:
        logger.warning(f"Could not clip selected reach flowlines: {e}")
        return None


def _iter_lines(geometries):
    """Yield LineString parts from a geometry collection."""
    for geom in geometries:
        if geom is None or geom.is_empty:
            continue
        if geom.geom_type == "LineString":
            yield geom
        elif geom.geom_type == "MultiLineString":
            yield from geom.geoms


def _coord_key(coord, precision=6):
    """Round map coordinates so shared NHD segment endpoints connect."""
    return (round(float(coord[0]), precision), round(float(coord[1]), precision))


def _nearest_segment_projection(lines, point):
    """Return the nearest segment plus the projected point on that segment."""
    from shapely.geometry import LineString

    best = None
    for line_index, line in enumerate(lines):
        coords = list(line.coords)
        for segment_index, (start, end) in enumerate(zip(coords, coords[1:])):
            segment = LineString([start, end])
            if segment.length == 0:
                continue
            distance_on_segment = segment.project(point)
            projected = segment.interpolate(distance_on_segment)
            distance_to_point = projected.distance(point)
            candidate = (distance_to_point, line_index, segment_index, projected)
            if best is None or candidate[0] < best[0]:
                best = candidate
    return best


def _add_graph_edge(graph, left_key, right_key, left_coord, right_coord):
    """Add an undirected weighted edge to a coordinate graph."""
    from math import hypot

    if left_key == right_key:
        return
    weight = hypot(right_coord[0] - left_coord[0], right_coord[1] - left_coord[1])
    graph.setdefault(left_key, {})[right_key] = weight
    graph.setdefault(right_key, {})[left_key] = weight


def _shortest_coord_path(graph, start_key, end_key):
    """Dijkstra path through the flowline coordinate graph."""
    import heapq

    queue = [(0.0, start_key, [start_key])]
    visited = set()
    while queue:
        distance, node, path = heapq.heappop(queue)
        if node == end_key:
            return path
        if node in visited:
            continue
        visited.add(node)
        for neighbor, weight in graph.get(node, {}).items():
            if neighbor not in visited:
                heapq.heappush(queue, (distance + weight, neighbor, path + [neighbor]))
    return None


def _trace_flowline_path_between_points(geometries, upstream_point, downstream_point):
    """Trace the connected NHD path between two projected gage points."""
    from shapely.geometry import LineString, Point

    lines = list(_iter_lines(geometries))
    if not lines:
        return None

    upstream_projection = _nearest_segment_projection(lines, upstream_point)
    downstream_projection = _nearest_segment_projection(lines, downstream_point)
    if upstream_projection is None or downstream_projection is None:
        return None

    projection_by_segment = {}
    _, up_line_idx, up_segment_idx, up_projected = upstream_projection
    _, dn_line_idx, dn_segment_idx, dn_projected = downstream_projection
    projection_by_segment.setdefault((up_line_idx, up_segment_idx), []).append(("upstream", up_projected))
    projection_by_segment.setdefault((dn_line_idx, dn_segment_idx), []).append(("downstream", dn_projected))

    graph = {}
    coordinates = {}
    start_key = None
    end_key = None

    for line_index, line in enumerate(lines):
        coords = list(line.coords)
        for segment_index, (segment_start, segment_end) in enumerate(zip(coords, coords[1:])):
            segment = LineString([segment_start, segment_end])
            split_points = [(0.0, None, Point(segment_start))]
            for label, projected in projection_by_segment.get((line_index, segment_index), []):
                split_points.append((segment.project(projected), label, projected))
            split_points.append((segment.length, None, Point(segment_end)))
            split_points = sorted(split_points, key=lambda item: item[0])

            keyed_points = []
            for _, label, point in split_points:
                key = _coord_key(point.coords[0])
                coordinates[key] = point.coords[0]
                if label == "upstream":
                    start_key = key
                elif label == "downstream":
                    end_key = key
                keyed_points.append((key, point.coords[0]))

            for (left_key, left_coord), (right_key, right_coord) in zip(keyed_points, keyed_points[1:]):
                _add_graph_edge(graph, left_key, right_key, left_coord, right_coord)

    if start_key is None or end_key is None:
        return None

    path_keys = _shortest_coord_path(graph, start_key, end_key)
    if not path_keys or len(path_keys) < 2:
        return None

    return LineString([coordinates[key] for key in path_keys])


def _candidate_position(site):
    """Return the user-facing network position for a candidate site."""
    direction = str(site.get("direction", "unknown")).lower()
    navigation_mode = str(site.get("navigation_mode", "")).lower()
    if "trib" in navigation_mode:
        return "Tributary"
    if direction == "upstream":
        return "Upstream"
    if direction == "downstream":
        return "Downstream"
    return "Anchor"


def _build_reach_candidate_options(origin_site_id, origin_name, related_sites):
    """Build labeled gage options for reach selectors."""
    candidates = [
        {
            "site_id": str(origin_site_id),
            "label": f"Anchor | {origin_site_id} | 0.0 km | {origin_name}",
            "name": origin_name,
            "position": "Anchor",
            "distance_km": 0.0,
        }
    ]
    for site in related_sites:
        site_id = str(site.get("site_id", ""))
        if not site_id:
            continue
        position = _candidate_position(site)
        distance = site.get("distance_km")
        distance_label = f"{float(distance):.1f} km" if distance is not None else "distance unknown"
        name = site.get("name") or site.get("description") or ""
        candidates.append(
            {
                "site_id": site_id,
                "label": f"{position} | {site_id} | {distance_label} | {name}",
                "name": name or site_id,
                "position": position,
                "distance_km": float(distance) if distance is not None else None,
            }
        )

    position_order = {"Anchor": 0, "Upstream": 1, "Tributary": 2, "Downstream": 3}
    candidates.sort(
        key=lambda candidate: (
            position_order.get(candidate["position"], 9),
            candidate["distance_km"] if candidate["distance_km"] is not None else 9999.0,
        )
    )
    return candidates


def _pair_label(gage, where):
    """The other gage of a reach, in words: name, distance, and position."""
    distance = gage.get("distance_km")
    how_far = f"{distance:.0f} km {where}" if distance is not None else where
    return f"{gage['name']} ({gage['site_id']}), {how_far}"


def _pair_key(upstream_id, downstream_id):
    """Return a stable selected-reach key."""
    return f"{upstream_id}__{downstream_id}"


def _build_recommended_reach_pairs(origin_site_id, candidates, max_pairs=12):
    """Build processable upstream/downstream reach pairs for the workspace."""
    origin_site_id = str(origin_site_id)
    by_position = {"Upstream": [], "Downstream": [], "Tributary": []}
    for candidate in candidates:
        site_id = str(candidate.get("site_id", ""))
        if not site_id or site_id == origin_site_id:
            continue
        position = candidate.get("position")
        if position in by_position:
            by_position[position].append(candidate)

    def distance_value(candidate):
        distance = candidate.get("distance_km")
        return float(distance) if distance is not None else 9999.0

    for values in by_position.values():
        values.sort(key=distance_value)

    pairs = []
    for upstream in by_position["Upstream"]:
        name = upstream["name"]
        pairs.append({
            "key": _pair_key(upstream["site_id"], origin_site_id),
            "upstream_id": str(upstream["site_id"]),
            "downstream_id": origin_site_id,
            "label": _pair_label(upstream, "upstream"),
            "kind": "mainstem upstream",
            "distance_km": upstream.get("distance_km"),
            "name": name,
        })
    for downstream in by_position["Downstream"]:
        name = downstream["name"]
        pairs.append({
            "key": _pair_key(origin_site_id, downstream["site_id"]),
            "upstream_id": origin_site_id,
            "downstream_id": str(downstream["site_id"]),
            "label": _pair_label(downstream, "downstream"),
            "kind": "mainstem downstream",
            "distance_km": downstream.get("distance_km"),
            "name": name,
        })
    for tributary in by_position["Tributary"]:
        name = tributary["name"]
        pairs.append({
            "key": _pair_key(tributary["site_id"], origin_site_id),
            "upstream_id": str(tributary["site_id"]),
            "downstream_id": origin_site_id,
            "label": _pair_label(tributary, "on a tributary"),
            "kind": "tributary context",
            "distance_km": tributary.get("distance_km"),
            "name": name,
        })

    seen = set()
    unique_pairs = []
    for pair in pairs:
        if pair["key"] in seen:
            continue
        seen.add(pair["key"])
        unique_pairs.append(pair)
    return unique_pairs[:max_pairs]


@st.cache_data(ttl=86400, show_spinner=False)
def _reach_pairs(anchor_id, anchor_name, distance_km, known_ids):
    """Reaches that start or end at a gage, with their length along the river."""
    related = discover_related_sites(anchor_id, direction="both", distance_km=distance_km,
                                     include_tributaries=True, max_sites=25, only_sites=set(known_ids))
    names = get_gages().set_index("site_id")["description"]
    related = [{**site, "name": names.get(site["site_id"], site.get("name"))} for site in related]
    pairs = _build_recommended_reach_pairs(
        anchor_id, _build_reach_candidate_options(anchor_id, anchor_name, related), max_pairs=25)
    return [{**pair, "reach_km": _estimate_reach_km(pair["upstream_id"], pair["downstream_id"], related, anchor_id)}
            for pair in pairs]


def show():
    """Render the Reach Analysis page."""
    anchor_id = gage_picker("Gage on the river", usgs_only=True)
    anchor = get_cached_site_info(anchor_id)
    distance_km = st.select_slider("Look for other gages within (km along the river)", [25, 50, 75, 150, 300],
                                   value=75, key="reach_distance")
    gages = get_gages()
    with st.spinner("Finding gages on the same river..."):
        try:
            pairs = _reach_pairs(anchor_id, anchor["description"], float(distance_km),
                                 tuple(gages.loc[gages["agency"] == "USGS", "site_id"]))
        except Exception as error:
            logger.warning(f"River network lookup failed for {anchor_id}: {error}")
            st.error("The USGS river network did not respond. Try again in a minute.")
            return
    if not pairs:
        st.info("No other gage was found that close. Try a longer distance or another gage.")
        return

    by_key = {pair["key"]: pair for pair in pairs}
    if st.session_state.get("reach_pair") not in by_key:
        st.session_state["reach_pair"] = pairs[0]["key"]
    pair = by_key[st.selectbox("Compare with", list(by_key), key="reach_pair",
                               format_func=lambda key: by_key[key]["label"])]
    period = period_picker([pair["upstream_id"], pair["downstream_id"]], key="reach_years")
    _show_reach(pair, period)


def _show_reach(pair, period):
    """Summary, map, and charts for one reach."""
    start, end = period.start, period.end
    gages = [get_cached_site_info(pair[side]) for side in ("upstream_id", "downstream_id")]
    with st.spinner("Loading flow at both gages..."):
        records = [fetch_station(gage["site_id"], start, end)[0] for gage in gages]
    for gage, record in zip(gages, records):
        warn_about_missing_ranges(gage["site_id"], DEFAULT_DISCHARGE_CODE, start, end)
        if record is None:
            st.error(f"No discharge at {gage['description']} in this period.")
            return
    upstream, downstream = (ensure_utc(record) for record in records)

    summary = summarize_reach_gain_loss(upstream[columns.DISCHARGE], downstream[columns.DISCHARGE], pair["reach_km"])
    if summary["classification"] == "insufficient_data":
        st.warning("These gages have no days in common in this period.")
        return
    _render_summary(pair, gages, summary, upstream[columns.DISCHARGE], downstream[columns.DISCHARGE])

    names = [gage["description"][:40] for gage in gages]
    view = st.pills("Chart", ["Flow and gain", "Map", "Baseflow breakdown", "Figures"], default="Flow and gain",
                    key="reach_view", required=True, label_visibility="collapsed")
    if view == "Flow and gain":
        show_chart(interactive_reach(upstream[columns.DISCHARGE], downstream[columns.DISCHARGE], *names), key="chart_reach")
    elif view == "Map":
        _render_map(pair, gages)
    elif view == "Baseflow breakdown":
        figure = baseflow_waterfall(upstream, downstream, upstream_name=names[0], downstream_name=names[1],
                                    title="Where the downstream flow comes from")
        show_chart(figure, key="chart_waterfall")
        if isinstance(figure.layout.meta, str) and figure.layout.meta.strip():
            st.caption(figure.layout.meta)
    else:
        _render_figures(pair, gages, upstream, downstream, period)


def _render_summary(pair, gages, summary, upstream, downstream):
    paired = pd.concat({"up": upstream, "down": downstream}, axis=1).dropna()
    clear = ((paired["down"] - paired["up"]).abs() > MEASUREMENT_ERROR * paired.max(axis=1)).mean()
    result, low, per_km, days = st.columns(4)
    result.metric("Typical change", f"{summary['median_gain_cfs']:+,.0f} cfs",
                  delta=CLASS_NAMES[summary["classification"]], delta_color="off", delta_arrow="off",
                  help="Median of downstream minus upstream flow on the same day.")
    low.metric("At low flow", f"{summary['low_flow_median_gain_cfs']:+,.0f} cfs",
               help="The same, on the driest quarter of days upstream. Closest to groundwater exchange.")
    per_km.metric("Per km", f"{summary['median_gain_cfs_per_km']:+,.1f} cfs" if pair["reach_km"] else "N/A",
                  delta=f"{pair['reach_km']:.0f} km of river" if pair["reach_km"] else None, delta_color="off", delta_arrow="off")
    days.metric("Days compared", f"{summary['n_days']:,.0f}")
    st.caption(
        f"From {gages[0]['description']} to {gages[1]['description']}. The change is larger than typical "
        f"measurement error (5%) on {clear:.0%} of days. It includes tributaries, diversions, and withdrawals, "
        "not only groundwater."
        + (" The upstream gage is on a tributary, so most of the change is the main river." if "tributary" in pair["kind"] else "")
    )


def _render_map(pair, gages):
    upstream, downstream = gages
    distance = max(pair["reach_km"] or 50, 10) * 1.3
    rivers, path = [], None
    with st.spinner("Loading the river network..."):
        try:
            rivers = upstream_rivers(downstream["site_id"], downstream["latitude"], downstream["longitude"],
                                     round(min(distance, 300)))
            import geopandas as gpd

            path = _clip_flowlines_between_gages(
                gpd.GeoDataFrame(geometry=rivers, crs="EPSG:4326"), upstream["latitude"], upstream["longitude"],
                downstream["latitude"], downstream["longitude"])
        except Exception as error:
            logger.warning(f"Reach map incomplete: {error}")
    reach_map(upstream, downstream, rivers, None if path is None else path.geometry.iloc[0])


def _render_figures(pair, gages, upstream, downstream, period):
    chosen = st.pills("Figures", REACH_PLOTS, selection_mode="multi", key="reach_figures",
                      default=["reach_comparison", "reach_index", "seasonal_gain_loss"],
                      format_func=lambda key: PLOTS[key].name)
    if not chosen:
        st.info("Tap at least one figure.")
        return

    def make():
        climate, note = None, None
        if plots_need_climate(chosen):
            with st.spinner("Loading basin climate (about 10 seconds the first time)..."):
                gage = gages[1]  # its basin contains the upstream one
                climate, note = fetch_climate(gage["site_id"], gage["latitude"], gage["longitude"], period.start, period.end)
        with st.spinner("Drawing..."):
            return {"note": note, "files": figure_files(_draw(chosen, gages, upstream, downstream, climate))}

    result = remember("reach", (pair["key"], period, tuple(chosen)), make)
    if result["note"]:
        st.caption(result["note"])
    show_figure(result["files"], f"reach_{pair['key']}")


def _draw(plots, gages, upstream, downstream, climate):
    """Reach figures in one sheet, two across when there are several."""
    across = 1 if len(plots) <= 2 else 2
    rows = -(-len(plots) // across)
    figure, axes = plt.subplots(rows, across, figsize=(9 * across, 5 * rows), dpi=150, squeeze=False)
    names = [gage["description"][:40] for gage in gages]
    for ax, key in zip(axes.flat, plots):
        PLOTS[key].function(ax, df_upstream=upstream, df_downstream=downstream, df_q=downstream, df_climate=climate,
                            config={"upstream_name": names[0], "downstream_name": names[1]})
    for ax in list(axes.flat)[len(plots):]:
        ax.set_visible(False)
    figure.suptitle(f"{names[0]} \u2192 {names[1]}", fontsize=14, fontweight="bold")
    figure.tight_layout()
    return figure
