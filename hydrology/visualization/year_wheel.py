"""
The water-year wheel: a year of flow as a ring, read like a clock from October.

The ring shows the usual range for each day and a line shows this year. Inside
it are the gage's own upstream rivers where they fill the basin, and the latest
flow where they would leave it mostly empty.
"""

import math
from html import escape
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from shapely.geometry.base import BaseGeometry

from . import palette

CENTER = 175.0
INNER, OUTER = 116.0, 170.0
BASIN_RADIUS = 104.0
FILLS_BASIN = 0.7
MAX_RIVERS = 260
MONTHS = [("Oct", 0, -181), ("Jan", 188, 5), ("Apr", 0, 192), ("Jul", -188, 5)]


def year_wheel_svg(
    this_year: pd.Series,
    usual: Optional[pd.DataFrame],
    outline: Optional[BaseGeometry] = None,
    rivers: Iterable[BaseGeometry] = (),
    gage: Optional[Tuple[float, float]] = None,
    label: str = "",
    middle: str = "",
) -> str:
    """
    Draw the wheel as one SVG.

    Args:
        this_year: Flow by day of the water year, 1 to 365
        usual: Percentiles for the same days from seasonal_context.usual_flow()
        outline, rivers, gage: Upstream basin, drawn inside the ring when given;
            gage is (longitude, latitude)
        label: What a screen reader says
        middle: Large text for the center when no basin is drawn
    """
    c = palette.current()
    radius = _radius_scale(this_year, usual)

    def ring(values: pd.Series) -> str:
        points = [_polar(day, radius(value)) for day, value in values.iloc[::4].items()]
        return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points) + "Z"

    parts = []
    if usual is not None:
        smooth = pd.concat([usual, usual, usual]).rolling(9, center=True).mean().iloc[len(usual):2 * len(usual)]
        for outer, inner, color in [("p90", "p75", c.wet), ("p75", "p25", c.usual), ("p25", "p10", c.dry)]:
            parts.append(f'<path fill-rule="evenodd" d="{ring(smooth[outer])}{ring(smooth[inner])}" fill="{color}"/>')
        parts.append(f'<path d="{ring(smooth["p50"])}" fill="none" stroke="{c.median}" stroke-width="1.2" stroke-dasharray="3 4"/>')
    else:  # too few years for a range, so only a guide for the eye
        parts.append(f'<circle cx="175" cy="175" r="{(INNER + OUTER) / 2}" fill="none" stroke="{c.track}" stroke-width="{OUTER - INNER}" opacity="0.5"/>')
    rivers = list(rivers)
    if outline is not None and gage is not None and rivers_fill_basin(outline, rivers, gage):
        parts.append(_basin(outline, rivers, gage, c))
    elif middle:
        big, _, small = middle.partition("|")
        parts.append(
            f'<text x="175" y="184" text-anchor="middle" font-size="46" font-weight="700" fill="{c.ink}">{escape(big)}</text>'
            f'<text x="175" y="208" text-anchor="middle" font-size="14" fill="{c.soft}">{escape(small)}</text>')
    parts.append(_this_year(this_year, radius, c))
    parts += [f'<text x="{CENTER + x:.0f}" y="{CENTER + y:.0f}" text-anchor="middle" font-size="13" fill="{c.soft}">{name}</text>'
              for name, x, y in MONTHS]
    return (f'<svg viewBox="-34 -28 418 406" role="img" aria-label="{escape(label, quote=True)}" '
            f'style="display:block;width:100%;max-width:460px;margin:0 auto">{"".join(parts)}</svg>')


def rivers_fill_basin(outline: BaseGeometry, rivers: Iterable[BaseGeometry], gage: Tuple[float, float]) -> bool:
    """
    Whether the mapped rivers reach most of the way up the basin.

    Rivers are loaded for 100 km upstream, so a large basin would show a few
    lines in one corner of an empty shape.
    """
    rivers = list(rivers)
    if not rivers:
        return False

    def reach(shapes) -> float:
        points = np.concatenate([np.array(line.coords)[:, :2] for line in shapes])
        away = (points - gage) * [math.cos(math.radians(gage[1])), 1]
        return float(np.linalg.norm(away, axis=1).max())

    lines = [part for line in rivers for part in getattr(line, "geoms", [line])]
    edges = [part.exterior for part in getattr(outline, "geoms", [outline])]
    return reach(lines) >= FILLS_BASIN * reach(edges)


def basin_svg(outline: BaseGeometry, rivers: Iterable[BaseGeometry], gage: Tuple[float, float], label: str = "") -> str:
    """The upstream basin and its rivers on their own, for any size of basin."""
    c = palette.current()
    return (f'<svg viewBox="58 58 234 234" role="img" aria-label="{escape(label, quote=True)}" '
            f'style="display:block;width:100%;max-width:460px;margin:0 auto">{_basin(outline, list(rivers), gage, c)}</svg>')


def _radius_scale(this_year: pd.Series, usual: Optional[pd.DataFrame]):
    """Log scale from flow to radius that fits the ring. Dry days sit on its inner edge."""
    shown = this_year.to_numpy(dtype=float)
    if usual is not None:
        shown = np.concatenate([usual[["p10", "p90"]].to_numpy(dtype=float).ravel(), shown])
    shown = shown[np.isfinite(shown) & (shown > 0)]
    low, high = (shown.min(), shown.max()) if shown.size else (1.0, 10.0)
    low = max(low, high / 1e4)
    span = max(math.log(high / low), 0.7)

    def radius(flow: float) -> float:
        if not flow > low:
            return INNER
        return min(INNER + (OUTER - INNER) * math.log(flow / low) / span, OUTER)

    return radius


def _polar(day: float, radius: float) -> Tuple[float, float]:
    angle = (day - 1) / 365 * 2 * math.pi - math.pi / 2
    return CENTER + radius * math.cos(angle), CENTER + radius * math.sin(angle)


def _this_year(flow: pd.Series, radius, c) -> str:
    """This year's line, broken where days are missing, with a dot on the last day."""
    pieces, previous = [], None
    known = flow.dropna()
    for day, value in known.items():
        x, y = _polar(day, radius(value))
        pieces.append(f"{'L' if previous == day - 1 else 'M'}{x:.1f} {y:.1f}")
        previous = day
    if not pieces:
        return ""
    x, y = _polar(known.index[-1], radius(known.iloc[-1]))
    line = "".join(pieces)
    dot = "" if len(known) >= 360 else f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7.5" fill="{c.now}" stroke="{c.ground}" stroke-width="3"/>'
    return (f'<path d="{line}" fill="none" stroke="{c.ground}" stroke-width="8" stroke-linejoin="round" stroke-linecap="round"/>'
            f'<path d="{line}" fill="none" stroke="{c.now}" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>{dot}')


def _basin(outline, rivers, gage, c) -> str:
    """Basin and rivers scaled into a circle, with wider lines where more river joins."""
    largest = max(getattr(outline, "geoms", [outline]), key=lambda part: part.area)
    west, south, east, north = largest.bounds
    squeeze = math.cos(math.radians((south + north) / 2))
    points = np.array(largest.exterior.coords)[:, :2] * [squeeze, 1]
    middle, reach = _enclosing_circle(points)
    scale = BASIN_RADIUS / reach
    step = reach / 160  # detail finer than this is under a pixel

    def draw(line) -> str:
        xy = np.array(line.simplify(step).coords)[:, :2] * [squeeze, 1]
        x, y = CENTER + (xy[:, 0] - middle[0]) * scale, CENTER - (xy[:, 1] - middle[1]) * scale
        return "M" + "L".join(f"{a:.1f} {b:.1f}" for a, b in zip(x, y))

    parts = [f'<path d="{draw(largest.exterior)}Z" fill="{c.basin}" stroke="{c.basin_edge}" stroke-width="1.3"/>']
    for width, color, lines in _river_classes(rivers, c):
        parts.append(f'<path d="{"".join(draw(line) for line in lines)}" fill="none" stroke="{color}" '
                     f'stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/>')
    x = CENTER + (gage[0] * squeeze - middle[0]) * scale
    y = CENTER - (gage[1] - middle[1]) * scale
    parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6.5" fill="{c.gage}" stroke="{c.ground}" stroke-width="2.5"/>')
    return "".join(parts)


def _enclosing_circle(points: np.ndarray) -> Tuple[np.ndarray, float]:
    """A circle around all points, close to the smallest one (Ritter's method)."""
    first = points[0]
    a = points[np.argmax(np.linalg.norm(points - first, axis=1))]
    b = points[np.argmax(np.linalg.norm(points - a, axis=1))]
    center, radius = (a + b) / 2, np.linalg.norm(a - b) / 2
    for _ in range(200):
        away = np.linalg.norm(points - center, axis=1)
        far = int(np.argmax(away))
        if away[far] <= radius * 1.0001:
            break
        radius = (radius + away[far]) / 2
        center = center + (points[far] - center) * (away[far] - radius) / away[far]
    return center, float(np.linalg.norm(points - center, axis=1).max())


def _river_classes(rivers: Iterable[BaseGeometry], c) -> List[Tuple[float, str, list]]:
    """Rivers grouped by how much river lies upstream of each piece, thinnest first."""
    lines = [part for line in rivers for part in getattr(line, "geoms", [line])]
    if not lines:
        return []

    def node(coordinate):
        return round(coordinate[0], 5), round(coordinate[1], 5)

    into: Dict[tuple, list] = {}
    for i, line in enumerate(lines):
        into.setdefault(node(line.coords[-1]), []).append(i)
    total = [line.length for line in lines]
    waiting = {i: len([j for j in into.get(node(line.coords[0]), []) if j != i]) for i, line in enumerate(lines)}
    starts: Dict[tuple, list] = {}
    for i, line in enumerate(lines):
        starts.setdefault(node(line.coords[0]), []).append(i)
    ready = [i for i, count in waiting.items() if count == 0]
    while ready:  # from the headwaters down
        i = ready.pop()
        for j in starts.get(node(lines[i].coords[-1]), []):
            if j != i:
                total[j] += total[i]
                waiting[j] -= 1
                if waiting[j] == 0:
                    ready.append(j)
    order = np.argsort(total)[::-1][:MAX_RIVERS]
    most = total[order[0]]
    classes: Dict[int, list] = {}
    for i in order:
        share = (total[i] / most) ** 0.5
        classes.setdefault(0 if share < 0.12 else 1 if share < 0.35 else 2 if share < 0.7 else 3, []).append(lines[i])
    return [([0.7, 1.2, 2.2, 3.6][k], c.rivers[k], classes[k]) for k in sorted(classes)]
