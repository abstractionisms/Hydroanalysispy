"""The water-year wheel."""

import re

import numpy as np
import pandas as pd
from shapely.geometry import LineString, box

from hydrology.visualization import year_wheel as wheel

DAYS = pd.RangeIndex(1, 366)


def _usual(low=50.0, high=500.0):
    return pd.DataFrame({p: v for p, v in zip(["p10", "p25", "p50", "p75", "p90"], np.geomspace(low, high, 5))}, index=DAYS)


def test_october_is_at_the_top_and_january_at_the_right():
    top, right = wheel._polar(1, 100), wheel._polar(93, 100)

    assert abs(top[0] - wheel.CENTER) < 1e-9 and top[1] == wheel.CENTER - 100
    assert right[0] > wheel.CENTER + 99 and abs(right[1] - wheel.CENTER) < 3


def test_more_flow_is_further_out_and_dry_days_sit_on_the_inner_edge():
    radius = wheel._radius_scale(pd.Series([0.0, 80.0], index=[1, 2]), _usual())

    assert radius(0) == wheel.INNER == radius(50.0)
    assert wheel.INNER < radius(100) < radius(400) < radius(500) == wheel.OUTER


def test_missing_days_break_the_line():
    flow = pd.Series([100.0] * 20 + [np.nan] * 10 + [100.0] * 5)
    flow.index = range(1, 36)

    line = re.findall(r'<path d="([^"]+)" fill="none" stroke="[^"]+" stroke-width="4"', wheel.year_wheel_svg(flow, _usual()))[0]

    assert line.count("M") == 2


def test_rivers_go_inside_only_when_they_fill_the_basin():
    basin, gage = box(-120, 45, -119, 46), (-120.0, 45.5)
    long, short = LineString([(-119.05, 45.5), (-120, 45.5)]), LineString([(-119.8, 45.5), (-120, 45.5)])
    flow = pd.Series(100.0, index=DAYS)

    filled = wheel.year_wheel_svg(flow, _usual(), basin, [long], gage, middle="7|cfs")
    empty = wheel.year_wheel_svg(flow, _usual(), basin, [short], gage, middle="7|cfs")

    assert ">7<" not in filled and ">7<" in empty


def test_a_basin_of_any_shape_stays_inside_the_ring():
    for shape in (box(-120, 45, -110, 45.2), box(-120, 40, -119.9, 49), box(-120, 45, -119.99, 45.01)):
        svg = wheel.basin_svg(shape, [], (shape.bounds[0], shape.bounds[1]))
        points = [float(n) for n in re.findall(r"[\d.]+", re.search(r'<path d="([^"]+)"', svg)[1])]
        away = np.hypot(np.array(points[::2]) - wheel.CENTER, np.array(points[1::2]) - wheel.CENTER)
        assert away.max() <= wheel.BASIN_RADIUS + 0.1


def test_rivers_get_wider_where_they_join():
    c = wheel.palette.current()
    creeks = [LineString([(0, y), (1, 0)]) for y in (1.0, -1.0, 2.0)]
    river = LineString([(1, 0), (2, 0)])

    classes = wheel._river_classes([*creeks, river], c)

    assert river in classes[-1][2] and classes[-1][0] > classes[0][0]
