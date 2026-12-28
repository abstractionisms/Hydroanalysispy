"""Climate stands for a gage's basin, from a few PRISM cells."""

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from hydrology.data import basins, climate

LONS = np.linspace(-121.5, -120.5, 25)
LATS = np.linspace(47.5, 48.5, 25)


@pytest.fixture
def service(monkeypatch, tmp_path):
    """A grid that is wetter to the west; cells east of -120.6 have no data."""
    monkeypatch.setattr(climate, "BASIN_DIR", tmp_path)
    monkeypatch.setattr(basins, "BASIN_DIR", tmp_path)
    lon, lat = np.meshgrid(LONS, LATS)
    rain = np.where(lon > -120.6, -999, 1000 + 1000 * (-lon - 120.5))
    asked = []

    def post(request):
        asked.append(request)
        if "bbox" in request:
            return {"meta": {"lat": lat.tolist(), "lon": lon.tolist(), "elev": np.full(lon.shape, 1000).tolist()},
                    "data": [["2015", rain.tolist()], ["2016", rain.tolist()]]}
        x = float(request["loc"].split(",")[0])
        days = pd.date_range(request["sdate"], request["edate"])
        return {"data": [[f"{d:%Y-%m-%d}", 5.0, "-999" if i == 1 else 1000 + 1000 * (-x - 120.5)]
                         for i, d in enumerate(days)]}

    monkeypatch.setattr(climate, "_post", post)
    return asked


def _outline(monkeypatch, shape):
    monkeypatch.setattr(climate, "basin_outline", lambda *a: shape)


def test_a_few_cells_match_the_whole_basin(service, monkeypatch):
    _outline(monkeypatch, box(-121.45, 47.6, -120.65, 48.4))

    data = climate.load_climate("1", 47.6, -120.7, "2020-01-01", "2020-01-05").data

    assert data["Precip_mm"].iloc[0] == pytest.approx(1000 + 1000 * (121.05 - 120.5), rel=0.02)
    assert sum("loc" in request for request in service) == climate.CELLS_PER_BASIN


def test_missing_days_stay_missing(service, monkeypatch):
    _outline(monkeypatch, box(-121.45, 47.6, -120.65, 48.4))

    data = climate.load_climate("1", 47.6, -120.7, "2020-01-01", "2020-01-05").data

    assert np.isnan(data["Precip_mm"].iloc[1])
    assert data["Temp_C"].iloc[1] == 5.0


def test_without_an_outline_the_gage_cell_is_used_and_said(service, monkeypatch):
    _outline(monkeypatch, None)

    area = climate.climate_area("1", 48.0, -121.0)

    assert len(area.cells) == 1 and not area.is_basin
    assert "may not represent" in area.describe()


def test_part_of_a_basin_outside_the_grid_is_reported(service, monkeypatch):
    _outline(monkeypatch, box(-121.0, 47.6, -120.5, 48.4))

    assert "PRISM stops at the US border" in climate.climate_area("1", 48.0, -121.0).describe()


def test_the_basin_is_looked_up_once(service, monkeypatch):
    _outline(monkeypatch, box(-121.45, 47.6, -120.65, 48.4))
    for _ in range(3):
        climate.load_climate("1", 47.6, -120.7, "2020-01-01", "2020-01-05")

    assert sum("bbox" in request for request in service) == 1
    assert sum("loc" in request for request in service) == climate.CELLS_PER_BASIN


@pytest.mark.parametrize("published, trusted", [(3000, True), (15, False), (None, True)])
def test_outlines_far_from_the_published_area_are_ignored(published, trusted, monkeypatch, tmp_path):
    monkeypatch.setattr(basins, "BASIN_DIR", tmp_path)
    monkeypatch.setattr(basins, "get_site_info", lambda s: {"drain_area_sq_mi": published})
    outline = box(-121, 47, -120, 48)
    monkeypatch.setattr(basins, "_features", lambda *a, **k: [{"geometry": outline.__geo_interface__}])

    found = basins.basin_outline("12422500", 47.5, -120.5)

    assert (found is not None) == trusted
