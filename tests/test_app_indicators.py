import pandas as pd

from hydrology.app.page_modules import indicators


def test_precipitation_comes_from_the_basin(monkeypatch):
    days = pd.date_range("2024-01-01", periods=3)
    monkeypatch.setattr(indicators, "fetch_climate", lambda site, lat, lon, start, end: (
        pd.DataFrame({"Precip_mm": [1.2, None, 4.5], "Temp_C": 1.0}, index=days), f"basin of {site}"))

    result = indicators._fetch_precip_data_result("12422500", "47.6", "-117.4", "2024-01-01", "2024-01-03")

    assert result["precip"].tolist() == [1.2, 4.5]
    assert result["note"] == "basin of 12422500"


def test_precipitation_needs_coordinates():
    result = indicators._fetch_precip_data_result("12422500", None, None, "2024-01-01", "2024-01-03")

    assert result["precip"] is None
    assert "coordinates" in result["note"]


def test_summarize_baseflow_methods_returns_dashboard_fields():
    from hydrology.app.page_modules.indicators import _summarize_baseflow_methods

    flow = pd.Series([100, 110, 130, 120, 105, 95, 90, 100], index=pd.date_range("2024-01-01", periods=8))

    summary = _summarize_baseflow_methods(flow)

    assert {"Lyne-Hollick BFI", "Eckhardt BFI", "Difference", "Agreement"}.issubset(summary)


def test_a_month_that_has_just_begun_is_not_a_drought():
    from hydrology.analysis.indicators import calculate_spi, calculate_sri

    days = pd.date_range("2005-01-01", "2025-06-10", freq="D")
    steady = pd.Series(5.0 + (days.dayofyear % 7) + days.year % 3, index=days)

    spi, sri = calculate_spi(steady, windows=[1])["SPI_1"], calculate_sri(steady, windows=[1])["SRI_1"]

    assert pd.isna(spi["2025-06-30"]) and pd.isna(sri["2025-06-30"])
    assert pd.notna(spi["2025-05-31"]) and pd.notna(sri["2025-05-31"])
