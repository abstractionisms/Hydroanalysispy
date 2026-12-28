"""
Refresh the list of SNOTEL stations that report snow water. Run it about once a year.

    python -m scripts.update_snow_stations
"""

import pandas as pd

from hydrology.data.snow import STATIONS_CSV, _get

METERS_PER_FOOT = 0.3048


def snow_water_years(station: dict) -> list:
    """First calendar year of each running daily snow water series at a station."""
    return [int(series["beginDate"][:4]) for series in station.get("stationElements", [])
            if series["elementCode"] == "WTEQ" and series["durationName"] == "DAILY" and series["endDate"] >= "2100"]


def main() -> None:
    found = _get("stations", stationTriplets="*:*:SNTL", activeOnly="true", elements="WTEQ",
                 durations="DAILY", returnStationElements="true")
    found = [s for s in found if snow_water_years(s)]
    stations = pd.DataFrame({
        "station": [s["stationTriplet"] for s in found],
        "name": [s["name"].strip() for s in found],
        "latitude": [round(s["latitude"], 4) for s in found],
        "longitude": [round(s["longitude"], 4) for s in found],
        "elevation_m": [round(s["elevation"] * METERS_PER_FOOT) for s in found],
        "first_year": [min(snow_water_years(s)) for s in found],
    })
    stations.sort_values("station").to_csv(STATIONS_CSV, index=False)
    print(f"{len(stations)} snow stations saved")


if __name__ == "__main__":
    main()
