"""
Rebuild the list of USGS gages: every one in the Pacific Northwest (hydrologic
region 17) with daily flow in the past year.

    python -m scripts.update_usgs_gages

Prints what was added and removed. Run it about once a year, together with
scripts.update_ecology_records and scripts.update_snow_stations.
"""

import pandas as pd

from hydrology.data.gages import RUNNING_WITHIN
from hydrology.data.inventory import DEFAULT_INVENTORY, INVENTORY_COLUMNS, load_inventory
from hydrology.data.usgs_api import get_items

REGION = "17"
REGION_BOUNDS = "-124.9,40.9,-109.0,49.1"  # west, south, east, north
BATCH = 100

# Our column -> the USGS field it comes from
FIELDS = {
    "site_id": "monitoring_location_number", "description": "monitoring_location_name",
    "latitude": "latitude", "longitude": "longitude", "datum": "original_horizontal_datum",
    "coord_accuracy": "horizontal_positional_accuracy_code", "state_cd": "state_code", "county_cd": "county_code",
    "district_cd": "district_code", "alt": "altitude", "alt_accuracy": "altitude_accuracy",
    "alt_datum": "vertical_datum", "huc_cd": "hydrologic_unit_code", "basin_cd": "basin_code",
    "drain_area_sq_mi": "drainage_area", "contrib_drain_area_sq_mi": "contributing_drainage_area",
}


def running_gages() -> pd.Series:
    """First day of daily mean flow for each gage in the bounds that still reports, by USGS id."""
    series = pd.DataFrame(get_items(
        "time-series-metadata", bbox=REGION_BOUNDS, parameter_code="00060", statistic_id="00003",
        computation_period_identifier="Daily", properties="monitoring_location_id,begin,end",
    )).dropna(subset=["begin", "end"])
    spans = series.groupby("monitoring_location_id").agg({"begin": "min", "end": "max"})
    ends = pd.to_datetime(spans["end"].str[:10])
    return spans.loc[ends >= pd.Timestamp.now() - RUNNING_WITHIN, "begin"].str[:10]


def main() -> None:
    begin = running_gages()
    found = []
    for i in range(0, len(begin), BATCH):
        found += get_items("monitoring-locations", id=",".join(begin.index[i:i + BATCH]), skipGeometry="false")
    places = pd.DataFrame(found)
    places = places[places["hydrologic_unit_code"].astype(str).str.startswith(REGION)]
    table = pd.DataFrame({ours: places[theirs] for ours, theirs in FIELDS.items()})
    table["begin_date"] = places["id"].map(begin)
    table = table.reindex(columns=INVENTORY_COLUMNS).sort_values("site_id")

    before = load_inventory()
    for word, new, old in [("Added", table, before), ("Removed", before, table)]:
        changed = new[~new["site_id"].isin(old["site_id"])]
        print(f"{word} {len(changed)}:")
        print("\n".join(f"  {row.site_id} {row.description}" for row in changed.itertuples()))
    table.to_csv(DEFAULT_INVENTORY, sep="\t", header=False, index=False)
    print(f"{len(table)} running USGS gages saved")


if __name__ == "__main__":
    main()
