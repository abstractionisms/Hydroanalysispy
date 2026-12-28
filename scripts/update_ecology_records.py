"""
Refresh when each Ecology gage has discharge and stage.

Reads each station page once, about a second apart, and rewrites
hydrology/data/catalogs/ecology_record_periods.csv. The app reads that file so
that it can show what a gage has before anyone selects it. Once a year is
enough: only the end date of active gages moves, and the app treats those as
reaching today.

    python -m scripts.update_ecology_records
"""

import re
import time
from html import unescape

import pandas as pd

from hydrology.data.ecology import load_ecology_stations
from hydrology.data.ecology_export import STATION_URL, _get, parse_series_ids
from hydrology.data.gages import ECOLOGY_RECORDS
from hydrology.data.ecology_datastream import EcologyDataError

ROW = re.compile(r"<tr.*?</tr>", re.S)
PERIOD = re.compile(r'data-label="Period of Record">\s*(\d{4}-\d{2}-\d{2})\s*-\s*(\d{4}-\d{2}-\d{2})')


def record_periods(html: str) -> dict:
    """First and last day of discharge and stage from a station page."""
    found = {}
    for row in ROW.findall(html):
        period = PERIOD.search(row)
        text = unescape(re.sub(r"<[^>]+>", " ", row)).strip()
        for name, column in (("Discharge", "discharge"), ("Gage Height", "stage")):
            if period and text.startswith(name):
                found[f"{column}_begin"], found[f"{column}_end"] = period.groups()
    if "Discharge" not in parse_series_ids(html):  # a period is listed, but there is nothing to download
        found.pop("discharge_begin", None)
        found.pop("discharge_end", None)
    return found


def main():
    rows = []
    for code in load_ecology_stations()["station_code"]:
        try:
            rows.append({"station_code": code, **record_periods(_get(STATION_URL, {"sta": code}).text)})
        except EcologyDataError as error:
            print(f"{code}: {error}")
            rows.append({"station_code": code})
        time.sleep(0.8)
    columns = ["station_code", "discharge_begin", "discharge_end", "stage_begin", "stage_end"]
    frame = pd.DataFrame(rows).reindex(columns=columns)
    frame.to_csv(ECOLOGY_RECORDS, index=False)
    print(f"{frame['discharge_begin'].notna().sum()} of {len(frame)} gages have discharge")


if __name__ == "__main__":
    main()
