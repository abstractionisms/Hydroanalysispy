"""
Upstream area of a gage: outline and rivers from the USGS network (NLDI), and
dams from the National Inventory of Dams.

These hardly change, so outlines and rivers are downloaded once and kept.
"""

import json
import re
from typing import Any, Dict, List, Optional

import numpy as np
import requests
from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.prepared import prep

from ..core.logging_setup import get_logger
from ..core.paths import CACHE_DIR
from .inventory import get_site_info

logger = get_logger(__name__)

BASIN_DIR = CACHE_DIR / "basins"
NLDI_URL = "https://api.water.usgs.gov/nldi/linked-data"
DAMS_URL = (
    "https://geospatial.sec.usace.army.mil/dls/rest/services/NID/"
    "National_Inventory_of_Dams_Public_Service/FeatureServer/0/query"
)
SQ_KM_PER_SQ_MI = 2.58999

# A gage can snap to the wrong stream. Do not trust an outline whose area is
# this far from the published drainage area.
MAX_AREA_MISMATCH = 0.5


# Parts of a reservoir's rim that the inventory lists with the storage of the whole
SIDE_STRUCTURE = re.compile(r"\b(dike|dyke|channel|structure|saddle|auxiliary|embankment|levee|wing)\b", re.I)


def area_km2(outline: BaseGeometry) -> float:
    """Approximate area of a longitude/latitude polygon."""
    return outline.area * 111.32 ** 2 * float(np.cos(np.radians(outline.centroid.y)))


def basin_outline(station_id: str, lat: float, lon: float) -> Optional[BaseGeometry]:
    """
    Upstream basin of a USGS or Ecology gage, or None when it is unreliable.

    USGS gages are looked up by number, others by position on the network.
    Raises requests.RequestException when the service cannot be reached.
    """
    path = BASIN_DIR / f"{station_id}.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        return shape(saved) if saved else None

    outline = _download_outline(station_id, lat, lon)
    if outline is not None and not _area_is_plausible(station_id, outline):
        outline = None
    BASIN_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mapping(outline) if outline is not None else None), encoding="utf-8")
    return outline


def upstream_rivers(station_id: str, lat: float, lon: float, distance_km: float = 100) -> List[BaseGeometry]:
    """River lines upstream of a gage, up to a distance along the network."""
    path = BASIN_DIR / f"{station_id}_rivers_{distance_km:.0f}.json"
    if path.exists():
        return [shape(line) for line in json.loads(path.read_text(encoding="utf-8"))]
    source = _network_source(station_id, lat, lon)
    found = _features(f"{source}/navigation/UT/flowlines", f="json", distance=distance_km) if source else []
    lines = [item["geometry"] for item in found if item.get("geometry")]
    BASIN_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lines), encoding="utf-8")
    return [shape(line) for line in lines]


def dams_in_basin(outline: BaseGeometry) -> List[Dict[str, Any]]:
    """
    Dams inside a basin, largest storage first.

    One dam can be listed as several structures (Post Falls has four), each with
    the storage of the whole reservoir, so only the first of each is kept. They
    can have their own NIDID, but share the start of FEDERAL_ID: ID00220S002.
    Dikes around one lake share only a name (Lake Tapps has 14), so a dike or
    side channel near a larger structure of the same name is left out too.
    """
    response = requests.get(DAMS_URL, params={
        "where": "1=1", "geometry": ",".join(map(str, outline.bounds)),
        "geometryType": "esriGeometryEnvelope", "inSR": 4326, "outSR": 4326,
        "outFields": "NIDID,FEDERAL_ID,NAME,DAM_HEIGHT,NID_STORAGE,YEAR_COMPLETED,PRIMARY_PURPOSE",
        "orderByFields": "NID_STORAGE DESC", "resultRecordCount": 2000, "f": "geojson",
    }, timeout=30)
    response.raise_for_status()
    area = prep(outline)
    dams: Dict[str, Dict[str, Any]] = {}
    for item in response.json().get("features", []):
        about = item["properties"]
        dam_id = re.sub(r"S\d+$", "", about.get("FEDERAL_ID") or about["NIDID"])
        if not item.get("geometry") or dam_id in dams or not area.contains(shape(item["geometry"])):
            continue
        dams[dam_id] = {
            "name": about["NAME"], "height_ft": about["DAM_HEIGHT"], "storage_acre_ft": about["NID_STORAGE"],
            "year": about["YEAR_COMPLETED"], "purpose": about["PRIMARY_PURPOSE"],
            "longitude": item["geometry"]["coordinates"][0], "latitude": item["geometry"]["coordinates"][1],
        }
    kept: List[Dict[str, Any]] = []
    for dam in sorted(dams.values(), key=lambda dam: -(dam["storage_acre_ft"] or 0)):
        if not (SIDE_STRUCTURE.search(dam["name"]) and any(_same_lake(dam, other) for other in kept)):
            kept.append(dam)
    return kept


def _same_lake(dam: Dict[str, Any], other: Dict[str, Any]) -> bool:
    """Whether two structures share the first two words of a name and stand within about 10 km."""
    names = [str(d["name"]).lower().split()[:2] for d in (dam, other)]
    away = np.hypot(dam["latitude"] - other["latitude"],
                    (dam["longitude"] - other["longitude"]) * np.cos(np.radians(dam["latitude"])))
    return names[0] == names[1] and away < 0.1


def _network_source(station_id: str, lat: float, lon: float) -> Optional[str]:
    """Where the gage sits on the river network, as an NLDI path."""
    if str(station_id).isdigit():
        return f"nwissite/USGS-{station_id}"
    nearest = _features("comid/position", coords=f"POINT({lon} {lat})")
    return f"comid/{nearest[0]['properties']['identifier']}" if nearest else None


def _download_outline(station_id: str, lat: float, lon: float) -> Optional[BaseGeometry]:
    source = _network_source(station_id, lat, lon)
    found = _features(f"{source}/basin", f="json") if source else []
    return shape(found[0]["geometry"]) if found else None


def _features(path: str, **params) -> list:
    response = requests.get(f"{NLDI_URL}/{path}", params=params, timeout=60)
    if response.status_code == 404:
        return []
    response.raise_for_status()
    return response.json().get("features", [])


def _area_is_plausible(station_id: str, outline: BaseGeometry) -> bool:
    if not str(station_id).isdigit():
        return True
    published = (get_site_info(station_id) or {}).get("drain_area_sq_mi")
    if not published or np.isnan(published):
        return True
    ratio = area_km2(outline) / (published * SQ_KM_PER_SQ_MI)
    if abs(ratio - 1) <= MAX_AREA_MISMATCH:
        return True
    logger.warning(f"Basin outline for {station_id} is {ratio:.1f} times its published area; ignoring it")
    return False
