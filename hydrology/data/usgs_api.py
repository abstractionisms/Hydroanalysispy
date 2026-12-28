"""
Client for the USGS Water Data APIs (https://api.waterdata.usgs.gov).

These replace waterservices.usgs.gov, which USGS slows down from November 2026
and switches off on 22 February 2027.

The service works without a key for light use. For more requests per hour, get
a free key at https://api.waterdata.usgs.gov/signup/ and set it as the
environment variable API_USGS_PAT, or as a Streamlit secret of the same name.
"""

import os
import random
import time
from typing import Any, Dict, List, Optional

import requests

from ..core.logging_setup import get_logger

logger = get_logger(__name__)

BASE_URL = "https://api.waterdata.usgs.gov/ogcapi/v1/collections"
KEY_VARIABLE = "API_USGS_PAT"
PAGE_SIZE = 50_000
RETRY_STATUSES = {408, 429, 500, 502, 503, 504}

_refused = False  # whether the newest answer was "too many requests"


class UsgsRequestError(Exception):
    """USGS could not be reached or refused the request."""


class UsgsRateLimitError(UsgsRequestError):
    """Too many requests this hour."""


def rate_limited() -> bool:
    """Whether USGS is refusing requests until the hour is over."""
    return _refused


def get_json(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    retries: int = 4,
    base_sleep: float = 1.0,
    timeout: int = 90,
) -> Dict[str, Any]:
    """GET a JSON document, retrying temporary failures with growing pauses."""
    global _refused
    key = os.environ.get(KEY_VARIABLE, "").strip()
    headers = {"X-Api-Key": key} if key else {}
    problem = ""
    for attempt in range(retries):
        if attempt:
            time.sleep(base_sleep * 2 ** (attempt - 1) + random.random() * 0.25)
        try:
            response = requests.get(url, params=params, headers=headers, timeout=timeout)
        except requests.RequestException as error:
            problem = str(error)
            logger.warning(f"USGS request failed ({attempt + 1}/{retries}): {error}")
            continue
        _refused = response.status_code == 429
        if response.status_code == 200:
            return response.json()
        problem = f"HTTP {response.status_code}"
        logger.warning(f"USGS returned {problem} ({attempt + 1}/{retries})")
        if response.status_code == 429 and attempt:
            hint = "" if key else f" Set {KEY_VARIABLE} to a free USGS key for a higher limit."
            raise UsgsRateLimitError(f"USGS hourly request limit reached.{hint}")
        if response.status_code not in RETRY_STATUSES:
            break
    raise UsgsRequestError(f"USGS request failed: {problem}")


def get_items(collection: str, **filters) -> List[Dict[str, Any]]:
    """
    All records of a collection that match the filters, across pages.

    Each record is the item's properties, plus 'longitude' and 'latitude' when
    geometry was not skipped.
    """
    params: Optional[Dict[str, Any]] = {"f": "json", "limit": PAGE_SIZE, "skipGeometry": "true", **filters}
    url: Optional[str] = f"{BASE_URL}/{collection}/items"
    records: List[Dict[str, Any]] = []
    while url:
        page = get_json(url, params)
        for feature in page.get("features", []):
            record = dict(feature["properties"])
            record.setdefault("id", feature.get("id"))
            if feature.get("geometry"):
                record["longitude"], record["latitude"] = feature["geometry"]["coordinates"][:2]
            records.append(record)
        url = next((link["href"] for link in page.get("links", []) if link.get("rel") == "next"), None)
        params = None  # the next link already carries them
    return records
