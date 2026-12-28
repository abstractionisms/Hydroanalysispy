"""Data fetching and parsing modules for hydrology package."""

from .usgs import (
    DailyValuesResult,
    fetch_daily_values,
    fetch_daily_values_result,
    fetch_discharge_data,
    DEFAULT_PARAM_DISCHARGE,
    DEFAULT_PARAM_STAGE,
)
from .climate import load_climate
from .inventory import (
    load_inventory,
    get_site_info,
    get_multiple_sites,
    search_sites,
)
from .nwm import NWMClient, NWMForecast, compare_nwm_usgs, get_forecast_skill
from .groundwater import (
    fetch_usgs_groundwater_measurements,
    normalize_usgs_groundwater_measurements,
)

__all__ = [
    'DailyValuesResult',
    'fetch_daily_values',
    'fetch_daily_values_result',
    'fetch_discharge_data',
    'load_climate',
    'load_inventory',
    'get_site_info',
    'get_multiple_sites',
    'search_sites',
    'DEFAULT_PARAM_DISCHARGE',
    'DEFAULT_PARAM_STAGE',
    # National Water Model
    'NWMClient',
    'NWMForecast',
    'compare_nwm_usgs',
    'get_forecast_skill',
    'fetch_usgs_groundwater_measurements',
    'normalize_usgs_groundwater_measurements',
]
