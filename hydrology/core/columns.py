"""
Column names shared by data loaders, analysis, plots, and the app.

Loaders rename provider fields to these names once, at the data boundary.
"""

DISCHARGE = "Discharge_cfs"
STAGE = "Gage_Height_ft"
TEMPERATURE = "Temp_C"
PRECIPITATION = "Precip_mm"

# How settled a daily value is, on one scale for every agency
STATUS = "status"
APPROVED = "Approved"
PROVISIONAL = "Provisional"
ESTIMATED = "Estimated"

# Annual peak records
PEAK_DATE = "peak_date"
PEAK_DISCHARGE = "peak_discharge_cfs"
PEAK_STAGE = "peak_gage_height_ft"
