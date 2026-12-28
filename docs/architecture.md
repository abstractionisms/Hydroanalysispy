# HydroPlot Architecture Notes

HydroPlot is organized around five user-facing workflows. New features should land in the workflow where the user decision happens, not in a catch-all tools page.

## Workflows

- **Stations** (`overview`): find a gage from the list or map, see its water-year wheel, rivers, and current condition.
- **Site Analysis** (`single-analysis`): one selected gage. This year, similar years, hydrograph, duration, raster, floods, drought, baseflow, rating, and figures share one plot workspace.
- **Compare Sites** (`comparisons`): 2 to 4 gages, or two periods at one gage. The multi-gage chart is one mode at a time.
- **Reach Analysis** (`reach-analysis`): upstream/downstream gage pairs, gain/loss screening, reach map and figures, and future groundwater observation support.
- **Watershed** (`watershed`): basin, rivers, and dams above a gage, the national gage list, and future well/log context.

## Plot Surface

Site Analysis has one plot workspace. Do not add a second plot builder or a separate indicator launcher on that page. A view may load its own data when it is selected. Compare Sites draws one multi-gage chart mode at a time.

## Interface Rules

- **One gage.** `gage_picker()` offers every agency and shares its choice with all pages.
- **Only what exists.** Periods come from `period_picker()`, which reaches no further than the record. A view or figure that needs more than the record has is not offered: set `min_years` on its `PlotSpec`.
- **Nothing is lost.** Link pages with `st.page_link` or `st.switch_page`, never an HTML link, which starts a new session. Give buttons a `btn_` key and maps a `map_` key; every other keyed input is remembered. Keep slow results with `remember()`.
- **No generate buttons.** Figures draw when the choice changes.
- **Colors come from `palette.py`.** Show Plotly charts with `show_chart()`, which switches them to day colors.
- **Say what the data show.** A title names a trend only when it beats year-to-year scatter.
- **Rivers go inside the wheel only when they fill the basin** (`rivers_fill_basin`). Large basins show the flow there instead, and always have the river map beside it.

## Groundwater Source Rules

Groundwater support should be implemented as public-source tiers with explicit eligibility.

1. **USGS groundwater field measurements**
   - Public monitoring data.
   - Eligible for time-series screening when enough records exist.
   - First implementation target.

2. **Washington Ecology EIM groundwater data**
   - Public Ecology/partner monitoring data when accessed through published search/download/API paths.
   - Eligible only after schema and public access are verified.

3. **Washington Ecology well logs / well reports**
   - Public context data, but locations and private-well details can be sensitive or approximate.
   - Context only unless a record is clearly a monitoring time series with usable public measurements.
   - Do not expose owner, address, parcel, phone/email, or other private fields.

## Groundwater UI Placement

- Primary: **Reach Analysis**
  - Button-driven "Find public groundwater data" for the selected reach.
  - Show monitoring wells separately from context-only well logs.
  - Map markers must identify source and eligibility.
  - Trend/correlation summaries only for eligible monitoring time series.

- Secondary: **Watershed**
  - Basin-scale well/log inventory context.
  - No reach-level interpretation.

- Later/optional: **Site Analysis**
  - Single-gage nearby groundwater context if it supports an actual user workflow.

## Station Data Flow

```
USGS Water Data ┐
Ecology export ┼─> fetch_* (download, parse) ─> series_store (local copy) ─> records.load_station ─> pages, scripts
PRISM climate ─┤
SNOTEL snow   ─┘
```

- **One format.** `records.load_station()` returns `Discharge_cfs`, optional `Gage_Height_ft`, and `status` (Approved, Provisional, Estimated) for USGS and Ecology gages. Add an agency there, not in a page. Column names live in `core/columns.py`.
- **One download path.** Pages and scripts read through `series_store`. It downloads only dates it does not hold, rechecks the last 120 days hourly, and refreshes a series every 30 days. Failed downloads are never saved.
- **Climate means the basin.** `load_climate()` averages PRISM over the upstream area, never the gage point alone, and says so when it cannot. Pages load it only for figures that use it.
- **Snow is an index.** `load_snow()` averages long-running SNOTEL stations in the basin. It compares one winter with others and is not the volume of snow. No station means no snow panel.
- **A match is not a forecast.** `similar_years` tests itself on past years for the gage and date, and the page must say when it does no better than the usual year. Do not lower `HELPS`: luck alone comes close to it.
- **Ratings are judged by hand measurements.** `data/ratings.py` loads them with the official rating. Compare with the base rating, not the shifted one: the shift is set from the newest measurements, so agreement would prove nothing.
- **One kind of river per flood estimate.** `analysis/peaks.py` separates regulated peaks by their USGS codes, as PeakFQ does. The page names the river the number describes.
- **Running gages only.** The list holds gages with daily flow in the past year. Refresh it yearly with `scripts/update_usgs_gages.py`, `update_ecology_records.py`, and `update_snow_stations.py`.
- **Few, large requests.** USGS limits requests per hour. Ask for the whole range and split only on failure.
- **"No data" is not "failed".** Loaders return `failed_ranges`, and pages must show them.
- **Keep dry and tidal days.** Zero and negative flows are measurements. Code that needs a logarithm excludes them itself and accounts for the share it left out.
- **One calculation.** Statistics live in `analysis/`. Plots call them and only draw.
- **One plot description.** To add a plot, write its function and one `PlotSpec` in `visualization/plots.py`.

Ecology's export service is what the "Export Station Data" button on the station page calls. It is not a documented API. If it changes, `ecology_export.py` is the only file to update.

## Data And Performance Rules

- Do not fetch groundwater data automatically on every Streamlit rerun.
- Cache public-data calls by source, reach bounds, dates, and buffer distance.
- Normalize provider output into a safe schema before UI rendering.
- Drop private fields at the data boundary.
- Label approximate locations and context-only sources in the UI.
- Avoid claiming calibrated groundwater modeling; use "screening", "proxy", and "observation support".

## Definition Of Done

A change to data loading or a calculation is finished when:

1. A test fails without the change and passes with it.
2. The expected value comes from somewhere else: a published table, SciPy, or the agency's own file. The code under test does not supply its own answer.
3. `python -m pytest tests` passes.
4. `python -m scripts.check_stations` passes on real gages, and `python -m scripts.check_app` when a page changed. An accepted exception goes in `KNOWN_LIMITS` with its reason; do not loosen a check to make it pass.
5. A person has reviewed any published number that moves.

If three attempts do not get there, write down what is blocking and narrow the task.

## Verification Pattern

Each new data source needs:

- Unit tests for normalization.
- Eligibility tests that prevent context-only records from being analyzed.
- Fixture/mocked tests for missing values, sparse time series, and private-field removal.
- One validation case in `docs/cases/` once the workflow produces a useful output.

