# HydroPlot

Streamlit dashboard for exploring USGS streamflow, climate context, and reach-scale hydrology.

**Use the app:** [hydroplot.streamlit.app](https://hydroplot.streamlit.app)

## Features

- **Stations:** every USGS and Washington Ecology gage in one list and map, colored by how today's flow compares with the season. The chosen gage opens as a water-year wheel with its upstream rivers.
- **Site Analysis:** this year against the usual range with the precipitation that fed it, plus hydrograph, duration, floods, drought, baseflow, rating, and figures to download.
- **Similar years:** the seven past years most like this one on a date, how they ended, and whether that has beaten expecting a usual year.
- **Compare:** 2 to 4 gages over the water years they share, or an earlier and a later period at one gage.
- **Reach Analysis:** gain or loss between gages on the same river.
- **Watershed:** basin, rivers, and dams above a gage, and USGS gages across the country.

Periods are water years, picked from what each gage really has. Choices and figures stay when you change pages. The app follows your light or dark setting.

## Package Structure

```
hydrology/
├── core/                    # Configuration and utilities
│   ├── config.py           # JSON/YAML config management
│   ├── parameters.py       # USGS parameter codes (discharge, stage, temp, etc.)
│   ├── paths.py            # Portable path handling
│   ├── logging_setup.py    # Centralized logging
│   ├── timezone.py         # Timezone normalization (UTC)
│   └── huc_regions.py      # HUC watershed region definitions
│
├── data/                    # Data fetching modules
│   ├── usgs.py             # USGS NWIS daily/instantaneous values
│   ├── climate.py          # PRISM temperature/precipitation over a gage's basin
│   ├── basins.py           # Upstream basin outlines, rivers, and dams
│   ├── snow.py             # SNOTEL snow water in the mountains above a gage
│   ├── gages.py            # Running gages in one list for USGS and Ecology, with record years
│   ├── records.py          # Daily record of any gage, in one format
│   ├── ecology_export.py   # Washington Ecology discharge and stage
│   ├── inventory.py        # Local site inventory parsing
│   ├── national_inventory.py  # National USGS inventory by HUC-2
│   ├── nwm.py              # NOAA National Water Model forecasts
│   └── nldi.py             # USGS NLDI river network navigation
│
├── analysis/                # Statistical analysis
│   ├── seasonal_context.py # One water year against the others
│   ├── trends.py           # Mann-Kendall, linear regression trends
│   ├── stage_discharge.py  # Power-law rating curve fitting
│   └── multisite.py        # Cross-site correlation analysis
│
├── visualization/           # Plotting
│   ├── plots.py            # 30+ plot functions and the plot registry
│   ├── registry.py         # PlotSpec: one description per plot
│   ├── interactive.py      # Interactive charts
│   ├── year_wheel.py       # The water-year wheel and river map
│   ├── palette.py          # Light and dark colors
│   └── composer.py         # Multi-panel layout system
│
├── app/                     # Streamlit dashboard
│   ├── app.py              # Entry point and navigation
│   ├── state.py            # What stays when the page changes
│   ├── water_years.py      # The period picker
│   ├── maps.py             # The clickable gage map
│   ├── plot_config.py      # Which figures each page offers
│   ├── styles.py           # Layout and styles
│   └── page_modules/       # Dashboard page implementations
│
└── scripts/                 # CLI tools
    ├── analyze_sites.py    # Config-driven batch analysis
    └── example_analysis.py # Example workflow
```

## Data Sources

| Source | Data | API |
|--------|------|-----|
| **USGS NWIS** | Discharge, stage, water quality | https://api.waterdata.usgs.gov |
| **Ecology streamflow gages** | Discharge and stage from the Freshwater DataStream export service, averaged to daily values | https://apps.ecology.wa.gov/ContinuousFlowAndWQ |
| **NRCS SNOTEL** | Daily snow water at mountain stations in the basin | https://wcc.sc.egov.usda.gov/awdbRestApi |
| **PRISM (RCC-ACIS)** | Daily temperature and precipitation, averaged over the upstream basin | https://www.rcc-acis.org |
| **USGS NLDI** | River network topology | https://api.water.usgs.gov/nldi/ |
| **National Inventory of Dams** | Dams inside a basin | https://nid.sec.usace.army.mil |
| **NOAA NWM** | Water model forecasts | https://api.water.noaa.gov/nwps/v1 |
| **USGS WBD** | HUC watershed boundaries | WMS layers |

## USGS API Key

The app works without a key for light use. USGS limits requests per hour, so for a shared or deployed app get a free key at https://api.waterdata.usgs.gov/signup/ and set it as `API_USGS_PAT`:

- Streamlit Cloud: **Settings > Secrets**, add `API_USGS_PAT = "your key"`
- Your computer: set an environment variable with that name

Never commit the key.

## Requirements

- Python 3.11 on Streamlit Cloud (`runtime.txt`)
- pandas >= 2.0.0, < 3.0.0
- numpy >= 1.24.0
- scipy >= 1.10.0
- matplotlib >= 3.7.0
- streamlit >= 1.69.0
- folium >= 0.14.0
- scikit-learn >= 1.2.0
- pymannkendall >= 1.4.3

See `requirements.txt` for complete list.

## License

MIT License - see [LICENSE](LICENSE) file.

## Acknowledgments

- **USGS** - Streamflow data via NWIS API and HUC watershed boundary WMS layers
- **NOAA** - National Water Model forecasts via Water Prediction Service
- **PRISM Climate Group** (Oregon State University) and the **Regional Climate Centers** - Climate data
- **Streamlit** - Web application framework
- **Folium** - Interactive mapping
