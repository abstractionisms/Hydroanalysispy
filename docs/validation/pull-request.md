## What this does

- Moves USGS data to the Water Data APIs. The old service closes on 22 February 2027.
- Fixes flood, 7Q10, low-flow, baseflow, and daily-average calculations.
- Loads Ecology gages through the DataStream export service, in the same format and workspace as USGS gages.
- Keeps local copies of downloads and loads in parallel, so pages open faster.
- Averages climate over each gage's upstream basin. At the gage alone, four of eight test rivers carried more water than fell as rain and snow.
- Fixes the live map: it ranked rivers by size instead of showing seasonal conditions.
- Keeps choices and figures when the page changes, and picks periods as water years from what each gage has.
- Adds the water-year wheel, new linked charts, and light and dark themes.
- Adds mountain snow, and past years that stood where this one stands, with a test of how far to trust them.
- Leaves regulated and dam-failure peaks out of flood estimates, and says which river each number describes.
- Judges ratings by USGS field measurements and the official rating instead of daily flow computed from stage.
- Lists only gages with flow in the past year: 788 USGS (62 were missing) and 60 Ecology.
- Adds `scripts/loop.py`: bounded attempts, saved state, and a pass that counts only for the exact code.
- Removes the HyRiver packages, which are no longer needed.
- Moves shared calculations, column names, and plot descriptions to one place each.

## Check before merging

- [ ] Try it first: `python run_dashboard.py`, or a second Streamlit app on this branch.
- [ ] In GitHub, Settings > Branches, require the "tests" check on `main`. Until then a failing change can be merged.
- [ ] Re-run any published flood, 7-day low-flow, or baseflow figures. They will change.
- [ ] Add a USGS key as `API_USGS_PAT` in Streamlit secrets (see the README).
- [ ] Open Site Analysis for one USGS and one Ecology gage.
- [ ] Look at the app in both light and dark, on a phone and a computer.

## Evidence

- `docs/validation/last-check.json`: every check, with the fingerprint of the code it ran on. `python -m scripts.loop --status` says whether that is this version.
- `python -m pytest tests`
- `docs/validation/station-checks.md`: results on 19 real gages
- `docs/roadmap.md`: known limits and next steps
