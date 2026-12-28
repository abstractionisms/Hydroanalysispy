# Roadmap

Improvements found while checking HydroPlot against 19 USGS and Ecology gages in
December 2026. Ordered by how much they affect the numbers people read.

## Accuracy

1. **Compare flood estimates with USGS PeakFQ.** The Log-Pearson III fit uses the station's own skew. Bulletin 17C also uses regional skew, the Expected Moments Algorithm, and a low-outlier test. Until then, label results as screening estimates.
   Done when: three gages match PeakFQ within 5%.
2. **Use historic peaks properly.** Regulated and dam-failure peaks are now left out. Historic peaks (known floods from before the gage) are fitted as if every year between had been watched, which can overstate floods. The Expected Moments Algorithm in item 1 handles them.
3. **Account for years with no flow in flood frequency.** 7Q10 does this. Flood fits still drop zero peaks, which matters on rivers like the Big Lost.
4. **Limit the GEV shape.** On short, heavy-tailed records such as Crab Creek at Irby it gives implausible floods. Fit with L-moments or a prior on the shape.
5. **Follow the hydrographer's shifts.** The Rating view compares measurements with the base rating. USGS also publishes the shifts it applies over time; showing them would tell weeds from scour. Fitting curves in segments was tested on 647 gages and did not predict the next measurement better, so it was dropped.
6. **Water years in every figure.** The annual trend still groups by calendar year.
7. **Similar years in fall.** They beat the usual year clearly from about March where snow feeds the river, and rarely in fall. Ocean conditions such as El Niño may help earlier.
   Done when: the December gain on ten rivers rises above 0.12.

## Data flow

8. **Ask Ecology about a supported API.** The export service works but is undocumented. Ask the Freshwater Monitoring Unit whether a public endpoint is planned, and for its usage limits.
9. **Ecology gages without current discharge.** Ecology marks 85 of 355 gages active, and 60 of those offer flow from the past year. The other 25 are left out: some have stopped, some measure only stage or lake level, and some export no flow. Some have older yearly files (`ecology_datastream.py`).
10. **Ecology in Reach Analysis and on the live map.** The river network search returns USGS gages only, and Ecology publishes no seasonal percentiles.
11. **Stage from daily values.** USGS publishes no daily stage at many gages, so it is averaged from 15-minute readings, the slowest load in the app. Load it only when a view needs it.
12. **Use status in plots.** Draw provisional and estimated days differently, and offer to leave them out of frequency fits.
13. **Local copies on Streamlit Cloud.** They are lost when the app restarts. Shared storage would keep them.
14. **Rivers beyond 100 km.** Large basins show only their lower rivers. A main-stem-only layer would fill the wheel for the Spokane and Salmon too.

## Code health

15. **Add a layout check.** `check_app` finds errors, not overlaps. Screenshots of each page in light and dark would catch those.
16. **Split `plots.py`.** It holds about 3,400 lines. One file per category matches the registry.

## Known limits

- The runoff drought index fits a gamma curve. On regulated rivers with a few very wet years, such as the Snake at Nyssa, a middling year reads about -0.4 instead of 0. An index from ranks would not.
- Dam storage above a gage is a sum of inventory entries. Side dikes that share a name with the main dam are counted once; others may not be recognized.
- Ecology withholds flow above a station's rating, so annual peaks there can be missing or too low.
- Ecology's export and its yearly files differ by 2-3% on the Walla Walla at McDonald Road. The export is newer, and is what the app uses.
- Daily discharge is often calculated from stage, so for Ecology gages the rating workshop is a consistency check and not an independent rating. Ecology publishes no field measurements.
- PRISM climate stops at the US border. The app says how much of a basin it covers.
- Ecology record years are a snapshot. Refresh them once a year with `python -m scripts.update_ecology_records`.
- One snow station can stand for a whole basin, as on the Stehekin. The app names the stations it uses.
