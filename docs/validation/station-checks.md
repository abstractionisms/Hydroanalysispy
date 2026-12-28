# Station checks

Run 2026-12-23 with `python -m scripts.check_stations`: 19 stations, 0 failed checks.
Daily values cover 1990-01-01 to 2025-12-31 for USGS, and October 2003 onwards for Ecology.

### 12422500: Spokane River: long record, regulated

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches USGS daily values | Pass | 13,149 days |
| annual peaks match | Pass | 135 of 135 peaks |
| 15-minute data averages to USGS daily | Pass | median gap 0.0% |
| runoff is less than basin precipitation | Pass | 487 of 988 mm a year |
| 7-day lows match | Pass | 36 years, lowest 501.7 cfs |
| 7Q10 near the observed 1-in-10 low | Pass | 585.48 against 558.63 cfs |
| LP3 matches | Pass | 50,889 cfs |
| flood models plausible | Pass | gumbel 49,899, lp3 50,889, gev 50,329 |
| baseflow index valid | Pass | 0.67 |
| plots draw | Pass | 28 drawn |

### 12424000: Hangman Creek: flashy, very low summers

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches USGS daily values | Pass | 13,149 days |
| annual peaks match | Pass | 78 of 78 peaks |
| 15-minute data averages to USGS daily | Pass | median gap 0.2% |
| runoff is less than basin precipitation | Pass | 116 of 552 mm a year |
| 7-day lows match | Pass | 36 years, lowest 0.9 cfs |
| 7Q10 near the observed 1-in-10 low | Pass | 1.94 against 1.51 cfs |
| LP3 matches | Pass | 19,129 cfs |
| flood models plausible | Pass | lp3 19,129, gev 20,720, gumbel 11,651 |
| baseflow index valid | Pass | 0.38 |
| plots draw | Pass | 28 drawn |

### 14105700: Columbia at The Dalles: very large

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches USGS daily values | Pass | 13,149 days |
| annual peaks match | Pass | 168 of 168 peaks |
| 15-minute data averages to USGS daily | Pass | median gap 0.4% |
| runoff is less than basin precipitation | Pass | 281 of 588 mm a year |
| 7-day lows match | Pass | 36 years, lowest 70,500.0 cfs |
| 7Q10 near the observed 1-in-10 low | Pass | 75207.59 against 76137.14 cfs |
| LP3 matches | Pass | 557,281 cfs |
| flood models plausible | Pass | gev 562,812, lp3 557,281, gumbel 712,316 |
| baseflow index valid | Pass | 0.77 |
| plots draw | Pass | 28 drawn |

### 14211720: Willamette at Portland: tidal, reverses

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches USGS daily values | Pass | 13,149 days |
| annual peaks match | Pass | 53 of 53 peaks |
| 15-minute data averages to USGS daily | Pass | median gap 0.1% |
| runoff is less than basin precipitation | Pass | 915 of 1,554 mm a year |
| 7-day lows match | Pass | 36 years, lowest 4,510.0 cfs |
| 7Q10 near the observed 1-in-10 low | Pass | 5742.90 against 5759.14 cfs |
| LP3 matches | Pass | 383,560 cfs |
| flood models plausible | Pass | gumbel 306,138, gev 346,206, lp3 383,560 |
| baseflow index valid | Pass | 0.58 |
| plots draw | Pass | 28 drawn |

### 14091500: Metolius: spring-fed, steady

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches USGS daily values | Pass | 13,149 days |
| annual peaks match | Pass | 106 of 106 peaks |
| 15-minute data averages to USGS daily | Pass | median gap 0.2% |
| runoff is less than basin precipitation | Known limit | 1,591 of 1,156 mm a year. The Metolius is fed by springs that drain land outside its surface basin |
| 7-day lows match | Pass | 36 years, lowest 1,124.3 cfs |
| 7Q10 near the observed 1-in-10 low | Pass | 1167.44 against 1161.43 cfs |
| LP3 matches | Pass | 6,301 cfs |
| flood models plausible | Pass | lp3 6,301, gev 6,373, gumbel 4,987 |
| baseflow index valid | Pass | 0.95 |
| plots draw | Pass | 28 drawn |

### 12041200: Hoh: coastal rain and snow

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches USGS daily values | Pass | 13,149 days |
| annual peaks match | Pass | 65 of 65 peaks |
| 15-minute data averages to USGS daily | Pass | median gap 0.1% |
| runoff is less than basin precipitation | Pass | 3,384 of 4,098 mm a year |
| 7-day lows match | Pass | 36 years, lowest 263.4 cfs |
| 7Q10 near the observed 1-in-10 low | Pass | 318.62 against 297.31 cfs |
| LP3 matches | Pass | 49,454 cfs |
| flood models plausible | Pass | gumbel 55,506, lp3 49,454, gev 46,236 |
| baseflow index valid | Pass | 0.52 |
| plots draw | Pass | 28 drawn |

### 13317000: Salmon at White Bird: free-flowing snowmelt

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches USGS daily values | Pass | 13,148 days |
| annual peaks match | Pass | 114 of 114 peaks |
| 15-minute data averages to USGS daily | Pass | median gap 0.1% |
| runoff is less than basin precipitation | Pass | 288 of 707 mm a year |
| 7-day lows match | Pass | 36 years, lowest 1,495.7 cfs |
| 7Q10 near the observed 1-in-10 low | Pass | 2257.80 against 2457.14 cfs |
| LP3 matches | Pass | 122,720 cfs |
| flood models plausible | Pass | gev 102,341, gumbel 134,993, lp3 122,720 |
| baseflow index valid | Pass | 0.64 |
| plots draw | Pass | 28 drawn |

### 13132500: Big Lost near Arco: dries up

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches USGS daily values | Pass | 13,148 days |
| annual peaks match | Pass | 76 of 76 peaks |
| 15-minute data averages to USGS daily | Pass | median gap 0.0% |
| runoff is less than basin precipitation | Pass | 8 of 461 mm a year |
| 7-day lows match | Pass | 36 years, lowest 0.0 cfs |
| 7Q10 near the observed 1-in-10 low | Pass | 0.00 against 0.00 cfs |
| LP3 matches | Pass | 1,238 cfs |
| flood models plausible | Pass | gumbel 1,829, gev 2,916, lp3 1,238 |
| baseflow index valid | Pass | 0.42 |
| plots draw | Pass | 28 drawn |

### 12465000: Crab Creek at Irby: semi-arid, near zero

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches USGS daily values | Pass | 13,149 days |
| annual peaks match | Pass | 83 of 83 peaks |
| 15-minute data averages to USGS daily | Pass | median gap 0.3% |
| runoff is less than basin precipitation | Pass | 13 of 333 mm a year |
| 7-day lows match | Pass | 36 years, lowest 0.0 cfs |
| 7Q10 near the observed 1-in-10 low | Pass | 0.20 against 0.20 cfs |
| LP3 matches | Pass | 4,709 cfs |
| flood models plausible | Known limit | lp3 4,709, gev 21,591, gumbel 1,447. GEV is a correct best fit but unstable on this heavy-tailed record; prefer LP3 |
| baseflow index valid | Pass | 0.62 |
| plots draw | Pass | 28 drawn |

### 14206900: Fanno Creek: small urban basin

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches USGS daily values | Pass | 12,876 days |
| annual peaks match | Pass | 40 of 40 peaks |
| 15-minute data averages to USGS daily | Pass | median gap 0.2% |
| runoff is less than basin precipitation | Pass | 407 of 1,103 mm a year |
| 7-day lows match | Pass | 36 years, lowest 0.0 cfs |
| 7Q10 near the observed 1-in-10 low | Pass | 0.03 against 0.02 cfs |
| LP3 matches | Pass | 183 cfs |
| flood models plausible | Pass | lp3 183, gumbel 149, gev 186 |
| baseflow index valid | Pass | 0.27 |
| plots draw | Pass | 28 drawn |

### 12438905: Ninemile Creek: short record

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches USGS daily values | Pass | 3,015 days |
| annual peaks match | Pass | 8 of 8 peaks |
| 15-minute data averages to USGS daily | Pass | median gap 0.3% |
| runoff is less than basin precipitation | Pass | 19 of 455 mm a year |
| 7-day lows match | Pass | 9 years, lowest 0.0 cfs |
| baseflow index valid | Pass | 0.47 |
| plots draw | Pass | 28 drawn |

### 10396000: Donner und Blitzen: high desert

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches USGS daily values | Pass | 13,149 days |
| annual peaks match | Pass | 100 of 100 peaks |
| 15-minute data averages to USGS daily | Pass | median gap 0.1% |
| runoff is less than basin precipitation | Pass | 189 of 592 mm a year |
| 7-day lows match | Pass | 36 years, lowest 13.7 cfs |
| 7Q10 near the observed 1-in-10 low | Pass | 19.85 against 20.83 cfs |
| LP3 matches | Pass | 3,080 cfs |
| flood models plausible | Pass | gumbel 2,619, lp3 3,080, gev 3,267 |
| baseflow index valid | Pass | 0.60 |
| plots draw | Pass | 28 drawn |

### 35B150: Tucannon near Marengo: active, long record

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches Ecology yearly files | Pass | 2,753 shared days, median gap 0.1% |
| covers the yearly files | Pass | 100% of 2,754 file days |
| 7-day lows match | Pass | 23 years, lowest 43.5 cfs |
| 7Q10 near the observed 1-in-10 low | Pass | 49.62 against 49.58 cfs |
| LP3 matches | Pass | 2,516 cfs |
| flood models plausible | Pass | gumbel 2,039, lp3 2,516, gev 3,799 |
| baseflow index valid | Pass | 0.73 |
| plots draw | Pass | 21 drawn |

### 18A050: Dungeness near mouth: snowmelt

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches Ecology yearly files | Pass | 2,810 shared days, median gap 0.1% |
| covers the yearly files | Pass | 100% of 2,810 file days |
| 7-day lows match | Pass | 24 years, lowest 49.5 cfs |
| 7Q10 near the observed 1-in-10 low | Pass | 54.25 against 56.54 cfs |
| LP3 matches | Pass | 4,600 cfs |
| flood models plausible | Pass | gumbel 4,578, lp3 4,600, gev 4,748 |
| baseflow index valid | Pass | 0.60 |
| plots draw | Pass | 21 drawn |

### 32A090: Walla Walla at McDonald Rd: years missing

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches Ecology yearly files | Known limit | 597 shared days, median gap 3.3%. The export and the November 2026 files differ here; the export is the newer source |
| covers the yearly files | Pass | 100% of 597 file days |
| 7-day lows match | Pass | 6 years, lowest 2.7 cfs |
| baseflow index valid | Pass | 0.53 |
| plots draw | Pass | 21 drawn |

### 45J070: Nason Creek: ice-affected winters

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches Ecology yearly files | Pass | 2,679 shared days, median gap 0.1% |
| covers the yearly files | Pass | 100% of 2,686 file days |
| 7-day lows match | Pass | 24 years, lowest 18.5 cfs |
| 7Q10 near the observed 1-in-10 low | Pass | 21.30 against 23.48 cfs |
| LP3 matches | Pass | 4,211 cfs |
| flood models plausible | Pass | gumbel 3,870, gev 4,037, lp3 4,211 |
| baseflow index valid | Pass | 0.57 |
| plots draw | Pass | 21 drawn |

### 23C070: NF Newaukum: missing days stored as 0.00

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches Ecology yearly files | Pass | 2,616 shared days, median gap 0.1% |
| covers the yearly files | Pass | 100% of 2,616 file days |
| 7-day lows match | Pass | 10 years, lowest 3.4 cfs |
| LP3 matches | Pass | 1,954 cfs |
| flood models plausible | Pass | gumbel 2,102, gev 1,740, lp3 1,954 |
| baseflow index valid | Pass | 0.44 |
| plots draw | Pass | 21 drawn |

### 35M100: Deadman Creek: small, idle since 2025

| Check | Result | Detail |
|---|---|---|
| yearly files used, no export | Pass | 2,765 days |
| 7-day lows match | Pass | 9 years, lowest 1.1 cfs |
| baseflow index valid | Pass | 0.81 |
| plots draw | Pass | 21 drawn |

### 01A140: Nooksack above Middle Fork: retired 2010

| Check | Result | Detail |
|---|---|---|
| nothing failed to load | Pass | complete |
| matches Ecology yearly files | Pass | 2,523 shared days, median gap 0.1% |
| covers the yearly files | Pass | 96% of 2,635 file days |
| 7-day lows match | Pass | 8 years, lowest 331.2 cfs |
| baseflow index valid | Pass | 0.62 |
| plots draw | Pass | 21 drawn |
