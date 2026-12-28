"""
Open every page of the app with real gages and report anything that breaks.

    python -m scripts.check_app
    python -m scripts.check_app 12422500 35B150

Covers wet, dry, small, and spring-fed gages from both agencies. Uses
the network the first time. It cannot see layout, so look at a changed page too.
"""

import argparse
import sys

from streamlit.testing.v1 import AppTest

GAGES = ["12451000", "13132500", "14206900", "14091500", "35B150", "45A070"]
VIEWS = ["This year", "Similar years", "Hydrograph", "Duration", "Raster", "Floods", "Drought", "Baseflow", "Rating", "Figures"]
TIMEOUT = 300

PAGE = """
import streamlit as st
from hydrology.app.page_modules import {module}
from hydrology.app.state import keep_inputs

keep_inputs()
{module}.show()
"""


def open_page(module: str, **state) -> AppTest:
    app = AppTest.from_string(PAGE.format(module=module), default_timeout=TIMEOUT)
    for key, value in state.items():
        app.session_state[key] = value
    return app.run()


def problems(app: AppTest) -> list:
    """Exceptions and error boxes on the page."""
    return [e.message for e in app.exception] + [e.value for e in app.error]


def pages(gages):
    """(name, function that opens it) for everything worth opening."""
    for gage in gages:
        yield f"Stations {gage}", lambda gage=gage: open_page("overview", site=gage)
        for view in VIEWS:
            yield f"Site Analysis {gage}, {view}", lambda gage=gage, view=view: open_page(
                "single_analysis", site=gage, site_view=view)
        yield f"Compare periods {gage}", lambda gage=gage: open_page("comparisons", site=gage, compare_view="Periods")
        yield f"Watershed {gage}", lambda gage=gage: open_page("watershed", site=gage)
    for chart in ["Overlay", "One chart per gage", "Relationships", "Figures"]:
        yield f"Compare gages, {chart}", lambda chart=chart: open_page(
            "comparisons", compare_gages=gages[:3], compare_chart=chart)
    for chart in ["Flow and gain", "Map", "Baseflow breakdown", "Figures"]:
        yield f"Reach, {chart}", lambda chart=chart: open_page("reach_analysis", site="12422500", reach_view=chart)
    yield "Watershed, national", lambda: open_page("watershed", watershed_view="Gages across the US")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gages", nargs="*", default=GAGES)
    failed = total = 0
    for name, visit in pages(parser.parse_args().gages):
        total += 1
        try:
            found = problems(visit())
        except Exception as error:
            found = [f"{type(error).__name__}: {error}"]
        failed += bool(found)
        print(f"{'FAIL' if found else 'Pass'}  {name}" + "".join(f"\n      {text[:300]}" for text in found), flush=True)
    print(f"{total} pages, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
