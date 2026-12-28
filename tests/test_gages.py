import pandas as pd
import pytest

from hydrology.data import gages as module
from hydrology.data.gages import find_gage, gage_label, load_gages
from hydrology.data.usgs_api import UsgsRequestError


@pytest.fixture(autouse=True)
def spans(monkeypatch):
    """USGS record periods without the network: one gage each running, ended, and empty."""
    today = str(pd.Timestamp.now().date())
    monkeypatch.setattr(module, "fetch_daily_spans", lambda ids: pd.DataFrame(
        {"discharge_begin": ["1891-04-01", "1950-10-01", None], "discharge_end": [today, "1999-09-30", None],
         "stage_begin": ["2007-10-01", None, None], "stage_end": [today, None, None]},
        index=["12422500", "12419000", "12424000"]))


def test_both_agencies_are_in_one_list_with_unique_ids():
    gages = load_gages()

    assert set(gages["agency"]) == {"USGS", "WA Ecology"}
    assert gages["site_id"].is_unique
    assert gages[["latitude", "longitude", "first_year"]].notna().all().all()


def test_only_running_gages_are_offered_and_the_list_says_what_they_have():
    gages = load_gages()

    spokane = find_gage("12422500", gages)
    assert (spokane["first_year"], spokane["has_stage"]) == (1891, True)
    assert find_gage("12419000", gages) is None  # ended in 1999
    assert find_gage("01A140", gages) is None    # Ecology, ended in 2010
    assert find_gage("12424000", gages) is None  # nothing to show, so not offered


def test_labels_show_the_record_before_a_gage_is_picked():
    gages = load_gages()

    assert gage_label(find_gage("12422500", gages)).endswith("· 12422500 (1891-now)")
    assert gage_label(find_gage("35B150", gages)).endswith("35B150 (2004-now, WA Ecology)")


def test_the_list_still_works_when_usgs_is_down(monkeypatch):
    def fail(ids):
        raise UsgsRequestError("down")

    monkeypatch.setattr(module, "fetch_daily_spans", fail)

    assert (load_gages()["agency"] == "USGS").sum() > 700


def test_ecology_page_periods_are_read_per_parameter():
    from scripts.update_ecology_records import record_periods

    def row(name, period):
        return (f'<tr><td data-label="Parameter Name"> {name} </td>'
                f'<td data-label="Period of Record"> {period} </td></tr>')

    def offer(name):
        return f'<label for="chkParam-{"0" * 36}"> {name} </label>'

    page = row("Discharge", "2004-01-14 - 2026-12-23") + row("Water Temp", "2001-01-01 - 2002-01-01") + row(
        "Gage Height", "2003-06-03 - 2026-12-23") + offer("Gage Height")

    assert "discharge_begin" not in record_periods(page)  # listed, but not offered for download
    assert record_periods(page + offer("Discharge")) == {"discharge_begin": "2004-01-14", "discharge_end": "2026-12-23",
                                    "stage_begin": "2003-06-03", "stage_end": "2026-12-23"}


def test_ecology_gages_do_not_vanish_as_the_saved_list_ages(monkeypatch):
    """The saved end dates stand still, so they are counted from the day they were saved."""
    before = (load_gages()["agency"] == "WA Ecology").sum()
    later = pd.Timestamp.now() + pd.Timedelta(days=700)
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: later), raising=False)

    assert (load_gages()["agency"] == "WA Ecology").sum() == before == 60
