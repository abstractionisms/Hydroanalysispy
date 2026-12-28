"""Ratings are judged by flows measured by hand."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from hydrology.analysis import ratings as an
from hydrology.data import ratings as data
from hydrology.visualization import interactive, plots

RATING_FILE = """# //RATING ID="20.1" TYPE="STGQ" NAME="stage-discharge" AGING=????
# //RATING_DATETIME BEGIN=20201001000000 BZONE=-07:00 END=-------------- EZONE=--- AGING=1
# //SHIFT_PREV BEGIN="20260901" BZONE="-07:00" END="--------------" EZONE="---"
# //SHIFT_PREV COMMENT="Light algae has  died off since last visit.  "
INDEP\tSHIFT\tDEP\tSTOR
16N\t16N\t16N\t1S
""" + "\n".join(f"{h:.2f}\t-0.02\t{50 * (h - 0.02 - 1) ** 2:.4f}\t" for h in np.arange(1.5, 12, 0.01))


@pytest.fixture
def rating():
    return data.parse_rating(RATING_FILE)


def _measured(count, scale=50.0, start="2021-01-01", seed=0, noise=0.03, quality="Good"):
    """Measurements on Q = scale (H - 1)^2."""
    rng = np.random.default_rng(seed)
    stage = rng.uniform(2, 9, count)
    return pd.DataFrame({
        "Gage_Height_ft": stage, "Discharge_cfs": scale * (stage - 1) ** 2 * np.exp(rng.normal(0, noise, count)),
        "quality": pd.array([quality] * count, "string"), "condition": pd.array(["Clear"] * count, "string"),
    }, index=pd.date_range(start, periods=count, freq="45D", name="date"))


def test_the_rating_file_is_read_with_its_shift_note(rating):
    assert (rating.number, rating.since) == ("20.1", pd.Timestamp("2020-10-01"))
    assert rating.note == "Light algae has died off since last visit."
    assert rating.table.iloc[0].tolist() == [1.5, 11.52, -0.02]


def test_a_measured_flow_is_paired_with_the_stage_of_its_own_visit(monkeypatch):
    def row(visit, code, kind, value, quality="Good", condition="Clear"):
        return {"field_visit_id": visit, "parameter_code": code, "reading_type": kind, "value": value, "time": "2024-05-01",
                "measurement_rated": quality, "control_condition": condition}

    monkeypatch.setattr(data, "get_items", lambda *a, **k: [
        row("a", "00065", "ReferencePrimary", "4.00"), row("a", "00065", "MeanGageHeight", "4.10"),
        row("a", "00060", "Discharge", "480", condition="Unspecifed"),
        row("b", "00065", "ReferencePrimary", "3.00"),  # a visit without a flow measurement
        row("c", "00060", "Discharge", "90"),           # and one without stage
    ])

    found = data.field_measurements("1")

    assert found[["Gage_Height_ft", "Discharge_cfs"]].to_numpy().tolist() == [[4.10, 480]]
    assert found["condition"].isna().all() and found["quality"].tolist() == ["Good"]


def test_the_recent_fit_follows_the_channel_as_it_is_now():
    """Forty old measurements in a wider channel and two blunders do not pull the curve."""
    old, new = _measured(40, scale=90, start="2010-01-01"), _measured(20, seed=1)
    new.iloc[[4, 11], 1] *= 1.8

    fit = an.fit_recent(pd.concat([old, new]))

    stage = np.array([3.0, 5.0, 8.0])
    np.testing.assert_allclose(fit["A"] * (stage - fit["H0"]) ** fit["B"], 50 * (stage - 1) ** 2, rtol=0.06)


def test_no_curve_is_offered_when_the_channel_moved_midway():
    assert an.fit_recent(pd.concat([_measured(10, scale=150), _measured(10, start="2024-01-01", seed=1)])) is None
    assert an.fit_recent(_measured(9)) is None


def test_health_counts_only_measurements_since_the_rating_began(rating):
    old = _measured(30, scale=90, start="2010-01-01")
    new = _measured(4, noise=0)
    new["Discharge_cfs"] *= [1.02, 0.97, 1.10, 0.96]  # 10% is outside a good measurement's 5%

    health = an.rating_health(pd.concat([old, new]), rating)

    assert (health.checked, health.within) == (4, 3)
    assert health.latest == pytest.approx(-0.04, abs=1e-3) and health.typical == pytest.approx(0.035, abs=1e-3)
    assert health.highest == old["Discharge_cfs"].max()


def test_peaks_above_every_measurement_are_pointed_out(rating):
    measured = _measured(12)
    top = measured["Discharge_cfs"].max()
    health = an.rating_health(measured, rating)

    assert "**2 of 3 annual peaks are higher.**" in an.describe_health(health, rating, pd.Series([top / 2, top * 2, top * 3]))
    assert "rest on real measurements" in an.describe_health(health, rating, pd.Series([top / 2]))


def test_ice_and_dry_visits_do_not_judge_the_rating():
    measured = _measured(12)
    measured.iloc[0, 3], measured.iloc[1, 1] = "Ice - Cover", 0

    assert len(an.usable(measured)) == 10


def test_both_rating_figures_draw_the_official_rating(rating):
    measured = _measured(30)
    names = [trace.name for trace in interactive.rating_check_figure(measured, rating, an.fit_recent(measured)).data]
    fig, ax = plt.subplots()
    plots.plot_rating_curve(ax, measurements=measured, rating=rating)
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    plt.close(fig)

    assert "USGS rating 20.1, shifted for today" in names and "USGS rating 20.1" in labels


def test_a_gage_never_measured_and_a_nearly_flat_one_do_not_break(monkeypatch):
    monkeypatch.setattr(data, "get_items", lambda *a, **k: [])
    assert an.fit_recent(data.field_measurements("1")) is None

    canal = _measured(20)  # flow multiplies while stage hardly moves
    canal["Gage_Height_ft"] = np.linspace(5.00, 5.02, 20)
    canal["Discharge_cfs"] = np.geomspace(1, 1e5, 20)
    assert an.fit_recent(canal) is None
