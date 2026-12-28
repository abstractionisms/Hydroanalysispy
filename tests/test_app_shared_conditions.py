from hydrology.app import shared


def _conditions(monkeypatch, flows, thresholds):
    shared.get_site_condition_details.clear()
    shared._seasonal_thresholds.clear()
    monkeypatch.setattr(shared, "fetch_current_conditions", lambda sites: flows)
    monkeypatch.setattr(shared, "fetch_daily_percentiles", lambda sites, day: thresholds)
    return shared.get_site_condition_details(list(flows))


def test_gages_are_never_ranked_against_each_other(monkeypatch):
    """A big river is not "much above normal" because small creeks are on the map."""
    details = _conditions(monkeypatch, {"1": 10.0, "2": 30000.0}, {})

    assert details == {"1": {"flow_cfs": 10.0, "percentile": None}, "2": {"flow_cfs": 30000.0, "percentile": None}}


def test_conditions_use_seasonal_percentiles(monkeypatch):
    limits = {"p10": 10.0, "p25": 20.0, "p50": 30.0, "p75": 40.0, "p90": 50.0}
    flows = {"a": 5.0, "b": 15.0, "c": 35.0, "d": 45.0, "e": 60.0}

    details = _conditions(monkeypatch, flows, {site: limits for site in flows})

    assert [details[site]["percentile"] for site in flows] == [5.0, 17.5, 50.0, 82.5, 95.0]


def test_climate_failure_is_explained_not_raised(monkeypatch):
    shared.fetch_climate.clear()

    def fail(*args):
        raise ValueError("PRISM climate covers only the contiguous United States.")

    monkeypatch.setattr(shared, "load_climate", fail)

    data, note = shared.fetch_climate("1", 60.0, -150.0, "2020-01-01", "2020-12-31")

    assert data is None
    assert "contiguous United States" in note


def test_only_climate_plots_ask_for_climate():
    assert not shared.plots_need_climate(["timeseries", "flow_duration", "7q10_analysis"])
    assert shared.plots_need_climate(["timeseries", "lag_correlation"])
    assert shared.plots_need_climate(["summer_climate_context"])
