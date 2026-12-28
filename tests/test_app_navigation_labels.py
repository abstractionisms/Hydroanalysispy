from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_app_shell_has_the_five_pages():
    text = (ROOT / "hydrology/app/app.py").read_text(encoding="utf-8")

    for title in ["Stations", "Site Analysis", "Compare", "Reach Analysis", "Watershed"]:
        assert f'title="{title}"' in text


def test_every_page_offers_both_agencies_from_one_picker():
    pages = ROOT / "hydrology/app/page_modules"

    for name in ["overview", "single_analysis", "comparisons", "reach_analysis", "watershed"]:
        assert "gage_picker(" in (pages / f"{name}.py").read_text(encoding="utf-8"), name
