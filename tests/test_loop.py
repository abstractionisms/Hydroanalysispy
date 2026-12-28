"""The repair loop stops for the right reason and never trusts an old pass."""

import pytest

from scripts import loop

DEFECT = [{"check": "tests", "defect": "tests/test_x.py::test_y - assert 1 == 2", "detail": ""}]
LIMIT = [{"check": "app", "defect": "Site Analysis 1, Floods", "detail": "USGS request failed: HTTP 429"}]


@pytest.mark.parametrize("defects, attempt, previous, state", [
    ([], 3, {}, "accepted"),
    (DEFECT, 1, {}, "repair"),
    (DEFECT, 2, {"defects": DEFECT, "code": "older"}, "repair"),     # the code changed, so one more try is fair
    (DEFECT, 2, {"defects": DEFECT, "code": "now"}, "exhausted"),    # nothing changed, so neither will the result
    (DEFECT, 3, {}, "exhausted"),
    (LIMIT, 1, {}, "blocked"),
    (DEFECT + LIMIT, 1, {}, "repair"),                               # a real defect is never hidden by an outage
])
def test_each_attempt_ends_in_one_state(defects, attempt, previous, state):
    assert loop.judge(defects, attempt, "now", previous) == state


def test_defects_are_read_from_every_check():
    assert loop.find_defects("tests", "FAILED tests/a.py::b - boom\n1 failed", 1)[0]["defect"] == "tests/a.py::b - boom"
    page = loop.find_defects("app", "Pass  Stations 1\nFAIL  Site Analysis 1, Rating\n      KeyError: 'x'\n2 pages, 1 failed", 1)
    assert page == [{"check": "app", "defect": "Site Analysis 1, Rating", "detail": "KeyError: 'x'"}]
    assert loop.find_defects("stations", "  Fail        annual peaks match: 1 of 2 peaks", 1)[0]["defect"].startswith("annual peaks")


def test_a_crash_without_a_message_is_still_a_defect():
    assert loop.find_defects("app", "Traceback...\nMemoryError", 137) == [
        {"check": "app", "defect": "stopped with exit code 137", "detail": "MemoryError"}]


def test_the_fingerprint_follows_the_code_and_not_line_endings(tmp_path):
    (tmp_path / "hydrology").mkdir()
    for name in loop.CODE[3:]:
        (tmp_path / name).write_text("x")
    code = tmp_path / "hydrology" / "a.py"
    code.write_bytes(b"a = 1\nb = 2\n")
    before = loop.fingerprint(tmp_path)
    code.write_bytes(b"a = 1\r\nb = 2\r\n")

    assert loop.fingerprint(tmp_path) == before
    code.write_bytes(b"a = 2\nb = 2\n")
    assert loop.fingerprint(tmp_path) != before
