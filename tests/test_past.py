"""Similar past forecasts: planted storms must be found, counted as storms, and never oversold."""

import importlib.util
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from synoptic_charts import past
from synoptic_charts.daily import KINDS, Day, Moment, impacts
from synoptic_charts.past import Choice, find, happened, likely_range, separate

AIRPORTS, DAYS = 4, 900
SAID = ["high", "low", "gust", "jet", *KINDS, "felt low", "felt high", "cape", "wet cape", "burst"]
SEEN = ["high", "low", "gust", *KINDS, "felt low", "felt high", "thunder", "snowfall"]
WIND = Choice(("gust",), 30)


def make(tmp_path, change):
    """A quiet archive of four airports, changed by the test."""
    said, seen = {k: np.zeros((4, DAYS, AIRPORTS)) for k in SAID}, {k: np.zeros((DAYS, AIRPORTS)) for k in SEEN}
    said["gust"][:], seen["gust"][:] = 10, 10
    change(said, seen)
    steps = {**{f"said/{k}": 0.1 for k in SAID}, **{f"seen/{k}": 0.1 for k in SEEN}}
    about = {"first": "2021-03-28", "ahead": [1, 2, 3, 4], "steps": steps, "stations": {"BOS": [42.4, -71.0], "JFK": [40.6, -73.8], "ALB": [42.7, -73.8], "PHL": [39.9, -75.2]}}
    whole = {f"{g}/{k}": np.where(np.isfinite(v), np.rint(v * 10), past.GAP).astype("<i2") for g, x in (("said", said), ("seen", seen)) for k, v in x.items()}
    path = tmp_path / "archive.npz"
    np.savez_compressed(path, about=json.dumps(about), **whole)
    return past.Archive(path)


def windy(storms, came_true, length=1, value=50.0):
    def change(said, seen):
        for n in range(storms):
            day = 10 + 20 * n
            said["gust"][:, day : day + length] = value
            if n < came_true:
                seen["gust"][day : day + length] = 45
    return change


NEW = {k: 0.0 for k in [*SAID, "ice", "wet"]}


def test_airports_and_days_of_one_storm_are_one_case(tmp_path):
    a = make(tmp_path, windy(12, 9, length=2))
    m = find(a, "wind", 1, {**NEW, "gust": 51.0}, 1, WIND)
    assert (m.storms, m.dates, m.reports) == (12, 24, 96) and m.rate == pytest.approx(0.75) and m.enough
    # The range is that of 12 cases, not 96.
    assert (m.low, m.high) == pytest.approx(likely_range(0.75, 12, past.SWINGS["wind"])) and m.high - m.low > 0.25


def test_too_few_storms_give_no_rate(tmp_path):
    a = make(tmp_path, windy(4, 3))
    m = find(a, "wind", 1, {**NEW, "gust": 50.0}, 1, WIND)
    text, basis = past.words(a, m, 1)
    assert "Closest" in basis
    assert not m.enough and "%" not in text and "Only 4 separate storms" in text and "in 3 of them" in text


def test_nothing_dissimilar_is_added(tmp_path):
    a = make(tmp_path, windy(12, 9))
    assert find(a, "wind", 1, {**NEW, "gust": 80.0}, 1, WIND).storms == 0
    assert "nothing to compare" in past.words(a, find(a, "wind", 1, {**NEW, "gust": 80.0}, 1, WIND), 1)[0]
    assert find(a, "wind", 1, {**NEW, "gust": 53.0}, 1, WIND).beyond


def test_nearest_storms_come_first_and_days_can_be_left_out(tmp_path):
    def change(said, seen):
        for n in range(40):
            said["gust"][:, 5 + 20 * n] = 44 + n * 0.25
    a = make(tmp_path, change)
    m = find(a, "wind", 2, {**NEW, "gust": 44.0}, 1, Choice(("gust",), 15))
    assert m.storms == 15 and m.used["gust"][1] == pytest.approx(47.5, abs=0.1)
    assert past.closest(a, m)[0][0] == date(2021, 3, 28) + timedelta(days=5)
    left_out = np.arange(DAYS) <= 5
    assert find(a, "wind", 2, {**NEW, "gust": 44.0}, 1, Choice(("gust",), 15), left_out).rows[:, 0].min() == 25


def test_missing_reports_are_not_counted_as_misses(tmp_path):
    def change(said, seen):
        windy(12, 12)(said, seen)
        seen["gust"][:, 0] = np.nan
    m = find(make(tmp_path, change), "wind", 1, {**NEW, "gust": 50.0}, 1, WIND)
    assert m.rate == 1 and m.reports == 36


def test_storm_numbers():
    assert separate([7, 3, 4, 9, 10, 3]).tolist() == [1, 0, 0, 2, 2, 0]


def test_likely_range_is_never_certain():
    low, high = likely_range(1.0, 10)
    assert high == pytest.approx(1) and 0.8 < low < 0.9
    assert likely_range(0.0, 10)[1] == pytest.approx(1 - low)


def test_years_that_differ_limit_what_more_cases_can_tell():
    many = likely_range(0.5, 1e6, 0.4)
    assert likely_range(0.5, 1e6)[0] > 0.49 and 0.35 < many[0] < 0.4 and many[0] > likely_range(0.5, 30, 0.4)[0]


def test_the_shipped_archive():
    a = past.archive()
    assert a.days == 2096 and a.airports == 20 and np.isfinite(a.seen["gust"]).mean() > 0.99
    assert a.covers(40.9, -73.6) and not a.covers(33.7, -84.4)
    # A day chosen from it finds itself, and the number of storms never passes what was asked for.
    new = {k: float(v[0, 600, 3]) for k, v in a.said.items()}
    m = find(a, "wind", 1, new, float(a.season[600]))
    assert [600, 3] in m.rows.tolist() and m.storms <= past.CHOICES["wind"].storms and 0 <= m.low <= m.rate <= m.high <= 1


def test_observed_hazards_follow_the_same_limits_as_the_icons():
    rng = np.random.default_rng(0)
    n = 400
    seen = {k: rng.gamma(0.5, 20, n) for k in KINDS}
    seen.update({"gust": rng.uniform(10, 70, n), "felt low": rng.uniform(-40, 20, n), "felt high": rng.uniform(0, 50, n),
                 "thunder": rng.integers(0, 2, n), "snowfall": np.full(n, np.nan)})
    found = happened({k: v[:, None] for k, v in seen.items()})
    for i in range(n):
        icons = impacts({k: seen[k][i] for k in KINDS}, bool(seen["thunder"][i]), seen["gust"][i], seen["felt low"][i], seen["felt high"][i])
        worst = set(icons[: icons.index("")])
        assert worst == {k for k in found if k != "gale" and found[k][i, 0]}


def moments(**change):
    base = dict(temperature=1.0, feels=-3.0, wind=20.0, gust=30.0, jet=40.0, cloud=1.0, cape=0.0, precipitation=1.0, hours=3, kind="rain",
                advection=0.0, dynamics={}, sinking=0.0, parts=(0, 0))
    return [Moment(lead=24 + 3 * k, valid=datetime(2026, 12, 24, 3) + timedelta(hours=3 * k), **{**base, **change}) for k in range(8)]


def test_new_and_past_days_are_summed_up_alike():
    spec = importlib.util.spec_from_file_location("past_days", Path(__file__).parent.parent / "evaluation" / "past.py")
    collect = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collect)
    m = moments()
    m[3].kind, m[3].precipitation, m[4].gust, m[5].cape = "snow", 4.0, 52.0, 700.0
    new = past.numbers(Day(m, []))
    old = collect.summary([{k: getattr(x, k) for k in [*collect.NUMBERS, "kind"]} for x in m])
    assert {k: new[k] for k in old} == pytest.approx(old) and set(collect.SAID) == set(old)


def test_every_claim_carries_its_sample(tmp_path):
    a = make(tmp_path, windy(12, 9))
    claims = past.compare(Day(moments(gust=50.0, jet=0.0), []), 1, a=a)
    assert claims[0]["said"] and claims[0]["storms"] == 12
    for c in claims:
        assert "since March 2021" in c["text"] and ("storm" in c["text"] or "nothing to compare" in c["text"])


@pytest.mark.parametrize("leads, ahead", [(range(3, 25, 3), 1), (range(18, 40, 3), 1), (range(42, 64, 3), 2), (range(99, 121, 3), 4)])
def test_days_ahead(leads, ahead):
    assert past.days_ahead(list(leads)) == ahead
