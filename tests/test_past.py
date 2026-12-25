"""Similar past forecasts: planted storms must be found, counted as storms, and never oversold."""

import importlib.util
import io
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
    a = past.Archive()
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


def script(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem + "_script", Path(__file__).parent.parent / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_new_and_past_days_are_summed_up_alike():
    collect = script("evaluation/past.py")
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


def cut(begin, end, **about):
    """Some days of the shipped record, as a file of their own."""
    old, whole = past.read(past.FILE)
    first = date.fromisoformat(old["first"]) + timedelta(days=begin)
    out = io.BytesIO()
    np.savez_compressed(out, about=json.dumps({**old, "first": first.isoformat(), **about}),
                        **{k: v[:, begin:end] if k.startswith("said/") else v[begin:end] for k, v in whole.items()})
    return out.getvalue()


@pytest.mark.parametrize("begin", [2000, 1990])
def test_added_days_follow_the_shipped_ones(tmp_path, begin):
    whole, base = past.Archive(), tmp_path / "base.npz"
    base.write_bytes(cut(0, 2000))
    a = past.Archive(base, io.BytesIO(cut(begin, 2096)))  # days that both have count once
    assert a.days == 2096 and a.last == whole.last and a.said["gust"].shape == whole.said["gust"].shape
    assert np.array_equal(a.seen["gust"], whole.seen["gust"], equal_nan=True) and np.array_equal(a.said["jet"], whole.said["jet"], equal_nan=True)


@pytest.mark.parametrize("added", [lambda: cut(2001, 2096), lambda: cut(2000, 2096, version=17)])
def test_days_that_do_not_fit_are_refused(tmp_path, added):
    base = tmp_path / "base.npz"
    base.write_bytes(cut(0, 2000))
    with pytest.raises(ValueError):
        past.Archive(base, io.BytesIO(added()))


def test_the_app_takes_in_new_days_and_does_without_when_offline(tmp_path, monkeypatch):
    base, looked = tmp_path / "base.npz", []
    base.write_bytes(cut(0, 2000))
    monkeypatch.setattr(past.Archive.__init__, "__defaults__", (base, None))

    def start():
        monkeypatch.setattr(past, "_current", None)
        monkeypatch.setattr(past, "_look_after", 0.0)

    def offline():
        raise OSError("no network")

    start()
    past.refresh(tmp_path / "record", offline)
    assert past.archive().days == 2000
    start()
    past.refresh(tmp_path / "record", lambda: looked.append(1) or cut(2000, 2096))
    past.refresh(tmp_path / "record", lambda: looked.append(1) or cut(2000, 2096))
    assert past.archive().days == 2096 and len(looked) == 1
    # What was fetched before is still there without a network, and nonsense never replaces it.
    for bad in (offline, lambda: b"<html>not found</html>", lambda: cut(2000, 2096, version=17)):
        start()
        past.refresh(tmp_path / "record", bad)
        assert past.archive().days == 2096


def test_update_adds_only_the_days_since(tmp_path, monkeypatch):
    collect, asked, path = script("evaluation/past.py"), [], tmp_path / "added.npz"
    shape = {k: v.shape for k, v in past.read(past.FILE)[1].items()}

    def made(wanted):
        asked.append(wanted)
        n = len(wanted)
        return {**past.read(past.FILE)[0], "first": wanted[0].isoformat()}, {
            k: np.full((s[0], n, s[2]) if k.startswith("said/") else (n, s[1]), len(asked), "<i2") for k, s in shape.items()}

    monkeypatch.setattr(collect, "collect", made)
    assert collect.update(str(path), date(2026, 12, 24)) == 0 and not path.exists()
    assert collect.update(str(path), date(2026, 12, 26)) == 2
    assert collect.update(str(path), date(2027, 1, 2)) == 7
    assert collect.update(str(path), date(2027, 1, 9)) == 7
    # The last week is collected again, but nothing that ships with the app.
    assert [d.isoformat() for w in asked for d in (w[0], w[-1])] == [
        "2026-12-23", "2026-12-24", "2026-12-23", "2026-12-31", "2026-12-25", "2027-01-07"]
    a = past.Archive(added=path)
    assert a.last == date(2027, 1, 7) and past.read(path)[1]["seen/gust"][:, 0].tolist() == [2, 2] + [3] * 14


def test_a_new_model_version_stops_the_update(monkeypatch):
    collect, begun = script("evaluation/past.py"), date(2027, 11, 3)
    monkeypatch.setattr(collect, "contents", lambda day: {("TMP", "2 m")} | ({("NEW", "surface")} if day >= begun else set()))
    runs = [date(2027, 11, 1) + timedelta(days=k) for k in range(4)]
    collect.same_contents(runs[:2])
    with pytest.raises(SystemExit, match="changed on 2027-11-03"):
        collect.same_contents(runs)
    monkeypatch.setattr(collect, "SAME_VERSION", ("2027-11-03",))
    collect.same_contents(runs)


def test_charts_show_the_scores(tmp_path):
    from xml.etree import ElementTree

    charts = script("docs/make_charts.py")
    charts.scores(tmp_path)
    for path in tmp_path.glob("*.svg"):
        assert path.read_bytes() == (charts.ROOT / "docs" / "images" / path.name).read_bytes(), "run docs/make_charts.py scores docs/images"
    text = {n: (charts.SCORES / f"{n}.txt").read_text() for n in ("radar", "trends", "storms")}
    assert charts.read_radar(text["radar"])["overlap"][20, "blend"][3] == (4, 0.251)
    assert charts.read_trends(text["trends"])["z500", "extended", "ECMWF"][0] == (24, -34.16, -36.45, -31.95)
    assert charts.read_storms(text["storms"])["NEW, all"] == (489, 7.9, 9.2, 8.6)
    a = past.Archive()
    hazard = {1: {"right": (0.5, 0.4, 0.6, 1234, 0.1), "caught": (0.5, 0.4, 0.6, 12, 0.1)}}
    rates = dict.fromkeys([(0, 0), (40, 6), (80, 12)], dict.fromkeys(charts.NAMES, {**hazard, 4: hazard[1]}))
    charts.draw_days("light", a, rates).save(tmp_path, "days", "light")
    charts.draw_wider("light", rates).save(tmp_path, "wider", "light")
    words = "".join(ElementTree.parse(tmp_path / "days-light.svg").getroot().itertext())
    assert "1234" in words and "22 December 2026: 2,096 days" in words
