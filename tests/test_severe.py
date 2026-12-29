"""Shear, storm motion and helicity on wind profiles with known answers, and the map made of them."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from synoptic_charts.app import map_data, profile_data
from synoptic_charts.daily import days_at, read_moment
from synoptic_charts.data.fields import Record, TimeFields, collect, levels_needed, only_wind
from synoptic_charts.explain import mark
from synoptic_charts.frames import load, save
from synoptic_charts.mixing import KNOTS, LEVELS, make_columns
from synoptic_charts.severe import (
    DEVIATION, STEP_M, TOP_M, UPPER, Storms, describe_storms, helicity, make_storms, storm_motion, storms_from, to_heights,
)
from test_explain import REGION, with_mixing

Z = np.arange(0, TOP_M + 1, STEP_M)
CYCLE = datetime(2026, 5, 6)


def tall(a):
    return np.asarray(a, dtype=float)[:, None, None]


def test_a_straight_hodograph():
    """Wind growing by 30 m/s over 6 km, all from the west."""
    u, v = tall(30 * Z / TOP_M), tall(Z * 0)
    cu, cv = storm_motion(u, v)
    assert cu[0, 0] == pytest.approx(15) and cv[0, 0] == pytest.approx(-DEVIATION)  # to the right of the shear
    # The storm sits a fixed distance off the line, so helicity is that distance times the change of wind.
    assert helicity(u, v, cu, cv, 3000)[0, 0] == pytest.approx(DEVIATION * 15)
    assert helicity(u, v, cu, cv, 1000)[0, 0] == pytest.approx(DEVIATION * 5)


@pytest.mark.parametrize("turn, sign", [(1, 1), (-1, -1)])
def test_a_half_circle_hodograph(turn, sign):
    """The wind turns through 180 degrees below 3 km at a steady 20 m/s; seen from its center the area is known."""
    angle = np.pi * np.minimum(Z, 3000) / 3000
    u, v = tall(-20 * np.cos(angle)), tall(turn * 20 * np.sin(angle))
    zero = np.zeros((1, 1))
    assert helicity(u, v, zero, zero, 3000)[0, 0] == pytest.approx(sign * np.pi * 20**2, rel=0.02)


def test_no_shear_means_no_side_to_turn_to():
    u, v = tall(Z * 0 + 8), tall(Z * 0 - 3)
    cu, cv = storm_motion(u, v)
    assert (cu[0, 0], cv[0, 0]) == pytest.approx((8, -3))
    assert helicity(u, v, cu, cv, 3000)[0, 0] == pytest.approx(0)


def test_heights_with_levels_missing():
    z = np.array([[10.0, 10], [100, np.nan], [1000, 1000], [5000, 7000]])
    got = to_heights(z, 2 * z, [0, 50, 550, 4000, 6000])
    np.testing.assert_allclose(got[:, 0], [20, 100, 1100, 8000, np.nan])  # nothing above the top
    np.testing.assert_allclose(got[:, 1], [20, 100, 1100, 8000, 12000])


def fields(model="GFS", ps=(1000.0, 840.0), cape=2000.0):
    """A standard-like atmosphere with 1 m/s of west wind for every 200 m above sea level, over low and high ground."""
    levels = sorted(set(LEVELS[model]) | set(only_wind(model)) | {1000, 850, 700})
    t0, lapse = 300.0, 0.0065
    height = lambda p: t0 / lapse * (1 - (np.asarray(p, dtype=float) / 1010) ** (287.04 * lapse / 9.80665))  # noqa: E731
    ps = np.asarray(ps)[None]
    out = TimeFields(np.array([35.0]), np.array([-97.0, -105.0]))
    for p in levels:
        z = np.full(ps.shape, height(p))
        out.aloft["height", p], out.aloft["temperature", p], out.aloft["q", p] = z, t0 - lapse * z, z * 0 + 1e-6
        out.aloft["u", p], out.aloft["v", p] = z / 200, z * 0
    ground = height(ps)
    out.near = {"pressure": ps * 100, "temperature": t0 - lapse * ground, "q": ground * 0 + 1e-6, "u": ground / 200, "v": ground * 0,
                "unstable cape": ground * 0 + cape, "inhibition": ground * 0 - 40}
    return out


def columns_of(time, model):
    profile = (np.stack([time.aloft[n, p] for p in LEVELS[model]]) for n in ("height", "temperature", "q", "u", "v"))
    return make_columns(time.lat, time.lon, LEVELS[model], *profile, time.near)


@pytest.mark.parametrize("model", ["GFS", "ECMWF"])
def test_shear_is_measured_from_the_ground_up(model):
    """The same wind profile gives the same 6 km shear at 100 m and at 1600 m."""
    time = fields(model)
    storms = storms_from(time, columns_of(time, model), model)
    np.testing.assert_allclose(storms.shear, 6000 / 200, rtol=0.02)
    np.testing.assert_allclose(storms.low_shear, 1000 / 200, rtol=0.05)
    np.testing.assert_allclose(storms.helicity, DEVIATION * 3000 / 200, rtol=0.03)
    np.testing.assert_allclose(storms.potential, np.sqrt(2 * 2000) * storms.shear)
    assert (storms.inhibition == 40).all()  # positive, whatever sign the model gives


def test_a_profile_that_ends_too_low_gives_no_shear():
    time = fields()
    c = columns_of(time, "GFS")
    storms = make_storms(c, {500: tuple(time.aloft[n, 500] for n in ("height", "u", "v"))}, np.zeros((1, 2)), time.near["unstable cape"])
    assert np.isnan(storms.shear).all() and storms.inhibition is None
    del time.near["unstable cape"]
    assert storms_from(time, c, "GFS") is None


def test_the_two_kinds_of_instability_are_kept_apart():
    def record(name, value, level=0):
        return Record(name, level, (24, 24), np.full((2, 3), float(value)), np.array([40.0, 41]), np.array([-75.0, -74, -73]))

    common = [record(n, v, p) for p in levels_needed("GFS") for n, v in (("gh", 10 * p), ("t", 280), ("q", 0.004), ("u", 9), ("v", 2))]
    common += [record("sp", 1e5), record("prmsl", 101000), record("2t", 290), record("2sh", 0.008), record("10u", 3), record("10v", 4)]
    for order in (1, -1):
        out = collect(common + [record("cape", 900), record("cape", 1700, 18000), record("cin", -60, 18000)][::order], "GFS", CYCLE, 24)
        assert out.near["cape"].max() == 900 and out.near["unstable cape"].min() == 1700 and out.near["inhibition"].min() == -60
    out = collect(common + [record("mucape", 1200)], "GFS", CYCLE, 24)
    assert out.near["cape"].max() == out.near["unstable cape"].max() == 1200 and "inhibition" not in out.near


def with_storms(cape=2500.0, shear=25.0, inhibition=30.0, rain=5.0):
    """The planted storm of the other tests, with unstable air near 38N 76W and shear wherever it is asked for."""
    e = with_mixing()
    LAT, LON = np.meshgrid(e.grid.lat, e.grid.lon, indexing="ij")
    core = np.exp(-(((LAT - 38) / 3) ** 2) - ((LON + 76) / 4) ** 2)
    every = np.ones(LAT.shape)
    e.storms = Storms(cape * core, shear * every, 12 * every, 220 * every, 110 * every, shear * every, 0 * every,
                      np.sqrt(2 * cape * core) * shear, inhibition * every)
    e.surface.precipitation = rain * core
    mark(e, REGION)
    return e


def test_the_overlap_is_marked_and_described():
    e = with_storms().severe_examples[0]
    assert abs(e.lat - 38) <= 0.5 and abs(e.lon + 76) <= 0.5
    assert "2500 J/kg" in e.sentence and "49 kt" in e.sentence and "rotating storms" in e.sentence and "has rain there" in e.sentence


@pytest.mark.parametrize("change", [{"cape": 100.0}, {"shear": 3.0}])
def test_one_ingredient_alone_is_not_marked(change):
    assert with_storms(**change).severe_examples == []


def test_words_for_each_kind_of_storm():
    assert "brief" in describe_storms(3000, 12, 20, None, None)[1]
    assert "clusters and lines" in describe_storms(3000, 30, 20, 0, None)[1]
    text = describe_storms(3000, 50, 300, 180, False)[1]
    assert "strong turning" in text and "inhibition may keep" in text and "no rain there" in text


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    path = tmp_path_factory.mktemp("severe") / "time.npz"
    save(with_storms(), path, {"extent": [-100.0, -50.0, 25.0, 57.0]})
    return path


def test_the_map_is_stored_and_served(stored):
    first, again = with_storms(), load(stored)
    mark(again, REGION)
    assert [x.sentence for x in first.severe_examples] == [x.sentence for x in again.severe_examples]
    panel = map_data(stored, "severe", REGION)
    assert panel["title"] == "Severe thunderstorms" and panel["examples"][0]["outline"]
    # Views are in different units, so each brings its own colors.
    assert {v["name"]: v["units"] for v in panel["views"]}["Shear to 6 km"] == "kt"
    for v in [*panel["views"], panel]:
        assert len(v["colors"]) == len(v["levels"]) + 1
    for v in panel["views"]:
        assert panel["fields"][v["field"]]["data"]
    assert profile_data(stored, 38, -76)["levels"] > 3


def test_a_day_says_what_a_storm_would_meet(stored, monkeypatch):
    monkeypatch.setitem(LEVELS, "TEST", LEVELS["GFS"][:9])  # the planted storm has nine levels above ground
    near, far = read_moment(str(stored), 38.0, -76.0), read_moment(str(stored), 47.0, -62.0)
    assert near.severe["cape"] == pytest.approx(2500, rel=0.01) and near.severe["shear"] == pytest.approx(25 * KNOTS, rel=0.01)
    assert far.severe == {}
    from dataclasses import replace

    def day(rain):
        read = lambda path, lat, lon: replace(near, lead=int(path), precipitation=rain, cape=2500.0, kind="rain", hours=3)  # noqa: E731
        leads = list(range(6, 31, 3))
        return max(days_at([str(t) for t in leads], leads, CYCLE, 38, -76, zone=timezone(timedelta(0)), read=read), key=lambda d: d["total"])

    wet, dry = day(5.0), day(0.0)
    assert wet["icon"] == "storm" and wet["panel"] == "severe" and "rotating" in wet["text"] and "no chance is given" in wet["text"]
    # Dry in the model, but the ingredients are there: said, without changing the icon.
    assert dry["icon"] != "storm" and "If a storm forms" in dry["text"]


def test_every_model_reaches_six_kilometers():
    for model, levels in UPPER.items():
        assert min(levels) <= 400 and set(levels) <= set(only_wind(model)) <= set(levels_needed(model))
