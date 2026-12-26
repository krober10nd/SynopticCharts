"""Cyclones with known answers: exact solutions, a reference code, and made-up storms read back."""

import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

import tropics_case as case
from synoptic_charts import base
from synoptic_charts.data.fields import Record
from synoptic_charts.exceptions import DataFetchError, InvalidParameterError
from synoptic_charts.mixing import KNOTS
from synoptic_charts.tropics import environment as around
from synoptic_charts.tropics import intensity as fast
from synoptic_charts.tropics import scene, storms, vortex
from synoptic_charts.tropics.environment import Grid
from synoptic_charts.tropics.potential import mixing_ratio, potential_intensity, saturation

HERE = Path(scene.__file__).parent.parent
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


# ---- Potential intensity

LEVELS = np.array([1000, 975, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400, 350, 300, 250, 200, 150, 100, 70, 50.0])
# Sea (C), pressure, how much cooler the air is, lapse rate (K/km), humidity at 600 mb; and what tcpyPI 1.6 gives for
# them: wind (m/s), central pressure (hPa), outflow temperature (K).
REFERENCE = [((29.5, 1010.0, 1.2, 5.9, 0.55), (64.46, 945.5, 197.0)), ((27.0, 1012.0, 0.8, 6.2, 0.4), (54.73, 965.6, 201.4)),
             ((31.0, 1004.0, 1.5, 5.7, 0.7), (72.19, 924.9, 197.2)), ((24.0, 1015.0, 0.5, 6.4, 0.3), (44.24, 986.5, 201.2))]


def column(sea, level, cooler, lapse, middle):
    z = 7.6 * np.log(1000 / LEVELS)
    t = np.maximum(sea + 273.15 - cooler - lapse * z - 0.06 * np.maximum(z - 8, 0) ** 2, 197)
    return t, mixing_ratio(saturation(t) * np.interp(LEVELS, [100, 300, 600, 850, 1000], [0.1, 0.4, middle, 0.8, 0.8]), LEVELS)


def test_potential_intensity_agrees_with_the_reference_code():
    t, r = (np.stack(v, axis=1) for v in zip(*(column(*c) for c, _ in REFERENCE)))
    sea, level = np.array([c[0] + 273.15 for c, _ in REFERENCE]), np.array([c[1] for c, _ in REFERENCE])
    found = potential_intensity(sea, level, LEVELS, t, r)
    wind, center, outflow = np.array([v for _, v in REFERENCE]).T
    np.testing.assert_allclose(found.wind, wind, atol=0.05)
    np.testing.assert_allclose(found.pressure, center, atol=0.2)
    np.testing.assert_allclose(found.outflow, outflow, atol=0.2)


def test_potential_intensity_is_missing_over_land_and_cold_water():
    t, r = column(28, 1010, 1, 6, 0.5)
    found = potential_intensity(np.array([np.nan, 275.0, 301.0]), np.full(3, 1010.0), LEVELS, np.stack([t] * 3, 1), np.stack([r] * 3, 1))
    assert np.isnan(found.wind[:2]).all() and 40 < found.wind[2] < 80


# ---- Vortex models

@pytest.mark.parametrize("peak, lat, edge", [(25, 12, 900), (45, -20, 1050), (70, 25, 1100), (35, 32, 1400)])
def test_the_complete_profile_solves_its_equations(peak, lat, edge):
    found = vortex.complete_from_edge(peak, edge, lat)
    r = np.arange(1, 1000, 0.5)
    v = found(r)
    # The inner solution leaves out part of the Coriolis force: large, weak storms peak a little inside the nominal radius.
    assert found(found.radius) == pytest.approx(peak) and v.max() == pytest.approx(peak, rel=0.01)
    assert 0.88 * found.radius < r[v.argmax()] < found.radius + 1
    assert found.radius < found.joint < found.edge == edge
    # Outside: dM/dr = (2 Cd / w) (rV)^2 / (r0^2 - r^2), here by finite differences of the finished profile.
    out = np.arange(found.joint + 20, 0.9 * found.edge, 1.0) * 1e3
    rv = out * found(out / 1e3)
    slope = np.gradient(rv + 0.5 * vortex.coriolis(lat) * out**2, out)
    wanted = 2 * vortex.DRAG / vortex.SINKING * rv**2 / ((found.edge * 1e3) ** 2 - out**2)
    np.testing.assert_allclose(slope[2:-2], wanted[2:-2], rtol=0.01)
    # No step where the two regions meet, and no kink.
    near = found(np.array([found.joint - 1, found.joint - 0.01, found.joint + 0.01, found.joint + 1]))
    assert abs(near[2] - near[1]) < 0.01 * peak and abs((near[3] - near[2]) - (near[1] - near[0])) < 0.01 * peak


def test_holland_peaks_where_told():
    r = np.arange(1, 600, 0.5)
    v = vortex.holland(r, 50, 40, 70, 18)
    assert v.max() == pytest.approx(50, rel=0.01) and r[v.argmax()] == pytest.approx(40, abs=2)


def test_the_quadrants_pass_through_the_reported_radii():
    radii = {34: (300, 250, 150, 220), 50: (150, 130, 80, 110), 64: (90, 80, 50, 70)}
    motion = (4.0, 3.0)
    found = vortex.fit_quadrants(47, 35, 60, 20, radii, motion)
    for level, each in radii.items():
        for q, (far, bearing) in enumerate(zip(each, vortex.QUADRANTS)):
            speed = float(found(np.array([far]), np.array([bearing]))[0])
            assert (speed + vortex._along(bearing, 47, speed, motion, 20)) * KNOTS == pytest.approx(level, abs=0.5), (level, q)


@pytest.mark.parametrize("lat, turn", [(20.0, 1), (-20.0, -1)])
def test_winds_turn_the_right_way_and_are_stronger_on_the_right_side(lat, turn):
    # Moving west: the stronger side is poleward, to the right in the north and to the left in the south.
    r, bearing = np.array([50.0, 50.0, 50.0, 50.0]), np.array([0.0, 90.0, 180.0, 270.0])
    east, north = vortex.on_map(np.full(4, 40.0), r, bearing, 40.0, 50.0, lat, (-6.0, 0.0))
    assert np.sign(east[0]) == -turn and np.sign(east[2]) == turn and np.sign(north[1]) == turn
    speed = np.hypot(east, north)
    assert speed[0 if lat > 0 else 2] > speed[2 if lat > 0 else 0] + 5
    # Inflow, without motion: part of the wind blows toward the center.
    east, north = vortex.on_map(np.full(4, 40.0), 2 * r, bearing, 40.0, 50.0, lat, (0.0, 0.0))
    assert north[0] == pytest.approx(-40 * np.sin(np.radians(25))) and east[1] == pytest.approx(-40 * np.sin(np.radians(25)))


# ---- Intensity

def path(potential=70.0, shear=0.0, motion=5.0, land=0.0, hours=240, **more):
    h = np.arange(0, hours + 1, 6.0)
    return fast.Path(h, *(np.full(h.size, v) for v in (potential, shear, motion, land)), **more)


def test_without_shear_or_cold_water_a_storm_reaches_its_potential():
    for settings in (fast.PUBLISHED, fast.SETTINGS):
        assert fast.simulate(path(layer=1e6), 15, 0.8, settings=settings).wind[-1] == pytest.approx(70 * settings.potential, rel=1e-3)


def test_it_settles_where_its_equations_balance():
    run = fast.simulate(path(shear=5, hours=1200), 30, 0.8)
    here = path(shear=5).at(0)
    assert abs(fast.terms(run.wind[-1], run.moisture[-1], here)["total"]) < 1e-6
    # Moisture where drying and moistening balance: m = V / (V + ventilation S).
    assert run.moisture[-1] == pytest.approx(run.wind[-1] / (run.wind[-1] + fast.SETTINGS.ventilation * 5), rel=1e-4)


def test_fourth_order_in_time(monkeypatch):
    ends = {}
    for step in (4800, 2400, 1200, 60):
        monkeypatch.setattr(fast, "STEP_S", step)
        ends[step] = fast.simulate(path(shear=6, hours=24), 25, 0.6).wind[-1]
    wrong = [abs(ends[s] - ends[60]) for s in (4800, 2400, 1200)]
    assert wrong[0] / wrong[1] > 11 and wrong[1] / wrong[2] > 11


@pytest.mark.parametrize("wind", [40, 60, 75])
def test_storms_weaken_inland_as_observed(wind):
    """Against Kaplan and DeMaria (1995): V = 13.75 + (0.9 V0 - 13.75) exp(-0.095 t), in m/s and hours."""
    run = fast.simulate(path(land=1, hours=24), wind, 0.95)
    for hour in (6, 12, 24):
        observed = 13.75 + (0.9 * wind - 13.75) * np.exp(-0.095 * hour)
        assert np.interp(hour, run.hours, run.wind) == pytest.approx(observed, abs=5)


def test_the_ocean_under_the_storms():
    layer, cooling = around.ocean_along([24, 15, -17], [-90, -107, 70], 9)
    assert 25 < layer[0] < 60 and 15 < layer[1] < 35 and 40 < layer[2] < 130  # Gulf, eastern Pacific, southern winter
    assert cooling[1] > 1.4 * cooling[0]
    np.testing.assert_allclose(around.ocean_along([10], [179.9], 1), around.ocean_along([10], [-180.1], 1))


def test_more_shear_and_slower_motion_weaken():
    ends = [fast.simulate(path(shear=s), 35, 0.8).wind[-1] for s in (0, 4, 8, 12)]
    assert ends == sorted(ends, reverse=True) and ends[0] > ends[-1] + 20
    ends = [fast.simulate(path(motion=c), 35, 0.9).wind[-1] for c in (1, 3, 6, 10)]
    assert ends == sorted(ends)


@pytest.mark.parametrize("land", [0.0, 0.5])
def test_moisture_is_recovered_from_the_change_in_wind(land):
    here = path(shear=5, land=land).at(0)
    change = fast.terms(35, 0.72, here)["total"]
    assert fast.moisture_from_change(35, change, here) == pytest.approx(0.72)


def test_the_parts_add_up():
    t = fast.terms(40, 0.8, path(shear=5, land=0.4).at(0))
    assert t["sea"] + t["cooling"] + t["dryness"] + t["land"] == pytest.approx(t["total"])
    assert t["sea"] > 0 > max(t["cooling"], t["dryness"], t["land"])


ROOT = Path(__file__).parent.parent


def test_radii_are_read_off_the_wind_as_drawn():
    """A wind that falls as 1/r and does not move reaches the same known distance everywhere; motion lifts the right side."""
    speed = lambda r, a: 50 / KNOTS * np.minimum(100 / r, 1)  # noqa: E731
    np.testing.assert_allclose(vortex.drawn_radii(speed, 50 / KNOTS, 20, 20, (0, 0), (34, 50)), [[5000 / 34] * 4, [100] * 4], atol=4)
    northeast, southeast, southwest, northwest = vortex.drawn_radii(speed, 50 / KNOTS, 20, 20, (0, 5), (34,))[0]
    assert min(northeast, southeast) > max(southwest, northwest) + 10


@pytest.mark.parametrize("peak, lat, radii, motion", [(50, 20, (260, 220, 180, 230), (-5, 2)), (35, -18, (150, 170, 190, 160), (-3, -3))])
def test_the_size_gives_back_the_radii_it_came_from(peak, lat, radii, motion):
    size = vortex.size_from_radii(peak, lat, radii, motion)
    strongest = peak + 0.55 * np.hypot(*motion)
    shape = vortex.complete_from_edge(peak, size.edge, lat)
    back = size.radii(strongest, shape, motion)
    np.testing.assert_allclose(back[34], radii, rtol=0.08)
    assert set(back) == {34, 50, 64} and back[64][0] == pytest.approx(0.22 * back[34][0])
    later = size.later(120)
    assert later.edge == pytest.approx(size.edge) and np.allclose(later.lopsided, 1, atol=0.01)


def test_radii_of_a_weak_storm_do_not_make_it_huge():
    """At 40 kt the radius of 34 kt says little about the outer size: it stays near the usual one."""
    found = [vortex.size_from_radii(38 / KNOTS, 15, (r,) * 4, (-4, 1)).edge for r in (80, 130, 200)]
    assert 500 < min(found) and max(found) < 2000


def test_only_missing_radii_are_filled_in():
    given = {34: (200.0,) * 4, 50: (70.0,) * 4}
    assert vortex.usual_shares(given, 45 / KNOTS * 1.0) == given
    filled = vortex.usual_shares(given, 80 / KNOTS)
    assert filled[50] == given[50] and filled[64] == pytest.approx((44.0,) * 4)


def test_what_the_page_claims_about_radii_is_what_was_scored():
    scores = json.loads((ROOT / "evaluation" / "scores" / "radii.json").read_text())
    now, ahead, close = scores["now, all oceans"], scores["ahead, all oceans"], scores["ahead, American waters, with the official forecast"]
    say = scene.RADII_RECORD
    assert say["now"] == {k: [round(v) for v in now[k]["error"][1:]] for k in ("quadrants", "complete")} and say["too wide"] == round(now["complete"]["bias"][2])
    assert say["ahead"] == {"this": [round(ahead["this app"]["error"][k]) for k in (0, 2)], "unchanged": [round(ahead["left as it is"]["error"][k]) for k in (0, 2)]}
    assert say["American, 72 h"] == {name: round(close[key]["error"][2]) for name, key in (("this", "this app"), ("GFS", "GFS"), ("official", "official"))}
    assert say["storms"] == [now["storms"][1], ahead["storms"][2], close["storms"][2]]


def test_what_the_page_claims_is_what_was_scored():
    scores = json.loads((ROOT / "evaluation" / "scores" / "cyclones.json").read_text())["all oceans"]
    for n, hour in enumerate(scene.RECORD["hours"]):
        k = hour // 12 - 1
        assert scene.RECORD["storms"][n] == scores["storms"][k]
        for what in ("error", "bias"):
            assert scene.RECORD[what][n] == pytest.approx(scores["this model"][what][k], abs=0.051)


@pytest.fixture(scope="module")
def scoring():
    sys.path.insert(0, str(ROOT / "evaluation"))
    import intensity

    return intensity


def test_no_storm_is_in_both_samples(scoring):
    cases = scoring.load()
    year = scoring.year_of(cases)
    early, late = ({c["code"] for c, y in zip(cases, year) if (y <= 2023) == before} for before in (True, False))
    assert len(early) == 220 and len(late) == 267 and not early & late


def test_the_scoring_runs_the_same_model(scoring):
    cases = [c for c in scoring.load() if len(c["lat"]) == 21][:40]
    batch = scoring.Batch(cases)
    together = batch.run(fast.SETTINGS)
    for n in (0, 13, 39):
        clock = np.arange(batch.met["shear"].shape[1]) * scoring.STEP_H / 2
        way = fast.Path(clock, *(batch.met[k][n] for k in fast.MET))
        wet = fast.moisture_from_change(batch.wind[n], batch.change[n], way.at(0)) if np.isfinite(batch.change[n]) else fast.moisture_from_humidity(batch.humidity[n])
        alone = fast.simulate(way, batch.wind[n], float(wet))
        np.testing.assert_allclose(together[n], (np.interp(scoring.LEADS, alone.hours, alone.wind) + batch.added[n]) * KNOTS, atol=0.3)


# ---- Forecast files

@pytest.fixture(scope="module")
def west():
    return storms.read_storm("wp992026", case.lines("WP99", case.WEST))


def test_a_forecast_file_is_read(west):
    assert (west.code, west.name, west.basin) == ("WP992026", "Madeup", "Western Pacific")
    assert west.now.time == case.CYCLE and west.now.wind * KNOTS == pytest.approx(65)
    assert west.now.radii[34] == pytest.approx([140 * 1.852, 130 * 1.852, 98 * 1.852, 120 * 1.852]) and 64 not in west.now.radii
    assert west.now.radius == pytest.approx(25 * 1.852) and west.now.around == 1008
    assert west.official[0] == "Joint Typhoon Warning Center" and len(west.official[1]) == 8
    assert set(west.models) == {"CHIPS", "GFS", "HAFS-A", "SHIPS with land"} and len(west.members) == 20
    assert west.official[1][-1].time - case.CYCLE == timedelta(hours=120)


def test_only_what_was_out_is_used():
    text = case.lines("WP99", case.WEST)
    early = storms.read_storm("WP992026", text, case.CYCLE - timedelta(hours=6))
    assert early.now.time == case.CYCLE - timedelta(hours=6) and not early.official[1] and not early.models


def test_odd_lines_are_passed_over():
    text = "\nrubbish, line\nWP, 99, 2026091000, 03, CARQ,   0,    0N,    0E,   0\n" + case.lines("WP99", case.WEST)
    assert storms.read_storm("WP992026", text).now.lat == 14.7
    with pytest.raises(DataFetchError):
        storms.read_storm("WP992026", "WP, 99, 2026091000, 03, JTWC, 12, 100N, 1300E, 40\n")


def test_active_storms_in_every_basin(monkeypatch):
    now = case.CYCLE + timedelta(hours=4)
    south = case.lines("SH04", case.SOUTH, "EXAMPLE")
    old = case.lines("AL02", case.WEST, "GONE", "OFCL").replace("20260910", "20260901").replace("20260909", "20260831")
    files = {"wp282026": case.lines("WP28", case.WEST), "wp932026": case.lines("WP93", case.WEST, "INVEST"), "sh042027": south, "al022026": old, "al802026": south}
    row = '<a href="a{0}.dat">a{0}.dat</a></td><td align="right">{1:%Y-%m-%d %H:%M}  </td>\n'
    page = "".join(row.format(k, now - timedelta(hours=1 if k != "ep012026" else 90)) for k in [*files, "ep012026"])

    def read(address):
        if address == storms.EVERYWHERE:
            return page
        return files[address.rsplit("/a", 1)[1][:8]]

    asked = []

    def last(address):
        code = address.rsplit("/a", 1)[1][:8]
        asked.append(code)
        return datetime(2026, 9, 1) - timedelta(days=9) if code.startswith("al") else case.CYCLE

    monkeypatch.setattr(storms, "newest_run", last)
    monkeypatch.setattr(storms, "_over", set())
    monkeypatch.setattr(storms, "_read", read)
    found, note = storms.find_active(now)
    storms.find_active(now)
    assert asked.count("al022026") == 1 and asked.count("wp932026") == 2  # what is over is asked about once
    # The exercise, the storm that is over, the one unchanged for days and the disturbance that got a number are left out.
    assert [s.code for s in found] == ["WP282026", "SH042027"] and note == ""

    def american_only(address):
        if address.startswith(storms.EVERYWHERE):
            raise DataFetchError("down")
        return row.format("al022026", now) if address == storms.AMERICAN else files["wp282026"]

    monkeypatch.setattr(storms, "_over", set())
    monkeypatch.setattr(storms, "_read", american_only)
    found, note = storms.find_active(now)
    assert len(found) == 1 and "Only the Atlantic" in note


def test_a_file_that_cannot_be_read_is_told(monkeypatch):
    now = case.CYCLE + timedelta(hours=4)
    monkeypatch.setattr(storms, "_over", set())
    monkeypatch.setattr(storms, "_read", lambda address: f'<a href="awp282026.dat">x</a> {now:%Y-%m-%d %H:%M}\n')

    def fail(address):
        raise DataFetchError("down")

    monkeypatch.setattr(storms, "newest_run", fail)
    found, note = storms.find_active(now)
    assert not found and "WP282026 could not be read" in note


def test_the_last_run_is_read_from_the_end_of_a_file(monkeypatch):
    from synoptic_charts.data import fields

    text = case.lines("WP99", case.WEST).encode()
    asked = []
    monkeypatch.setattr(fields, "_get", lambda address, headers, **more: asked.append(headers) or text[-2000:])
    assert storms.newest_run("x") == case.CYCLE and asked == [{"Range": "bytes=-2000"}]
    monkeypatch.setattr(fields, "_get", lambda *a, **k: b"nothing of use")
    assert storms.newest_run("x") is None


def test_a_past_storm_is_looked_for_in_its_year(monkeypatch):
    asked = []
    monkeypatch.setattr(storms, "_read", lambda address: asked.append(address) or "text")
    assert storms.fetch_file("AL142024", datetime(2024, 10, 8)) == "text" and asked[-1].endswith("adecks_open/aal142024.dat")
    storms.fetch_file("AL142024", datetime(2026, 12, 1))
    assert asked[-1].endswith("adecks_open/2024/aal142024.dat")
    for bad in ("AL1420", "../../x", "XX142024"):
        with pytest.raises(InvalidParameterError):
            storms.fetch_file(bad, datetime(2026, 12, 1))


def test_a_late_forecast_starts_from_where_the_storm_is():
    base_time = case.CYCLE
    ahead = [storms.Fix(base_time + timedelta(hours=h), 10 + h / 12, 179 + h / 12 if h < 12 else -181 + h / 12, 30) for h in range(-6, 97, 6)]
    now = storms.Fix(base_time, 10.5, 179.5, 30)
    track = storms.make_track(storms.join(now, ahead), base_time)
    assert tuple(map(float, track.at(0))) == (10.5, 179.5)
    np.testing.assert_allclose(track.at(24)[0], 12.25)  # half of the offset is left after a day
    np.testing.assert_allclose(track.at(72), [16, 185])  # past the date line, without a jump
    east, north = track.motion(72)
    assert north == pytest.approx(111195 / 12 / 3600, rel=1e-3) and east == pytest.approx(north * np.cos(np.radians(16)), rel=1e-2)


# ---- Fields

def test_a_storm_is_followed_through_the_models():
    fields = case.fields(case.SOUTH)
    lat, lon, _ = case.at(case.SOUTH, 0)
    found = around.follow(fields.winds["GFS"], (lat + 0.4, lon - 0.4), (3.0, -1.0))
    assert sorted(found) == list(range(0, 121, 6))
    for lead, center in found.items():
        y, x, kt = case.at(case.SOUTH, lead)
        away, _ = vortex.polar(center.lat, center.lon, (y + 0.004 * lead, x + 0.006 * lead))
        assert away < 15 and center.wind * KNOTS == pytest.approx(0.75 * kt, abs=8)


def test_no_storm_is_found_in_calm_weather():
    grid = case.fields(case.WEST).winds["GFS"][0]
    flat = Grid(grid.lat, grid.lon, {"pressure": np.full(grid.values["pressure"].shape, 1010.0), "east": 0 * grid.values["east"], "north": 0 * grid.values["north"]})
    assert around.find_center(flat, 14.7, 133.7) is None and around.follow({0: flat}, (14.7, 133.7), (0, 0)) == {}


def test_surroundings_are_a_mean_around_the_storm_on_both_sides_of_the_date_line():
    air = {0: case.air(5.0)}
    here = around.surroundings(air, [(0, 15.0, 140.0), (0, 15.0, 179.9), (0, -15.0, -179.9), (0, 15.0, 185.0)])
    np.testing.assert_allclose(here.shear, here.shear[0], rtol=5e-3)
    np.testing.assert_allclose(here.potential, here.potential[0], atol=0.2)
    assert here.shear[0] == pytest.approx(5 * (1 + (15 / 25) ** 3), rel=0.1) and here.shear_toward[0] == pytest.approx(90)
    assert here.humidity[0] == pytest.approx(0.6, abs=0.01) and here.sea[0] == pytest.approx(273.15 + 30 - 0.0035 * 225, abs=0.05)


def test_a_grid_is_cut_across_the_date_line():
    air = case.air()
    air.values["east_of"] = np.tile(air.lon, (air.lat.size, 1))
    part = around.cut(air, (170, 200, -10, 10))
    assert part.lon[0] == 170 and part.lon[-1] == 200 and part.lat[0] == -10
    np.testing.assert_allclose(part.values["east_of"][0], (part.lon + 180) % 360 - 180)
    np.testing.assert_allclose(air.sample("sea", [15.5], [359.5]), air.sample("sea", [15.5], [-0.5]))


def test_model_files_are_sorted_into_fields(monkeypatch, tmp_path):
    from synoptic_charts import Config

    lat, lon = np.arange(-90, 91.0), np.arange(-180, 180.0)
    full = lambda v: np.full((lat.size, lon.size), float(v))  # noqa: E731
    records = [Record("t", 0, (12, 12), full(301), lat, lon), Record("lsm", 0, (12, 12), full(0), lat, lon), Record("prmsl", 0, (12, 12), full(101000), lat, lon)]
    records += [Record(n, p, (12, 12), full(v), lat, lon) for p in around.LEVELS for n, v in (("t", 200 + p / 10), ("q", 0.01))]
    records += [Record(n, p, (12, 12), full(p / 50), lat, lon) for p in (850, 250) for n in "uv"]
    asked, config = [], Config(cache_dir=tmp_path)
    monkeypatch.setattr(around.fields, "_ranges", lambda source, search: asked.append(search) or b"")
    monkeypatch.setattr(around.fields, "decode", lambda data, domain: iter(records))
    grid = around.fetch_around(case.CYCLE, 12, config)
    assert grid.values["sea"][5, 5] == 301 and grid.values["t600"][5, 5] == 260 and grid.values["pressure"][5, 5] == 1010
    assert grid.values["r600"][5, 5] == pytest.approx(0.01 / 0.99) and grid.values["u250"][5, 5] == 5
    import re

    for line in ("1:0:d=2026091000:TMP:600 mb:12 hour fcst:", "1:0:d=2026091000:UGRD:850 mb:12 hour fcst:", "1:0:d=2026091000:TMP:surface:anl:"):
        assert re.search(asked[0], line)
    assert not re.search(asked[0], "1:0:d=2026091000:UGRD:600 mb:12 hour fcst:")
    with pytest.raises(DataFetchError):
        around.fetch_surface("GFS", case.CYCLE, 12, config)


def test_a_run_still_being_published_ends_where_its_files_do():
    def work(lead):
        if lead > 24:
            raise DataFetchError("not yet")
        return lead

    assert around.fetch_many(work, [0, 12, 24, 36, 48]) == {0: 0, 12: 12, 24: 24}
    tried = []

    def shaky(lead):
        tried.append(lead)
        if tried.count(lead) < (2 if lead < 24 else 9):
            raise ConnectionResetError("dropped")
        return lead

    assert around.fetch_many(shaky, [0, 12, 24]) == {0: 0, 12: 12}  # tried twice each
    with pytest.raises(DataFetchError):
        around.fetch_many(work, [36, 48])


# ---- The whole of it

@pytest.fixture(scope="module", params=["WEST", "SOUTH"])
def result(request):
    truth = getattr(case, request.param)
    code = {"WEST": "WP992026", "SOUTH": "SH042027"}[request.param]
    return scene.work_out(storms.read_storm(code, case.lines(code, truth)), case.fields(truth)), truth


def test_a_storm_is_worked_out(result):
    found, truth = result
    json.dumps(found, allow_nan=False)
    assert set(found["models"]) == {"GFS", "ECMWF"} and found["plume"]["members"] == 20
    west, east, south, north = found["extent"]
    for hour in range(0, 121, 24):
        lat, lon, _ = case.at(truth, hour)
        assert south < lat < north and west < lon < east
    series = found["series"]
    assert series["fast"]["wind"][0] == pytest.approx(series["past"]["wind"][-1], abs=0.1)
    # The winds on the map are as strong as the official forecast.
    v = found["vortex"]
    official = dict(zip(series["official"]["hours"], series["official"]["wind"]))
    assert all(v["strongest"][v["hours"].index(h)] == pytest.approx(w, abs=0.1) for h, w in official.items())
    assert max(v["edge"]) < 2000 and max(v["radius"]["holland"]) < 300
    assert any("Joint Typhoon Warning Center" in t for t in found["text"])


def test_land_weakens_a_storm():
    storm = storms.read_storm("WP992026", case.lines("WP99", case.WEST))
    lat, lon, _ = case.at(case.WEST, 60)
    clear, blocked = (scene.work_out(storm, case.fields(case.WEST, island=place)) for place in (None, (lat, lon)))
    at = lambda r: float(np.interp(72, r["series"]["fast"]["hours"], r["series"]["fast"]["wind"]))  # noqa: E731
    assert at(blocked) < at(clear) - 5 and min(blocked["budget"]["land"]) < -1


def test_a_storm_nobody_forecasts_follows_the_model():
    text = "\n".join(line for line in case.lines("WP99", case.WEST, members=0).splitlines() if "CARQ" in line)
    found = scene.work_out(storms.read_storm("WP992026", text), case.fields(case.WEST))
    assert found["followed"] == "GFS" and "official" not in found["series"] and found["plume"] is None
    assert found["vortex"]["from"] == "the intensity model"
    assert found["vortex"]["strongest"][-1] == pytest.approx(found["series"]["fast"]["wind"][-1], abs=0.5)


def test_without_an_official_forecast_the_wind_follows_the_intensity_model():
    text = "\n".join(line for line in case.lines("WP99", case.WEST).splitlines() if "JTWC" not in line)
    found = scene.work_out(storms.read_storm("WP992026", text), case.fields(case.WEST))
    v = found["vortex"]
    series = found["series"]["fast"]
    assert v["from"] == "the intensity model" and v["strongest"][v["hours"].index(72)] == pytest.approx(series["wind"][series["hours"].index(72)], abs=0.5)
    assert "lat" not in found["series"]["CHIPS"] and any("no official forecast" in t for t in found["text"])


def test_runs_that_should_be_out():
    assert scene.cycles(datetime(2026, 9, 10, 4, 30)) == (datetime(2026, 9, 9, 18), datetime(2026, 9, 9, 12))
    assert scene.cycles(datetime(2026, 9, 10, 5, 10)) == (datetime(2026, 9, 10, 0), datetime(2026, 9, 9, 12))
    assert scene.cycles(datetime(2026, 9, 10, 9, 10)) == (datetime(2026, 9, 10, 0), datetime(2026, 9, 10, 0))


def test_nothing_is_downloaded_without_a_storm(monkeypatch):
    monkeypatch.setattr(scene, "find_active", lambda now: ([], ""))
    monkeypatch.setattr(scene, "fetch_fields", lambda *a, **k: pytest.fail("fields were fetched"))
    assert scene.make_scenes(None, case.CYCLE)["storms"] == []


def test_the_page_holds_the_storm(monkeypatch, tmp_path, result):
    from synoptic_charts import Config

    found, _ = result
    monkeypatch.setattr(scene, "make_scenes", lambda config, now, code: {"time": "2026-09-10T00:00:00Z", "note": "", "failed": [], "storms": [found]})
    text = Path(scene.create_tropics_page(tmp_path / "page.html", Config(cache_dir=tmp_path))).read_text(encoding="utf-8")
    assert found["code"] in text and "2.2 S m" in text and "$" + "data" not in text
    path = tmp_path / "scenes.json.gz"
    scene.save_scenes({"storms": [found]}, path)
    assert scene.load_scenes(path)["storms"][0]["code"] == found["code"]


def test_the_world_map_is_whole_across_the_date_line():
    under = base.world([165, 200, -25, -10])
    lon = np.concatenate([base.degrees(line)[:, 0] for line in under["coast"]])
    assert lon.min() > 160 and lon.max() < 205 and (lon > 180).any() and (lon < 180).any()
    names = {c[0]: c[2] for c in under["cities"]}
    assert names["Suva"] == pytest.approx(178.4, abs=0.1) and names["Apia"] == pytest.approx(188.2, abs=0.1)


# ---- The same in the browser

def node(module, script, data):
    code = f"const M = require({json.dumps(str(HERE / module))}), D = JSON.parse(require('fs').readFileSync(0));{script}"
    done = subprocess.run(["node", "-e", code], input=json.dumps(data), capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@needs_node
def test_the_what_if_is_the_same_model(result):
    p = result[0]["path"]
    start = result[0]["begin"]
    assert p["settings"] == asdict(fast.SETTINGS)
    settings = fast.Settings(1.1, 1.2, 1.4, 1.5, 0.7)  # none of them neutral
    mine = fast.simulate(fast.Path(*(np.array(p[k]) for k in ("hours", *fast.MET))), start["wind"], start["moisture"], settings=settings)
    p = {**p, "settings": asdict(settings)}
    theirs = node("intensity.js", "console.log(JSON.stringify(M.simulate(D.path, D.wind, D.moisture)))", {"path": p, "wind": start["wind"], "moisture": start["moisture"]})
    np.testing.assert_allclose(theirs["wind"], mine.wind, rtol=1e-9)
    np.testing.assert_allclose(theirs["moisture"], mine.moisture, rtol=1e-9)


@needs_node
def test_the_browser_draws_the_same_wind(result):
    found, _ = result
    v, k = found["vortex"], 4
    center = v["lat"][k], v["lon"][k]
    rng = np.random.default_rng(0)
    points = [(center[0] + a, center[1] + b) for a, b in rng.uniform(-4, 4, (60, 2))]
    lat, lon = np.array(points).T
    r, bearing = vortex.polar(lat, lon, center)
    theirs = node("vortex.js", "const w = new M.Winds(D.storm, f => f); console.log(JSON.stringify(D.names.map(n => D.points.map(p => w.at(n, D.hour).wind(...p)))))",
                  {"storm": found, "hour": v["hours"][k], "names": ["complete", "holland", "quadrants"], "points": points})
    motion = [c * KNOTS for c in v["motion"][k]]
    peak = v["peak"][k] * KNOTS
    for name, got in zip(("complete", "holland", "quadrants"), theirs):
        if name == "quadrants":
            at = ((bearing - 45) % 360) / 90
            low, share = at.astype(int) % 4, at % 1
            each = np.stack([np.interp(r, v["distances"], q) for q in v["quadrants"][k]])
            speed = each[low, np.arange(r.size)] * (1 - share) + each[(low + 1) % 4, np.arange(r.size)] * share
        else:
            speed = np.interp(r, v["distances"], v[name][k])
        u, w = vortex.on_map(speed, r, bearing, peak, v["radius"][name][k], center[0], motion)
        np.testing.assert_allclose(got, np.stack([u, w], 1), atol=0.6)


@needs_node
def test_the_vortex_is_set_into_the_model():
    r = np.linspace(0, 1000, 21)
    theirs = node("vortex.js", "console.log(JSON.stringify(D.map(r => M.inside(r, 200))))", r.tolist())
    mine, _ = vortex.set_into((np.ones(21), np.ones(21)), (np.zeros(21), np.zeros(21)), r, 200)
    np.testing.assert_allclose(theirs, mine, atol=1e-12)
    assert mine[0] == 1 and mine[-1] == 0


@needs_node
def test_the_tropical_map_projection():
    p = scene.mercator([165, 205, -30, -5])
    got = node("map.js", "const p = M.lambert(D.p); console.log(JSON.stringify(D.points.map(q => [p.forward(...q), p.inverse(...p.forward(...q))])))",
               {"p": p, "points": [[-30, 165], [-5, 205], [-17, 185]]})
    np.testing.assert_allclose(got[0][0], [0, 1], atol=1e-9)
    np.testing.assert_allclose(got[1][0], [1, 0], atol=1e-9)
    np.testing.assert_allclose(got[2][1], [-17, 185], atol=1e-9)


@pytest.mark.parametrize("words, wanted", [(["--time", "2024100800"], "name the storm too"), (["--storm", "nonsense"], "basin, number and year")])
def test_the_command_explains_what_is_wrong(words, wanted, monkeypatch, capsys, tmp_path):
    from synoptic_charts import cli

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["synoptic-charts", "tropics", *words, "--output", str(tmp_path / "x.html")])
    assert cli.main() == 1 and wanted in capsys.readouterr().err
