"""Planted changes must be recovered, and unrelated changes not called trends."""

import json
import shutil
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

import synoptic_charts
from synoptic_charts.dynamics import SphereGrid
from synoptic_charts.exceptions import InvalidParameterError
from synoptic_charts.trend import (
    Chain, Feature, Origin, Runs, _derive, _derive_spread, _precipitation_parts, _to_common, add_motion, collect,
    common_grid, distance_km, find_systems, follow, pack, precipitation_window, summarize, write_trend_page,
)
from synoptic_charts.uncertainty import KNOTS

PACKAGE = Path(synoptic_charts.__path__[0])
VALID = datetime(2026, 12, 24, 12)
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")
LAT, LON = common_grid()
Y, X = np.meshgrid(LAT, LON, indexing="ij")


def bump(lat, lon, km):
    return np.exp(-0.5 * (distance_km(lat, lon, Y, X) / km) ** 2)


def state(lat=40.0, lon=-72.0, depth=20.0, trough=-85.0):
    """A low and an upper trough on a westerly flow."""
    z500 = 552 - 0.9 * (Y - 40) - 14 * bump(42, trough, 600)
    return {"z500": z500, "mslp": 1014 - depth * bump(lat, lon, 400), "t850": 2 - 0.6 * (Y - 40),
            "pwat": 18 + 0 * Y, "wind925": 30 + 0 * Y, "t2m": 4 - 0.8 * (Y - 40),
            "wind10": 8 + 1.6 * depth * bump(lat - 2, lon, 350), "precip": 5 + 0 * Y, "surface": 1000 + 0 * Y}


def make_runs(system="GFS", count=9, shift=0.25, deepen=1.0, **more):
    """Each run has the low farther east and deeper than the one before."""
    maps = [state(lon=-74 + shift * k, depth=15 + deepen * k) for k in range(count)]
    runs = Runs(system, [VALID - timedelta(hours=48 + 6 * k) for k in range(count)][::-1],
                {k: np.stack([m[k] for m in maps]) for k in maps[0]}, **more)
    last = -74 + shift * (count - 1)
    for side in (-6, 6):  # travels east at 3 degrees in 6 hours
        s = state(lon=last + side / 2, depth=15 + deepen * (count - 1))
        runs.around[side] = {k: s[k] for k in ("z500", "mslp")}
    return runs


def test_position_is_finer_than_the_grid():
    grid = SphereGrid(LAT, LON)
    for lat, lon in ((40.13, -72.31), (41.4, -70.05)):
        low = [f for f in find_systems(grid, state()["z500"], state(lat, lon)["mslp"]) if f.kind == "low"]
        assert len(low) == 1
        assert distance_km(low[0].lat, low[0].lon, lat, lon) < 6  # the grid step is 42 to 56 km
        assert low[0].strength == pytest.approx(994, abs=0.1)


def test_separates_timing_track_and_depth():
    runs = make_runs()
    grid = SphereGrid(LAT, LON)
    chains = follow([find_systems(grid, z, p) for z, p in zip(runs.fields["z500"], runs.fields["mslp"])])
    sides = [find_systems(grid, runs.around[s]["z500"], runs.around[s]["mslp"]) for s in (-6, 6)]
    add_motion(chains, *sides)
    low = next(c for c in chains if c.kind == "low")
    s = summarize(low)
    # 2 degrees farther east at 40N is 170 km; at 3 degrees in 6 hours that is 4 hours.
    assert s["ahead"] == pytest.approx(170, abs=6) and abs(s["left"]) < 6
    assert s["hours"] == pytest.approx(4.0, abs=0.2) and s["strength"] == pytest.approx(-8, abs=0.2)


def test_left_of_track_is_positive():
    new, old = Feature("low", 41.0, -70.0, 980), Feature("low", 40.0, -70.0, 980)
    s = summarize(Chain("low", [old, new], motion=(15.0, 0.0)))  # moving east, newer run is north
    assert s["left"] == pytest.approx(111, abs=1) and s["ahead"] == 0
    s = summarize(Chain("low", [old, new], motion=(1.0, 0.0)))  # nearly stationary
    assert "ahead" not in s


def test_a_low_missing_from_one_run_is_still_followed():
    def low(lon):
        return Feature("low", 40.0, lon, 990)

    chains = follow([[low(-72), low(-40)], [low(-71.5)], [], [low(-71)], [low(-70), low(-100)]])
    assert len(chains) == 1  # the one at 100W is in a single run
    assert [None if p is None else p.lon for p in chains[0].places] == [-72, -71.5, None, -71, -70]


def test_two_lows_are_not_swapped():
    a, b = Feature("low", 40, -72, 990), Feature("low", 44, -68, 985)
    chains = follow([[b, a], [a, b], [a, b]])
    for c in chains:
        assert len({p.lat for p in c.places}) == 1


def test_precipitation_covers_the_window_once():
    assert [precipitation_window(h) for h in (6, 18, 24, 120)] == [6, 18, 24, 24]
    for system in ("GFS", "ECMWF"):
        assert [(e, s) for e, _, s in _precipitation_parts(system, 72, 24)] == [(72, 1), (48, -1)]
        assert [(e, s) for e, _, s in _precipitation_parts(system, 24, 24)] == [(24, 1)]
    assert [e for e, _, _ in _precipitation_parts("GEFS", 72, 24)] == [54, 60, 66, 72]


def test_models_are_put_on_the_same_points():
    for step in (0.25, 0.5):
        lat, lon = np.arange(20, 65 + step / 2, step), np.arange(-170, -50 + step / 2, step)
        A, B = np.meshgrid(lat, lon, indexing="ij")
        np.testing.assert_allclose(_to_common(A + B, lat, lon, 0), Y + X, atol=1e-9)
    with pytest.raises(ValueError):
        _to_common(np.zeros((40, 100)), np.arange(20, 60, 1.0) + 0.1, np.arange(-170, -70, 1.0), 0)


def test_spread_of_wind_follows_the_wind():
    one = np.ones((2, 2))
    mean = {"u": 20 * one, "v": 0 * one}
    mean.update(u10=0 * one, v10=12 * one)
    raw = {"z": one, "mslp": one, "t": one, "t2m": 2 * one, "pwat": one, "u": 3 * one, "v": 9 * one, "u10": 7 * one, "v10": 4 * one}
    spread = _derive_spread(raw, mean)
    np.testing.assert_allclose(spread["wind925"], 3 * KNOTS)
    np.testing.assert_allclose(spread["wind10"], 4 * KNOTS)
    np.testing.assert_allclose(spread["t2m"], 2)


def test_weather_at_the_ground_is_offered_first():
    offered = pack([make_runs()], VALID, 24)["quantities"]
    assert list(offered)[:3] == ["wind10", "t2m", "precip"]
    assert [k for k, q in offered.items() if q["ground"]] == ["wind10", "t2m", "precip"]
    fields = _derive({"z": 5500.0, "mslp": 1e5, "t": 270.0, "t2m": 263.15, "pwat": 9.0, "u": 3.0, "v": 4.0,
                      "u10": 6.0, "v10": 8.0, "surface": 1e5})
    assert fields["t2m"] == pytest.approx(-10) and fields["wind10"] == pytest.approx(10 * KNOTS)


@pytest.mark.parametrize("cycle, lead, count", [
    (datetime(2026, 12, 22), 27, 9), (datetime(2026, 12, 22), 0, 9), (datetime(2026, 12, 22), 126, 9),
    (datetime(2026, 12, 22), 48, 1), (datetime(2026, 12, 22, 3), 48, 9),
])
def test_refuses_times_that_runs_do_not_share(cycle, lead, count):
    with pytest.raises(InvalidParameterError):
        collect(cycle, lead, count, None)


# ------------------------------------------------------------ the engine


def packet_origin(noise=0.0, seed=0, start_lon=-125.0, speed=15.0, born=0):
    """A height difference that grows as it travels east to 72W."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    times = [VALID - timedelta(hours=h) for h in range(48, -1, -6)]
    change = []
    for k in range(9):
        lon = start_lon + speed * 6 * 3.6 * k / (111.2 * np.cos(np.radians(45)))
        size = (1 + 0.6 * k) * (k >= born)
        n = gaussian_filter(rng.normal(size=Y.shape), 12)
        change.append(-size * bump(45, lon, 350) + noise * n / n.std())
    return Origin(times, np.stack([state()["z500"]] * 9), np.stack(change)), lon


def run_node(tmp_path, data, script, *arguments):
    path = tmp_path / "t.json"
    path.write_text(json.dumps(data))
    head = f"const R = require({json.dumps(str(PACKAGE / 'trend.js'))}); const T = R.load(JSON.parse(require('fs').readFileSync(process.argv[1])));"
    done = subprocess.run(["node", "-e", head + script, str(path), *map(str, arguments)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@needs_node
def test_engine_matches_numpy(tmp_path):
    rng = np.random.default_rng(1)
    runs = make_runs()
    runs.fields["t850"] = runs.fields["t850"] + rng.normal(size=(9, 1, 1)) * bump(40, -75, 900)
    data = pack([runs], VALID, 24)
    got = run_node(tmp_path, data, """
      const f = T.systems.GFS.fields.t850, s = R.series(T, 'GFS', 't850', 40.2, -75.3);
      console.log(JSON.stringify({s, map: Array.from(R.steadinessMap(f, 0.05), v => v === v ? v : null)}));""")
    t = runs.fields["t850"]
    path = np.abs(np.diff(t, axis=0)).sum(axis=0)
    expected = np.where(path > 0.11, (t[-1] - t[0]) / np.maximum(path, 1e-9), np.nan)
    ok = np.isfinite(expected)
    np.testing.assert_allclose(np.array(got["map"], dtype=float).reshape(Y.shape)[ok], expected[ok], atol=0.02)
    from scipy.interpolate import RegularGridInterpolator

    at = [float(RegularGridInterpolator((LAT, LON), m)((40.2, -75.3))) for m in t]
    np.testing.assert_allclose(got["s"]["values"], at, atol=0.01)
    assert got["s"]["net"] == pytest.approx(at[-1] - at[0], abs=0.01)


@needs_node
def test_numbers_survive_the_drawing_format(tmp_path):
    got = run_node(tmp_path, pack([make_runs()], VALID, 24), """
      const back = m => { const q = R.quantize(m); return Array.from(q.raw, v => v === -32768 ? null : v * q.scale + q.offset); };
      console.log(JSON.stringify([back([-7.5, NaN, 0, 31]), back([5, 5]), back([NaN, NaN])]));""")
    assert got[0][1] is None and got[2] == [None, None]
    np.testing.assert_allclose([got[0][0], *got[0][2:], *got[1]], [-7.5, 0, 31, 5, 5], atol=1e-3)


@needs_node
def test_words_for_a_trend(tmp_path):
    runs = make_runs()
    steps = {"z500": np.arange(9) * 2.0, "mslp": np.array([0, 4, 0, 4, 0, 4, 0, 4, 0.0]), "pwat": np.arange(9) * 0.1}
    for k, s in steps.items():
        runs.fields[k] = 100 + s[:, None, None] + 0 * Y
    got = run_node(tmp_path, pack([runs], VALID, 24), """
      console.log(JSON.stringify(['z500', 'mslp', 'pwat'].map(f => R.series(T, 'GFS', f, 40, -75).kind)));""")
    assert got == ["steady", "swinging", "still"]


@needs_node
def test_spread_is_the_one_forecast_before_the_change(tmp_path):
    one = np.ones((9,) + Y.shape)
    spread = {k: one * np.arange(1, 10)[:, None, None] for k in ("z500", "mslp", "t850", "pwat", "wind925")}
    got = run_node(tmp_path, pack([make_runs(), make_runs("GEFS", spread=spread)], VALID, 24), """
      const runs = T.systems.GFS.runs;
      console.log(JSON.stringify([R.spreadBefore(T, 'z500', runs[8])[0], R.spreadBefore(T, 'z500', runs[0]), R.spreadBefore(T, 'precip', runs[8])]));""")
    assert got[0] == pytest.approx(8, abs=0.01) and got[1:] == [None, None]


@needs_node
def test_agreement_between_models(tmp_path):
    a, b = make_runs(), make_runs("ECMWF")
    b.fields["mslp"] = a.fields["mslp"] + np.linspace(4, 1, 9)[:, None, None]
    got = run_node(tmp_path, pack([a, b], VALID, 24), "console.log(JSON.stringify(R.agreement(T, 'mslp', 'GFS', 'ECMWF', [-82, -66, 36, 47])));")
    np.testing.assert_allclose([v for _, v in got], np.linspace(4, 1, 9), atol=0.01)


TRACE = "console.log(JSON.stringify(R.trace(T.systems.GFS.origin, +process.argv[2], +process.argv[3])));"


@needs_node
@pytest.mark.parametrize("speed", [8.0, 15.0, 25.0])
def test_change_is_followed_to_its_start(tmp_path, speed):
    origin, end = packet_origin(noise=0.15, speed=speed)
    got = run_node(tmp_path, pack([make_runs(origin=origin)], VALID, 24), TRACE, 45, end)
    assert got["reachedStart"] and len(got["path"]) == 9
    first = got["path"][0]
    assert distance_km(first["lat"], first["lon"], 45, -125) < 250
    assert first["value"] < -0.5 and got["path"][-1]["value"] == pytest.approx(-5.8, abs=0.5)


@needs_node
def test_does_not_hop_to_a_change_of_the_other_sign(tmp_path):
    origin, end = packet_origin(noise=0.1, born=4)
    k = np.arange(4)[:, None, None]
    # A deeper, opposite change sits where the search will look next.
    origin.change[:4] += 4 * bump(44, -101, 400) * (k >= 0)
    got = run_node(tmp_path, pack([make_runs(origin=origin)], VALID, 24), TRACE, 45, end)
    assert not got["reachedStart"] and {np.sign(p["value"]) for p in got["path"]} == {-1}


@needs_node
def test_change_that_began_later_is_not_followed_further(tmp_path):
    """The search must stop, not hop to unrelated noise."""
    late = 0
    for seed in range(10):
        origin, end = packet_origin(noise=0.15, seed=seed, born=4)
        got = run_node(tmp_path, pack([make_runs(origin=origin)], VALID, 24), TRACE, 45, end)
        late += got["reachedStart"]
    assert late <= 1


def test_page_is_self_contained(tmp_path):
    origin, _ = packet_origin()
    path = tmp_path / "trend.html"
    write_trend_page(pack([make_runs(origin=origin)], VALID, 24), path, lines=[])
    text = path.read_text(encoding="utf-8")
    assert not any(name in text for name in ("$engine", "$data", "$mapjs"))
    assert "https://" not in text and "http://" not in text.replace("http://www.w3.org/2000/svg", "")


@pytest.mark.parametrize("carry", [-0.3, 0.0, 0.5])
def test_scoring_recovers_how_much_of_a_change_continues(carry):
    import importlib.util

    source = Path(__file__).parent.parent / "evaluation" / "trends.py"
    spec = importlib.util.spec_from_file_location("trends", source)
    trends = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trends)
    rng, cases = np.random.default_rng(0), []
    for _ in range(60):
        runs = np.cumsum(rng.normal(size=(5, 20, 20)), axis=0)
        truth = runs[-1] + carry * (runs[-1] - runs[-2]) + rng.normal(size=(20, 20))
        cases.append(trends.statistics(runs, truth, np.ones((20, 20)), 1.0))
    for name in ("last", "steady"):
        assert trends.slope(name)(cases) == pytest.approx(carry, abs=0.05)
    assert (trends.gain("extrapolated")(cases) > 0) == (carry > 0.5) or carry == 0.5
