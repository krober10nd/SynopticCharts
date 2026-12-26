"""What reaches the ground, against direct integration and cases with a known answer."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from synoptic_charts import below as B
from synoptic_charts.data import rapid
from synoptic_charts.mixing import saturation_vapor_pressure

LEVELS = rapid.LEVELS


def sounding(surface_c, dew_c, celsius, humidity, hpa=1000.0):
    """One column from (heights, values) of temperature and humidity."""
    z = 7600 * np.log(hpa / np.array(LEVELS, float))
    t, rh = np.interp(z, *celsius) + 273.15, np.interp(z, *humidity)
    return B.make_air(LEVELS, t[:, None], rh[:, None], np.array([hpa]), np.array([surface_c + 273.15]),
                      B.humidity_of(saturation_vapor_pressure(np.array([dew_c + 273.15])), hpa))


SOUNDINGS = {
    "desert": (30, 2, ([0, 9000], [30, -51]), ([0, 3000, 4000, 9000], [17, 75, 85, 60])),
    "dry cold": (2, -9, ([0, 9000], [2, -34]), ([0, 1500, 2500, 9000], [44, 50, 95, 80])),
    "damming": (1.5, -6, ([0, 600, 1200, 2500, 9000], [1.5, -1, 4, 0, -45]), ([0, 800, 1500, 9000], [58, 60, 95, 80])),
    "moist": (8, 7.5, ([0, 9000], [8, -46]), ([0, 5000, 9000], [96, 96, 50])),
}
COLUMNS = {k: B.examine(sounding(*v)) for k, v in SOUNDINGS.items()}


@pytest.mark.parametrize("table, spectrum, snow", [(B.RAIN, B._rain, False), (B.SNOW, B._snow, True)])
def test_the_table_agrees_with_stepping_down_the_column(table, spectrum, snow):
    """dR/dz = G (1 - S) e(R), in small steps, against F(R at the ground) = F(R aloft) - D."""
    slope = np.geomspace(1e6, 2e2, 4000)
    rate, loss = spectrum(slope)
    kelvin, hpa, s, depth = 278.0 if not snow else 266.0, 900.0, 0.6, 1200.0
    g = float(B._conductance(np.array(kelvin), hpa, snow))
    for start in (1.0, 4.0, 15.0):
        r, dz = start / 3600, 1.0
        for _ in range(int(depth / dz)):
            half = max(r - 0.5 * dz * g * (1 - s) * np.interp(r, rate, loss), 0)
            r = max(r - dz * g * (1 - s) * np.interp(half, rate, loss), 0)
        assert B.left_over(start, g * (1 - s) * depth, table) == pytest.approx(r * 3600, abs=0.02 * start)


def test_marshall_palmer_rate_and_slope():
    """Their slope is 4.1 R^-0.21 per mm."""
    slope = np.array([4100.0])
    assert B._rain(slope)[0][0] * 3600 == pytest.approx(1.0, rel=0.2)


def test_weak_echoes_are_lost_and_strong_ones_kept():
    c = COLUMNS["damming"]
    least = float(B.least_echo(c)[0])
    assert 5 < least < 30
    assert B.landing(c, least - 0.5)[1][0] == 0 and B.landing(c, least + 1)[1][0] > 0
    aloft, ground = B.landing(c, np.array([least + 5, least + 15, least + 25])[:, None])
    share = (ground / aloft)[:, 0]
    assert (np.diff(share) > 0).all() and share[-1] > 0.5
    assert B.least_echo(COLUMNS["desert"])[0] > 35 and B.least_echo(COLUMNS["moist"])[0] < 0


def test_nothing_is_lost_in_saturated_air():
    c = B.examine(sounding(5, 5, ([0, 9000], [5, -49]), ([0, 9000], [100, 100])))
    assert B.landing(c, 20)[1][0] == pytest.approx(B.landing(c, 20)[0][0], rel=0.01)
    assert c.demand[0] < 0.02 and c.now[3, 0] == pytest.approx(c.cooled[3, 0], abs=0.02)


@pytest.mark.parametrize("celsius, humidity, hpa, expected", [(20, 50, 1000, 13.8), (0, 50, 1000, -3.0), (35, 15, 850, 16.3)])
def test_wet_bulb(celsius, humidity, hpa, expected):
    """Against the psychrometric equation, solved by bisection."""
    k = celsius + 273.15
    q = B.humidity_of(humidity / 100 * saturation_vapor_pressure(k), hpa)
    low, high = k - 40, k
    for _ in range(60):
        mid = (low + high) / 2
        gain = B.HEAT_CAPACITY * (mid - k) + B.LATENT_HEAT * (B.humidity_of(saturation_vapor_pressure(mid), hpa) - q)
        low, high = (mid, high) if gain < 0 else (low, mid)
    assert float(B.wet_bulb(k, q, hpa)) == pytest.approx(mid, abs=1e-3)
    assert float(B.wet_bulb(k, q, hpa)) - 273.15 == pytest.approx(expected, abs=0.4)


def test_the_demand_is_the_water_that_saturates_the_column():
    """Cooling the air by evaporation gives back exactly the heat the water takes."""
    air = sounding(*SOUNDINGS["dry cold"])
    p, t, q, wet = B.layers(air)
    mass = 100 * p / (287.05 * t) * B.STEP_M
    heat = (B.HEAT_CAPACITY * mass * (t - wet)).sum(axis=0) / B.LATENT_HEAT
    assert COLUMNS["dry cold"].demand[0] == pytest.approx(heat[0], rel=0.01)
    assert 1 < heat[0] < 5  # mm


def test_evaporation_turns_rain_to_ice():
    dam, cold, moist = (COLUMNS[k] for k in ("damming", "dry cold", "moist"))
    names = lambda c, x: B.KINDS[int(B.kinds(c, x)[0])]  # noqa: E731
    assert names(dam, 0) == "rain" and names(dam, 1) == "freezing rain"
    assert names(cold, 0) == "rain" and names(cold, 1) == "snow"
    assert names(moist, 0) == names(moist, 1) == "rain"
    chance = {k: float(B.chance_of_ice(c)[0]) for k, c in COLUMNS.items()}
    # Under a warm nose about a fifth turned on past dates, fewer than the wet bulb alone suggests.
    assert chance["dry cold"] > 0.4 > chance["damming"] > 0.15 and chance["moist"] < 0.05 and chance["desert"] < 0.01


def test_airports_move_the_chance_of_ice_and_the_type():
    dam = COLUMNS["damming"]
    colder, warmer = (float(B.chance_of_ice(dam, np.array([[d], [d]]))[0]) for d in (-1.5, 1.5))
    assert colder > float(B.chance_of_ice(dam, np.zeros((2, 1)))[0]) > warmer
    # Not where it is too cold for rain to begin with.
    assert np.isnan(B.chance_of_ice(B.examine(sounding(-3, -4, ([0, 9000], [-3, -50]), ([0, 9000], [90, 80])))))[0]
    up = B.shifted(dam, np.array([4.0]), np.array([5.0]))
    assert B.KINDS[int(B.kinds(up)[0])] == "rain" and up.cooled[3, 0] <= up.now[3, 0]
    assert dam.now[3, 0] == pytest.approx(1.5, abs=0.01)  # the original is left alone


def test_types_agree_with_the_day_view():
    """The same rule as ``daily.precipitation_kind``, where at most one warm layer lies over cold air."""
    from synoptic_charts.daily import precipitation_kind

    rng = np.random.default_rng(1)
    agree = []
    for _ in range(200):
        z = np.array([0, 400, 900, 1500, 2200, 3000, 9000.0])
        t = np.r_[rng.uniform(-6, 6, 5), rng.uniform(-8, -1), -45]
        if np.count_nonzero(np.diff(np.sign(t))) > 2:
            continue
        air = sounding(t[0], t[0], (z, t), (z, np.full(7, 100.0)))
        agree.append(B.KINDS[int(B.kinds(B.examine(air))[0])] == precipitation_kind(air.height[:, 0], air.wet[:, 0] - 273.15))
    assert len(agree) > 80 and np.mean(agree) > 0.95  # they step differently, so close calls may differ


def test_levels_below_ground_do_not_count():
    high = sounding(2, -5, ([0, 9000], [2, -50]), ([0, 9000], [60, 60]), hpa=830.0)
    assert np.isnan(high.height[1:8]).all() and np.isfinite(high.height[9:]).all()
    t = high.kelvin.copy()
    t[1:8] += 50
    again = B.Air(high.height, high.pressure, t, high.q, high.wet)
    np.testing.assert_allclose(B.examine(again).now, B.examine(high).now)


def test_the_rap_grid():
    """Corners of NOAA's grid 130."""
    i, j = rapid.cells(np.array([16.281, 55.481]), np.array([-126.138, -57.381]))
    np.testing.assert_allclose(i, [0, 336], atol=0.1)
    np.testing.assert_allclose(j, [0, 450], atol=0.1)


def test_columns_are_kept_and_spread(tmp_path, monkeypatch):
    calls = []
    shape = (rapid.ROWS, rapid.COLUMNS)

    def fetch(run, lead):
        calls.append(lead)
        flat = lambda v: np.full(shape, v, np.float32)  # noqa: E731
        return rapid.Profiles(np.stack([flat(280 - 3 * n) for n in range(14)]), np.stack([flat(60)] * 14), flat(1000), flat(282), flat(274))

    monkeypatch.setattr(rapid, "fetch", fetch)
    run = datetime(2026, 12, 24, 11)
    first, again = (rapid.fetch_column(run, 2, tmp_path) for _ in range(2))
    assert calls == [2]
    np.testing.assert_array_equal(first.now, again.now)
    there = rapid.spread_out(first, np.array([40.9, 5.0]), np.array([-73.6, -73.6]))
    assert there.demand[0] == pytest.approx(first.demand[0, 0], rel=1e-5) and np.isnan(there.demand[1])
    assert rapid.newest_run(datetime(2026, 12, 24, 12, 50)) == run and rapid.newest_run(datetime(2026, 12, 24, 12, 55)) == run + timedelta(hours=1)
