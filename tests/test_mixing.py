"""Mixing depth and strength on profiles with known answers."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import synoptic_charts
from synoptic_charts.dynamics.diagnostics import DRY_AIR_GAS_CONSTANT, KAPPA
from synoptic_charts.dynamics.sphere import GRAVITY
from synoptic_charts.mixing import (
    CLOUD_HUMIDITY,
    Columns,
    cloud_fraction,
    latent_allowance,
    make_columns,
    mix,
    moist_theta_v_gradient,
    pack_columns,
    relative_humidity,
    saturation_vapor_pressure,
)

PACKAGE = Path(synoptic_charts.__path__[0])


def column(z, theta, speed):
    def shaped(a):
        return np.broadcast_to(np.asarray(a, dtype=float)[:, None, None], (len(z), 2, 2)).copy()

    return Columns(np.array([40.0, 41.0]), np.array([-73.0, -72.0]), shaped(z), shaped(theta),
                   shaped(speed), shaped(np.zeros(len(z))), shaped(np.full(len(z), 70.0)),
                   shaped(np.zeros(len(z))))


Z = np.concatenate([[10.0], np.arange(50, 3001, 50)])


@pytest.mark.parametrize("lapse, speed", [(0.003, 10.0), (0.005, 20.0), (0.010, 15.0)])
def test_sheared_depth_matches_the_exact_solution(lapse, speed):
    # theta = T0 + lapse z and constant wind give h = |V| sqrt(T0 / (4 g lapse)).
    result = mix(column(Z, 285 + lapse * Z, np.full(Z.size, speed)))
    exact = speed * np.sqrt(285 / (4 * GRAVITY * lapse))
    # The surface value is at 10 m, which moves the answer by about that much.
    assert result.high_depth[0, 0] == pytest.approx(exact, abs=20)
    # Buoyancy alone stops 0.5 K up.
    assert result.low_depth[0, 0] == pytest.approx(10 + 0.5 / lapse, abs=1)


def test_well_mixed_layer_stops_at_the_inversion():
    theta = np.where(Z <= 1000, 285.0, 290.0)
    result = mix(column(Z, theta, 10 + 0.01 * Z))
    assert 1000 <= result.low_depth[0, 0] <= 1050
    assert 20 <= result.low[0, 0] <= 20.5


def jet_over_inversion():
    return column(Z, 283 + 0.006 * Z, 8 + 27 * np.exp(-(((Z - 700) / 300) ** 2)))


def test_warming_needed_reaches_the_jet():
    """Adding the warming it asks for must be enough, and a bit less must not."""
    now = mix(jet_over_inversion())
    need = now.warming[0, 0]
    assert now.jet_height[0, 0] == 700 and need == pytest.approx(0.006 * 690 - 0.5)
    assert mix(jet_over_inversion(), need + 0.01).low[0, 0] == pytest.approx(35, abs=0.1)
    assert mix(jet_over_inversion(), need - 0.5).low[0, 0] < 34.9


def test_range_is_wide_when_a_strong_jet_sits_over_an_inversion():
    now = mix(jet_over_inversion())
    # Shear alone passes the Richardson test here; buoyancy alone does not come close.
    assert now.high[0, 0] == pytest.approx(35, abs=0.1)
    assert now.low[0, 0] < 12


def test_more_warming_never_mixes_less():
    results = [mix(jet_over_inversion(), w) for w in np.arange(0, 6, 0.5)]
    for name in ("low", "low_depth", "high", "high_depth"):
        assert (np.diff([getattr(r, name)[0, 0] for r in results]) >= 0).all()
    assert all((r.low <= r.high).all() for r in results)


def test_heights_and_ground():
    """An isothermal dry atmosphere has exact heights, and levels below ground vanish."""
    levels = [1000, 925, 850, 700]
    shape = (4, 2, 2)
    ps = np.full((2, 2), 95000.0)
    c = make_columns([40, 41], [-73, -72], levels, np.zeros(shape), np.full(shape, 280.0), np.zeros(shape),
                     np.ones(shape), np.zeros(shape),
                     {"pressure": ps, "temperature": np.full((2, 2), 280.0), "q": np.zeros((2, 2)),
                      "u": np.ones((2, 2)), "v": np.zeros((2, 2))})
    assert np.isnan(c.height[1]).all()
    scale = DRY_AIR_GAS_CONSTANT * 280 / GRAVITY
    np.testing.assert_allclose(c.height[2:, 0, 0], scale * np.log(950 / np.array([925, 850, 700])))
    np.testing.assert_allclose(c.theta_v[2:, 0, 0], 280 * (1000 / np.array([925, 850, 700])) ** KAPPA)


def test_relative_humidity():
    # At 20 C saturation is 23.4 hPa, a specific humidity near 14.7 g/kg at 1000 hPa.
    assert relative_humidity(0.0147, 293.15, 1000.0) == pytest.approx(100, abs=1.5)


def test_moist_adiabat_matches_published_lapse_rates():
    # Saturated adiabatic lapse rates at 1000 hPa, K/km (Smithsonian tables).
    for celsius, published in ((-20, 8.7), (0, 6.5), (20, 4.3)):
        t = celsius + 273.15
        theta_rise = moist_theta_v_gradient(t, 1000.0) * 1000
        # Undo the vapor terms (under a tenth) to recover the lapse rate.
        r = 0.622 * saturation_vapor_pressure(t) / (1000 - saturation_vapor_pressure(t))
        lapse = 9.77 - theta_rise / (1 + 0.608 * r - 0.608 * t * 1004.7 / 2.5e6)
        assert lapse == pytest.approx(published, abs=0.2)


def test_saturated_column_on_a_moist_adiabat_is_neutral():
    """Integrate a saturated ascent independently, by conserving Bolton's theta-e."""
    from scipy.optimize import brentq

    def theta_e(t, p):
        e = saturation_vapor_pressure(t)
        r = 0.622 * e / (p - e)
        dry = t * (1000 / (p - e)) ** 0.2854
        return dry * np.exp((3036 / t - 1.78) * r * (1 + 0.448 * r))

    p = np.arange(1000, 799, -10.0)
    t0 = 285.0
    t = np.array([brentq(lambda x, q=q: theta_e(x, q) - theta_e(t0, 1000.0), 240, 300) for q in p])
    e = saturation_vapor_pressure(t)
    q = 0.622 * e / (p - 0.378 * e)
    tv = t * (1 + 0.608 * q)
    z = np.concatenate([[0], np.cumsum(DRY_AIR_GAS_CONSTANT / GRAVITY * 0.5 * (tv[1:] + tv[:-1]) * np.log(p[:-1] / p[1:]))])
    theta_v = tv * (1000 / p) ** KAPPA
    left = theta_v - latent_allowance(z[:, None], t[:, None], p[:, None], np.full((p.size, 1), 100.0))[:, 0]
    assert theta_v[-1] - theta_v[0] > 7  # looks very stable if condensation is ignored
    assert np.ptp(left) < 0.35


def test_dry_air_gets_no_allowance_and_cloud_never_adds_stability():
    assert cloud_fraction(CLOUD_HUMIDITY) == 0 and cloud_fraction(50) == 0 and cloud_fraction(100) == 1
    z = np.array([10.0, 200, 600, 1000])[:, None]
    t, p = np.array([285.0, 284, 282, 280])[:, None], np.array([1000.0, 977, 931, 887])[:, None]
    assert (latent_allowance(z, t, p, np.full((4, 1), 80.0)) == 0).all()
    assert (np.diff(latent_allowance(z, t, p, np.full((4, 1), 97.0))[:, 0]) > 0).all()


def test_condensation_makes_mixing_easier():
    dry = jet_over_inversion()
    cloudy = jet_over_inversion()
    cloudy.allowance = cloudy.height * 0.004
    a, b = mix(dry), mix(cloudy)
    assert (b.low >= a.low).all() and (b.high >= a.high).all() and (b.warming < a.warming).all()
    np.testing.assert_allclose(b.dry_warming, a.warming)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")
def test_page_and_map_agree(tmp_path):
    rng = np.random.default_rng(1)
    z = np.array([10.0, 180, 400, 620, 850, 1330, 1830, 2350, 2900, 3500])
    lat, lon = np.arange(36, 48, 1.0), np.arange(-82, -66, 1.0)
    shape = (z.size, lat.size, lon.size)
    height = z[:, None, None] + rng.uniform(-5, 5, shape)
    height[0] = 10
    theta = 280 + np.cumsum(rng.uniform(-0.3, 2.0, shape), axis=0)
    u = 5 + np.cumsum(rng.uniform(-3, 5, shape), axis=0)
    height[1, :4] = np.nan  # below ground
    c = Columns(lat, lon, height, theta, u, np.zeros(shape), np.full(shape, 80.0),
                np.cumsum(rng.uniform(0, 0.8, shape), axis=0) - 0.0)
    c.allowance[0] = 0
    packed = pack_columns(c, {"extent": [-82, -66, 36, 48]}, False)
    path = tmp_path / "p.json"
    path.write_text(json.dumps(packed))
    script = f"""
    const P = require({json.dumps(str(PACKAGE / 'profile.js'))});
    const D = P.load(JSON.parse(require('fs').readFileSync({json.dumps(str(path))})));
    const out = [];
    for (const w of [0, 2]) for (const a of D.lat) for (const o of D.lon) {{
      const m = P.mix(P.column(D, a, o).levels, w); out.push([m.lowDepth, m.low, m.highDepth, m.high, m.jet, m.jetHeight, m.warming, m.dryWarming]);
    }}
    console.log(JSON.stringify(out));"""
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    page = np.array(json.loads(done.stdout)).reshape(2, lat.size, lon.size, 8)
    for i, w in enumerate((0, 2)):
        m = mix(c, w)
        for j, (name, tolerance) in enumerate((("low_depth", 15), ("low", 0.2), ("high_depth", 15), ("high", 0.2), ("jet", 0.02), ("jet_height", 1), ("warming", 0.03), ("dry_warming", 0.03))):
            difference = np.abs(page[i, ..., j] - getattr(m, name))
            assert np.percentile(difference, 99) < tolerance, name
