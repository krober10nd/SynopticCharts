"""Operators and diagnostics against exact solutions on the sphere."""

import numpy as np
import pytest

from synoptic_charts.dynamics import (
    SphereGrid,
    frontogenesis,
    q_vector_forcing,
    temperature_advection,
    vorticity_advection,
)
from synoptic_charts.dynamics.diagnostics import DRY_AIR_GAS_CONSTANT
from synoptic_charts.dynamics.sphere import EARTH_RADIUS_M as A
from synoptic_charts.dynamics.sphere import GRAVITY, ROTATION_RATE


def make(resolution, lat=(70, 20), lon=(-180, 180)):
    # Cell centers, so refined grids cover the same area.
    lats = np.arange(lat[0] - resolution / 2, lat[1], -resolution)
    lons = np.arange(lon[0] + resolution / 2, lon[1], resolution)
    grid = SphereGrid(lats, lons)
    lam, phi = np.meshgrid(np.radians(lons), np.radians(lats))
    return grid, lam, phi


def orders(error):
    e = [error(r) for r in (2.0, 1.0, 0.5)]
    return [np.log2(a / b) for a, b in zip(e, e[1:])]


def rms(x):
    return np.sqrt(np.mean(x[3:-3, 3:-3] ** 2))


def harmonic(lam, phi, k=1e8):
    """Streamfunction k cos^2(phi) sin(phi) cos(2 lam): Laplacian = -12 psi / a^2."""
    psi = k * np.cos(phi) ** 2 * np.sin(phi) * np.cos(2 * lam)
    u = -k * (np.cos(phi) ** 3 - 2 * np.cos(phi) * np.sin(phi) ** 2) * np.cos(2 * lam) / A
    v = -2 * k * np.cos(phi) * np.sin(phi) * np.sin(2 * lam) / A
    return psi, u, v


def test_vorticity_and_divergence_converge_at_second_order():
    def vorticity_error(r):
        g, lam, phi = make(r)
        psi, u, v = harmonic(lam, phi)
        return rms(g.vorticity(u, v) + 12 * psi / A**2)

    def divergence_error(r):
        g, lam, phi = make(r)
        _, u, v = harmonic(lam, phi)
        return rms(g.divergence(u, v))

    assert min(orders(vorticity_error)) > 1.9
    assert min(orders(divergence_error)) > 1.9


def test_vorticity_advection_converges_to_exact():
    def error(r):
        g, lam, phi = make(r)
        k = 1e8
        psi, u, v = harmonic(lam, phi, k)
        zx = 24 * k * np.cos(phi) * np.sin(phi) * np.sin(2 * lam) / A**3
        zy = -12 / A**3 * k * (np.cos(phi) ** 3 - 2 * np.cos(phi) * np.sin(phi) ** 2) * np.cos(2 * lam)
        exact = -(u * zx + v * zy) - v * 2 * ROTATION_RATE * np.cos(phi) / A
        return rms(vorticity_advection(g, u, v).total - exact)

    assert min(orders(error)) > 1.9


def test_solid_body_rotation_does_not_deform():
    g, lam, phi = make(1.0)
    ux, uy, vx, vy = g.velocity_gradient(30 * np.cos(phi), 0 * phi)
    scale = 30 / A
    for strain in (ux - vy, vx + uy, ux + vy):
        assert np.abs(strain).max() < 1e-3 * scale


def test_regional_and_periodic_grids_agree():
    globe, lam, phi = make(1.0)
    _, u, v = harmonic(lam, phi)
    region = SphereGrid(globe.lat, globe.lon[100:200])
    np.testing.assert_allclose(
        region.vorticity(u[:, 100:200], v[:, 100:200])[:, 2:-2], globe.vorticity(u, v)[:, 102:198]
    )


def test_latitude_direction_does_not_matter():
    g, lam, phi = make(1.0)
    _, u, v = harmonic(lam, phi)
    t = 280 - 30 * np.sin(phi)
    flipped = SphereGrid(g.lat[::-1], g.lon)
    a = frontogenesis(g, u, v, t, 850).total
    b = frontogenesis(flipped, u[::-1], v[::-1], t[::-1], 850).total
    np.testing.assert_allclose(a, b[::-1], atol=1e-22)


def baroclinic_wave(resolution, half_width=25.0):
    """Westward-tilting wave in a westerly jet; exact expressions for z and T."""
    g, lam, phi = make(resolution, (65, 25), (-half_width * 2, half_width * 2))
    y = (phi - np.radians(45)) / np.radians(15)
    envelope = np.exp(-(y**2))
    k = 9  # 40 degrees per wavelength; trough at 0
    z = 3000 - 250 * np.tanh(y) - 60 * envelope * np.cos(k * lam)
    t = 270 - 12 * np.tanh(y) - 4 * envelope * np.cos(k * lam + np.pi / 2)
    return g, lam, phi, z, t


def test_q_vector_forcing_converges():
    coarse, medium, fine = (q_vector_forcing(*(lambda b: (b[0], b[3], b[4]))(baroclinic_wave(r)), 700).total
                            for r in (1.0, 1 / 3, 1 / 9))
    # Refining by 3 keeps every coarse cell center on the finer grid.
    medium_c, fine_c = medium[1::3, 1::3], fine[4::9, 4::9]
    cut = (slice(4, -4), slice(4, -4))
    ratio = np.sqrt(np.mean((coarse - medium_c)[cut] ** 2) / np.mean((medium_c - fine_c)[cut] ** 2))
    assert np.log(ratio) / np.log(3) > 1.9


def test_ascent_is_forced_ahead_of_the_trough():
    g, lam, phi, z, t = baroclinic_wave(1.0)
    forcing = q_vector_forcing(g, z, t, 700).total
    row = np.argmin(np.abs(g.lat - 45))
    ahead, behind = np.argmin(np.abs(g.lon - 10)), np.argmin(np.abs(g.lon + 10))
    assert forcing[row, ahead] > 0 > forcing[row, behind]
    ug, vg = g.geostrophic_wind(z)
    assert temperature_advection(g, ug, vg, t).total[row, ahead] > 0


def test_q_vector_and_frontogenesis_agree():
    """Q . grad T = (R/p) |grad T| F for the geostrophic wind, term by term."""
    g, lam, phi, z, t = baroclinic_wave(1.0)
    ug, vg = g.geostrophic_wind(z)
    qx, qy = q_vector_forcing(g, z, t, 1000).vector
    tx, ty = g.ddx(t), g.ddy(t)
    f = frontogenesis(g, ug, vg, t, 1000).total
    expected = DRY_AIR_GAS_CONSTANT / 1e5 * np.hypot(tx, ty) * f
    np.testing.assert_allclose(qx * tx + qy * ty, expected, rtol=1e-8, atol=1e-22)


def test_geostrophic_wind_magnitude():
    # 60 m per 5 degrees of latitude at 45N is close to 10.3 m/s.
    lat, lon = np.arange(50, 39, -1.0), np.arange(0, 10, 1.0)
    z = np.repeat(-12.0 * lat[:, None], lon.size, axis=1)
    u, v = SphereGrid(lat, lon).geostrophic_wind(z)
    f = 2 * ROTATION_RATE * np.sin(np.radians(45))
    assert u[5, 5] == pytest.approx(GRAVITY / f * 12 / (A * np.radians(1)))
    assert abs(v[5, 5]) < 1e-9


def test_terms_add_up():
    g, lam, phi, z, t = baroclinic_wave(1.0)
    u, v = g.geostrophic_wind(z)
    for d in (vorticity_advection(g, u, v), q_vector_forcing(g, z, t, 700), frontogenesis(g, u, v, t, 850)):
        np.testing.assert_allclose(sum(d.terms.values()), d.total, rtol=1e-9, atol=1e-25)


def test_smoothing_width_is_the_same_in_km_at_all_latitudes():
    g, lam, phi = make(0.5, (75, 15), (-60, 60))
    widths = []
    for lat0 in (25, 60):
        i, j = np.argmin(np.abs(g.lat - lat0)), g.lon.size // 2
        spike = np.zeros(phi.shape)
        spike[i, j] = 1
        row = g.smooth(spike, 200)[i]
        x = (g.lon - g.lon[j]) * 111.2 * np.cos(np.radians(g.lat[i]))
        widths.append(np.sqrt((row * x**2).sum() / row.sum()))
    np.testing.assert_allclose(widths, 200, rtol=0.02)
