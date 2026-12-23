"""Pressure centers on idealized systems with known answers."""

import numpy as np
import pytest

from synoptic_charts.calculations.features import find_closed_minima


def grid(resolution, west=-140.0, east=-20.0):
    return np.arange(75, 10, -resolution), np.arange(west, east, resolution)


def system(lats, lons, lat0, lon0, amplitude, radius_km):
    dlon = (lons[None, :] - lon0 + 180) % 360 - 180
    x = dlon * 111.2 * np.cos(np.radians(lat0))
    y = (lats[:, None] - lat0) * 111.2
    return amplitude * np.exp(-(x**2 + y**2) / (2 * radius_km**2))


@pytest.mark.parametrize("resolution", [0.25, 0.5, 1.0])
@pytest.mark.parametrize("radius_km", [200, 400, 600, 800])
@pytest.mark.parametrize("sign", [-1, 1])
def test_found_at_any_breadth_and_grid(resolution, radius_km, sign):
    lats, lons = grid(resolution)
    pressure = 1014 + system(lats, lons, 42, -75, sign * 20, radius_km)
    centers = find_closed_minima(-sign * pressure, lats, lons, 2.0)
    assert len(centers) == 1
    i, j = centers[0]
    assert abs(lats[i] - 42) <= resolution and abs(lons[j] + 75) <= resolution


def test_open_wave_is_not_a_low():
    # A trough in a strong gradient has no closed isobar.
    lats, lons = grid(0.5)
    pressure = 1000 + 0.8 * (lats[:, None] - 42) + system(lats, lons, 42, -75, -2, 400)
    assert find_closed_minima(pressure, lats, lons, 2.0) == []


def test_shallow_low_rejected():
    lats, lons = grid(0.5)
    pressure = 1014 + system(lats, lons, 42, -75, -1.5, 400)
    assert find_closed_minima(pressure, lats, lons, 2.0) == []


def test_two_lows():
    lats, lons = grid(0.5)
    pressure = (1014 + system(lats, lons, 45, -90, -20, 350)
                + system(lats, lons, 38, -65, -12, 350))
    assert len(find_closed_minima(pressure, lats, lons, 2.0)) == 2


def test_low_on_the_date_line_of_a_global_grid():
    lats, lons = grid(1.0, -180, 180)
    pressure = 1014 + system(lats, lons, 50, 180, -30, 500)
    centers = find_closed_minima(pressure, lats, lons, 2.0)
    assert len(centers) == 1
    assert abs(abs(lons[centers[0][1]]) - 180) <= 1


def test_missing_data_does_not_create_a_center():
    lats, lons = grid(1.0)
    pressure = 1014 + system(lats, lons, 42, -75, -20, 400)
    pressure[:5, :5] = np.nan
    assert len(find_closed_minima(pressure, lats, lons, 2.0)) == 1
