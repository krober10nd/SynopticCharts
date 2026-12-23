"""Second-order finite differences on a regular latitude-longitude grid."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

EARTH_RADIUS_M = 6.371e6
ROTATION_RATE = 7.292115e-5
GRAVITY = 9.80665


class SphereGrid:
    """Differential operators for fields shaped (latitude, longitude).

    Vector derivatives include the metric terms that come from the turning of
    the east and north directions. Without them, solid-body rotation would
    appear to deform the flow.

    Args:
        lat, lon: Uniformly spaced 1-D axes in degrees, in either direction.
            A full circle of longitude is treated as periodic. The grid must
            not include the poles.
    """

    def __init__(self, lat: np.ndarray, lon: np.ndarray):
        self.lat = np.asarray(lat, dtype=float)
        self.lon = np.asarray(lon, dtype=float)
        for axis in (self.lat, self.lon):
            step = np.diff(axis)
            if axis.size < 3 or not np.allclose(step, step[0], rtol=1e-3):
                raise ValueError("Axes must be uniform with at least 3 points")
        if np.abs(self.lat).max() > 89.9:
            raise ValueError("Grid must not include the poles")

        phi = np.radians(self.lat)[:, None]
        self.dphi = np.radians(self.lat[1] - self.lat[0])
        self.dlam = np.radians(self.lon[1] - self.lon[0])
        self.periodic = bool(np.isclose(abs(self.dlam) * self.lon.size, 2 * np.pi, rtol=1e-3))
        self.cos = np.cos(phi)
        self.tan_over_a = np.tan(phi) / EARTH_RADIUS_M
        self.coriolis = 2 * ROTATION_RATE * np.sin(phi)
        self.beta = 2 * ROTATION_RATE * self.cos / EARTH_RADIUS_M

    def ddx(self, s: np.ndarray) -> np.ndarray:
        """Eastward derivative of a scalar, per meter."""
        if self.periodic:
            slope = (np.roll(s, -1, axis=1) - np.roll(s, 1, axis=1)) / (2 * self.dlam)
        else:
            slope = np.gradient(s, self.dlam, axis=1, edge_order=2)
        return slope / (EARTH_RADIUS_M * self.cos)

    def ddy(self, s: np.ndarray) -> np.ndarray:
        """Northward derivative of a scalar, per meter."""
        return np.gradient(s, self.dphi, axis=0, edge_order=2) / EARTH_RADIUS_M

    def velocity_gradient(self, u, v):
        """(u_x, u_y, v_x, v_y) of a vector, metric terms included."""
        return (
            self.ddx(u) - v * self.tan_over_a,
            self.ddy(u),
            self.ddx(v) + u * self.tan_over_a,
            self.ddy(v),
        )

    def divergence(self, u, v) -> np.ndarray:
        ux, _, _, vy = self.velocity_gradient(u, v)
        return ux + vy

    def vorticity(self, u, v) -> np.ndarray:
        _, uy, vx, _ = self.velocity_gradient(u, v)
        return vx - uy

    def geostrophic_wind(self, height):
        """Geostrophic wind from height in meters; NaN within 15 degrees of the equator."""
        f = np.where(np.abs(self.lat[:, None]) < 15, np.nan, self.coriolis)
        return -GRAVITY / f * self.ddy(height), GRAVITY / f * self.ddx(height)

    def smooth(self, s: np.ndarray, sigma_km: float) -> np.ndarray:
        """Gaussian smoothing with the same width in km at every latitude."""
        if sigma_km <= 0:
            return np.array(s, dtype=float)
        sigma = sigma_km * 1e3 / EARTH_RADIUS_M
        out = gaussian_filter1d(np.asarray(s, dtype=float), sigma / abs(self.dphi), axis=0, mode="nearest")
        mode = "wrap" if self.periodic else "nearest"
        for i, cos in enumerate(self.cos[:, 0]):
            out[i] = gaussian_filter1d(out[i], sigma / (abs(self.dlam) * cos), mode=mode)
        return out
