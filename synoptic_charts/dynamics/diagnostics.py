"""Synoptic diagnostics that keep their terms.

Inputs are SI: meters, m/s, K, hPa for pressure levels. Every result is
positive for the process in its name (cyclonic advection, warming, forcing for
ascent, frontogenesis) and equals the sum of its terms.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from .sphere import GRAVITY, SphereGrid

DRY_AIR_GAS_CONSTANT = 287.05
KAPPA = 0.2857


@dataclass
class Diagnostic:
    """A field, the terms that add up to it, and an optional vector."""

    total: np.ndarray
    terms: Dict[str, np.ndarray] = field(default_factory=dict)
    vector: Optional[Tuple[np.ndarray, np.ndarray]] = None


def vorticity_advection(grid: SphereGrid, u, v) -> Diagnostic:
    """Horizontal advection of absolute vorticity, s^-2."""
    zeta = grid.vorticity(u, v)
    relative = -(u * grid.ddx(zeta) + v * grid.ddy(zeta))
    planetary = -v * grid.beta
    return Diagnostic(relative + planetary, {"Relative": relative, "Planetary": planetary})


def temperature_advection(grid: SphereGrid, u, v, temperature) -> Diagnostic:
    """Horizontal temperature advection, K/s."""
    return Diagnostic(-(u * grid.ddx(temperature) + v * grid.ddy(temperature)))


def _q_vectors(grid: SphereGrid, ug, vg, tx, ty) -> Diagnostic:
    """-2 div Q for a geostrophic wind and a gradient of RT/p, split along and across that gradient."""
    ux, uy, vx, vy = grid.velocity_gradient(ug, vg)
    qx, qy = -(ux * tx + vx * ty), -(uy * tx + vy * ty)
    # The floor avoids a direction where there is no gradient.
    across = (qx * tx + qy * ty) / np.maximum(tx**2 + ty**2, 1e-24)
    total = -2 * grid.divergence(qx, qy)
    frontal = -2 * grid.divergence(across * tx, across * ty)
    return Diagnostic(total, {"Across-isotherm": frontal, "Along-isotherm": total - frontal}, (qx, qy))


def q_vector_forcing(grid: SphereGrid, height, temperature, level_hpa: float) -> Diagnostic:
    """Quasi-geostrophic forcing for ascent at one level, -2 div Q, in m kg^-1 s^-1.

    Q = -(R/p) (dVg/dx . grad T, dVg/dy . grad T), with Vg the geostrophic
    wind. The terms split Q into its parts across the isotherms (which changes
    the strength of the temperature gradient) and along them (which turns it).
    """
    scale = DRY_AIR_GAS_CONSTANT / (level_hpa * 100.0)
    return _q_vectors(grid, *grid.geostrophic_wind(height), scale * grid.ddx(temperature), scale * grid.ddy(temperature))


def _layer(grid: SphereGrid, lower, upper, lower_hpa: float, upper_hpa: float):
    """Mean geostrophic wind of a layer, and RT/p from its thickness (hydrostatic balance)."""
    below, above = grid.geostrophic_wind(lower), grid.geostrophic_wind(upper)
    depth = (lower_hpa - upper_hpa) * 100.0
    return below, above, (below[0] + above[0]) / 2, (below[1] + above[1]) / 2, GRAVITY * (np.asarray(upper) - lower) / depth, depth


def ascent_forcing(grid: SphereGrid, lower, upper, lower_hpa: float, upper_hpa: float) -> Diagnostic:
    """Quasi-geostrophic forcing for ascent in a layer, m kg^-1 s^-1: the traditional form.

        f d/dp [Vg . grad(zeta_g + f)]  +  (R/p) lap(Vg . grad T)

    Positive favors rising air: cyclonic vorticity advection that increases with
    height, or a local maximum of warm advection. Everything comes from two
    heights in meters, so the wind and temperature are in thermal wind balance
    and the sum equals -2 div Q + f beta dvg/dp for the same layer, up to the
    change of f and the curvature of the Earth.
    """
    below, above, u, v, heat, depth = _layer(grid, lower, upper, lower_hpa, upper_hpa)
    vorticity = grid.coriolis * (vorticity_advection(grid, *above).total - vorticity_advection(grid, *below).total) / depth
    warming = -(u * grid.ddx(heat) + v * grid.ddy(heat))
    thermal = -grid.divergence(grid.ddx(warming), grid.ddy(warming))
    return Diagnostic(vorticity + thermal, {"Vorticity advection": vorticity, "Temperature advection": thermal})


def layer_q_vectors(grid: SphereGrid, lower, upper, lower_hpa: float, upper_hpa: float) -> Diagnostic:
    """The same forcing as ``ascent_forcing`` in Q-vector form, without its planetary part (``planetary_forcing``)."""
    _, _, u, v, heat, _ = _layer(grid, lower, upper, lower_hpa, upper_hpa)
    return _q_vectors(grid, u, v, grid.ddx(heat), grid.ddy(heat))


def planetary_forcing(grid: SphereGrid, lower, upper, lower_hpa: float, upper_hpa: float) -> np.ndarray:
    """f beta dvg/dp: the part of the forcing for ascent that Q-vectors leave out."""
    below, above, *_, depth = _layer(grid, lower, upper, lower_hpa, upper_hpa)
    return -grid.coriolis * grid.beta * (above[1] - below[1]) / depth


def frontogenesis(grid: SphereGrid, u, v, temperature, level_hpa: float) -> Diagnostic:
    """Petterssen frontogenesis of potential temperature, K m^-1 s^-1."""
    theta = temperature * (1000.0 / level_hpa) ** KAPPA
    ux, uy, vx, vy = grid.velocity_gradient(u, v)
    tx, ty = grid.ddx(theta), grid.ddy(theta)
    magnitude = np.maximum(np.hypot(tx, ty), 1e-9)
    total = -(tx**2 * ux + ty**2 * vy + tx * ty * (vx + uy)) / magnitude
    convergence = -0.5 * np.hypot(tx, ty) * (ux + vy)
    return Diagnostic(total, {"Deformation": total - convergence, "Convergence": convergence})
