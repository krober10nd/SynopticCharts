"""Synoptic diagnostics that keep their terms.

Inputs are SI: meters, m/s, K, hPa for pressure levels. Every result is
positive for the process in its name (cyclonic advection, warming, forcing for
ascent, frontogenesis) and equals the sum of its terms.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from .sphere import SphereGrid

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


def q_vector_forcing(grid: SphereGrid, height, temperature, level_hpa: float) -> Diagnostic:
    """Quasi-geostrophic forcing for ascent, -2 div Q, in m kg^-1 s^-1.

    Q = -(R/p) (dVg/dx . grad T, dVg/dy . grad T), with Vg the geostrophic
    wind. The terms split Q into its parts across the isotherms (which changes
    the strength of the temperature gradient) and along them (which turns it).
    """
    ug, vg = grid.geostrophic_wind(height)
    ux, uy, vx, vy = grid.velocity_gradient(ug, vg)
    tx, ty = grid.ddx(temperature), grid.ddy(temperature)
    scale = -DRY_AIR_GAS_CONSTANT / (level_hpa * 100.0)
    qx = scale * (ux * tx + vx * ty)
    qy = scale * (uy * tx + vy * ty)

    # The floor (0.1 K per 100 km) avoids a direction where there is no gradient.
    across = (qx * tx + qy * ty) / np.maximum(tx**2 + ty**2, 1e-12)
    nx, ny = across * tx, across * ty

    total = -2 * grid.divergence(qx, qy)
    frontal = -2 * grid.divergence(nx, ny)
    return Diagnostic(
        total, {"Across-isotherm": frontal, "Along-isotherm": total - frontal}, (qx, qy)
    )


def frontogenesis(grid: SphereGrid, u, v, temperature, level_hpa: float) -> Diagnostic:
    """Petterssen frontogenesis of potential temperature, K m^-1 s^-1."""
    theta = temperature * (1000.0 / level_hpa) ** KAPPA
    ux, uy, vx, vy = grid.velocity_gradient(u, v)
    tx, ty = grid.ddx(theta), grid.ddy(theta)
    magnitude = np.maximum(np.hypot(tx, ty), 1e-9)
    total = -(tx**2 * ux + ty**2 * vy + tx * ty * (vx + uy)) / magnitude
    convergence = -0.5 * np.hypot(tx, ty) * (ux + vy)
    return Diagnostic(total, {"Deformation": total - convergence, "Convergence": convergence})
