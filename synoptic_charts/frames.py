"""Keep one explained time on disk, ready to be shown for any region or place.

Numbers are stored as 16-bit integers with a scale for each field, so a time
takes about 3 MB and loads in a few hundredths of a second.
"""

import json
from dataclasses import fields as dataclass_fields
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .dynamics import Diagnostic, SphereGrid
from .explain import SPECS, Explanation, Ground, Panel, Surface
from .mixing import Columns, Mixed
from .severe import Storms

# What can be shown. The data reach farther, to keep edge errors off the map.
DISPLAY = {"extent": [-131.0, -61.0, 20.0, 54.0]}  # west, east, south, north
GAP = -32768


def quantize(values: np.ndarray) -> tuple:
    """(integers, scale, offset), with NaN as ``GAP``. Error is under 1/60000 of the range."""
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return np.full(values.shape, GAP, "<i2"), 1.0, 0.0
    low, high = float(values[finite].min()), float(values[finite].max())
    scale = (high - low) / 64000 or 1.0
    offset = (high + low) / 2
    whole = np.where(finite, np.rint((np.where(finite, values, offset) - offset) / scale), GAP)
    return whole.astype("<i2"), scale, offset


def restore(whole: np.ndarray, scale: float, offset: float) -> np.ndarray:
    return np.where(whole == GAP, np.nan, whole * scale + offset)


def _arrays(e: Explanation) -> Dict[str, Optional[np.ndarray]]:
    out: Dict[str, Optional[np.ndarray]] = {}
    for p in e.panels:
        key = p.spec.key
        out[f"{key}/total"], out[f"{key}/height"], out[f"{key}/temperature"] = p.result.total, p.height, p.temperature
        for name, term in p.result.terms.items():
            out[f"{key}/term/{name}"] = term
        if p.result.vector is not None:
            out[f"{key}/east"], out[f"{key}/north"] = p.result.vector
    if e.surface is not None:
        for name in ("mslp", "thickness", "precipitation"):
            out[f"surface/{name}"] = getattr(e.surface, name)
    for group, source, skip in (("columns", e.columns, ("lat", "lon")), ("mixed", e.mixed, ()), ("storms", e.storms, ()), ("ground", e.ground, ())):
        if source is not None:
            for f in dataclass_fields(source):
                if f.name not in skip:
                    out[f"{group}/{f.name}"] = getattr(source, f.name)
    return {name: values for name, values in out.items() if values is not None}


def save(explanation: Explanation, path: Path, display: dict = DISPLAY) -> None:
    west, east, south, north = display["extent"]
    grid = explanation.grid
    i = np.flatnonzero((grid.lat >= south) & (grid.lat <= north))
    j = np.flatnonzero((grid.lon >= west) & (grid.lon <= east))
    i, j = slice(i[0], i[-1] + 1), slice(j[0], j[-1] + 1)
    scales, stored = {}, {}
    for name, values in _arrays(explanation).items():
        stored[name], *scales[name] = quantize(values[..., i, j])
    about = {
        "model": explanation.model, "cycle": explanation.cycle.isoformat(), "lead": explanation.lead_time,
        "hours": explanation.surface.hours if explanation.surface else 0,
        "coarse": explanation.coarse_levels, "scales": scales,
    }
    with open(path, "wb") as file:
        np.savez_compressed(file, about=json.dumps(about), lat=grid.lat[i], lon=grid.lon[j], **stored)


def load(path: Path) -> Explanation:
    """Read a stored time. Examples are added by ``explain.mark``."""
    with np.load(path) as file:
        about = json.loads(str(file["about"]))
        a = {name: restore(file[name], *scale) for name, scale in about["scales"].items()}
        lat, lon = file["lat"], file["lon"]
    panels = []
    for spec in SPECS:
        k = spec.key
        terms = {name.split("/", 2)[2]: v for name, v in a.items() if name.startswith(f"{k}/term/")}
        vector = (a[f"{k}/east"], a[f"{k}/north"]) if f"{k}/east" in a else None
        panels.append(Panel(spec, Diagnostic(a[f"{k}/total"], terms, vector), a[f"{k}/height"], a.get(f"{k}/temperature")))
    surface = columns = mixed = None
    if "surface/mslp" in a:
        surface = Surface(a["surface/mslp"], a["surface/thickness"], a.get("surface/precipitation"), about["hours"], [])

    def group(kind, name, **extra):
        prefix = name + "/"
        return kind(**{n[len(prefix):]: v for n, v in a.items() if n.startswith(prefix)}, **extra)

    if "columns/height" in a:
        columns, mixed = group(Columns, "columns", lat=lat, lon=lon), group(Mixed, "mixed")
    storms = group(Storms, "storms") if "storms/cape" in a else None
    return Explanation(about["model"], datetime.fromisoformat(about["cycle"]), about["lead"], DISPLAY,
                       SphereGrid(lat, lon), panels, surface, columns, mixed, storms=storms,
                       ground=group(Ground, "ground") if "ground/temperature" in a else None, coarse_levels=about["coarse"])
