"""Where the radar echoes are going: their measured motion, and how the flow changes it.

An echo pattern moves with the wind that steers its cells, plus propagation: new
cells forming preferentially on one side (Corfidi et al. 1996). The last hour of
radar gives their sum, the model gives the first, and the difference is the second:

    V(x, t) = S(x, t) + D(x, t),   with D constant following the echo

S is the model's steering wind, which changes with time and place, and D is the
propagation, which the echo carries along. With V held fixed in place this would be
ordinary radar extrapolation.

The echoes are carried by a semi-Lagrangian scheme. What is stepped forward is the
map from each point back to where its echo is now, on a coarse grid, so the image
itself is looked up only once and does not blur however many steps are taken.
"""

import base64
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, label, map_coordinates, maximum_filter, minimum_filter

from .data.mrms import UNSEEN
from .dynamics import SphereGrid
from .dynamics.sphere import EARTH_RADIUS_M

logger = logging.getLogger("synoptic_charts.radar")

# Radar images are on a 0.02 degree grid. Motion is measured on FINE, and kept with the
# wind and the trajectories on GRID. All three cover the same area.
FINE, COARSE = 0.04, 0.25
FINE_LAT, FINE_LON = 20 + FINE * (np.arange(875) + 0.5), -130 + FINE * (np.arange(1750) + 0.5)
GRID = SphereGrid(20 + COARSE * (np.arange(140) + 0.5), -130 + COARSE * (np.arange(280) + 0.5))
LATS, LONS = np.meshgrid(GRID.lat, GRID.lon, indexing="ij")

STEERING_LEVELS = (850, 700, 500, 300)  # mb, averaged: the cloud layer of Corfidi et al. (1996)
WINDOW_KM = 30.0  # motion is taken as uniform over about this distance; 20 to 150 were tried on past dates
WIDE_KM = 350.0  # away from echoes, propagation is taken from this far around
TRUST = 2e-5  # weight of the first guess against the radar
STEP_S = 600.0  # of the trajectories
DEGREES = np.degrees(1 / EARTH_RADIUS_M)  # of latitude in a meter
KNOTS = 1.943844
Wind = Tuple[np.ndarray, np.ndarray]


def sample(values: np.ndarray, lat, lon, order: int = 1) -> np.ndarray:
    """A field on GRID at any points; beyond the edge, the value there."""
    i, j = (np.asarray(lat) - GRID.lat[0]) / COARSE, (np.asarray(lon) - GRID.lon[0]) / COARSE
    return map_coordinates(values, [np.atleast_1d(i), np.atleast_1d(j)], order=order, mode="nearest").reshape(i.shape)


# ---- Measuring motion

def brightness(echo: np.ndarray) -> np.ndarray:
    """The pattern to follow: 0 to 1 between 10 and 50 dBZ, on FINE."""
    scaled = np.clip((echo.astype(np.float32) - 10) / 40, 0, 1)
    return scaled.reshape(FINE_LAT.size, 2, FINE_LON.size, 2).mean(axis=(1, 3))


def _upsample(values: np.ndarray) -> np.ndarray:
    """From GRID to FINE, by straight lines."""
    def spots(fine, coarse):
        at = np.clip((fine - coarse[0]) / COARSE, 0, coarse.size - 1)
        first = np.minimum(at.astype(int), coarse.size - 2)
        return first, (at - first).astype(np.float32)

    (i, s), (j, t) = spots(FINE_LAT, GRID.lat), spots(FINE_LON, GRID.lon)
    rows = values.astype(np.float32)
    rows = rows[i] * (1 - s[:, None]) + rows[i + 1] * s[:, None]
    return rows[:, j] * (1 - t) + rows[:, j + 1] * t


def _average(values: np.ndarray) -> np.ndarray:
    """From FINE to GRID, averaging over about a cell."""
    i, j = (GRID.lat - FINE_LAT[0]) / FINE, (GRID.lon - FINE_LON[0]) / FINE
    soft = gaussian_filter(values, 0.4 * COARSE / FINE, mode="constant")
    return map_coordinates(soft, np.meshgrid(i, j, indexing="ij"), order=1).astype(float)


def measure_motion(frames: Sequence[np.ndarray], times: Sequence[datetime], steering: Wind,
                   window_km: float = WINDOW_KM, trust: float = TRUST) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Echo motion over a series of images: (east, north) in m/s on GRID, and how far radar decides it, 0 to 1.

    Least squares on the brightness equation within a Gaussian window (Lucas and
    Kanade 1981), over all pairs of images together, repeated from broad pattern to
    fine. The first guess, and the answer where there is no echo, is the steering
    wind plus the propagation measured over a wide area. Starting from the wind
    keeps fast echoes from being matched to the wrong neighbor.
    """
    su, sv = steering
    u, v = su.copy(), sv.copy()
    pictures = [brightness(f) for f in frames]
    covered = np.logical_and.reduce([(f != UNSEEN).reshape(FINE_LAT.size, 2, FINE_LON.size, 2).all(axis=(1, 3)) for f in frames])
    covered = minimum_filter(covered, 9)  # the edge of coverage is not a pattern
    seconds = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
    cos = np.cos(np.radians(FINE_LAT)).astype(np.float32)[:, None]
    row, column = (a.astype(np.float32) for a in np.meshgrid(np.arange(FINE_LAT.size), np.arange(FINE_LON.size), indexing="ij"))
    cells = np.float32(DEGREES / FINE)  # per meter

    for blur, rounds in ((6, 2), (3, 2), (2, 1)):
        soft = [gaussian_filter(p, blur, mode="constant") for p in pictures]
        for _ in range(rounds):
            east, north = _upsample(u), _upsample(v)
            sums = np.zeros((5, *row.shape), np.float32)
            for before, after, dt in zip(soft, soft[1:], seconds):
                # Each image is moved half way toward the other.
                di, dj = 0.5 * dt * cells * north, 0.5 * dt * cells * east / cos
                a = map_coordinates(before, [row - di, column - dj], order=1, mode="constant")
                b = map_coordinates(after, [row + di, column + dj], order=1, mode="constant")
                # Slopes per 10 km; the change that motion so far leaves over, per 10 km/s.
                gy, gx = np.gradient((a + b) * np.float32(0.5e4) * cells)
                gx, change = gx / cos, (b - a) * np.float32(1e4 / dt)
                for total, part in zip(sums, (gx * gx, gx * gy, gy * gy, gx * change, gy * change)):
                    total += part
            xx, xy, yy, xt, yt = (_average(s * covered) / len(seconds) for s in sums)
            # The equations are for the motion itself, so that smoothing and the first guess act on it.
            right_u, right_v = xx * u + xy * v - xt, xy * u + yy * v - yt

            def solve(km, first_u, first_v, weight):
                a, b, c, p, q = (GRID.smooth(s, km) for s in (xx, xy, yy, right_u, right_v))
                a, c, p, q = a + weight, c + weight, p + weight * first_u, q + weight * first_v
                area = a * c - b * b
                return (c * p - b * q) / area, (a * q - b * p) / area, area / (a + c)

            wide_u, wide_v, _ = solve(WIDE_KM, su, sv, trust)
            u, v, certain = solve(window_km, su + GRID.smooth(wide_u - su, WIDE_KM / 2),
                                  sv + GRID.smooth(wide_v - sv, WIDE_KM / 2), trust)
    return u, v, np.clip(1 - trust / certain, 0, 1)


# ---- Carrying the echoes

@dataclass
class Flow:
    """Steering wind at a few times, on GRID; straight lines in between."""

    times: List[datetime]
    east: np.ndarray  # (time, lat, lon), m/s
    north: np.ndarray

    def at(self, when: datetime) -> Wind:
        hours = [(t - self.times[0]).total_seconds() for t in self.times]
        x = np.interp((when - self.times[0]).total_seconds(), hours, np.arange(len(hours)))
        n = min(int(x), max(len(hours) - 2, 0))
        s = x - n
        m = min(n + 1, len(hours) - 1)
        return self.east[n] * (1 - s) + self.east[m] * s, self.north[n] * (1 - s) + self.north[m] * s


def trace_back(motion: Wind, flow: Flow, start: datetime, steps: int, step_s: float = STEP_S,
               evolve: bool = True, keep_s: float = np.inf) -> List[Wind]:
    """Where the echo at each point of GRID is now, in degrees (north, east) from that point.

    One entry for each step ahead. Second order in time: the path over a step
    follows the wind at its middle.

    Args:
        motion: Echo motion at ``start``.
        evolve: Whether the steering wind changes in time and along the path. If
            not, the motion measured now stays fixed in place.
        keep_s: Time over which propagation fades by a factor e.
    """
    now = flow.at(start)
    propagation = motion[0] - now[0], motion[1] - now[1]
    back_i, back_j = np.zeros_like(LATS), np.zeros_like(LATS)
    out = []
    for n in range(steps):
        if evolve:
            su, sv = flow.at(start + timedelta(seconds=(n + 0.5) * step_s))
        di, dj = np.zeros_like(LATS), np.zeros_like(LATS)  # the path over this step, degrees
        for _ in range(4):
            i, j = LATS - di / 2, LONS - dj / 2
            if evolve:
                # Propagation is read where the echo is now, since it is carried along.
                a, b = LATS - di, LONS - dj
                a, b = a + sample(back_i, a, b, 3), b + sample(back_j, a, b, 3)
                fade = np.exp(-(n + 0.5) * step_s / keep_s)
                u = sample(su, i, j) + fade * sample(propagation[0], a, b)
                v = sample(sv, i, j) + fade * sample(propagation[1], a, b)
            else:
                u, v = sample(motion[0], i, j), sample(motion[1], i, j)
            di, dj = step_s * DEGREES * v, step_s * DEGREES * u / np.cos(np.radians(i))
        i, j = LATS - di, LONS - dj
        back_i, back_j = sample(back_i, i, j, 3) - di, sample(back_j, i, j, 3) - dj
        out.append((back_i, back_j))
    return out


def look_up(image: np.ndarray, back: Optional[Wind], lat: np.ndarray, lon: np.ndarray, step: float, south=20.0, west=-130.0) -> np.ndarray:
    """An image at a later time, on axes ``lat`` and ``lon``: each point takes the pixel its echo is in now.

    Echo that would come from outside the image, or from where no radar sees, is unknown.
    """
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    if back is not None:
        LAT, LON = LAT + sample(back[0], LAT, LON), LON + sample(back[1], LAT, LON)
    i, j = np.floor((LAT - south) / step + 1e-6).astype(int), np.floor((LON - west) / step + 1e-6).astype(int)
    inside = (i >= 0) & (j >= 0) & (i < image.shape[0]) & (j < image.shape[1])
    return np.where(inside, image[np.clip(i, 0, image.shape[0] - 1), np.clip(j, 0, image.shape[1] - 1)], UNSEEN)


# ---- Echo areas

@dataclass
class Echo:
    """One echo area, on FINE."""

    lat: float  # of its center, weighted by brightness
    lon: float
    mask: np.ndarray
    corner: Tuple[int, int]  # row and column of the mask's first cell
    area_km2: float
    weight: float


CELL_KM2 = (FINE / DEGREES / 1e3) ** 2 * np.cos(np.radians(FINE_LAT))


def find_echoes(bright: np.ndarray, most: int = 40, apart_km: float = 150.0, smallest_km2: float = 500.0) -> List[Echo]:
    """The main echo areas, brightest first. A long band is divided around its bright centers."""
    soft = gaussian_filter(bright, 2, mode="constant")
    broad = gaussian_filter(bright, 7, mode="constant")
    area, _ = label(soft >= 0.15)
    tops = np.argwhere((broad >= maximum_filter(broad, 5) - 1e-6) & (broad > 0.02) & (area > 0))
    tops = tops[np.argsort(-broad[tuple(tops.T)], kind="stable")]
    peaks = []
    # The brightest first; others count only well away from it, even along an even band.
    while len(tops) and len(peaks) < 200:
        i, j = tops[0]
        peaks.append((i, j))
        apart = np.hypot(tops[:, 0] - i, (tops[:, 1] - j) * np.cos(np.radians(FINE_LAT[i]))) * FINE / DEGREES / 1e3
        tops = tops[(apart > apart_km / 2) & ((apart > apart_km) | (area[tuple(tops.T)] != area[i, j]))]
    if not peaks:
        return []
    cells = np.argwhere(area > 0)
    cos = np.cos(np.radians(FINE_LAT[cells[:, 0]]))
    # Each cell goes to the nearest center within the same connected area.
    best, owner = np.full(len(cells), np.inf), np.full(len(cells), -1)
    of = area[tuple(cells.T)]
    for n, (i, j) in enumerate(peaks):
        near = np.where(of == area[i, j], (cells[:, 0] - i) ** 2 + ((cells[:, 1] - j) * cos) ** 2, np.inf)
        closer = near < best
        best[closer], owner[closer] = near[closer], n
    out = []
    for n in range(len(peaks)):
        mine = cells[owner == n]
        if not len(mine) or (size := float(CELL_KM2[mine[:, 0]].sum())) < smallest_km2:
            continue
        w = bright[tuple(mine.T)] * CELL_KM2[mine[:, 0]]
        corner = mine.min(axis=0)
        mask = np.zeros(mine.max(axis=0) - corner + 1, bool)
        mask[tuple((mine - corner).T)] = True
        out.append(Echo(float((FINE_LAT[mine[:, 0]] * w).sum() / w.sum()), float((FINE_LON[mine[:, 1]] * w).sum() / w.sum()),
                        mask, (int(corner[0]), int(corner[1])), size, float(w.sum())))
    return sorted(out, key=lambda e: -e.weight)[:most]


def spread_over(image_shape: Tuple[int, int], echo: Echo) -> np.ndarray:
    """The echo's cells on the whole FINE grid, widened by about 30 km to allow for error and growth."""
    mask = np.zeros(image_shape, np.float32)
    i, j = echo.corner
    mask[i : i + echo.mask.shape[0], j : j + echo.mask.shape[1]] = echo.mask
    return gaussian_filter(mask, 5) > 0.05


def amount(bright: np.ndarray, where: np.ndarray, moved_km: Tuple[float, float] = (0.0, 0.0)) -> float:
    """Brightness times area, km2, inside a footprint moved (east, north)."""
    rows, columns = np.nonzero(where)
    if not rows.size:
        return 0.0
    lat = FINE_LAT[int(rows.mean())]
    i = rows + int(round(moved_km[1] * 1e3 * DEGREES / FINE))
    j = columns + int(round(moved_km[0] * 1e3 * DEGREES / FINE / np.cos(np.radians(lat))))
    ok = (i >= 0) & (j >= 0) & (i < bright.shape[0]) & (j < bright.shape[1])
    return float((bright[i[ok], j[ok]] * CELL_KM2[i[ok]]).sum())


# Fitted on 96 past dates by evaluation/radar.py: the logarithm of how much an echo area
# grows in 1, 2 and 3 hours. Constant, then slopes on the logarithm of its growth over the
# last 30 minutes, on that of its size, and on the model's ascent where it is going, Pa/s.
GROWTH = {1: (-0.444, 0.989, 0.134, 0.241), 2: (-0.993, 1.396, 0.242, 0.765), 3: (-1.381, 1.345, 0.268, 1.145)}


def expected_growth(size: float, half_hour_ago: float, ascent: float, hours: int) -> float:
    a, trend, large, lift = GROWTH[hours]
    recent = np.clip(np.log(max(size, 1.0) / max(half_hour_ago, 1.0)), -1.5, 1.5)
    return float(np.exp(a + trend * recent + large * np.log(max(size, 1.0) / 1000) + lift * np.clip(ascent, -1.5, 1.5)))


# ---- Chances

# Also fitted there: how far around to count echoes, km, and the weights of the carried
# echoes and of the HRRR at 1, 2 and 3 hours, by threshold in dBZ; then the weight without the HRRR.
HOURS = (0, 1, 2, 3)
SPREAD_KM = (4.0, 15.0, 25.0, 40.0)
MODEL_SPREAD_KM = 40.0
BLEND = {20: ((1.0, 0.895, 0.714, 0.581), (0.0, 0.101, 0.257, 0.374), (1.0, 0.945, 0.860, 0.817)),
         35: ((1.0, 0.833, 0.618, 0.471), (0.0, 0.090, 0.222, 0.338), (1.0, 0.867, 0.721, 0.646))}


def share_nearby(image: np.ndarray, level: float, km: float) -> np.ndarray:
    """Share of the area around each FINE point at or above a level, of what is known."""
    known = np.isfinite(image)
    cells = km * 1e3 * DEGREES / FINE
    near = gaussian_filter((np.nan_to_num(image, nan=-99) >= level).astype(np.float32), cells)
    seen = gaussian_filter(known.astype(np.float32), cells)
    return np.where(known, near / np.maximum(seen, 0.05), np.nan)


def chance(carried: np.ndarray, model_share: Optional[np.ndarray], level: int, hours: float) -> np.ndarray:
    """Chance of at least ``level`` dBZ, 0 to 1, NaN where unknown."""
    own, model, alone = (np.interp(hours, HOURS, w) for w in BLEND[level])
    near = share_nearby(carried, level, float(np.interp(hours, HOURS, SPREAD_KM)))
    if model_share is None:
        return np.clip(alone * near, 0, 1)
    return np.clip(np.where(np.isfinite(model_share), own * near + model * np.nan_to_num(model_share), alone * near), 0, 1)


def coarser(image: np.ndarray, by: int = 2) -> np.ndarray:
    """The strongest echo in each block, in whole dBZ. Unknown only where all of it is."""
    rows, columns = image.shape[0] // by * by, image.shape[1] // by * by
    return image[:rows, :columns].reshape(rows // by, by, columns // by, by).max(axis=(1, 3))


def as_dbz(image: np.ndarray) -> np.ndarray:
    return np.where(image == UNSEEN, np.nan, image).astype(np.float32)


# ---- Data

# The steering wind, and what shows where air is forced to rise.
RECORDS = {"UGRD": STEERING_LEVELS, "VGRD": STEERING_LEVELS, "VVEL": (700,), "HGT": (700,), "TMP": (850, 700)}


@dataclass
class Surroundings:
    """What the newest GFS run says about the hours around the forecast, on GRID."""

    cycle: datetime
    flow: Flow
    lift: Dict[str, np.ndarray]  # (time, lat, lon): "ascent" in Pa/s, "q_vector" and "frontogenesis" in display units


def fetch_surroundings(start: datetime, end: datetime, config, now: Optional[datetime] = None) -> Surroundings:
    """Every 3 hours from ``start`` to ``end``, from the newest run out by ``now``."""
    from .data.fields import fetch_records
    from .dynamics import frontogenesis, q_vector_forcing
    from .exceptions import DataFetchError

    ready = (now or end) - timedelta(hours=4.5)
    cycle = ready.replace(hour=ready.hour // 6 * 6, minute=0, second=0, microsecond=0)
    for attempt in range(2):
        first = max(0, int((start - cycle).total_seconds() // 10800) * 3)
        last = int(np.ceil((end - cycle).total_seconds() / 10800)) * 3
        leads = list(range(first, last + 1, 3))
        try:
            found = [fetch_records(cycle, lead, RECORDS, config) for lead in leads]
            break
        except DataFetchError:
            if attempt:
                raise
            cycle -= timedelta(hours=6)

    east, north = [], []
    lift: Dict[str, list] = {"ascent": [], "q_vector": [], "frontogenesis": []}
    for records in found:
        r = records[0]
        f = {(x.name, x.level): np.nan_to_num(x.values) for x in records}
        grid = SphereGrid(r.lat, r.lon)
        where = [(LATS - r.lat[0]) / (r.lat[1] - r.lat[0]), (LONS - r.lon[0]) / (r.lon[1] - r.lon[0])]
        try:
            fields = {
                "u": np.mean([f["u", p] for p in STEERING_LEVELS], axis=0), "v": np.mean([f["v", p] for p in STEERING_LEVELS], axis=0),
                "ascent": -grid.smooth(f["w", 700], 100),
                "q_vector": q_vector_forcing(grid, grid.smooth(f["gh", 700], 150), grid.smooth(f["t", 700], 150), 700).total * 1e18,
                "frontogenesis": frontogenesis(grid, *(grid.smooth(f[n, 850], 50) for n in ("u", "v", "t")), 850).total * 1.08e9,
            }
        except KeyError as error:
            raise DataFetchError(f"GFS {cycle:%d %b %H} UTC lacks {error}") from None
        fields = {k: map_coordinates(v, where, order=1) for k, v in fields.items()}
        east.append(fields["u"]), north.append(fields["v"])
        for name, series in lift.items():
            series.append(fields[name])
    times = [cycle + timedelta(hours=t) for t in leads]
    return Surroundings(cycle, Flow(times, np.stack(east), np.stack(north)), {k: np.stack(v) for k, v in lift.items()})


def _hrrr_cells() -> Tuple[np.ndarray, np.ndarray]:
    """Row and column of the HRRR's 3 km Lambert grid nearest to each FINE point; -1 outside."""
    n, radius, lon0 = np.sin(np.radians(38.5)), 6371229.0, np.radians(-97.5)
    scale = radius * np.cos(np.radians(38.5)) * np.tan(np.pi / 4 + np.radians(38.5) / 2) ** n / n

    def project(lat, lon):
        rho = scale / np.tan(np.pi / 4 + np.radians(lat) / 2) ** n
        turn = n * (np.radians(lon) - lon0)
        return rho * np.sin(turn), -rho * np.cos(turn)

    x0, y0 = project(21.138123, -122.719528)
    x, y = project(*np.meshgrid(FINE_LAT, FINE_LON, indexing="ij"))
    i, j = np.rint((y - y0) / 3000).astype(int), np.rint((x - x0) / 3000).astype(int)
    outside = (i < 0) | (j < 0) | (i >= 1059) | (j >= 1799)
    return np.where(outside, -1, i), np.where(outside, -1, j)


def fetch_hrrr(start: datetime, hours: Sequence[int]) -> Tuple[datetime, List[datetime], List[np.ndarray]]:
    """Composite reflectivity from the newest hourly HRRR run out by ``start``, on FINE, covering ``hours`` ahead.

    Raises:
        DataFetchError: If neither of the last two runs is there.
    """
    from herbie import Herbie

    from .data.fields import _ranges, split_messages
    from .exceptions import DataFetchError

    import eccodes as ec

    i, j = _hrrr_cells()
    newest = (start - timedelta(minutes=55)).replace(minute=0, second=0, microsecond=0)
    problem: Exception = DataFetchError("No HRRR run")
    for run in (newest, newest - timedelta(hours=1)):
        first = int((start - run).total_seconds() // 3600)
        try:
            out = []
            for lead in range(first, first + max(hours) + 2):
                source = Herbie(run, model="hrrr", product="sfc", fxx=lead, verbose=False)
                handle = ec.codes_new_from_message(next(split_messages(_ranges(source, ":REFC:entire atmosphere"))))
                try:
                    values = ec.codes_get_values(handle).reshape(1059, 1799)
                finally:
                    ec.codes_release(handle)
                out.append(np.where(i >= 0, values[i, j], np.nan).astype(np.float32))
            return run, [run + timedelta(hours=first + n) for n in range(len(out))], out
        except (DataFetchError, StopIteration, ValueError) as error:
            problem = error
    raise DataFetchError(f"No HRRR reflectivity: {problem}")


# ---- One analysis: the last hour, now, and the next three

EVERY = 10  # minutes between images
BEFORE, AHEAD = 6, 18  # images before now, and after
CHANCE_STEP = 0.08  # degrees


@dataclass
class Scene:
    """Everything worked out from one mosaic, over the lower 48."""

    time: datetime
    times: List[datetime]  # of the images, the last one now
    images: np.ndarray  # (time, lat, lon), dBZ
    motion: Wind  # now, m/s on GRID
    trust: np.ndarray  # how far radar decided the motion, 0 to 1
    back: np.ndarray  # (step, 2, lat, lon), degrees back to where each point's echo is now
    chances: Dict[int, np.ndarray]  # by level in dBZ: (step, lat, lon), percent, 255 unknown
    around: Surroundings
    hrrr: Optional[datetime]  # its run
    hindsight: Optional[np.ndarray]  # what this method, an hour ago, would have shown for now, on FINE

    def wind(self, minutes: float = 0) -> Wind:
        return self.around.flow.at(self.time + timedelta(minutes=minutes))

    def lift(self, name: str, minutes: float) -> np.ndarray:
        series = Flow(self.around.flow.times, self.around.lift[name], self.around.lift[name])
        return series.at(self.time + timedelta(minutes=minutes))[0]


def motion_now(images: Sequence[np.ndarray], times: Sequence[datetime], flow: Flow) -> Tuple[Wind, np.ndarray]:
    """Motion at the last image. It is measured over all of them, so it belongs to their middle,
    and is brought up to date with the change in the steering wind since."""
    middle = times[0] + (times[-1] - times[0]) / 2
    then, now = flow.at(middle), flow.at(times[-1])
    u, v, trust = measure_motion(images, times, then)
    return (u + now[0] - then[0], v + now[1] - then[1]), trust


def work_out(images: Sequence[np.ndarray], times: Sequence[datetime], around: Surroundings, model=None) -> Scene:
    """Forecast from a series of images ending now; an hour more of them allows the check.

    Args:
        model: What ``fetch_hrrr`` returns, or None.
    """
    now, flow, start = images[-1], around.flow, times[-1]
    motion, trust = motion_now(images[-BEFORE - 1 :], times[-BEFORE - 1 :], flow)
    back = trace_back(motion, flow, start, AHEAD, EVERY * 60)

    chances: Dict[int, list] = {level: [] for level in BLEND}
    shares = {level: [share_nearby(m, level, MODEL_SPREAD_KM) for m in model[2]] for level in BLEND} if model else {}
    pooled = coarser(now)
    for n in range(AHEAD):
        minutes = (n + 1) * EVERY
        carried = as_dbz(look_up(pooled, back[n], FINE_LAT, FINE_LON, FINE))
        for level, series in chances.items():
            share = None
            if model:
                x = (start + timedelta(minutes=minutes) - model[1][0]).total_seconds() / 3600
                k = min(int(x), len(shares[level]) - 2)
                share = shares[level][k] * (1 - x + k) + shares[level][k + 1] * (x - k)
            p = chance(carried, share, level, minutes / 60)[::2, ::2]
            series.append(np.where(np.isfinite(p), np.rint(np.nan_to_num(p) * 100), 255).astype(np.uint8))

    hindsight = None
    if len(images) > 2 * BEFORE:
        old = slice(-2 * BEFORE - 1, -BEFORE)
        ago, _ = motion_now(images[old], times[old], flow)
        steps = max(1, round((start - times[-BEFORE - 1]).total_seconds() / 600))
        hindsight = look_up(coarser(images[-BEFORE - 1]), trace_back(ago, flow, times[-BEFORE - 1], steps)[-1], FINE_LAT, FINE_LON, FINE).astype(np.int8)
    return Scene(start, list(times[-BEFORE - 1 :]), np.stack(images[-BEFORE - 1 :]), motion, trust,
                 np.array(back, np.float32), {k: np.stack(v) for k, v in chances.items()}, around, model[0] if model else None, hindsight)


def newest_mark(now: datetime) -> datetime:
    """Images are taken every 10 minutes by the clock, so that most are already here at the next one."""
    ready = now - timedelta(minutes=3)
    return ready.replace(minute=ready.minute // EVERY * EVERY, second=0, microsecond=0)


def make_scene(cache_dir, config, now: Optional[datetime] = None, archived: bool = False) -> Scene:
    """Download the newest radar and model fields and work out the forecast.

    Args:
        now: Time to forecast from, UTC; the present unless given.
        archived: Whether to use only what was out at that time, for a past date.

    Raises:
        DataFetchError: If the last hour of radar is not there.
    """
    from pathlib import Path

    from .data import mrms
    from .exceptions import DataFetchError

    clock = datetime.now(timezone.utc).replace(tzinfo=None)
    mark = newest_mark(now or clock)
    kept = Path(cache_dir) / "mosaics"
    kept.mkdir(parents=True, exist_ok=True)
    marks = [mark - timedelta(minutes=EVERY * n) for n in range(2 * BEFORE, -1, -1)]
    listed = mrms.available(marks[0] - mrms.APART, marks[-1] + mrms.APART)
    # A radar network never stops for long, but the newest mosaic may be late.
    while marks and mrms.nearest(listed, marks[-1]) is None and mark - marks[-1] < timedelta(minutes=30):
        marks = [m - timedelta(minutes=EVERY) for m in marks]
    picked = [mrms.nearest(listed, m) for m in marks]
    if any(p is None for p in picked[-BEFORE - 1 :]):
        raise DataFetchError("The radar mosaics of the last hour are not all there. The service may be down.")
    if any(p is None for p in picked):
        picked = picked[-BEFORE - 1 :]
    with ThreadPoolExecutor(3) as pool:
        images = list(pool.map(lambda p: mrms.fetch(p[1], kept), picked))
    times = [p[0] for p in picked]
    mrms.tidy(kept, times[0] - timedelta(minutes=EVERY))
    end = times[-1] + timedelta(minutes=EVERY * AHEAD)
    around = fetch_surroundings(times[0], end, config, now=times[-1] if archived else clock)
    try:
        model = fetch_hrrr(times[-1], HOURS[1:])
    except DataFetchError as error:
        logger.warning(f"Chances from radar alone: {error}")
        model = None
    return work_out(images, times, around, model)


def save_scene(scene: Scene, path) -> None:
    around = scene.around
    about = {"time": scene.time.isoformat(), "times": [t.isoformat() for t in scene.times], "cycle": around.cycle.isoformat(),
             "flow": [t.isoformat() for t in around.flow.times], "hrrr": scene.hrrr and scene.hrrr.isoformat()}
    arrays = {"images": scene.images, "motion": np.stack(scene.motion).astype(np.float32), "trust": scene.trust.astype(np.float32),
              "back": scene.back, "wind": np.stack([around.flow.east, around.flow.north]).astype(np.float32),
              **{f"chance/{k}": v for k, v in scene.chances.items()}, **{f"lift/{k}": v.astype(np.float32) for k, v in around.lift.items()}}
    if scene.hindsight is not None:
        arrays["hindsight"] = scene.hindsight
    with open(path, "wb") as file:
        np.savez_compressed(file, about=json.dumps(about), **arrays)


def load_scene(path) -> Scene:
    with np.load(path) as file:
        about = json.loads(str(file["about"]))
        a = {k: file[k] for k in file.files if k != "about"}
    when = datetime.fromisoformat
    part = lambda name: {k[len(name) + 1 :]: v for k, v in a.items() if k.startswith(name + "/")}  # noqa: E731
    flow = Flow([when(t) for t in about["flow"]], *a["wind"].astype(float))
    return Scene(when(about["time"]), [when(t) for t in about["times"]], a["images"], tuple(a["motion"].astype(float)), a["trust"], a["back"],
                 {int(k): v for k, v in part("chance").items()}, Surroundings(when(about["cycle"]), flow, part("lift")),
                 when(about["hrrr"]) if about["hrrr"] else None, a.get("hindsight"))


# ---- Following an echo area

def trace_forward(lat, lon, motion: Wind, flow: Flow, start: datetime, steps: int, step_s: float = STEP_S) -> np.ndarray:
    """Points carried with the echoes: (step, point, 2), latitude and longitude, the first being now."""
    lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
    now = flow.at(start)
    keep = [sample(m - n, lat, lon) for m, n in zip(motion, now)]  # propagation goes along

    def slope(y, x, when):
        u, v = (sample(w, y, x) + k for w, k in zip(flow.at(when), keep))
        return v * DEGREES, u * DEGREES / np.cos(np.radians(y))

    out = [np.stack([lat, lon], axis=-1)]
    for n in range(steps):
        t = start + timedelta(seconds=n * step_s)
        a, b = slope(lat, lon, t)
        a, b = slope(lat + a * step_s / 2, lon + b * step_s / 2, t + timedelta(seconds=step_s / 2))
        lat, lon = lat + a * step_s, lon + b * step_s
        out.append(np.stack([lat, lon], axis=-1))
    return np.stack(out)


COMPASS = ["north", "north-northeast", "northeast", "east-northeast", "east", "east-southeast", "southeast", "south-southeast",
           "south", "south-southwest", "southwest", "west-southwest", "west", "west-northwest", "northwest", "north-northwest"]


def toward(u: float, v: float) -> str:
    return COMPASS[int(np.rint(np.degrees(np.arctan2(u, v)) % 360 / 22.5)) % 16]


def describe_echo(scene: Scene, echo: Echo, bright: np.ndarray, earlier: np.ndarray, path: np.ndarray) -> dict:
    """What moves an echo area, how that will change, and whether such areas usually grew. Numbers only, no guesses."""
    lat, lon = echo.lat, echo.lon
    here = lambda pair, y=lat, x=lon: np.array([float(sample(p, y, x)) for p in pair]) * KNOTS  # noqa: E731
    moves, steered = here(scene.motion), here(scene.wind())
    own = moves - steered
    speed, wind, extra = (float(np.hypot(*w)) for w in (moves, steered, own))
    text = [f"Moving {toward(*moves)} at {speed:.0f} kt." if speed >= 3 else "Nearly still."]
    if extra < 5:
        text.append("That is the steering wind; there is little propagation.")
    else:
        text.append(f"The steering wind is toward the {toward(*steered)} at {wind:.0f} kt. The rest is propagation, "
                    f"{extra:.0f} kt toward the {toward(*own)}.")
    later = here(scene.wind(AHEAD * EVERY), *path[-1])
    turn = float((np.degrees(np.arctan2(*later) - np.arctan2(*steered)) + 180) % 360 - 180)
    if wind >= 8 and np.hypot(*later) >= 8 and (abs(turn) >= 12 or abs(np.hypot(*later) - wind) >= 8):
        parts = [f"turns {abs(turn):.0f}° to the {'right' if turn > 0 else 'left'}"] if abs(turn) >= 12 else []
        change = np.hypot(*later) - wind
        if abs(change) >= 8:
            parts.append(f"{'strengthens' if change > 0 else 'weakens'} to {np.hypot(*later):.0f} kt")
        text.append(f"Over the next {AHEAD * EVERY // 60} hours the steering along its path {' and '.join(parts)}.")

    wide = spread_over(bright.shape, echo)
    minutes = (scene.times[-1] - scene.times[-1 - BEFORE // 2]).total_seconds() / 60
    km = -moves / KNOTS * minutes * 60 / 1000
    size, before = amount(bright, wide), amount(earlier, wide, tuple(km))
    growth, words = size / max(before, 1.0), ""
    if before > 0 and abs(growth - 1) >= 0.1:
        words = f"It {'grew' if growth > 1 else 'shrank'} by {abs(growth - 1):.0%} in the last {minutes:.0f} minutes. " if growth < 2 \
            else f"It more than doubled in the last {minutes:.0f} minutes. "
    lift = float(sample(scene.lift("ascent", 120), *path[min(12, len(path) - 1)]))
    ratio = expected_growth(size, before, lift, 2)
    # The two outer fifths of past cases, and those between; outcomes from the dates kept for testing.
    if ratio <= FADES:
        words += "Of past echo areas like this, nine in ten were smaller 2 hours later, and two in three had lost over half their size."
    elif ratio >= HOLDS:
        words += "Of past echo areas like this, about half were larger 2 hours later, and few had lost over half their size."
    else:
        words += "Of past echo areas like this, two in three were smaller 2 hours later, usually by less than half."
    return {"text": " ".join(text), "growth": words, "speed": round(speed), "ratio": round(ratio, 2),
            "strongest": int(scene.images[-1][_fine_slice(echo)].max())}


FADES, HOLDS = 0.37, 0.83  # expected growth in 2 hours, the lowest and highest fifths of past cases


def _fine_slice(echo: Echo):
    (i, j), (rows, columns) = echo.corner, echo.mask.shape
    return slice(2 * i, 2 * (i + rows)), slice(2 * j, 2 * (j + columns))


# ---- For the page

LEVELS = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65]
# The order forecasters know, from blue through green, yellow and red to magenta, a little softened.
COLORS = ["#eceae4", "#c9dcea", "#8fbbe0", "#4f8fce", "#5cb56a", "#2f8f45", "#176230", "#f2d43c", "#e0a01f", "#ea6a2b", "#cc2a24", "#8c1414", "#b3409c"]
CHANCE_LEVELS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90]
MOST_CELLS = 260_000  # in one image sent to the browser
PLACE_KM = 5.0  # an echo this near counts as at the place


def _axis(low: float, high: float, start: float, step: float, count: int) -> slice:
    first = max(0, int(np.floor((low - start) / step)) - 1)
    return slice(first, max(first + 2, min(count, int(np.ceil((high - start) / step)) + 2)))


def _bytes(values: np.ndarray) -> dict:
    return {"data": base64.b64encode(values.astype(np.int8).tobytes()).decode(), "bytes": 1, "scale": 1, "offset": 0}


def _grid(lat: np.ndarray, lon: np.ndarray) -> dict:
    return {"south": float(lat[0]), "west": float(lon[0]), "rows": lat.size, "columns": lon.size,
            "step": [float(lat[1] - lat[0]), float(lon[1] - lon[0])]}


def _distance_km(lat1, lon1, lat2, lon2):
    a, b = np.radians(lat1), np.radians(lat2)
    h = np.sin((b - a) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(np.radians(np.asarray(lon2) - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M / 1e3 * np.arcsin(np.sqrt(h))


def near_city(lat: float, lon: float) -> str:
    """"40 km west of Scranton", by the well-known cities."""
    from .explain import format_place
    from .viewer import load_cities

    cities = load_cities()
    away = _distance_km(lat, lon, np.array([c[1] for c in cities]), np.array([c[2] for c in cities]))
    # A larger city is worth a longer distance.
    name, y, x, _ = cities[int(np.argmin(away + 6 * np.array([min(c[3], 10) for c in cities])))]
    km = float(_distance_km(lat, lon, y, x))
    if km < 15:
        return f"Over {name}"
    if km > 300:
        return f"Near {format_place(lat, lon)}"
    side = np.degrees(np.arctan2((lon - x) * np.cos(np.radians(y)), lat - y)) % 360
    return f"{round(km / 10) * 10:.0f} km {COMPASS[int(np.rint(side / 45)) % 8 * 2]} of {name}"


def overlap(forecast: np.ndarray, truth: np.ndarray, level: int = 20) -> Optional[float]:
    """Hits as a share of hits, misses and false alarms."""
    known = (forecast != UNSEEN) & (truth != UNSEEN)
    f, o = (forecast >= level) & known, (truth >= level) & known
    either = int((f | o).sum())
    return None if either < 50 else float((f & o).sum() / either)


def view(scene: Scene, region: dict, most: int = 6) -> dict:
    """What the page needs for one region or place."""
    import contourpy

    from .data.mrms import LAT, LON, STEP
    from .frames import quantize
    from .viewer import LambertMap

    edge = np.linspace(0, 1, 41)
    view_ = LambertMap(region)
    y, x = view_.inverse(np.concatenate([edge, edge, edge * 0, edge * 0 + 1]), np.concatenate([edge * 0, edge * 0 + 1, edge, edge]))
    box = float(y.min()), float(y.max()), float(x.min()), float(x.max())
    cells = (box[1] - box[0]) * (box[3] - box[2]) / STEP**2
    by = next((n for n in (1, 2, 3, 4, 5) if cells / n**2 <= MOST_CELLS), 5)
    now = scene.images[-1]
    step = STEP * by
    rows, columns = _axis(box[0], box[1], 20, step, LAT.size // by), _axis(box[2], box[3], -130, step, LON.size // by)
    lat, lon = (20 + step * (np.arange(LAT.size // by) + 0.5))[rows], (-130 + step * (np.arange(LON.size // by) + 0.5))[columns]
    small = coarser(now, by)
    frames = [{"at": t.isoformat() + "Z", "minutes": round((t - scene.time).total_seconds() / 60), **_bytes(coarser(image, by)[rows, columns])}
              for t, image in zip(scene.times, scene.images)]
    for n, back in enumerate(scene.back):
        minutes = (n + 1) * EVERY
        frames.append({"at": (scene.time + timedelta(minutes=minutes)).isoformat() + "Z", "minutes": minutes,
                       **_bytes(look_up(small, back, lat, lon, step))})

    count = scene.chances[20].shape
    ci, cj = _axis(box[0], box[1], 20, CHANCE_STEP, count[1]), _axis(box[2], box[3], -130, CHANCE_STEP, count[2])
    thin = 2 if by > 2 else 1  # they are smooth, so a wide map needs fewer points
    chance_grid = _grid(FINE_LAT[::2][ci][::thin], FINE_LON[::2][cj][::thin])
    chances = {str(k): [_bytes(np.where(q == 255, UNSEEN, q.astype(int))) for q in v[:, ci, cj][:, ::thin, ::thin]] for k, v in scene.chances.items()}

    # Arrows, only where there were echoes to measure by.
    gi, gj = _axis(box[0], box[1], 20, COARSE, GRID.lat.size), _axis(box[2], box[3], -130, COARSE, GRID.lon.size)
    coarse_grid = _grid(GRID.lat[gi], GRID.lon[gj])
    wind = scene.wind()
    arrows = {"motion": scene.motion, "steering": wind, "propagation": (scene.motion[0] - wind[0], scene.motion[1] - wind[1])}

    def pack(values):
        whole, scale, offset = quantize(np.asarray(values)[gi, gj])
        return {"data": base64.b64encode(whole.tobytes()).decode(), "scale": scale, "offset": offset}

    blind = scene.trust < 0.9
    sent = {name: {"grid": coarse_grid, **{side: pack(np.where(blind & (name != "steering"), np.nan, w) * KNOTS) for side, w in zip(("east", "north"), pair)}}
            for name, pair in arrows.items()}
    # Contours of what lifts the air, hourly.
    lift = {name: [pack(scene.lift(name, m) * (10 if name == "ascent" else 1)) for m in range(-60, 181, 60)] for name in scene.around.lift}

    # Echo areas in view, and where they go.
    bright = brightness(now)
    half = brightness(scene.images[-1 - BEFORE // 2])
    soft = gaussian_filter(bright, 2, mode="constant")
    if "circle" in region:
        inside = lambda e: _distance_km(e.lat, e.lon, *region["circle"][:2]) <= region["circle"][2]  # noqa: E731
    else:
        west, east, south, north = region["extent"]
        inside = lambda e: west < e.lon < east and south < e.lat < north  # noqa: E731
    echoes = []
    for e in [e for e in find_echoes(bright, 400) if inside(e)][:most]:
        path = trace_forward(e.lat, e.lon, scene.motion, scene.around.flow, scene.time, AHEAD, EVERY * 60)[:, 0]
        # Its brighter part: the whole of a divided rain shield would be outlined by the dividing lines.
        i, j = e.corner
        part = soft[i : i + e.mask.shape[0], j : j + e.mask.shape[1]] * e.mask
        mask = np.pad((part >= max(0.15, 0.6 * part.max())).astype(float), 3)
        edge_lat = FINE_LAT[0] + FINE * (e.corner[0] - 3 + np.arange(mask.shape[0]))
        edge_lon = FINE_LON[0] + FINE * (e.corner[1] - 3 + np.arange(mask.shape[1]))
        lines = contourpy.contour_generator(edge_lon, edge_lat, gaussian_filter(mask, 1.2)).lines(0.4)
        lines = sorted(lines, key=len, reverse=True)[:5]
        lines = [line[:: max(1, len(line) // 60)] for line in lines if len(line) > 8]
        lines = [np.concatenate([line, line[:1]]) for line in lines]
        moved = [trace_forward(line[:, 1], line[:, 0], scene.motion, scene.around.flow, scene.time, AHEAD, EVERY * 60) for line in lines]
        echoes.append({
            "name": near_city(e.lat, e.lon), "lat": e.lat, "lon": e.lon, "km2": round(e.area_km2, -2),
            "path": path.round(3).tolist(),
            # One outline for each step, as longitude and latitude in turn.
            "outlines": [[m[n][:, ::-1].round(3).ravel().tolist() for m in moved] for n in range(AHEAD + 1)],
            **describe_echo(scene, e, bright, half, path),
        })

    place = None
    if "circle" in region:
        y, x = region["circle"][:2]
        reach = PLACE_KM * 1e3 * DEGREES
        ring = [(y + reach * a, x + reach * b / np.cos(np.radians(y))) for a in np.linspace(-1, 1, 5) for b in np.linspace(-1, 1, 5) if a * a + b * b <= 1.01]
        ys, xs = map(np.array, zip(*ring))

        def strongest(image, back=None):
            a, b = (ys, xs) if back is None else (ys + sample(back[0], ys, xs), xs + sample(back[1], ys, xs))
            i, j = np.floor((a - 20) / STEP).astype(int), np.floor((b + 130) / STEP).astype(int)
            if (i < 0).any() or (j < 0).any() or (i >= LAT.size).any() or (j >= LON.size).any():
                return None
            value = int(image[i, j].max())
            return None if value == UNSEEN else value

        i, j = int(np.argmin(abs(FINE_LAT[::2] - y))), int(np.argmin(abs(FINE_LON[::2] - x)))
        place = {"dbz": [strongest(p) for p in scene.images] + [strongest(now, b) for b in scene.back],
                 **{f"chance{k}": [None if v[n, i, j] == 255 else int(v[n, i, j]) for n in range(AHEAD)] for k, v in scene.chances.items()}}

    check = None
    if scene.hindsight is not None:
        cut = _axis(box[0], box[1], 20, FINE, FINE_LAT.size), _axis(box[2], box[3], -130, FINE, FINE_LON.size)
        truth = coarser(now)[cut]
        found, still = overlap(scene.hindsight[cut], truth), overlap(coarser(scene.images[0])[cut], truth)
        if found is not None and still is not None:
            check = {"forecast": round(100 * found), "still": round(100 * still)}

    return {"time": scene.time.isoformat() + "Z", "cycle": f"{scene.around.cycle:%Y%m%d%H}", "hrrr": scene.hrrr and scene.hrrr.isoformat() + "Z",
            "grid": _grid(lat, lon), "frames": frames, "chance_grid": chance_grid, "chances": chances, "arrows": sent,
            "lift": {"grid": coarse_grid, "minutes": list(range(-60, 181, 60)), **lift}, "echoes": echoes, "place": place, "check": check,
            "spread": [round(float(np.interp(m / 60, HOURS, SPREAD_KM))) for m in range(0, 181, EVERY)],
            "levels": LEVELS, "colors": COLORS, "chance_levels": CHANCE_LEVELS}


def render_page(page: Optional[dict] = None) -> str:
    """The radar page: with one region inside it, or empty for the app to fill."""
    from pathlib import Path
    from string import Template

    from .viewer import _card

    here = Path(__file__).parent
    pack = lambda value: json.dumps(value, ensure_ascii=False).replace("</", "<\\/")  # noqa: E731
    return Template((here / "radar.html").read_text(encoding="utf-8")).substitute(
        mapjs=(here / "map.js").read_text(encoding="utf-8"), data=pack(page), card=pack(_card("radar")))


def create_radar_page(output_path, region: dict, config=None, name: Optional[str] = None, now: Optional[datetime] = None) -> str:
    """Download the newest radar, or that of a past time, and write one self-contained page.

    Args:
        region: From ``REGIONS`` or ``explain.place_region``.
        name: Of the place, if the region is around one.

    Returns:
        Path of the HTML file.
    """
    from pathlib import Path

    from . import base
    from .config import Config
    from .viewer import LambertMap, load_cities, projection

    config = config or Config()
    scene = make_scene(config.cache_dir / "radar", config, now, archived=now is not None)
    west, east, south, north = region["extent"]
    place = {"name": name, "lat": region["circle"][0], "lon": region["circle"][1]} if "circle" in region else None
    page = {"view": view(scene, region), "projection": projection(LambertMap(region)), "place": place,
            "base": {n: base.crop(n, region["extent"]) for n in base.NAMES},
            "cities": [c for c in load_cities() if west - 3 < c[2] < east + 3 and south - 3 < c[1] < north + 3]}
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_page(page), encoding="utf-8")
    return str(path)
