"""Echoes carried by a known flow must be measured and forecast correctly."""

import json
import re
from datetime import datetime, timedelta

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from synoptic_charts import radar as R
from synoptic_charts.data import mrms
from synoptic_charts.data.mrms import CLEAR, LAT, LON, STEP, UNSEEN
from synoptic_charts.explain import place_region

NOW = datetime(2026, 12, 24, 12)
INNER = (R.LATS > 27) & (R.LATS < 48) & (R.LONS > -115) & (R.LONS < -75)


def make_flow(change=6.0):
    """A westerly jet with a trough that moves east, given every 3 hours."""
    def wind(hours):
        u = 18 + 10 * np.exp(-(((R.LATS - 42) / 7) ** 2))
        return u, 12 * np.sin(np.radians((R.LONS + 100 - change * hours / 3) * 6))

    hours = [-3, 0, 3, 6]
    east, north = zip(*(wind(h) for h in hours))
    return R.Flow([NOW + timedelta(hours=h) for h in hours], np.stack(east), np.stack(north))


@pytest.fixture(scope="module")
def series():
    """Two hours of images and the three that follow, with propagation of 6 m/s westward and 5 southward."""
    rng = np.random.default_rng(0)
    pattern = sum(w * f / f.std() for w, f in ((w, gaussian_filter(rng.standard_normal((1750, 3500)).astype(np.float32), s)) for w, s in ((0.6, 40), (0.45, 12), (0.35, 4))))
    first = np.where(pattern > 0.7, np.clip(15 + 22 * (pattern - 0.7), CLEAR, 65), CLEAR).astype(np.int8)
    flow, start = make_flow(), NOW - timedelta(hours=2)
    u, v = flow.at(start)
    back = R.trace_back((u - 6, v - 5), flow, start, 30)
    images = [first] + [R.look_up(first, b, LAT, LON, STEP).astype(np.int8) for b in back]
    return images, [start + timedelta(minutes=10 * n) for n in range(31)], flow


@pytest.fixture(scope="module")
def scene(series):
    images, times, flow = series
    shape = (len(flow.times), *R.LATS.shape)
    around = R.Surroundings(NOW - timedelta(hours=6), flow, {k: np.full(shape, 0.2) for k in ("ascent", "q_vector", "frontogenesis")})
    model = (NOW - timedelta(hours=1), [NOW + timedelta(hours=n) for n in range(5)], [R.as_dbz(R.coarser(images[12 + 6 * min(n, 3)])) for n in range(5)])
    return R.work_out(images[:13], times[:13], around, model)


def test_motion_is_recovered_where_there_are_echoes(series, scene):
    u, v = scene.wind()
    wrong = np.hypot(scene.motion[0] - (u - 6), scene.motion[1] - (v - 5))[INNER]
    assert np.sqrt(np.mean(wrong**2)) < 1.5  # m/s, where the wind alone is 7.8 off
    assert scene.trust[INNER].mean() > 0.7


def test_without_echoes_the_wind_is_kept():
    flow = make_flow()
    empty = np.full((1750, 3500), CLEAR, np.int8)
    u, v, trust = R.measure_motion([empty] * 3, [NOW + timedelta(minutes=10 * n) for n in range(3)], flow.at(NOW))
    np.testing.assert_allclose((u, v), flow.at(NOW), atol=1e-6)
    assert trust.max() < 1e-6


def test_a_changing_flow_beats_a_fixed_one_and_both_beat_standing_still(series, scene):
    images, _, flow = series
    truth = R.coarser(images[30])  # 3 hours ahead
    fixed = R.trace_back(scene.motion, flow, NOW, 18, evolve=False)[-1]
    carried, held = (R.look_up(images[12], b, LAT, LON, STEP) for b in (scene.back[-1], fixed))
    inside = np.s_[175:700, 375:1375]
    scores = [R.overlap(R.coarser(m.astype(np.int8))[inside], truth[inside]) for m in (carried, held, images[12])]
    assert scores[0] > 0.6 and scores[0] > scores[1] + 0.15 and scores[1] > scores[2]


def rotation(period_h=24.0):
    """Solid-body turning about the pole of a point at 38 N 95 W, whose exact paths are known."""
    pole = unit(38.0, -95.0)
    omega = 2 * np.pi / (period_h * 3600)
    r = unit(R.LATS, R.LONS)
    speed = np.cross(omega * pole, r) * R.EARTH_RADIUS_M
    lam, phi = np.radians(R.LONS), np.radians(R.LATS)
    east = np.stack([-np.sin(lam), np.cos(lam), 0 * lam], -1)
    north = np.stack([-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi)], -1)
    return pole, omega, ((speed * east).sum(-1), (speed * north).sum(-1))


def unit(lat, lon):
    a, b = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1)


def test_paths_are_second_order_on_the_sphere():
    pole, omega, wind = rotation()
    flow = R.Flow([NOW, NOW + timedelta(hours=9)], *(np.stack([w, w]) for w in wind))
    near = np.hypot(R.LATS - 38, (R.LONS + 95) * 0.79) < 7
    angle = -omega * 3 * 3600
    r = unit(R.LATS, R.LONS)
    exact = r * np.cos(angle) + np.cross(pole, r) * np.sin(angle) + pole * (r @ pole)[..., None] * (1 - np.cos(angle))
    errors = []
    for steps in (3, 6, 12):
        i, j = R.trace_back(wind, flow, NOW, steps, 3 * 3600 / steps)[-1]
        apart = np.linalg.norm(unit(R.LATS + i, R.LONS + j) - exact, axis=-1)[near] * R.EARTH_RADIUS_M / 1e3
        errors.append(np.sqrt(np.mean(apart**2)))
    assert errors[0] / errors[1] > 3.5 and errors[1] / errors[2] > 3.5
    assert errors[-1] < 0.5  # km after 3 hours, during which points move up to 600


def test_forward_paths_undo_backward_ones(scene):
    lat, lon = np.array([36.0, 41.0, 44.0]), np.array([-100.0, -88.0, -80.0])
    there = R.trace_forward(lat, lon, scene.motion, scene.around.flow, NOW, 18)[-1]
    i, j = (R.sample(b, there[:, 0], there[:, 1]) for b in scene.back[-1])
    assert np.abs(R._distance_km(lat, lon, there[:, 0] + i, there[:, 1] + j)).max() < 6
    assert R._distance_km(lat, lon, there[:, 0], there[:, 1]).min() > 150


def test_what_comes_from_outside_is_unknown(scene, series):
    late = R.look_up(series[0][12], scene.back[-1], LAT, LON, STEP)
    assert (late[600:1200, :50] == UNSEEN).all()  # the wind is from the west
    assert not (late[600:1200, 1500:2000] == UNSEEN).any()


def test_the_check_uses_only_what_was_known_an_hour_ago(series, scene):
    images, times, _ = series
    changed = images[:7] + [np.full_like(images[0], CLEAR)] * 5 + [images[12]]
    again = R.work_out(changed, times[:13], scene.around)
    np.testing.assert_array_equal(again.hindsight, scene.hindsight)
    truth = R.coarser(images[12])
    assert R.overlap(scene.hindsight, truth) > R.overlap(R.coarser(images[6]), truth) + 0.2


@pytest.mark.parametrize("level", R.BLEND)
def test_chances(level):
    image = np.full((875, 1750), float(CLEAR), np.float32)
    image[300:500, 600:900] = 50
    image[:, 1500:] = np.nan
    share = R.share_nearby(image, level, 40)
    for hours in (1, 2, 3):
        p = R.chance(image, share, level, hours)
        alone = R.chance(image, None, level, hours)
        middle = sum(np.interp(hours, R.HOURS, w) for w in R.BLEND[level][:2])
        assert p[400, 750] == pytest.approx(min(middle, 1), abs=0.01) and p[100, 200] == 0
        assert np.isnan(p[400, 1600]) and 0 < p[400, 903] < p[400, 890]
        assert alone[400, 750] < p[400, 750]  # less sure without the second opinion


def test_a_missing_model_is_said_and_survived(series, scene):
    images, times, _ = series
    alone = R.work_out(images[6:13], times[6:13], scene.around)
    assert alone.hrrr is None and alone.hindsight is None
    assert R.view(alone, place_region(41, -90, 250))["check"] is None


def test_echo_areas_are_found_and_bands_divided():
    bright = np.zeros((875, 1750), np.float32)
    bright[400:420, 300:700] = 0.5  # a band 1400 km long
    bright[600:612, 1000:1012] = 0.8
    bright[200:202, 200:202] = 0.9  # too small
    found = R.find_echoes(bright)
    assert len(found) >= 5
    round_one = min(found, key=lambda e: abs(e.lat - 44.24) + abs(e.lon + 89.76))
    assert round_one.lat == pytest.approx(44.24, abs=0.03) and round_one.lon == pytest.approx(-89.76, abs=0.03)
    cover = np.zeros(bright.shape, int)
    for e in found:
        i, j = e.corner
        cover[i : i + e.mask.shape[0], j : j + e.mask.shape[1]] += e.mask
    assert cover.max() == 1 and cover[410, 350:650].all() and not cover[200:202, 200:202].any()


def test_amount_follows_the_moving_footprint():
    bright = np.zeros((875, 1750), np.float32)
    bright[500:510, 800:812] = 1
    where = bright > 0
    moved = np.roll(bright, (9, 20), axis=(0, 1))
    lat = R.FINE_LAT[504]
    km = 20 * R.FINE * np.cos(np.radians(lat)) / R.DEGREES / 1e3, 9 * R.FINE / R.DEGREES / 1e3
    assert R.amount(moved, where, km) == pytest.approx(R.amount(bright, where), rel=0.02)
    assert R.amount(moved, where) == 0


def test_growth_follows_its_signs():
    usual = R.expected_growth(5000, 5000, 0.0, 2)
    assert R.expected_growth(5000, 3000, 0.0, 2) > usual > R.expected_growth(5000, 8000, 0.0, 2)
    assert R.expected_growth(5000, 5000, 0.5, 2) > usual


def test_a_scene_survives_storage(scene, tmp_path):
    R.save_scene(scene, tmp_path / "scene.npz")
    again = R.load_scene(tmp_path / "scene.npz")
    assert (again.time, again.times, again.hrrr, again.around.cycle) == (scene.time, scene.times, scene.hrrr, scene.around.cycle)
    for name in ("images", "back", "hindsight"):
        np.testing.assert_array_equal(getattr(again, name), getattr(scene, name))
    np.testing.assert_allclose(again.motion, scene.motion, atol=1e-4)
    np.testing.assert_allclose(again.lift("ascent", 90), scene.lift("ascent", 90))


def test_what_the_page_gets(scene, series):
    found = R.view(scene, place_region(41.0, -88.0, 400))
    json.dumps(found, allow_nan=False)
    minutes = [f["minutes"] for f in found["frames"]]
    assert minutes == list(range(-60, 181, 10))
    cells = found["grid"]["rows"] * found["grid"]["columns"]
    assert cells <= 1.1 * R.MOST_CELLS and len(found["chances"]["20"]) == 18
    assert len(found["place"]["dbz"]) == 25 and len(found["place"]["chance20"]) == 18
    assert found["check"]["forecast"] > found["check"]["still"]
    assert found["echoes"]
    for e in found["echoes"]:
        assert len(e["path"]) == len(e["outlines"]) == 19
        assert "nan" not in e["text"] + e["growth"]
        assert "propagation" in e["text"] and re.search(r"Moving [a-z-]+ at \d+ kt\.", e["text"])
        assert R._distance_km(e["lat"], e["lon"], 41, -88) <= 400
    # The first forecast frame agrees with the full-size one.
    import base64

    frame = np.frombuffer(base64.b64decode(found["frames"][6]["data"]), np.int8).reshape(found["grid"]["rows"], -1)
    i = round((found["grid"]["south"] - LAT[0]) / STEP)
    j = round((found["grid"]["west"] - LON[0]) / STEP)
    np.testing.assert_array_equal(frame, series[0][12][i : i + frame.shape[0], j : j + frame.shape[1]])


@pytest.mark.parametrize("u, v, words", [(0, 5, "north"), (5, 0, "east"), (-5, -5, "southwest"), (5, 2, "east-northeast")])
def test_directions(u, v, words):
    assert R.toward(u, v) == words


def test_marks_by_the_clock():
    assert R.newest_mark(datetime(2026, 12, 24, 12, 2)) == datetime(2026, 12, 24, 11, 50)
    assert R.newest_mark(datetime(2026, 12, 24, 12, 13)) == datetime(2026, 12, 24, 12, 10)


# ---- The mosaics

def test_reduction_keeps_the_strongest_and_turns_north_up():
    values = np.full((3500, 7000), -99.0, np.float32)
    values[:2, :2] = [[-999, 41.4], [-99, 12]]  # the northwest corner
    values[-2:, -2:] = -999
    echo = mrms.reduce(values)
    assert echo.shape == (1750, 3500) and echo.dtype == np.int8
    assert echo[-1, 0] == 41 and echo[0, -1] == UNSEEN and echo[800, 800] == CLEAR


def test_mosaics_are_listed_and_picked(monkeypatch):
    asked = []

    def listing(url, *args, **kwargs):
        asked.append(url)
        hour = url[-11:]
        return "".join(f"<Key>{mrms.PRODUCT}/x/MRMS_MergedReflectivityQCComposite_00.50_{hour}{m:02d}40.grib2.gz</Key>" for m in range(0, 60, 2)).encode()

    monkeypatch.setattr(mrms, "_get", listing)
    found = mrms.available(datetime(2026, 12, 24, 23, 50), datetime(2026, 12, 25, 0, 11))
    assert len(asked) == 2 and "20261225-00" in asked[0] + asked[1]
    assert found[0][0] == datetime(2026, 12, 24, 23, 50, 40) and found[-1][0] == datetime(2026, 12, 25, 0, 10, 40)
    assert mrms.nearest(found, datetime(2026, 12, 25))[0] == datetime(2026, 12, 25, 0, 0, 40)
    assert mrms.nearest(found, datetime(2026, 12, 25, 1)) is None


def test_a_mosaic_is_downloaded_once_and_a_broken_copy_replaced(monkeypatch, tmp_path):
    import gzip

    calls = []
    monkeypatch.setattr(mrms, "_get", lambda url: calls.append(url) or gzip.compress(b"x"))
    monkeypatch.setattr(mrms, "decode", lambda data: np.zeros((4, 4), np.int8))
    key = f"{mrms.PRODUCT}/20261224/MRMS_MergedReflectivityQCComposite_00.50_20261224-120039.grib2.gz"
    mrms.fetch(key, tmp_path), mrms.fetch(key, tmp_path)
    assert len(calls) == 1
    (tmp_path / "20261224-120039.npz").write_bytes(b"cut short")
    assert mrms.fetch(key, tmp_path).shape == (4, 4) and len(calls) == 2
    mrms.tidy(tmp_path, datetime(2026, 12, 24, 13))
    assert not list(tmp_path.glob("*.npz"))


def test_the_hrrr_grid():
    """Corners and a point inside, against the published grid."""
    i, j = R._hrrr_cells()

    def at(lat, lon):
        a, b = np.argmin(abs(R.FINE_LAT - lat)), np.argmin(abs(R.FINE_LON - lon))
        return i[a, b], j[a, b]

    assert at(21.14, -122.72) == pytest.approx((0, 0), abs=2)
    assert at(21.14, -72.29) == pytest.approx((0, 1798), abs=2)
    assert at(38.5, -97.5) == pytest.approx((529, 899), abs=2)
    assert at(54, -128) == (-1, -1)
