"""Echoes carried by a known flow must be measured and forecast correctly."""

import json
import re
from datetime import datetime, timedelta

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from synoptic_charts import below
from synoptic_charts import radar as R
from synoptic_charts.data import mrms, rapid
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
    # A model that is right for 3 hours, and then has the echoes stay.
    hourly = np.stack([R.coarser(images[12 + 6 * min(n, 3)]).astype(np.int8) for n in range(14)])
    model = R.Model(NOW - timedelta(hours=1), [NOW + timedelta(hours=n) for n in range(14)], hourly)
    return R.work_out(images[:13], times[:13], around, model)


def uniform_air(surface_c, dew_c, dry=60.0, hours=(-1, 0, 1, 2, 3, 6, 12, 13)):
    """The same column everywhere and always: a dry layer with warmer, moister air above."""
    z = 7600 * np.log(1000 / np.array(rapid.LEVELS, float))
    kelvin = np.interp(z, [0, 600, 1200, 2500, 9000], [surface_c, -1, 4, 0, -45]) + 273.15
    q = below.humidity_of(below.saturation_vapor_pressure(np.array([dew_c + 273.15])), 1000.0)
    column = below.examine(below.make_air(rapid.LEVELS, kelvin[:, None], np.interp(z, [0, 800, 1500, 9000], [dry, dry, 95, 80])[:, None],
                                          np.array([1000.0]), np.array([surface_c + 273.15]), q))
    shape = (R.CHANCE_LAT.size, R.CHANCE_LON.size)
    whole = below.Column(*(np.broadcast_to(getattr(column, f)[..., None], (*getattr(column, f).shape[:-1], *shape)) for f in below.FIELDS))
    return R.Below(NOW - timedelta(hours=1), [NOW + timedelta(hours=h) for h in hours], [whole] * len(hours))


@pytest.fixture(scope="module")
def grounded(series, scene):
    images, times, _ = series
    # The lowest beam misses what lies west of 95 W.
    low = images[12].copy()
    low[:, :1750] = np.where(low[:, :1750] == UNSEEN, UNSEEN, CLEAR)
    return R.work_out(images[6:13], times[6:13], scene.around, scene.model, uniform_air(1.5, -6), [None] * 6 + [low])


def test_what_lands_grows_with_the_echo_and_falls_where_the_lowest_beam_sees_none(grounded):
    g, now = grounded.ground, 6
    assert g.lands.shape == g.kind.shape == g.ice.shape == (7 + len(grounded.minutes), *R.CHANCE_LAT.shape, *R.CHANCE_LON.shape)
    echo = R.echo_around(R.coarser(grounded.images[-1]))
    box = np.s_[80:350, 460:680]
    strong, weak = (g.lands[now][box][m[box]] for m in ((echo > 30), (echo > 10) & (echo < 15)))
    assert strong.mean() > weak.mean() + 30
    lost, kept = (g.lands[now][80:350, c][echo[80:350, c] > 20] for c in (np.s_[190:420], np.s_[460:680]))
    assert lost.mean() < kept.mean() - 20
    assert set(np.unique(g.kind[now])) <= {below.FREEZING_KIND, 255}


def test_ice_is_warned_of_only_near_echoes_and_only_if_the_air_can_cool_to_freezing(series, scene, grounded):
    echo = R.echo_around(R.coarser(grounded.images[-1]))
    assert (grounded.ground.ice[6][np.nan_to_num(echo) >= 10] >= 15).all() and not grounded.ground.ice[6].all()
    images, times, _ = series
    mild = R.work_out(images[6:13], times[6:13], scene.around, scene.model, uniform_air(6, 4, 95))
    assert mild.ground.ice.max() < 10 and set(np.unique(mild.ground.kind)) <= {below.RAIN_KIND, 255}


def test_the_chance_to_land():
    p = lambda *a: float(R.chance_to_land(*(np.array(v, float) for v in a[:3]), a[3]))  # noqa: E731
    for hours in (0, 0.5, 2, 6, 12):
        assert p(25, 20, 0, hours) > p(25, -10, 0, hours) and p(25, 5, np.nan, hours) > p(15, -5, np.nan, hours)
    assert np.isnan(p(np.nan, np.nan, 0, 0))
    assert p(20, 80, 0, 0) == p(20, 30, 0, 0)
    assert len(R.LAND_HOURS) == len(R.WITH_LOWEST) == len(R.WITHOUT_LOWEST)


def test_the_ground_survives_storage_and_reaches_the_page(grounded, tmp_path):
    R.save_scene(grounded, tmp_path / "scene.npz")
    again = R.load_scene(tmp_path / "scene.npz")
    for name in ("lands", "kind", "ice", "air", "minutes", "run"):
        np.testing.assert_array_equal(getattr(again.ground, name), getattr(grounded.ground, name))
    found = R.view(again, place_region(41.0, -88.0, 400))
    json.dumps(found, allow_nan=False)
    g = found["ground"]
    assert len(g["lands"]) == len(g["kind"]) == len(g["ice"]) == len(found["frames"]) and len(g["weakest"]["fields"]) == len(g["weakest"]["minutes"])
    place = found["place"]["ground"]
    assert len(place["lands"]) == len(found["frames"]) and 15 <= place["air"][0]["ice"] < 40 and "°F" in place["air"][0]["air"]
    assert any("freezing rain" in e["ground"] or "evaporates" in e["ground"] for e in found["echoes"])


def test_airports_are_named_on_the_page_and_change_the_ice(series, scene, tmp_path):
    images, times, _ = series
    air = uniform_air(1.5, -6)
    off = np.full((2, R.CHANCE_LAT.size, R.CHANCE_LON.size), 3.0, np.float32)
    told = R.work_out(images[6:13], times[6:13], scene.around, scene.model, R.Below(air.run, air.times, air.columns, off, (2214, NOW)))
    alone = R.work_out(images[6:13], times[6:13], scene.around, scene.model, air)
    assert told.ground.ice[6].max() < alone.ground.ice[6].max()
    np.testing.assert_array_equal(told.ground.lands, alone.ground.lands)  # what lands was fitted without them
    R.save_scene(told, tmp_path / "scene.npz")
    found = R.view(R.load_scene(tmp_path / "scene.npz"), place_region(41.0, -88.0, 400))
    assert found["ground"]["airports"][0] == 2214 and R.view(alone, place_region(41.0, -88.0, 400))["ground"]["airports"] is None
    assert found["place"]["ground"]["air"][1]["air"] == "40°F (4°C)"


def test_without_profiles_nothing_is_said_of_the_ground(scene):
    found = R.view(scene, place_region(41.0, -88.0, 400))
    assert found["ground"] is None and found["place"]["ground"] is None and all(e["ground"] == "" for e in found["echoes"])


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
    carried, held = (R.look_up(images[12], b, LAT, LON, STEP) for b in (scene.back[17], fixed))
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
    i, j = (R.sample(b, there[:, 0], there[:, 1]) for b in scene.back[17])
    assert np.abs(R._distance_km(lat, lon, there[:, 0] + i, there[:, 1] + j)).max() < 6
    assert R._distance_km(lat, lon, there[:, 0], there[:, 1]).min() > 150


def test_what_comes_from_outside_is_unknown(scene, series):
    late = R.look_up(series[0][12], scene.back[17], LAT, LON, STEP)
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
    model = np.where(np.isnan(image), 50, image)
    for hours in (1, 2, 3, 6, 12):
        share = R.share_nearby(model, level, R.model_spread_km(hours))
        p = R.chance(image, share, level, hours)
        alone = R.chance(image, None, level, hours)
        at = lambda w: float(np.interp(hours, R.HOURS, w))  # noqa: E731, B023
        assert p[200, 375] == pytest.approx(sum(at(w) for w in R.BLEND[level]["both"]), abs=0.02) and p[50, 100] < 1e-3
        assert alone[200, 375] == pytest.approx(at(R.BLEND[level]["carried"]), abs=0.02) and alone[200, 375] < p[200, 375]
        # Where carried echoes would come from out of view there is only the model, and without it nothing.
        assert p[200, 850] == pytest.approx(at(R.BLEND[level]["model"]), abs=0.03) and np.isnan(alone[200, 850])
        assert 0 < p[200, 451] < p[200, 440]


def test_weights_hand_over_without_jumps():
    for w in R.BLEND.values():
        own, theirs = w["both"]
        assert len(own) == len(theirs) == len(w["carried"]) == len(w["model"]) == len(R.HOURS) == len(R.SPREAD_KM)
        assert all(np.diff(own) <= 0) and own[-1] < 0.2 < 0.5 < theirs[-1]
    assert all(np.diff(R.IN_PICTURE[1]) < 0) and R.IN_PICTURE[1][-1] == 0
    assert R.MINUTES[: R.AHEAD] == list(range(10, 181, 10)) and all(np.diff(R.MINUTES) > 0)


def test_the_picture_goes_from_radar_to_the_model(series, scene):
    images, _, _ = series
    axes = R.FINE_LAT, R.FINE_LON
    inside = np.s_[175:700, 375:1375]
    carried, first = R.look_up(R.coarser(images[12]), scene.back[0], *axes, R.FINE), scene.picture(0, *axes)
    assert R.overlap(first[inside], carried[inside]) > 0.9
    last = scene.picture(len(scene.minutes) - 1, *axes)
    np.testing.assert_allclose(last[inside], scene.model.images[12][inside], atol=1)


def test_a_blend_keeps_the_strengths_of_its_parts():
    y, x = np.mgrid[0:875, 0:1750]
    storm = lambda j: np.where(np.hypot(y - 400, x - j) < 60, 60 - np.hypot(y - 400, x - j), CLEAR).astype(np.int8)  # noqa: E731
    parts = [(0.5, storm(800)), (0.5, storm(850))]
    mean = R.average(parts)
    curve = R.strengths(parts)
    shown = np.interp(mean, R.CURVE, curve)
    for level in (20, 35, 45):
        real = (parts[0][1] >= level).sum()
        assert (shown >= level).sum() == pytest.approx(real, rel=0.08)
    assert (mean >= 45).sum() < 0.4 * (parts[0][1] >= 45).sum()  # what plain averaging would do
    assert (np.diff(curve) >= 0).all()


def test_hours_of_the_model_are_moved_to_the_time_between_them(series, scene):
    """Halfway between two hours, both are carried to the same place."""
    images, _, flow = series
    hourly = np.stack([R.coarser(images[12 + 6 * n]).astype(np.int8) for n in range(4)])
    model = R.Model(NOW, [NOW + timedelta(hours=n) for n in range(4)], hourly)
    truth = R.coarser(images[21])[175:700, 375:1375]  # 90 minutes ahead
    parts = R.model_parts(model, flow, NOW + timedelta(minutes=90), R.FINE_LAT, R.FINE_LON)
    assert [w for w, _ in parts] == [0.5, 0.5]
    for _, image in parts:
        # The model's wind alone, so its propagation (28 km an hour here) is missed by half an hour's worth.
        assert R.overlap(image[175:700, 375:1375], truth) > R.overlap(hourly[1][175:700, 375:1375], truth)


def test_without_the_model_it_stops_at_three_hours(series, scene):
    images, times, _ = series
    alone = R.work_out(images[6:13], times[6:13], scene.around)
    assert alone.model is None and alone.hindsight is None and alone.minutes == list(range(10, 181, 10))
    found = R.view(alone, place_region(41, -90, 250))
    assert found["check"] is None and found["hrrr"] is None and len(found["frames"]) == 25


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
    assert (again.time, again.times, again.minutes, again.around.cycle) == (scene.time, scene.times, scene.minutes, scene.around.cycle)
    assert (again.model.run, again.model.times) == (scene.model.run, scene.model.times)
    np.testing.assert_array_equal(again.model.images, scene.model.images)
    np.testing.assert_array_equal(again.picture(20, R.FINE_LAT, R.FINE_LON), scene.picture(20, R.FINE_LAT, R.FINE_LON))
    for name in ("images", "back", "hindsight"):
        np.testing.assert_array_equal(getattr(again, name), getattr(scene, name))
    np.testing.assert_allclose(again.motion, scene.motion, atol=1e-4)
    np.testing.assert_allclose(again.lift("ascent", 90), scene.lift("ascent", 90))


def test_what_the_page_gets(scene, series):
    found = R.view(scene, place_region(41.0, -88.0, 400))
    json.dumps(found, allow_nan=False)
    minutes = [f["minutes"] for f in found["frames"]]
    assert minutes == list(range(-60, 1, 10)) + R.MINUTES
    cells = found["grid"]["rows"] * found["grid"]["columns"]
    assert cells <= 1.1 * R.MOST_CELLS and len(found["chances"]["20"]) == 30
    assert len(found["place"]["dbz"]) == 37 and len(found["place"]["chance20"]) == 30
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
