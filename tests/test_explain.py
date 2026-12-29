"""Examples must be where the concept really is, on a storm we built."""

import base64
import json
import re
from datetime import datetime

import numpy as np
import pytest

from synoptic_charts.dynamics import SphereGrid
from synoptic_charts.explain import FIELDS, SPECS, SURFACE_FIELDS, explain_fields, find_examples, mark, place_region
from synoptic_charts.reminders import REMINDERS
from synoptic_charts.viewer import LambertMap, describe_panel, write_page

REGION = {
    "extent": [-90.0, -60.0, 32.0, 50.0],
    "projection_params": {"central_longitude": -75.0, "standard_parallels": (36.0, 46.0)},
}


def storm(mountain=False):
    """Baroclinic wave tilting west with height; upper trough at 80W."""
    lat, lon = np.arange(20, 62.1, 0.5), np.arange(-105, -44.9, 0.5)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    grid = SphereGrid(lat, lon)
    y = (LAT - 41) / 9

    def wave(trough, amplitude):
        return -amplitude * np.exp(-(y**2)) * np.cos(np.radians(LON - trough) * 9)

    fields = {}
    for level, base, slope, amplitude, trough in ((500, 5580, 260, 110, -80), (700, 3010, 150, 70, -77),
                                                  (850, 1460, 80, 50, -74)):
        z = base - slope * np.tanh(y) + wave(trough, amplitude)
        fields[("height", level)] = z
        u, v = grid.geostrophic_wind(z)
        fields[("u", level)], fields[("v", level)] = u, v
        fields[("temperature", level)] = (
            {500: 255, 700: 270, 850: 280}[level] - 11 * np.tanh(y) + wave(trough - 10, 4)
        )
    pressure = np.full(LAT.shape, 101000.0)
    if mountain:
        pressure[(np.abs(LON + 70) < 2)] = 80000.0
    fields[("pressure", None)] = pressure
    fields[("height", 1000)] = 120 - 60 * np.tanh(y) + wave(-70, 80)
    fields[("mslp", None)] = 1013 + fields[("height", 1000)] / 8 - 15
    fields[("precipitation", None)] = np.maximum(0, wave(-65, 14))
    return {key: fields[key] for key in FIELDS + SURFACE_FIELDS}, lat, lon


def explanation(**kwargs):
    fields, lat, lon = storm(**kwargs)
    return explain_fields(fields, lat, lon, REGION, "TEST", datetime(2026, 12, 22), 48, 3)


def panel(result, key):
    return next(p for p in result.panels if p.spec.key == key)


def test_every_diagnostic_has_a_reminder():
    assert {"surface", "mixing", "severe", "trend", "radar", "intensity", "vortex"} | {s.key for s in SPECS} == set(REMINDERS)


@pytest.mark.parametrize("key, trough", [("waves", -80), ("ascent", -77), ("q_vector", -77),
                                         ("temperature_advection", -74)])
def test_examples_lie_ahead_of_the_trough(key, trough):
    examples = panel(explanation(), key).examples
    assert examples
    # The wavelength is 40 degrees, so "ahead" is the next 20.
    assert 0 < examples[0].lon - trough < 20


def test_examples_are_inside_the_region_and_positive():
    for p in explanation().panels:
        for e in p.examples:
            assert -90 < e.lon < -60 and 32 < e.lat < 50
            assert abs(e.value) >= p.spec.floor and (e.value > 0 or p.spec.both)
            assert np.nanmin(np.sign(e.value) * p.result.total[e.mask]) > 0
            assert e.sentence


def test_rising_and_sinking_air_are_told_apart():
    result = explanation()
    for key in ("ascent", "q_vector"):
        page = describe_panel(result, key, LambertMap(REGION))
        up, down = [e for e in page["examples"] if e["label"] == "▲"], [e for e in page["examples"] if e["label"] == "▼"]
        assert up and len(down) == 1 and down[0]["lon"] < up[0]["lon"]  # sinks behind the trough, rises ahead of it
        assert "forcing for rising air" in up[0]["sentence"] and "forcing for sinking air" in down[0]["sentence"]
        assert up[0]["outline"] and down[0]["outline"]
        assert page["low"].startswith("▼ sinking") and page["high"].endswith("rising ▲")

        def tint(color):  # more green than red, or the reverse
            return int(color[3:5], 16) - int(color[1:3], 16)

        assert tint(page["colors"][-2]) > 60 and tint(page["colors"][1]) < -30
    # The same forcing twice is not two reasons.
    both = [e.elsewhere for k in ("ascent", "q_vector") for e in panel(result, k).examples]
    assert not any("forcing for" in text for text in both)


def test_the_two_forms_agree_on_a_chart():
    result = explanation()
    a, q = (panel(result, k).result.total[8:-8, 8:-8] for k in ("ascent", "q_vector"))
    ok = np.isfinite(a)
    assert np.corrcoef(a[ok], q[ok])[0, 1] > 0.97


def test_every_chart_says_what_to_look_for():
    for key in ("surface", *(s.key for s in SPECS)):
        cue = describe_panel(explanation(), key, LambertMap(REGION))["cue"]
        assert 40 < len(cue) < 230 and cue.endswith(".")
    assert REMINDERS["mixing"].cue and 40 < len(REMINDERS["severe"].cue) < 230


def test_high_ground_uses_the_higher_layer_without_a_seam():
    flat, high = explanation(), explanation(mountain=True)
    a, b = panel(flat, "ascent").result.total, panel(high, "ascent").result.total
    # Ground at 800 hPa hides 850 mb but not the layer above 700 mb, so there is still something to show.
    assert np.isfinite(b[:, np.argmin(np.abs(high.grid.lon + 70))]).all()
    far = np.argmin(np.abs(high.grid.lon + 95))
    np.testing.assert_allclose(b[:, far], a[:, far], rtol=1e-6)
    # Across the edge the values change smoothly: no step larger than those already in the field.
    assert np.nanmax(np.abs(np.diff(b, axis=1))) < 2.5 * np.nanmax(np.abs(np.diff(a, axis=1)))


def test_nothing_is_marked_below_ground():
    result = explanation(mountain=True)
    column = np.argmin(np.abs(result.grid.lon + 70))
    low = panel(result, "temperature_advection")
    assert np.isnan(low.result.total[:, column]).all()
    assert not any(e.mask[:, column].any() for e in low.examples)
    assert np.isfinite(panel(result, "waves").result.total[:, column]).all()


def test_quiet_chart_has_no_example():
    lat, lon = np.arange(30, 50, 0.5), np.arange(-90, -60, 0.5)
    grid = SphereGrid(lat, lon)
    assert find_examples(grid, np.full((40, 60), 0.1), np.ones((40, 60), bool), floor=1.0) == []


def test_projection_round_trip():
    view = LambertMap(REGION)
    lat, lon = np.meshgrid(np.linspace(32, 50, 7), np.linspace(-90, -60, 7))
    x, y = view.forward(lat, lon)
    assert min(x.min(), y.min()) > -1e-4 and max(x.max(), y.max()) < 1 + 1e-4
    back = view.inverse(x, y)
    np.testing.assert_allclose(back[0], lat)
    np.testing.assert_allclose(back[1], lon)


def page_data(path):
    text = path.read_text(encoding="utf-8")
    return text, json.loads(re.search(r"const page = (.*);  // one time", text).group(1))


def test_page_is_complete(tmp_path):
    path = tmp_path / "page.html"
    write_page(explanation(), path)
    text, page = page_data(path)
    assert [p["title"] for p in page["panels"].values()] == ["Surface"] + [s.title for s in SPECS]
    for p in page["panels"].values():
        assert p["reminder"]["Careful"] and len(p["colors"]) == len(p["levels"]) + 1
        assert {v["field"] for v in p["views"]} | {line["field"] for line in p["lines"]} <= set(p["fields"])
    assert "http://" not in text.replace("http://www.w3.org/2000/svg", "") and "https://" not in text


def test_packed_field_is_the_field():
    """Undo what the page is given, and compare with the grid."""
    result = explanation()
    p = describe_panel(result, "temperature_advection", LambertMap(REGION))
    g, f = p["grid"], p["fields"]["Total"]
    raw = np.frombuffer(base64.b64decode(f["data"]), "<i2").reshape(g["rows"], g["columns"])
    lat, lon = g["south"] + g["step"][0] * np.arange(g["rows"]), g["west"] + g["step"][1] * np.arange(g["columns"])
    truth = panel(result, "temperature_advection")
    i, j = np.searchsorted(result.grid.lat, lat - 0.01), np.searchsorted(result.grid.lon, lon - 0.01)
    expected = truth.result.total[np.ix_(i, j)] * truth.spec.scale
    np.testing.assert_allclose(raw * f["scale"] + f["offset"], expected, atol=1e-3)
    # The map's corners must be covered.
    assert lat[0] < 32 and lat[-1] > 50 and lon[0] < -90 and lon[-1] > -60


def test_surface_low_is_marked_where_it_is():
    lows = [c for c in explanation().surface.centers if c[0] == "L"]
    assert len(lows) == 1
    assert abs(lows[0][2] + 70) < 2


def with_mixing(inversion=0.0025):
    """The storm with a jet over a shallow inversion, strongest near 41N 72W."""
    from synoptic_charts.explain import add_mixing
    from synoptic_charts.mixing import Columns

    result = explanation()
    grid = result.grid
    LAT, LON = np.meshgrid(grid.lat, grid.lon, indexing="ij")
    z = np.array([10.0, 150, 380, 600, 830, 1300, 1800, 2300, 2900, 3500])[:, None, None] * np.ones(LAT.shape)
    core = np.exp(-(((LAT - 41) / 4) ** 2) - ((LON + 72) / 5) ** 2)
    u = 6 + 34 * core * np.exp(-(((z - 700) / 450) ** 2)) + z / 400
    theta = 285 + np.minimum(z, 500) * inversion + z * 0.0025
    add_mixing(result, Columns(grid.lat, grid.lon, z, theta, u, u * 0, z * 0 + 97, z * 0.003,
                               gust=20 * core + 8, cape=core * 400))
    return result


def test_mixing_map_marks_the_wind_and_its_error():
    result = with_mixing()
    first = result.mixing_examples[0]
    assert abs(first.lat - 41) <= 1 and abs(first.lon + 72) <= 1
    i, j = np.argmin(abs(result.grid.lat - 41)), np.argmin(abs(result.grid.lon + 72))
    assert 35 / 1.94 < result.mixed.wind[i, j] < result.mixed.jet[i, j]
    assert "could mix down (in 8 past storms" in first.sentence and "model’s own gust" in first.sentence


def test_page_with_mixing(tmp_path):
    path = tmp_path / "page.html"
    write_page(with_mixing(), path)
    text, page = page_data(path)
    assert page["panels"]["mixing"]["title"] == "Wind mixing" and page["profiles"] and "$profile" not in text


def test_jet_trapped_above_an_inversion_is_not_marked():
    result = with_mixing(inversion=0.012)
    assert result.mixed.jet.max() * 1.94 > 70
    assert result.mixing_examples == []


def test_a_place_keeps_examples_within_its_radius():
    result = with_mixing()
    whole = [(e.lat, e.lon) for p in result.panels for e in p.examples]
    mark(result, place_region(41, -72, 400))
    near = [(e.lat, e.lon) for p in result.panels for e in p.examples] + [(e.lat, e.lon) for e in result.mixing_examples]
    assert near and near != whole
    for lat, lon in near:
        assert np.hypot((lat - 41) * 111.2, (lon + 72) * 111.2 * np.cos(np.radians(41))) < 410


def test_a_place_is_the_middle_of_its_map():
    view = LambertMap(place_region(40.9, -73.6, 400))
    x, y = view.forward(40.9, -73.6)
    assert abs(x - 0.5) < 0.01 and abs(y - 0.5) < 0.02
    assert abs(view.width * 6371 / 800 - 1) < 0.1
