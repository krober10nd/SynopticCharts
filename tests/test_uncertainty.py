"""The engine must find a planted driver, and nothing where there is none."""

import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

import synoptic_charts
from synoptic_charts.uncertainty import pack, write_ask_page

PACKAGE = Path(synoptic_charts.__path__[0])
CYCLE = datetime(2026, 12, 22)  # a Tuesday
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")


def ensemble(seed=0, planted=True, members=31):
    """A trough near 45N 110W at 0 h whose longitude sets the wind near 41N 72W at 24 h."""
    rng = np.random.default_rng(seed)
    lat, lon = np.arange(20, 65.1, 1.0), np.arange(-170, -49.9, 1.0)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")

    def noise(size):
        n = np.stack([gaussian_filter(rng.normal(size=LAT.shape), 5) for _ in range(members)])
        return n / n.std() * size

    shift = rng.normal(size=members)
    out = {}
    for lead in (0, 24):
        center = -110 + 1.6 * lead / 2
        trough = np.stack([-12 * np.exp(-(((LAT - 45) / 6) ** 2) - ((LON - center - 1.5 * s) / 8) ** 2) for s in shift])
        out[("z500", lead)] = 560 - 0.9 * (LAT - 40) + trough + noise(0.8)
        out[("mslp", lead)] = 1012 + noise(1.0)
        out[("t850", lead)] = 5 - 0.6 * (LAT - 40) + noise(1.0)
        out[("pwat", lead)] = 20 + noise(2.0)
        out[("wind925", lead)] = 40 + noise(3.0)
        out[("surface", lead)] = np.where((LON > -112) & (LON < -104) & (LAT > 35) & (LAT < 45), 800.0, 1000.0)
    signal = 8 * np.exp(-(((LAT - 41) / 5) ** 2) - ((LON + 72) / 5) ** 2)
    if planted:
        out[("wind925", 24)] += shift[:, None, None] * signal
    out[("precip", 24)] = np.maximum(0, 5 + noise(2.0))
    return out, lat, lon


def run_node(script, *arguments):
    done = subprocess.run(["node", "-e", script, *map(str, arguments)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


ANALYZE = f"""
const S = require({json.dumps(str(PACKAGE / 'sensitivity.js'))}), fs = require('fs');
const [file, field] = process.argv.slice(1);
const E = S.load(JSON.parse(fs.readFileSync(file)));
const a = S.analyze(E, field, 24, 41, -72, 0);
console.log(JSON.stringify({{skill: a.skill, average: a.average, deviation: a.deviation, limit: a.limit,
  values: Array.from(a.values), map: Array.from(a.maps[0], v => v === v ? v : null),
  drivers: a.drivers.map(d => ({{field: d.field, lat: d.lat, lon: d.lon, r: d.total, feature: d.feature, change: d.change}}))}}));
"""


def analyze(tmp_path, field="wind925", **kwargs):
    fields, lat, lon = ensemble(**kwargs)
    data = pack(fields, lat, lon, CYCLE, stride=1)
    path = tmp_path / "e.json"
    path.write_text(json.dumps(data))
    return run_node(ANALYZE, path, field), fields, data


@needs_node
def test_finds_the_planted_trough(tmp_path):
    result, _, data = analyze(tmp_path)
    first = result["drivers"][0]
    assert first["field"] == "z500"
    assert abs(first["lat"] - 45) < 6 and abs(first["lon"] + 110) < 14
    assert first["feature"]["kind"] == "500 mb trough"
    # The trough moves east and west without changing depth.
    assert first["change"] == "position"
    assert result["skill"] > 0.6


@needs_node
def test_correlation_matches_numpy(tmp_path):
    from synoptic_charts.dynamics import SphereGrid
    from synoptic_charts.uncertainty import SMOOTHING_KM

    result, fields, data = analyze(tmp_path)
    grid = SphereGrid(np.array(data["lat"]), np.array(data["lon"]))
    z = np.stack([grid.smooth(m, SMOOTHING_KM) for m in fields[("z500", 0)]]).reshape(31, -1)
    j = np.array(result["values"])
    expected = np.corrcoef(j, z.T)[0, 1:]
    np.testing.assert_allclose(np.array(result["map"], dtype=float), expected, atol=0.02)


@needs_node
def test_no_driver_is_claimed_for_noise(tmp_path):
    """What the page reports as reliable (skill of 0.1 or more) must be rare in noise."""
    skills = [analyze(tmp_path, planted=False, seed=s)[0]["skill"] for s in range(20)]
    assert sum(s >= 0.1 for s in skills) <= 2, skills


def test_underground_points_are_left_out():
    fields, lat, lon = ensemble()
    data = pack(fields, lat, lon, CYCLE, stride=1)
    import base64

    def block(key, name):
        return np.frombuffer(base64.b64decode(data["blocks"][key][name]), "<f4").reshape(lat.size, lon.size)

    i, j = np.argmin(abs(lat - 40)), np.argmin(abs(lon + 108))
    assert np.isnan(block("t850@0", "mean")[i, j]) and block("t850@0", "scale")[i, j] == 0
    assert np.isfinite(block("z500@0", "mean")[i, j])


READ = f"""
const Q = require({json.dumps(str(PACKAGE / 'questions.js'))});
const start = Date.UTC(2026, 11, 22), leads = [0, 12, 24, 36, 48];
let last = null; const out = [];
for (const t of JSON.parse(process.argv[1])) {{ const q = Q.read(t, last, leads, start); out.push(q); if (!q.problem) last = q; else if (q.keep) last = q.keep; }}
console.log(JSON.stringify(out));
"""


def read(*questions):
    return run_node(READ, json.dumps(questions))


@needs_node
@pytest.mark.parametrize("text, field, place, lead", [
    ("What's driving the uncertainty in 925 mb wind near Montauk at 48 hours?", "wind925", "Montauk", 48),
    ("why is rain uncertain in Boston Thursday 00Z", "precip", "Boston", 48),
    ("What controls the low's pressure at 41.5N 70W, F36?", "mslp", "41.5°N 70°W", 36),
    ("850 temps over New York City 24h", "t850", "New York City", 24),
    ("500 mb heights near Washington, D.C. in 2 days", "z500", "Washington", 48),
])
def test_reads_questions(text, field, place, lead):
    q = read(text)[0]
    assert (q.get("field"), q.get("place"), q.get("lead")) == (field, place, lead), q


@needs_node
def test_follow_ups_keep_the_rest():
    first, second, third, fourth = read(
        "Wind near Montauk at 48 hours", "What about rain?", "and Boston?", "show me 24 hours earlier")
    assert (second["field"], second["place"], second["lead"]) == ("precip", "Montauk", 48)
    assert (third["field"], third["place"]) == ("precip", "Boston")
    assert fourth["back"] == 24 and fourth["lead"] == 48


@needs_node
@pytest.mark.parametrize("text, says", [
    ("hello", "couldn’t find"),
    ("Will there be fog in Boston at 24 hours?", "does not hold"),
    ("Wind near Timbuktu at 24 hours", "don’t have a location"),
    ("Wind near Boston at 200 hours", "stops at 48"),
    ("Wind near Boston", "At what time"),
])
def test_says_so_when_it_cannot_answer(text, says):
    assert says in read(text)[0]["problem"]


def test_page_is_self_contained(tmp_path):
    fields, lat, lon = ensemble()
    path = tmp_path / "ask.html"
    write_ask_page(pack(fields, lat, lon, CYCLE, stride=1), path, lines=[])
    text = path.read_text(encoding="utf-8")
    assert "$sensitivity" not in text and "$data" not in text
    assert "https://" not in text and "http://" not in text
