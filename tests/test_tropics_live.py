"""The Tropics view on real storms. Run with: pytest -m network -s tests/test_tropics_live.py"""

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from synoptic_charts import Config
from synoptic_charts.mixing import KNOTS
from synoptic_charts.tropics import scene, storms

pytestmark = pytest.mark.network

# Code, time, name, and what is known of it then: latitude, longitude, wind in kt.
PAST = {
    "Milton": ("AL142024", datetime(2024, 10, 7, 12), (21.8, -91.3, 140), "National Hurricane Center"),
    "Krathon": ("WP202024", datetime(2024, 9, 30, 0), (18.9, 122.7, 100), "Joint Typhoon Warning Center"),
}


def show(title, result):
    print(f"\n{title}: {result['name']} {result['code']} {result['now']} {result['wind']} kt {result['pressure']} mb at {result['lat']} {result['lon']}, run {result['cycle']}, following {result['followed']}")
    for name, s in result["series"].items():
        print(f"  {name:18}", " ".join(f"{h:.0f}:{w:.0f}" for h, w in list(zip(s["hours"], s["wind"]))[:: 4 if name == "fast" else 1] if w is not None and h >= -24))
    print("  met", json.dumps(result["met"]))
    print("  begin", result["begin"], "plume", result["plume"] and result["plume"]["members"], "land", max(result["path"]["land"]))
    v = result["vortex"]
    for key in ("strongest", "edge"):
        print("  vortex", key, v[key])
    print("  radius", v["radius"], "\n  radii", v["radii"][:3], "reported", sum(v["reported"]))
    for name, m in result["models"].items():
        print("  model", name, "to", m["hours"][-1], "peak", m["peak"], "pressure", m["pressure"], "radius", m["radius"])
    print("  " + "\n  ".join(result["text"]))


@pytest.fixture(scope="module")
def config(tmp_path_factory):
    root = tmp_path_factory.mktemp("storms")
    return Config(cache_dir=root, output_dir=root)


@pytest.mark.parametrize("name", PAST)
def test_a_past_storm(name, config):
    code, when, (lat, lon, wind), center = PAST[name]
    scenes = scene.make_scenes(config, when, code)
    assert not scenes["failed"], scenes["failed"]
    found = scenes["storms"][0]
    show("PAST", found)
    folder = Path(os.environ.get("CHART_DIR", config.output_dir))
    (folder / f"tropics-{name}.html").write_text(scene.render_page({**scenes, "storms": [scene.for_page(found)]}), encoding="utf-8")
    assert found["name"] == name and found["followed"] == center
    assert abs(found["lat"] - lat) < 1 and abs(found["lon"] - lon) < 1 and abs(found["wind"] - wind) <= 15
    # Both models hold the storm near where it was seen.
    for model in ("GFS", "ECMWF"):
        m = found["models"][model]
        assert m["hours"][-1] >= 24 and abs(m["lat"][0] - lat) < 1.5 and abs(m["lon"][0] - lon) < 1.5, model
    # Warm water, and a potential intensity that the tropics can have.
    assert 27 < found["met"]["sea"][0] < 33 and 100 < found["met"]["potential"][0] < 200
    assert 0 < found["met"]["shear"][0] < 60 and 20 < found["met"]["humidity"][0] < 100
    assert max(found["path"]["land"]) > 0.3  # both came ashore


def test_storms_now(config):
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    for address in (storms.EVERYWHERE, storms.AMERICAN):
        page = storms._read(address)
        listed = storms._listed(page)
        print("LISTED", address, len(listed), sorted(listed, key=lambda s: s[1])[-6:])
        assert listed
    scenes = scene.make_scenes(config, now)
    print("NOW", scenes["note"] or "all oceans", [s["code"] for s in scenes["storms"]], scenes["failed"])
    assert not scenes["note"]
    for found in scenes["storms"]:
        show("NOW", found)
        assert now - datetime.strptime(found["now"], scene.FULL) < timedelta(hours=31)


def test_the_american_center_can_stand_in():
    page = storms._listed(storms._read(storms.AMERICAN))
    code = max(page, key=lambda s: s[1])[0].lower()
    text = None
    for ending in (".dat.gz", ".dat"):
        try:
            text = storms._read(f"{storms.AMERICAN}a{code}{ending}")
            break
        except Exception as error:
            print(ending, error)
    storm = storms.read_storm(code, text)
    print("AMERICAN", storm.code, storm.name, storm.now, list(storm.models), len(storm.members))
    assert np.isfinite(storm.now.lat) and (storm.now.wind or 0) * KNOTS < 200
