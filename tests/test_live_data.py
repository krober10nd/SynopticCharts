"""Checks against real files. Run with: pytest -m network -s"""

import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from synoptic_charts.explain import create_explanation
from synoptic_charts import Config, ModelDownloader, create_chart
from synoptic_charts.data.accumulation import window_search_string

pytestmark = pytest.mark.network

DAY = datetime.now(timezone.utc).replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
CYCLE = DAY - timedelta(days=1)


@pytest.fixture(scope="module")
def config(tmp_path_factory):
    root = tmp_path_factory.mktemp("live")
    return Config(cache_dir=root, output_dir=root)


@pytest.mark.parametrize("lead", [24, 27])
def test_gfs_run_total_equals_sum_of_disjoint_buckets(config, lead):
    downloader = ModelDownloader("GFS", CYCLE, config, lead)
    print(lead, downloader._accumulation_windows())
    total = downloader.fetch_precipitation_accumulation()["precip_accum"]
    buckets = [(s, min(s + 6, lead)) for s in range(0, lead, 6)]
    parts = [
        downloader._at_lead(w[1])._fetch_accumulation_field(window_search_string(w), True)
        for w in buckets
    ]
    summed = sum(p.values for p in parts)
    print("mean", float(total.mean()), summed.mean())
    np.testing.assert_allclose(total.values, summed, atol=0.5)


@pytest.mark.parametrize("model, mode", [("GFS", "rate"), ("GFS", "accumulated"), ("ECMWF", "rate"), ("ECMWF", "accumulated")])
def test_real_chart(config, model, mode):
    from dataclasses import replace

    out = os.path.join(os.environ.get("CHART_DIR", str(config.output_dir)), f"{model}_{mode}.png")
    create_chart(model, CYCLE, 24, region="NORTHEAST", output_path=out,
                 config=replace(config, precip_mode=mode))
    assert os.path.getsize(out) > 10_000


FIELDS = {
    "GFS": ["mslp", "height_500", "height_1000", "precip_rate", "rain", "snow", "frzr", "sleet"],
    "ECMWF": ["mslp", "height_500", "height_1000", "precip_accum"],
}


@pytest.mark.parametrize("model", FIELDS)
def test_each_search_matches_exactly_one_record(config, model):
    """Several matches would mean an average and an instantaneous value were mixed."""
    downloader = ModelDownloader(model, CYCLE, config, 24)
    everything = list(downloader._herbie.inventory()["search_this"])
    counts = {}
    for name in FIELDS[model]:
        found = list(downloader._herbie.inventory(downloader._get_search_string(name))["search_this"])
        counts[name] = len(found)
        print(model, name, found)
    if set(counts.values()) != {1}:
        print("INVENTORY", len(everything), everything[:150])
    assert counts == dict.fromkeys(FIELDS[model], 1)


def test_models_broadly_agree(config):
    """A unit or time-window error in either model would break this."""
    means = []
    for model in ("GFS", "ECMWF"):
        total = ModelDownloader(model, CYCLE, config, 24).fetch_precipitation_accumulation()
        band = total["precip_accum"].sel(lat=slice(60, -60))
        means.append(float(band.mean()))
    print("mean 24 h precipitation, mm:", means)
    assert 0.6 < means[0] / means[1] < 1.6


@pytest.mark.parametrize("model", ["GFS", "ECMWF"])
def test_explain_page(config, model, monkeypatch):
    from synoptic_charts import viewer

    seen = {}
    write = viewer.write_page
    monkeypatch.setattr(viewer, "write_page", lambda e, path: (seen.update(e=e), write(e, path)))
    out = os.path.join(os.environ.get("CHART_DIR", str(config.output_dir)), f"{model}_explained.html")
    create_explanation(model, CYCLE, 48, out, region="NORTHEAST", config=config)
    for panel in seen["e"].panels:
        values = np.abs(panel.result.total * panel.spec.scale)
        print("SCALE", model, panel.spec.key, "50/95/99/99.9%:",
              np.nanpercentile(values, [50, 95, 99, 99.9]).round(1), "limit", panel.spec.limit)
        for e in panel.examples:
            print("EXAMPLE", model, panel.spec.key, round(e.lat, 1), round(e.lon, 1), e.sentence, "|", e.elsewhere)
    assert sum(bool(p.examples) for p in seen["e"].panels) >= 2
    assert os.path.getsize(out) > 100_000
