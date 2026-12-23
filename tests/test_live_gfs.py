"""Checks against real files. Run with: pytest -m network -s"""

import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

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
def test_run_total_equals_sum_of_disjoint_buckets(config, lead):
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


@pytest.mark.parametrize("model, mode", [("GFS", "rate"), ("GFS", "accumulated"), ("ECMWF", "accumulated")])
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


def test_probe_ecmwf_sources(config):
    from herbie import Herbie
    for days in (1, 2, 3):
        for source in ("ecmwf", "aws", "azure", "google"):
            try:
                h = Herbie(DAY - timedelta(days=days), model="ifs", product="oper", fxx=24,
                           priority=[source], save_dir=config.cache_dir / f"{source}{days}", verbose=False)
                inv = h.inventory()
                levels = [r for r in inv["search_this"] if ":pl:" in r]
                print("PROBE", days, source, len(inv), len(levels), [r for r in levels if "gh" in r or ":z:" in r][:20], h.grib)
            except Exception as error:
                print("PROBE", days, source, type(error).__name__, str(error)[:150])
