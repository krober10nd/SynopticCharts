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


def test_ask_page(config):
    """Real members, a real question, answered by the engine in the page."""
    import json
    import subprocess
    from pathlib import Path

    import synoptic_charts
    from synoptic_charts.uncertainty import fetch_ensemble, pack, write_ask_page

    fields, lat, lon = fetch_ensemble(CYCLE, range(0, 49, 12), config.cache_dir)
    for (name, lead), values in sorted(fields.items()):
        print("ENSEMBLE", name, lead, values.shape, round(float(values.min()), 1), round(float(values.mean()), 1),
              round(float(values.max()), 1), "spread", round(float(values.std(axis=0).mean()), 2))
    data = pack(fields, lat, lon, CYCLE)
    print("FEATURES", data["features"]["24"])
    out = Path(os.environ.get("CHART_DIR", str(config.output_dir))) / "ask.html"
    write_ask_page(data, out)
    print("PAGE MB", out.stat().st_size / 1e6)
    packed = config.output_dir / "ensemble.json"
    packed.write_text(json.dumps(data))
    here = Path(synoptic_charts.__path__[0])
    script = f"""
    const S = require('{here}/sensitivity.js'), Q = require('{here}/questions.js');
    const E = S.load(JSON.parse(require('fs').readFileSync('{packed}')));
    for (const t of ['925 wind near Montauk at 48 hours', 'rain near Boston at 48 hours', 'pressure near Buffalo at 48 hours']) {{
      const q = Q.read(t, null, E.leads, E.cycle), from = [0, 12, 24, 36];
      const start = Date.now();
      const v = S.target(E, q.field, q.lead, q.lat, q.lon), s = from.map(h => S.skill(E, h, v, 2).toFixed(2));
      console.log('ASK', t, '| explained at 0/12/24/36 h', s.join(' '), '|', Date.now() - start, 'ms');
      for (const h of from) {{
        const a = S.analyze(E, q.field, q.lead, q.lat, q.lon, h);
        console.log('  ASK from', h, 'mean', a.average.toFixed(1), 'range', a.low.toFixed(1), a.high.toFixed(1),
          a.drivers.map(d => [d.field, d.lat, d.lon, 'r', d.total.toFixed(2), d.change || '', d.feature ? d.feature.kind + ' ' + d.feature.lat + ' ' + d.feature.lon : '', 'typical', d.typical.toFixed(1), 'effect', d.effect.toFixed(1)].join(' ')).join(' || '));
      }}
    }}"""
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    print(done.stdout, done.stderr)
    assert done.returncode == 0
    assert data["members"] >= 25


def test_app_from_the_command_line(tmp_path):
    """Start the installed command, request real maps, and read the finished page."""
    import json
    import re
    import subprocess
    import time
    from urllib.request import Request, urlopen

    settings = tmp_path / "config.json"
    settings.write_text(json.dumps({"cache_dir": str(tmp_path / "cache"), "output_dir": str(tmp_path)}))
    process = subprocess.Popen(
        ["synoptic-charts", "app", "--no-browser", "--port", "8799", "--config", str(settings), "--quiet"]
    )
    try:
        base = "http://127.0.0.1:8799"
        for _ in range(60):
            try:
                urlopen(base + "/", timeout=2)
                break
            except OSError:
                time.sleep(1)
        for model in ("GFS", "ECMWF"):
            body = {"kind": "maps", "model": model, "cycle": f"{CYCLE:%Y%m%d%H}", "lead": 48, "region": "NORTHEAST"}
            begun = time.time()
            reply = json.load(urlopen(Request(base + "/api/build", json.dumps(body).encode(), {"Content-Type": "application/json"})))
            key = reply["key"]
            while reply["state"] in ("waiting", "working") and time.time() - begun < 240:
                time.sleep(1)
                reply = json.load(urlopen(f"{base}/api/status?key={key}"))
            print("APP", model, reply, round(time.time() - begun), "s")
            assert reply["state"] == "ready", reply
            page = urlopen(base + reply["url"]).read().decode()
            assert '"title": "Surface"' in page
            for low in re.findall(r'"name": "((?:Low|High), [^"]*)"', page):
                print("APP", model, low)
    finally:
        process.terminate()
        process.wait(20)


@pytest.mark.parametrize("model", ["GFS", "ECMWF"])
def test_mixing_on_real_profiles(config, model, monkeypatch):
    from dataclasses import replace

    from synoptic_charts import viewer
    from synoptic_charts.mixing import KNOTS, mix

    seen = {}
    write = viewer.write_page
    monkeypatch.setattr(viewer, "write_page", lambda e, path: (seen.update(e=e), write(e, path)))
    out = os.path.join(os.environ.get("CHART_DIR", str(config.output_dir)), f"{model}_mixing.html")
    create_explanation(model, CYCLE, 60, out, region="NORTHEAST", config=config)
    e = seen["e"]
    c, now = e.columns, e.mixed
    dry = mix(replace(c, allowance=c.allowance * 0))
    assert (now.low >= dry.low - 1e-6).all() and (now.warming <= now.dry_warming + 1e-6).all()
    # Heights from the hypsometric equation must be physical and increase upward.
    assert np.nanmin(np.diff(c.height, axis=0)) > 0
    assert (now.low <= now.high + 1e-6).all()
    print("MIX", model, "page MB", round(os.path.getsize(out) / 1e6, 1), "CAPE", c.cape is not None, "gust", c.gust is not None)
    for name, lat, lon in (("Montauk", 41.0, -72.0), ("Islip", 40.75, -73.0), ("Boston", 42.25, -71.0), ("offshore", 39.5, -71.0)):
        i, j = np.argmin(abs(c.lat - lat)), np.argmin(abs(c.lon - lon))
        gust = c.gust[i, j] * KNOTS if c.gust is not None else np.nan
        print("MIX", model, name, *(f"{n} {getattr(now, n)[i, j] * f:.0f}" for n, f in (
            ("low", KNOTS), ("low_depth", 1), ("high", KNOTS), ("high_depth", 1), ("jet", KNOTS), ("jet_height", 1))),
            f"needs {now.warming[i, j]:.1f} K (dry {now.dry_warming[i, j]:.1f}), dry low {dry.low[i, j] * KNOTS:.0f} high {dry.high[i, j] * KNOTS:.0f}, gust {gust:.0f}",
            "low if warmer by 1/2/3:", *(f"{mix(c, w).low[i, j] * KNOTS:.0f}" for w in (1, 2, 3)))
        print("MIX", model, name, "z", np.round(c.height[:7, i, j]), "theta_v-T0", np.round(c.theta_v[:7, i, j] - c.theta_v[0, i, j], 1),
              "kt", np.round(np.hypot(c.u, c.v)[:7, i, j] * KNOTS), "rh", np.round(c.humidity[:7, i, j]), "allowance", np.round(c.allowance[:7, i, j], 1))
    if c.gust is not None:
        between = (c.gust >= now.low - 1) & (c.gust <= now.high + 1)
        windy = now.jet * KNOTS > 40
        print("MIX", model, "model gust inside the range where the jet tops 40 kt:", round(float(between[windy].mean()), 2), int(windy.sum()))
        print("MIX", model, "mean over those points: low dry/moist", *(round(float(m.low[windy].mean() * KNOTS), 1) for m in (dry, now)),
              "high dry/moist", *(round(float(m.high[windy].mean() * KNOTS), 1) for m in (dry, now)),
              "warming dry/moist", round(float(now.dry_warming[windy].mean()), 1), round(float(now.warming[windy].mean()), 1),
              "gust", round(float(c.gust[windy].mean() * KNOTS), 1))


# Southerly windstorms around New York, chosen before looking at any result.
STORMS = {
    "2023-12-18": (datetime(2023, 12, 17, 0), datetime(2023, 12, 18, 0), datetime(2023, 12, 19, 0)),
    "2024-01-10": (datetime(2024, 1, 9, 0), datetime(2024, 1, 9, 18), datetime(2024, 1, 10, 18)),
    "2022-12-23": (datetime(2022, 12, 22, 0), datetime(2022, 12, 23, 0), datetime(2022, 12, 24, 0)),
}


@pytest.mark.parametrize("storm", STORMS)
def test_check_against_past_storms(config, storm):
    from synoptic_charts.check import collect, summarize, write_check_page

    cycle, start, end = STORMS[storm]
    rows = collect("GFS", cycle, ["KISP", "KMTP", "KJFK", "KBDR"], start, end, config)
    for r in rows:
        print("CHECK", storm, r.station, f"{r.time:%d/%H}", "obs", r.observed, "low", r.low, "high", r.high, "gust", r.gust,
              "jet", r.jet, "T", r.temperature, r.observed_temperature, "corrected", r.low_corrected)
    print("SCORE", storm, summarize(rows))
    write_check_page(rows, f"GFS wind mixing against observations, {storm}",
                     os.path.join(os.environ.get("CHART_DIR", str(config.output_dir)), f"check_{storm}.html"))
    assert len(rows) >= 20
