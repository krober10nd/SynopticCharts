"""Checks against real files. Run with: pytest -m network -s"""

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from synoptic_charts.explain import create_explanation
from synoptic_charts import Config, ModelDownloader, create_chart
from synoptic_charts.constants import REGIONS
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


def test_ask_page(config, monkeypatch):
    """Real members, a real question, answered by the engine in the page."""
    import json
    import subprocess
    from pathlib import Path

    import synoptic_charts
    from synoptic_charts.uncertainty import fetch_ensemble, pack, write_ask_page

    from synoptic_charts.data import fields as source

    fetched, ranges = [], source._ranges
    monkeypatch.setattr(source, "_ranges", lambda *a: (fetched.append(ranges(*a)), fetched[-1])[1])
    fields, lat, lon = fetch_ensemble(CYCLE, range(0, 49, 12), config.cache_dir)
    print("FETCHED MB for 5 times", round(sum(map(len, fetched)) / 1e6))
    # Each hazard must be there, and vary between members.
    for name in ("gust", "t2m", "cape", "severe"):
        assert fields[name, 48].std(axis=0).max() > 0, name
    assert (fields["snow", 48] + fields["ice", 48] <= fields["precip", 48] + 0.01).all() and fields["snow", 48].max() > 0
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
    for (const t of ['925 wind near Montauk at 48 hours', 'rain near Boston at 48 hours', 'pressure near Buffalo at 48 hours', 'gusts near New York at 48 hours', 'snow near Buffalo at 48 hours', 'severe storms near Atlanta at 48 hours']) {{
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


# Mid-month 24-hour forecasts from one cool season, fixed so that the answer does not change from day to day.
MIDMONTH = [datetime(2025, 11, 15), datetime(2025, 12, 15), datetime(2026, 1, 15), datetime(2026, 2, 15), datetime(2026, 3, 15), datetime(2026, 4, 15)]


def test_forcing_goes_with_the_models_own_rising_air(config):
    """Vertical motion solved from the forcing should resemble the model's.

    Over these six forecasts 500 mb vorticity advection alone resembles it about as well (correlation 0.63 against
    0.61), so the test does not ask the forcing to do better. The forcing leads east of 100W (0.70 against 0.57)
    and trails over the mountains to the west (0.39 against 0.49).
    """
    from scipy.stats import pearsonr
    from test_dynamics import solve_ascent

    from synoptic_charts.data.fields import _ranges, _source, decode, fetch_time
    from synoptic_charts.dynamics import vorticity_advection
    from synoptic_charts.explain import explain_time

    scores = []
    for day in MIDMONTH:
        time = fetch_time("GFS", day, 24, config)
        e = explain_time(time, REGIONS["CONUS"], "GFS", day, 24)
        grid, panels = e.grid, {p.spec.key: p.result for p in e.panels}
        rising = -grid.smooth(next(iter(decode(_ranges(_source("GFS", day, 24, config), ":VVEL:700 mb:")))).values, 150)
        old = vorticity_advection(grid, *(grid.smooth(time.aloft[(n, 500)], 100) for n in ("u", "v"))).total
        a = panels["ascent"]
        inside = (np.abs(grid.lat[:, None] - 40) < 10) & (np.abs(grid.lon[None, :] + 95) < 30) & np.isfinite(a.total)
        near = (np.abs(grid.lat - 40) < 20), (np.abs(grid.lon + 95) < 45)
        fields = {"total": a.total, **a.terms, "Q-vectors": panels["q_vector"].total, "500 mb alone": old}
        row = {}
        for name, forcing in fields.items():
            solved = np.full(forcing.shape, np.nan)
            solved[np.ix_(*near)] = solve_ascent(grid.lat[near[0]], grid.lon[near[1]], np.nan_to_num(forcing[np.ix_(*near)]))
            east = np.broadcast_to(grid.lon[None, :] > -100, inside.shape)
            row[name] = [pearsonr(v[i], rising[i])[0] for v, i in ((solved, inside), (forcing, inside), (solved, inside & east), (solved, inside & ~east))]
        scores.append(row)
        print("RISING", day.date(), {k: np.round(v, 2).tolist() for k, v in row.items()})
    mean = {k: np.mean([s[k] for s in scores], axis=0) for k in scores[0]}
    print("RISING mean of solved, unsolved, solved in the east, in the west", {k: np.round(v, 2).tolist() for k, v in mean.items()})
    assert mean["total"][0] > 0.45 and min(s["total"][0] for s in scores) > 0.2


@pytest.mark.parametrize("model", ["GFS", "ECMWF"])
def test_cloud(config, model):
    """Without it the days fall back on an estimate from humidity."""
    from synoptic_charts.data.fields import fetch_time

    cloud = fetch_time(model, CYCLE, 24, config).near.get("cloud")
    print("CLOUD", model, "none" if cloud is None else np.round(np.percentile(cloud, [0, 25, 50, 75, 100])))
    if model == "GFS" or cloud is not None:
        assert cloud.min() >= -0.1 and 50 < cloud.max() <= 100.1


def test_official_warnings():
    from synoptic_charts.official import places_to_ask, warnings_at

    for name, lat, lon in (("Glen Cove", 40.891, -73.651), ("Montauk", 41.048, -71.946), ("Buffalo", 42.89, -78.88), ("Denver", 39.74, -104.99), ("Toronto", 43.7, -79.42)):
        found = warnings_at(lat, lon)
        print("OFFICIAL", name, found["state"], [(round(a, 3), round(o, 3)) for a, o in places_to_ask(lat, lon)],
              [(a["event"], a["end"], a["water"]) for a in found["alerts"]])
        assert found["state"] == ("outside" if name == "Toronto" else "ok")
    # Its stored point is in Long Island Sound, so the nearest land must be asked about too.
    assert len(places_to_ask(40.891, -73.651)) == 2


def test_members(config, tmp_path):
    """One time of the whole ensemble; and at a place, numbers that make sense."""
    import time

    from synoptic_charts.members import read, save_time

    begun = time.time()
    save_time(CYCLE, 24, tmp_path / "m.npz")
    print("MEMBERS", round(time.time() - begun), "s,", round(os.path.getsize(tmp_path / "m.npz") / 1e6, 1), "MB kept")
    for name, lat, lon in (("Glen Cove", 40.89, -73.65), ("Duluth", 46.79, -92.1), ("Seattle", 47.61, -122.33)):
        got = read(str(tmp_path / "m.npz"), lat, lon)
        print("MEMBERS", name, len(got), {k: [round(min(m[k] for m in got.values()), 1), round(max(m[k] for m in got.values()), 1)] for k in got["gec00"]})
        assert len(got) >= 25
        for m in got.values():
            assert 0 <= m["gust"] < 150 and -70 < m["cold"] <= m["hot"] + 1 < 60 and 0 <= m["rain"] + m["snow"] + m["ice"] < 200


def _draw_trend(address, picture):
    """Open a page of successive runs in a browser, and read what it says."""
    import html
    import re
    import shutil
    import subprocess

    chrome = shutil.which("google-chrome")
    if chrome is None:
        return
    options = [chrome, "--headless=new", "--no-sandbox", "--window-size=1360,1500", "--virtual-time-budget=5000"]
    done = subprocess.run([*options, "--dump-dom", address], capture_output=True, text=True, timeout=120)

    def text(name):
        # The page's own elements end where the next one with a name begins.
        part = re.search(rf'id="{name}"[^>]*>(.*?)(?=<[^>]* id="|<script)', done.stdout, re.S)
        return html.unescape(re.sub(r"<[^>]+>", " ", part[1])).split() if part else []

    for name in ("about", "here", "words", "chains", "agreement", "low", "high", "caption"):
        print("TREND-DRAWN", name, " ".join(text(name)))
    subprocess.run([*options, f"--screenshot={os.path.join(os.environ.get('CHART_DIR', '.'), picture)}", address],
                   capture_output=True, timeout=120)
    assert "American: 9 runs" in " ".join(text("about"))
    assert len(text("words")) > 20 and text("caption") and text("high")


def test_app_from_the_command_line(tmp_path):
    """Start the installed command, let it prepare real times, and read the maps."""
    import json
    import subprocess
    import time
    from urllib.request import Request, urlopen

    settings = tmp_path / "config.json"
    settings.write_text(json.dumps({"cache_dir": str(tmp_path / "cache"), "output_dir": str(tmp_path)}))
    process = subprocess.Popen(
        ["synoptic-charts", "app", "--no-browser", "--port", "8799", "--config", str(settings), "--quiet"]
    )
    base = "http://127.0.0.1:8799"
    get = lambda path: json.load(urlopen(base + path, timeout=120))  # noqa: E731
    post = lambda path, body: json.load(  # noqa: E731
        urlopen(Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})))
    try:
        for _ in range(60):
            try:
                urlopen(base + "/", timeout=2)
                break
            except OSError:
                time.sleep(1)
        begun = time.time()
        for model in ("GFS", "ECMWF"):
            cycle = get("/api/options")["cycles"][model][1]
            body = {"kind": "maps", "model": model, "cycle": cycle, "lead": 48}
            asked, reply = time.time(), post("/api/build", body)
            while reply["state"] in ("waiting", "working") and time.time() - asked < 240:
                time.sleep(0.5)
                reply = {**reply, **get(f"/api/status?key={reply['key']}")}
            print("APP", model, reply, round(time.time() - asked, 1), "s")
            assert reply["state"] == "ready", reply
            for panel in ("surface", "mixing", "ascent", "q_vector", "waves", "temperature_advection", "frontogenesis"):
                found = get(f"/data/{reply['key']}/{panel}?lat=40.89&lon=-73.65&km=400")
                print("APP", model, panel, [(e["name"], e["sentence"]) for e in found["examples"]])
                assert found["fields"]
            assert get(f"/profile/{reply['key']}?lat=40.89&lon=-73.65")["levels"] > 4
        # Every day at places with different weather, once one run is whole.
        cycle = get("/api/options")["cycles"]["GFS"][1]
        ready = 0
        while ready < 41 and time.time() - begun < 600:
            time.sleep(5)
            ready = get(f"/days/gfs-{cycle}?lat=40.89&lon=-73.65")["ready"]
        assert ready == 41, get("/api/progress")["messages"]
        for name, lat, lon in (("Glen Cove", 40.89, -73.65), ("Buffalo", 42.89, -78.88), ("Duluth", 46.79, -92.1), ("Denver", 39.74, -104.99),
                               ("Seattle", 47.61, -122.33), ("Houston", 29.76, -95.37), ("Miami", 25.76, -80.19), ("Caribou", 46.86, -68.01)):
            asked = time.time()
            reply = get(f"/days/gfs-{cycle}?lat={lat}&lon={lon}")
            days = reply["days"]
            print("DAYS", name, round(time.time() - asked, 1), "s")
            for d in days:
                print("DAYS  ", d["date"], d["members"], d.get("icon"), d.get("also"), d.get("high"), d.get("low"), d.get("wet"), d.get("gust"), d.get("panel"), d.get("lead"), "|", d.get("text"))
                for claim in d.get("past", []):
                    print("PAST    ", claim["hazard"], claim["said"], claim["storms"], "|", claim["text"], claim["basis"])
                    assert "since March 2021" in claim["text"] and "nan" not in claim["text"] + claim["basis"]
            # Only the Northeast has a record; elsewhere it says why there is none.
            assert any("past" in d for d in days) != bool(reply["unscored"])
            assert len(days) >= 5 and all(d["icon"] and "nan" not in d["text"] for d in days)
            assert all(-60 < int(d["low"][:-1].replace("−", "-")) <= int(d["high"][:-1].replace("−", "-")) < 120 for d in days)
        # Successive runs, at the front of the queue, while the rest goes on.
        asked = time.time()
        reply = post("/api/build", {"kind": "trend", "cycle": get("/api/options")["cycles"]["GFS"][0], "lead": 48})
        while reply["state"] in ("waiting", "working") and time.time() - asked < 300:
            time.sleep(1)
            reply = {**reply, **get(f"/api/status?key={reply['key']}")}
        print("APP trend", reply, round(time.time() - asked, 1), "s")
        assert reply["state"] == "ready", reply
        _draw_trend(base + reply["url"] + "#40.89,-73.65,600", "trend_in_app.png")
        # The runs asked for above are finished first, then the latest. Servers differ in speed.
        latest = 0
        while latest <= 20 and time.time() - begun < 900:
            time.sleep(10)
            progress = get("/api/progress")
            latest = progress["stages"][0]["done"]
            print("APP", round(time.time() - begun), "s", sum(v == "ready" for t in progress["times"].values() for v in t.values()),
                  "times ready,", latest, "of the latest")
        assert latest > 20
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
    assert (now.wind >= dry.wind - 1e-6).all() and (now.warming <= now.dry_warming + 1e-6).all()
    # Heights from the hypsometric equation must be physical and increase upward.
    assert np.nanmin(np.diff(c.height, axis=0)) > 0
    for name, lat, lon in (("Montauk", 41.0, -72.0), ("Islip", 40.75, -73.0), ("Boston", 42.25, -71.0)):
        i, j = np.argmin(abs(c.lat - lat)), np.argmin(abs(c.lon - lon))
        print("MIX", model, name, f"mixed {now.wind[i, j] * KNOTS:.0f} depth {now.depth[i, j]:.0f} jet {now.jet[i, j] * KNOTS:.0f}"
              f" needs {now.warming[i, j]:.1f} K gust {c.gust[i, j] * KNOTS if c.gust is not None else np.nan:.0f}")


@pytest.mark.parametrize("model", ["GFS", "ECMWF"])
def test_severe_ingredients(config, model):
    """Helicity worked out here must follow the model's own; the wind must reach 6 km nearly everywhere."""
    from synoptic_charts.constants import REGIONS
    from synoptic_charts.data import fields
    from synoptic_charts.explain import explain_time
    from synoptic_charts.mixing import KNOTS

    time = fields.fetch_time(model, CYCLE, 48, config)
    e = explain_time(time, REGIONS["CONUS"], model, CYCLE, 48)
    s = e.storms
    print("SEVERE", model, "CAPE 50/99/100%", np.nanpercentile(s.cape, [50, 99, 100]).round(), "shear kt", np.nanpercentile(s.shear * KNOTS, [5, 50, 95]).round(),
          "helicity", np.nanpercentile(s.helicity, [5, 50, 95]).round(), "gaps", np.isnan(s.shear).mean().round(3), "terrain ok", [x.sentence for x in e.severe_examples])
    assert np.isnan(s.shear).mean() < 0.02 and 0 <= np.nanmin(s.cape) and np.nanmax(s.cape) < 9000
    if model == "GFS":
        assert s.inhibition.min() >= 0 and s.inhibition.max() > 0
        own = next(r for r in fields.decode(fields._ranges(fields._source(model, CYCLE, 48, config), ":HLCY:3000-0 m above ground:")))
        ok = np.isfinite(s.helicity) & np.isfinite(own.values)
        r, slope = np.corrcoef(own.values[ok], s.helicity[ok])[0, 1], np.polyfit(own.values[ok], s.helicity[ok], 1)[0]
        print("HELICITY against the model's own: correlation", r.round(3), "slope", slope.round(2))
        assert r > 0.9 and 0.75 < slope < 1.25


def test_check_command_on_a_past_storm(config):
    """Observations and archived forecasts still arrive. Scores are in evaluation/storms.py."""
    from synoptic_charts.check import collect, summarize

    rows = collect("GFS", datetime(2023, 12, 17), ["KISP"], datetime(2023, 12, 18, 9), datetime(2023, 12, 18, 15), config)
    print("CHECK", summarize(rows))
    assert len(rows) == 3 and max(r.observed for r in rows) >= 40


def test_trend_page(config):
    """Every system arrives, on one grid, with believable changes."""
    import time

    from synoptic_charts.trend import collect as collect_runs
    from synoptic_charts.trend import pack, precipitation_window, write_trend_page

    begun = time.time()
    found, valid = collect_runs(CYCLE, 48, 9, config)
    print("TREND", round(time.time() - begun), "s to download")
    data = pack(found, valid, precipitation_window(48))
    for runs in found:
        print("TREND", runs.system, len(runs.runs), "runs; origin", None if runs.origin is None else len(runs.origin.times),
              "; either side", sorted(runs.around))
        for key, maps in runs.fields.items():
            step = np.sqrt(np.mean(np.diff(maps, axis=0) ** 2, axis=(1, 2)))
            spread = runs.spread.get(key)
            print("TREND  ", key, "range", maps.min().round(1), maps.max().round(1), "change per run", step.round(2),
                  "" if spread is None else f"spread {spread.mean(axis=(1, 2)).round(2)}")
        for c in data["systems"][runs.system]["chains"]:
            print("TREND  ", c["kind"], c["places"], c["summary"])
    out = os.path.join(os.environ.get("CHART_DIR", str(config.output_dir)), "trend.html")
    write_trend_page(data, out)
    print("TREND MB", os.path.getsize(out) / 1e6)
    _draw_trend(f"file://{os.path.abspath(out)}#NORTHEAST", "trend.png")
    import json
    import subprocess
    from pathlib import Path

    import synoptic_charts

    packed = config.output_dir / "trend.json"
    packed.write_text(json.dumps(data))
    script = f"""
    const R = require('{Path(synoptic_charts.__path__[0])}/trend.js'), T = R.load(JSON.parse(require('fs').readFileSync('{packed}')));
    const box = [-82, -66, 36, 47.5];
    for (const field of Object.keys(T.quantities)) {{
      const p = R.mostChanged(T, 'GFS', field, box);
      console.log('TREND-PAGE', field, p.join(' '), Object.keys(T.systems).map(k => {{ const s = R.series(T, k, field, ...p); return k + ' ' + (s ? s.values.map(v => v.toFixed(1)).join(' ') + ' ' + s.kind + ' ' + s.steady.toFixed(2) : 'none'); }}).join(' | '),
        '| models differ by', R.agreement(T, field, 'GFS', 'ECMWF', box).map(a => a[1].toFixed(1)).join(' '));
    }}
    for (const k of ['GFS', 'ECMWF']) for (const p of [[41, -72], R.mostChanged(T, k, 'z500', [-125, -66, 28, 52])]) {{
      const t = R.trace(T.systems[k].origin, ...p);
      console.log('TREND-PAGE trace', k, p.join(' '), 'to the start:', t.reachedStart, t.path.map(q => new Date(q.time).toISOString().slice(8, 13) + ' ' + q.lat + ' ' + q.lon + ' ' + q.value.toFixed(1)).join(' < '));
    }}"""
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    print(done.stdout, done.stderr)
    assert done.returncode == 0
    assert [r.system for r in found] == ["GFS", "ECMWF", "GEFS"]
    assert all(len(r.runs) >= 7 for r in found)
    # The mean and its spread are different files; swapping them would show here.
    assert found[2].spread["z500"].max() < 100 < found[2].fields["z500"].min()
    # Models must broadly agree at the ground too, or a field or unit is wrong.
    for key, most in (("t2m", 4), ("wind10", 6)):
        means = [r.fields[key][-1].mean() for r in found]
        print("TREND mean", key, np.round(means, 1))
        assert max(means) - min(means) < most
    # 24-hour totals from different kinds of record must agree roughly.
    rain = [r.fields["precip"][-1].mean() for r in found]
    print("TREND rain", np.round(rain, 2))
    assert max(rain) < 1.8 * min(rain)


def test_the_hrrr_grid_is_where_it_is_said_to_be():
    """The nearest-point lookup against the positions in a real file."""
    from datetime import timedelta, timezone

    import eccodes as ec
    from herbie import Herbie

    from synoptic_charts import radar as R
    from synoptic_charts.data.fields import _ranges, split_messages

    run = (datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=3)).replace(minute=0, second=0, microsecond=0)
    data = _ranges(Herbie(run, model="hrrr", product="sfc", fxx=1, verbose=False), ":REFC:entire atmosphere")
    handle = ec.codes_new_from_message(next(split_messages(data)))
    lat, lon = (ec.codes_get_array(handle, k).reshape(1059, 1799) for k in ("latitudes", "longitudes"))
    i, j = R._hrrr_cells()
    a, b = np.meshgrid(R.FINE_LAT, R.FINE_LON, indexing="ij")
    inside = i >= 0
    apart = R._distance_km(a[inside], b[inside], lat[i, j][inside], lon[i, j][inside])
    print("RADAR HRRR grid: farthest nearest point", apart.max().round(2), "km")
    assert apart.max() < 2.2


def test_the_rap_is_where_it_should_be():
    from herbie import Herbie
    import eccodes as ec
    from synoptic_charts.data import rapid
    from synoptic_charts.data.fields import _ranges, split_messages

    run = rapid.newest_run(datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=1))
    data = _ranges(Herbie(run, model="rap", product="awp130pgrb", fxx=1, verbose=False), ":PRES:surface:")
    handle = ec.codes_new_from_message(next(split_messages(data)))
    lat, lon = (ec.codes_get_array(handle, k).reshape(rapid.ROWS, rapid.COLUMNS) for k in ("latitudes", "longitudes"))
    i, j = rapid.cells(lat, (lon + 180) % 360 - 180)
    assert abs(i - np.arange(rapid.ROWS)[:, None]).max() < 0.02 and abs(j - np.arange(rapid.COLUMNS)).max() < 0.02


@pytest.mark.parametrize("when", [None, datetime(2023, 7, 26, 0, 3)])
def test_radar(config, when):
    """The newest radar, and an evening of summer storms."""
    import json
    import time

    from synoptic_charts import radar as R
    from synoptic_charts.constants import REGIONS
    from synoptic_charts.explain import place_region

    begun = time.time()
    scene = R.make_scene(config.cache_dir / "radar", config, when, archived=when is not None)
    print("RADAR", scene.time, "GFS", scene.around.cycle, "HRRR", scene.model and scene.model.run, "echo cover", (scene.images[-1] >= 20).mean().round(4), round(time.time() - begun), "s")
    begun = time.time()
    R.make_scene(config.cache_dir / "radar", config, when, archived=when is not None)
    print("RADAR again, with the downloads kept:", round(time.time() - begun), "s")
    assert scene.hindsight is not None and scene.model is not None and scene.minutes == R.MINUTES
    seen = (scene.images[-1] > R.UNSEEN).mean()
    print("RADAR covered", seen.round(2), "motion decided by radar over", (scene.trust > 0.5).mean().round(2))
    assert 0.4 < seen < 0.95 and np.hypot(*scene.motion).max() < 90
    for name, region in (("CONUS", REGIONS["CONUS"]), ("NORTHEAST", REGIONS["NORTHEAST"]), ("Glen Cove", place_region(40.89, -73.65, 400))):
        begun = time.time()
        found = R.view(scene, region)
        text = json.dumps(found, allow_nan=False)
        print("RADAR", name, round(time.time() - begun, 1), "s", round(len(text) / 1e6, 1), "MB, check", found["check"], "place", found["place"])
        for e in found["echoes"]:
            print("RADAR  ", e["name"], e["strongest"], "dBZ", e["km2"], "km2:", e["text"], e["growth"], e["ratio"])
    whole = R.view(scene, REGIONS["CONUS"])
    if whole["check"] and when:  # quiet weather proves little
        assert whole["check"]["forecast"] > whole["check"]["still"]
    g = scene.ground
    lands, kind = g.lands[6], g.kind[6]
    echo = R.echo_around(R.coarser(scene.images[-1])) >= 10
    print("RADAR ground: RAP", g.run, "of echoes from 10 dBZ", (lands[echo] >= 50).mean().round(2), "probably land; types",
          np.bincount(kind[echo & (lands != 255)], minlength=4), "ice 30% or more", (g.ice[6] >= 30).mean().round(4), "airports", g.airports, "weakest that lands", np.percentile(g.air[0, 3][g.air[0, 3] > -32768] / 10, [10, 50, 90]))
    assert g.airports and g.airports[0] > 1200
    assert 0.1 < (lands[echo] >= 50).mean() < 1 and (lands[echo] != 255).mean() > 0.9
    out = os.path.join(os.environ.get("CHART_DIR", str(config.output_dir)), f"radar_{'past' if when else 'now'}.html")
    R.create_radar_page(out, REGIONS["CONUS"], config, now=when)
    assert os.path.getsize(out) > 1e6


def test_the_weekly_update_repeats_the_shipped_record(tmp_path):
    """Collecting the last two days again must give what ``evaluation/past.py`` first found."""
    import subprocess
    import sys
    from datetime import date

    import numpy as np

    from synoptic_charts import past

    folder = Path(__file__).parent.parent / "evaluation"
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import past; from datetime import date\n"
            "if __name__ == '__main__': past.write(*past.collect([date(2026, 12, 21), date(2026, 12, 22)]), sys.argv[2])")
    subprocess.run([sys.executable, "-c", code, str(folder), str(tmp_path / "again.npz")], check=True, timeout=1200)
    about, again = past.read(tmp_path / "again.npz")
    shipped = past.read(past.FILE)[1]
    assert about["first"] == str(date(2026, 12, 21))
    for name, values in again.items():
        old = shipped[name][:, -2:] if name.startswith("said/") else shipped[name][-2:]
        same = np.mean(values == old)
        print("AGAIN", name, f"{same:.1%} the same")
        # Reports are sometimes corrected later; forecasts are not.
        assert same == 1 if name.startswith("said/") else same > 0.9, name


def test_the_app_finds_the_days_added_since(tmp_path, monkeypatch):
    from synoptic_charts import past

    monkeypatch.setattr(past, "_current", None)
    monkeypatch.setattr(past, "_look_after", 0.0)
    past.refresh(tmp_path)
    print("RECORD to", past.archive().last)
    assert (tmp_path / "added.npz").exists() and past.archive().days > past.Archive().days


SEVERAL_OFFICES = ["OKX", "BOX", "PHI", "LWX", "FFC", "TBW", "BMX", "FWD", "OUN", "DDC", "LOT", "MPX", "BOU", "SLC", "SEW", "LOX", "BUF", "GYX"]


def test_discussions_of_many_offices():
    """Whatever the layout, a discussion must come apart into sections, and most of its forecast must be understood."""
    from synoptic_charts.discussion.desk import Desk
    from synoptic_charts.discussion.link import SUBJECTS

    desk = Desk()
    listed = desk.latest()
    wrote = [o for o in listed["offices"] if o["issued"]]
    print("DISCUSSIONS listed", listed["state"], len(wrote), "offices")
    assert listed["state"] == "ok" and len(wrote) > 100
    shares, charted, unread = [], [], []
    for code in SEVERAL_OFFICES:
        try:
            _, d, passages = desk.get(code)
        except Exception as error:  # one office may be quiet, or the service slow
            unread.append(code)
            print("DISCUSSION", code, repr(error)[:150])
            continue
        weather = [p for p in passages if d.sections[p.section].kind == "weather"]
        about = sum(bool(p.subjects) for p in weather)
        shares.append(about / max(len(weather), 1))
        charted.append(sum(bool(p.subjects) and any(SUBJECTS[k].chart for k in p.subjects) for p in weather) / max(len(weather), 1))
        print("DISCUSSION", code, d.issued, d.zone, [f"{s.title} ({s.kind})" for s in d.sections], f"{about} of {len(weather)} sentences understood,",
              sum(bool(p.when) for p in weather), "with a time,", sum(bool(p.claim) for p in weather), "with a number")
        assert d.issued and d.sections and weather
        odd = [(p.text, p.start, p.end) for p in passages if not timedelta(0) < p.end - p.start < timedelta(days=14)]
        assert not odd, (code, odd)
    print("DISCUSSIONS understood", np.round(np.median(shares), 2), "with a chart", np.round(np.median(charted), 2))
    assert len(unread) <= 4 and np.median(shares) > 0.75 and min(shares) > 0.4


def test_a_discussion_beside_a_real_run(config, tmp_path):
    """Every sentence about the next day must find its chart in the newest run, with numbers that make sense."""
    from synoptic_charts.app import lead_times, recent_cycles
    from synoptic_charts.data.fields import fetch_time
    from synoptic_charts.discussion.desk import Desk, office_area
    from synoptic_charts.discussion.evidence import Runs, find_evidence
    from synoptic_charts.explain import explain_time
    from synoptic_charts.frames import DISPLAY, save

    cycle = recent_cycles("GFS", datetime.now(timezone.utc).replace(tzinfo=None))[1]  # the newest may still be on its way
    for lead in (24, 27):
        save(explain_time(fetch_time("GFS", cycle, lead, config), DISPLAY, "GFS", cycle, lead), tmp_path / f"gfs-{cycle:%Y%m%d%H}-{lead}.npz")
    runs = Runs(lambda key: str(p) if (p := tmp_path / f"{key}.npz").exists() else None, {"GFS": [cycle]}, {"GFS": lead_times("GFS")})
    desk, shown = Desk(), 0
    for code in ("OKX", "FWD", "SEW"):
        for p in desk.get(code)[2]:
            if not p.subjects:
                continue
            p.start, p.end = cycle + timedelta(hours=22), cycle + timedelta(hours=27)
            e = find_evidence(p, p.subjects[0], office_area(code), runs, None)
            assert e["chart"], (code, p.text)
            shown += bool(e["said"])
            print("BESIDE", code, p.subjects[0], "|", p.text[:80], "|", e["said"], "|", (e["claim"] or {}).get("text"))
    assert shown > 10
