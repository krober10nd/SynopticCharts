"""The app's queue and server, with downloading replaced by a stand-in."""

import json
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from synoptic_charts import app as application
from synoptic_charts.app import MAX_LEAD, Library, lead_times, make_handler, normalize, options, recent_cycles
from synoptic_charts.exceptions import InvalidParameterError
from synoptic_charts.frames import save
from test_explain import with_mixing

NOW = datetime(2026, 12, 22, 15)
MAPS = {"kind": "maps", "model": "GFS", "cycle": "2026122200", "lead": 24}
ASK = {"kind": "ask", "cycle": "2026122200"}
TREND = {"kind": "trend", "cycle": "2026122200", "lead": 48}


class ByHand:
    """An executor whose jobs finish when the test says so."""

    def __init__(self):
        self.jobs = []

    def submit(self, builder, request, output, cache_dir):
        job = Future()
        self.jobs.append((request, output, job))
        return job

    def finish(self, error=None):
        request, output, job = self.jobs.pop(0)
        if error:
            job.set_exception(RuntimeError(error))
        else:
            Path(output).write_text("done")
            job.set_result(output)
        return request


@pytest.fixture
def library(tmp_path):
    return Library(tmp_path / "library", tmp_path, ByHand(), workers=2)


def names(requests):
    return [(r.get("model", "ask"), r["cycle"], r["lead"]) for r in requests]


def test_latest_runs_first_then_the_three_before(library):
    library.plan(NOW)
    made = [library.executor.finish() for _ in range(8 * 41 + 1)]
    assert not library.executor.jobs and not library.planned
    runs = list(dict.fromkeys((n[0], n[1]) for n in names(made)))
    assert runs == [
        ("GFS", "2026122206"), ("ECMWF", "2026122206"), ("ask", "2026122206"),
        ("GFS", "2026122200"), ("ECMWF", "2026122200"), ("GFS", "2026122118"), ("ECMWF", "2026122118"),
        ("GFS", "2026122112"), ("ECMWF", "2026122112"),
    ]
    assert [n[2] for n in names(made)[:3]] == [0, 3, 6]
    progress = library.progress()
    assert [(s["done"], s["total"]) for s in progress["stages"]] == [(83, 83), (246, 246)]
    assert not progress["busy"] and progress["times"]["gfs-2026122206"]["120"] == "ready"


def test_what_is_looked_at_goes_first_then_the_rest_of_its_run(library):
    library.plan(NOW)
    library.request({**MAPS, "lead": 60})
    for _ in range(2):  # already under way
        library.executor.finish()
    nexts = names([library.executor.finish() for _ in range(5)])
    assert nexts[0] == ("GFS", "2026122200", 60)
    assert {n[1] for n in nexts} == {"2026122200"} and {n[2] for n in nexts[1:]} == {57, 63, 54, 66}


def test_members_are_counted_only_once_asked_for_and_never_fill_every_process(tmp_path):
    library = Library(tmp_path / "library", tmp_path, ByHand(), workers=3)
    library.plan(NOW)
    assert not any(k.startswith("members-") for k in library.planned)
    library.count_members(NOW)
    made = []
    while library.executor.jobs:
        assert sum(k.startswith("members-") for k in library.running) <= 2
        made.append(library.executor.finish())
    order = [r["kind"] + r["cycle"] for r in made]
    members = [n for n, r in enumerate(made) if r["kind"] == "members"]
    # GFS and ECMWF at 06 UTC first, and the ensemble run that is out by 15 UTC.
    assert len(members) == 20 and members[0] >= 80 and members[-1] < 83 + 2 * 20 + 5
    assert [made[n]["lead"] for n in members] == list(range(6, 121, 6)) and "members2026122206" in order
    assert [s["name"] for s in library.progress()["stages"]] == ["Latest runs", "Ensemble members for the days", "Earlier runs"]
    assert library.progress()["times"]["members-2026122206"]["48"] == "ready"
    # Older ensemble runs go sooner than maps do.
    library.plan(datetime(2026, 12, 23, 3))
    assert "members-2026122206-6" in library.done
    library.plan(datetime(2026, 12, 23, 9))
    assert "members-2026122206-6" not in library.done and "gfs-2026122206-6" in library.done


def test_never_more_at_once_than_there_are_processes(library):
    library.plan(NOW)
    assert len(library.executor.jobs) == 2
    library.executor.finish()
    assert len(library.executor.jobs) == 2


def test_pausing_stops_preparing_but_not_requests(library):
    library.plan(NOW)
    library.pause(True)
    library.executor.finish(), library.executor.finish()
    assert not library.executor.jobs
    library.request(MAPS)
    assert names(r for r, _, _ in library.executor.jobs) == [("GFS", "2026122200", 24)]
    library.executor.finish()
    assert not library.executor.jobs
    library.pause(False)
    assert len(library.executor.jobs) == 2


def test_times_not_published_are_tried_again_later(library, monkeypatch):
    library.plan(NOW)
    library.executor.finish("The run may not be published yet.")
    key = "gfs-2026122206-0"
    assert "not be published" in library.status(key)["message"]
    library.plan(NOW)
    assert library.state(key) == "failed"  # too soon
    later = time.time() + 400
    monkeypatch.setattr(application.time, "time", lambda: later)
    library.plan(NOW)
    assert library.state(key) == "waiting"


def test_old_runs_are_removed_and_kept_ones_are_found_again(library, tmp_path):
    library.request({**MAPS, "cycle": "2026121000"})
    library.executor.finish()
    library.request(MAPS)
    while library.executor.jobs[0][0]["cycle"] == "2026121000":
        library.executor.finish()
    again = Library(tmp_path / "library", tmp_path, ByHand())
    assert "gfs-2026121000-24" in again.done
    again.plan(NOW)
    assert not any("2026121000" in k for k in again.done) and not list((tmp_path / "library").glob("*2026121000*"))


@pytest.fixture
def server(tmp_path):
    calls = []

    def builder(request, output, cache_dir):
        calls.append(request)
        if request["kind"] != "maps":
            Path(output).write_text("<p>page</p>")
        elif request["lead"] == 120:
            raise RuntimeError("The run may not be published yet.")
        else:
            save(with_mixing(), output, {"extent": [-100.0, -50.0, 25.0, 57.0]})

    with ThreadPoolExecutor(1) as executor:
        library = Library(tmp_path / "library", tmp_path, executor, 1, builder)
        library.pause(True)
        web = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(library))
        threading.Thread(target=web.serve_forever, daemon=True).start()
        port = web.server_address[1]

        def call(method, path, body=None, raw=False, **headers):
            connection = HTTPConnection("127.0.0.1", port)
            connection.request(method, path, None if body is None else json.dumps(body), headers)
            response = connection.getresponse()
            data = response.read()
            return response.status, json.loads(data) if not raw and "json" in response.getheader("Content-Type") else data

        call.calls = calls
        yield call
        web.shutdown()
        web.server_close()


def wait(call, key):
    for _ in range(200):
        status = call("GET", f"/api/status?key={key}")[1]
        if status["state"] in ("ready", "failed"):
            return status
        time.sleep(0.05)
    raise AssertionError("still working")


@pytest.mark.parametrize("page", [ASK, TREND])
def test_page_is_built_once_and_served(server, page):
    key = server("POST", "/api/build", page)[1]["key"]
    server("POST", "/api/build", page)
    assert server("GET", wait(server, key)["url"]) == (200, b"<p>page</p>")
    assert server("POST", "/api/build", page)[1]["state"] == "ready"
    assert len(server.calls) == 1


def test_maps_and_profile_for_a_region_and_a_place(server):
    key = server("POST", "/api/build", MAPS)[1]["key"]
    assert wait(server, key)["state"] == "ready"
    for query in ("region=NORTHEAST", "lat=40.9&lon=-73.6&km=400"):
        status, panel = server("GET", f"/data/{key}/temperature_advection?{query}")
        assert status == 200 and panel["title"] == "Temperature advection" and panel["fields"]["Total"]["data"]
        assert server("GET", f"/region?{query}")[1]["width"] > 0
    profile = server("GET", f"/profile/{key}?lat=40.9&lon=-73.6")[1]
    assert min(abs(x - 40.9) for x in profile["lat"]) <= 0.5 and profile["levels"] > 3


def test_days_at_a_place(server):
    days = server("GET", "/days/gfs-2026122200?lat=40.9&lon=-73.6")[1]
    assert days["days"][0]["members"] is None  # no ensemble run as old as these maps
    assert days["ready"] == 0 and len(days["days"]) >= 5 and all("icon" not in d for d in days["days"])
    assert server("GET", "/days/nam-2026122200?lat=40.9&lon=-73.6")[0] == 400
    assert server("GET", "/days/gfs-2026122200?lat=64&lon=-150")[0] == 400
    assert server("GET", "/days/gfs-2026139900?lat=40.9&lon=-73.6")[0] == 400


def test_base_map_and_towns(server):
    import gzip

    for path, layers in (("/base/coarse", {"coast", "lakes", "nations", "states"}), ("/base/fine", {"counties", "interstates", "rivers"})):
        status, body = server("GET", path, raw=True)
        assert status == 200 and layers <= set(json.loads(gzip.decompress(body)))
    towns = json.loads(gzip.decompress(server("GET", "/towns", raw=True)[1]))
    assert ["Glen Cove", 40.891, -73.651] in [[n, round(y, 3), round(x, 3)] for n, y, x in towns] or any(t[0] == "Glen Cove" for t in towns)


def test_two_readers_do_not_share_marks(server):
    """Marking for one region must not change what another is given."""
    key = server("POST", "/api/build", MAPS)[1]["key"]
    wait(server, key)
    queries = ["region=NORTHEAST", "lat=41&lon=-72&km=150", "region=SOUTHEAST"]
    alone = [server("GET", f"/data/{key}/q_vector?{q}")[1]["examples"] for q in queries]
    with ThreadPoolExecutor(6) as pool:
        together = list(pool.map(lambda q: server("GET", f"/data/{key}/q_vector?{q}")[1]["examples"], queries * 6))
    assert together == alone * 6


@pytest.mark.parametrize("query", ["region=NOWHERE", "lat=x&lon=2&km=400", "lat=40&lon=-73&km=7", "lat=nan&lon=-73&km=400",
                                   "lat=64&lon=-150&km=400", ""])
def test_bad_places_are_refused(server, query):
    assert server("GET", f"/region?{query}")[0] == 400


def test_failure_is_reported_and_can_be_retried(server):
    late = {**MAPS, "lead": 120}
    key = server("POST", "/api/build", late)[1]["key"]
    assert "not be published" in wait(server, key)["message"]
    server("POST", "/api/build", late)
    wait(server, key)
    assert sum(c["lead"] == 120 for c in server.calls) == 2


def test_opening_page_and_choices(server):
    status, page = server("GET", "/")
    assert status == 200 and b"SynopticCharts" in page
    status, page = server("GET", "/view")
    assert status == 200 and b"const page = null;" in page and b"ChartMap" in page
    choices = server("GET", "/api/options")[1]
    assert choices["trend"] == list(range(6, 121, 6))
    assert set(choices["cycles"]) == {"GFS", "ECMWF", "GEFS"} and choices["radius"] in choices["radii"]
    assert server("GET", "/places?q=glen%20cove")[1][0]["name"] == "Glen Cove, NY"
    assert len(server("GET", "/cities")[1]) > 500


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
@pytest.mark.parametrize("page", ["app.html", "viewer.html", "trend.html", "ask.html", "radar.html", "tropics.html", "discussion/discussion.html"])
def test_page_scripts_can_be_read(page, tmp_path):
    """One name used twice stops a whole page from working."""
    text = (Path(application.__file__).parent / page).read_text(encoding="utf-8")
    scripts = [s for s in re.findall(r"<script>(.*?)</script>", text, re.S) if len(s) > 40]
    assert scripts
    for script in scripts:
        # The pages are templates: $$ stands for $, and $name for data.
        script = script if page == "app.html" else re.sub(r"\$(data|page|band|cards?)\b", "null", script.replace("$$", "\0")).replace("\0", "$")
        (tmp_path / "page.js").write_text(script, encoding="utf-8")
        done = subprocess.run(["node", "--check", str(tmp_path / "page.js")], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("path", ["/page/../../etc/passwd", "/page/none", "/etc/passwd", "/data/gfs-2026122200-24/surface",
                                  "/base/../x", "/base/other", "/lines/50m", "/page/gfs-2026122200-24", "/data/members-2026122200-24/surface?region=NORTHEAST"])
def test_serves_nothing_else(server, path):
    assert server("GET", path)[0] == 404


def test_refuses_other_sites(server):
    assert server("GET", "/", Host="evil.example")[0] == 403
    assert server("POST", "/api/build", MAPS, Origin="https://evil.example")[0] == 403
    assert server.calls == []


@pytest.mark.parametrize("change", [
    {"kind": "other"}, {"model": "NAM"}, {"cycle": "2026139900"}, {"cycle": "x"},
    {"lead": 25}, {"lead": "24"}, {"lead": 500}, {"lead": True},
])
def test_rejects_bad_requests(server, change):
    assert server("POST", "/api/build", {**MAPS, **change})[0] == 400
    with pytest.raises(InvalidParameterError):
        normalize({**MAPS, **change})


@pytest.mark.parametrize("lead", [0, 27, 126, "24", True, None])
def test_runs_are_compared_only_at_times_they_share(lead):
    with pytest.raises(InvalidParameterError):
        normalize({**TREND, "lead": lead})


def test_one_ask_page_covers_every_time():
    assert normalize({**ASK, "lead": 48}) == normalize(ASK)
    assert normalize(ASK)["lead"] == MAX_LEAD == lead_times("ECMWF")[-1]


def test_trend_pages_are_remade_when_another_model_arrives(library):
    def at(hour):
        return datetime(2026, 12, 22, hour)

    def begun(hour):
        moment = at(hour).replace(tzinfo=timezone.utc).timestamp()
        os.utime(library.path(key), (moment, moment))

    key = library.request(TREND, at(6))
    library.executor.finish()
    begun(6)
    assert library.request(TREND, at(6)) == key and library.state(key) == "ready"
    address = library.status(key)["url"]
    library.request(TREND, at(7))  # the ensemble is out
    assert library.state(key) == "working"
    library.executor.finish()
    begun(9)
    assert library.status(key)["url"] != address  # so the browser loads it again
    library.request(TREND, at(20))
    assert library.state(key) == "ready"  # every model was in it


def test_a_trend_page_is_as_old_as_its_start(library):
    key = library.request(TREND, NOW)
    library.started[key] = 1_000_000_000.0
    library.executor.finish()
    assert library.path(key).stat().st_mtime == 1_000_000_000


def test_trend_pages_show_on_the_time_bar_and_go_when_old(library, tmp_path):
    key = library.request(TREND, NOW)
    library.executor.finish()
    again = Library(tmp_path / "library", tmp_path, ByHand())
    assert again.progress()["times"]["trend-2026122200"] == {"48": "ready"}
    again.plan(datetime(2026, 12, 25, 15))
    assert again.state(key) == "none" and not library.path(key).exists()


def test_latest_run_is_one_that_is_out():
    now = datetime(2026, 12, 22, 4, 30)
    assert recent_cycles("GFS", now)[0] == datetime(2026, 12, 21, 18)
    assert recent_cycles("GFS", datetime(2026, 12, 22, 5))[0] == datetime(2026, 12, 22, 0)
    assert options(now)["models"]["ECMWF"][-1] == 120


# ---- Radar

def make_desk(tmp_path):
    from synoptic_charts.app import RadarDesk

    jobs = []

    class Hand:
        def submit(self, builder, folder, cache_dir):
            jobs.append(Future())
            return jobs[-1]

    return RadarDesk(tmp_path / "radar", tmp_path, Hand()), jobs


def test_radar_is_made_when_looked_at_and_again_when_newer_is_out(tmp_path, monkeypatch):
    desk, jobs = make_desk(tmp_path)
    assert not jobs  # nothing until somebody looks
    now = datetime(2026, 12, 24, 12, 5)
    assert desk.look(now)["key"] is None and desk.look(now)["working"] and len(jobs) == 1
    (tmp_path / "radar" / "radar-20261224120039.npz").write_text("x")
    jobs[0].set_result("done")
    seen = desk.look(now)
    assert seen["key"] == "radar-20261224120039" and seen["age"] == 4 and not seen["working"] and len(jobs) == 1
    desk.look(datetime(2026, 12, 24, 12, 14))
    assert len(jobs) == 1  # out, but the last one has only just been made
    later = time.time() + 200
    monkeypatch.setattr(application.time, "time", lambda: later)
    assert desk.look(datetime(2026, 12, 24, 12, 14))["key"] == "radar-20261224120039" and len(jobs) == 2
    for minute in (10, 20):
        (tmp_path / "radar" / f"radar-2026122412{minute}39.npz").write_text("x")
    jobs[1].set_result("done")
    assert sorted(p.name for p in (tmp_path / "radar").iterdir()) == ["radar-20261224121039.npz", "radar-20261224122039.npz"]


def test_a_radar_failure_is_told_and_tried_again(tmp_path, monkeypatch):
    desk, jobs = make_desk(tmp_path)
    now = datetime(2026, 12, 24, 12, 5)
    desk.look(now)
    jobs[0].set_exception(RuntimeError("The service may be down."))
    assert desk.look(now)["message"] == "The service may be down." and len(jobs) == 1
    later = time.time() + 70
    monkeypatch.setattr(application.time, "time", lambda: later)
    assert desk.look(now)["working"] and len(jobs) == 2


def test_radar_over_the_web(tmp_path, monkeypatch):
    import gzip

    from synoptic_charts import radar

    desk, jobs = make_desk(tmp_path)
    (desk.folder / "radar-20261224120039.npz").write_text("x")
    monkeypatch.setattr(application, "_load_radar", lambda path: "scene")
    monkeypatch.setattr(radar, "view", lambda scene, region: {"scene": scene, "extent": region["extent"]})
    web = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Library(tmp_path / "library", tmp_path, ByHand()), desk))
    threading.Thread(target=web.serve_forever, daemon=True).start()

    def get(path):
        connection = HTTPConnection("127.0.0.1", web.server_address[1])
        connection.request("GET", path)
        reply = connection.getresponse()
        return reply.status, reply.read()

    try:
        status, page = get("/radar")
        assert status == 200 and b"const page = null;" in page and b"ChartMap" in page
        assert json.loads(get("/radar/status")[1])["key"] == "radar-20261224120039"
        status, body = get("/radar/radar-20261224120039?lat=40.9&lon=-73.6&km=400")
        assert status == 200 and json.loads(gzip.decompress(body))["scene"] == "scene"
        assert get("/radar/radar-20261224120039?lat=40.9&lon=-73.6&km=7")[0] == 400
        assert get("/radar/radar-20261224130039?region=NORTHEAST")[0] == 404
        assert get("/radar/../library?region=NORTHEAST")[0] == 404
    finally:
        web.shutdown()
        web.server_close()


# ---- Tropical cyclones

def test_cyclones_are_looked_for_when_a_new_run_is_out(tmp_path, monkeypatch):
    from synoptic_charts.app import TropicsDesk

    jobs = []

    class Hand:
        def submit(self, *args):
            jobs.append(Future())
            return jobs[-1]

    desk = TropicsDesk(tmp_path / "tropics", tmp_path, Hand())
    (desk.folder / "tropics-202609100600.json.gz").write_bytes(b"x")
    seen = desk.look(datetime(2026, 9, 10, 8, 30))
    assert seen["key"] == "tropics-202609100600" and seen["age"] == 150 and not jobs
    assert desk.look(datetime(2026, 9, 10, 9, 5))["working"] and len(jobs) == 1  # three hours: newer positions
    jobs[0].set_result("done")
    later = time.time() + 700
    monkeypatch.setattr(application.time, "time", lambda: later)
    (desk.folder / "tropics-202609101040.json.gz").write_bytes(b"x")
    desk.look(datetime(2026, 9, 10, 10, 50))
    assert len(jobs) == 1
    desk.look(datetime(2026, 9, 10, 11, 5))
    assert len(jobs) == 2  # the 06 UTC run


def test_cyclones_over_the_web(tmp_path):
    import gzip

    import tropics_case as case
    from synoptic_charts.app import TropicsDesk
    from synoptic_charts.tropics import scene, storms

    desk = TropicsDesk(tmp_path / "tropics", tmp_path, ByHand())
    found = scene.work_out(storms.read_storm("SH042027", case.lines("SH04", case.SOUTH, "EXAMPLE")), case.fields(case.SOUTH))
    scene.save_scenes({"time": "2026-09-10T05:00:00Z", "note": "", "failed": [], "storms": [found]}, desk.folder / "tropics-299909100500.json.gz")
    web = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Library(tmp_path / "library", tmp_path, ByHand()), None, desk))
    threading.Thread(target=web.serve_forever, daemon=True).start()

    def get(path):
        connection = HTTPConnection("127.0.0.1", web.server_address[1])
        connection.request("GET", path)
        reply = connection.getresponse()
        return reply.status, reply.read()

    try:
        status, page = get("/tropics")
        assert status == 200 and b"const page = null" in page and b"ChartMap" in page
        key = json.loads(get("/tropics/status")[1])["key"]
        listed = json.loads(get("/tropics/" + key)[1])
        assert listed["storms"] == [{"code": "SH042027", "name": "Example", "basin": "Southern Hemisphere", "wind": 55}]
        status, body = get(f"/tropics/{key}/SH042027")
        storm = json.loads(gzip.decompress(body))
        assert status == 200 and storm["projection"]["kind"] == "mercator" and storm["base"]["coarse"]["coast"]
        assert get(f"/tropics/{key}/AL012026")[0] == 404 and get("/tropics/tropics-202609100500")[0] == 404
    finally:
        web.shutdown()
        web.server_close()
