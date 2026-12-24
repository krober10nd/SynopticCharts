"""The app's server, with page building replaced by a stand-in."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from synoptic_charts.app import Library, make_handler, normalize, options, recent_cycles
from synoptic_charts.exceptions import InvalidParameterError

MAPS = {"kind": "maps", "model": "GFS", "cycle": "2026122200", "lead": 24, "region": "NORTHEAST"}


@pytest.fixture
def app(tmp_path):
    calls = []

    def builder(request, output, cache_dir):
        calls.append(request)
        time.sleep(0.1)
        if request["lead"] == 120:
            raise RuntimeError("The run may not be published yet.")
        Path(output).write_text("<p>page</p>")

    with ThreadPoolExecutor(1) as executor:
        library = Library(tmp_path / "pages", tmp_path, executor, builder)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(library))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]

        def call(method, path, body=None, **headers):
            connection = HTTPConnection("127.0.0.1", port)
            connection.request(method, path, None if body is None else json.dumps(body), headers)
            response = connection.getresponse()
            data = response.read()
            return response.status, json.loads(data) if "json" in response.getheader("Content-Type") else data

        call.calls = calls
        yield call
        server.shutdown()
        server.server_close()


def wait(call, key):
    for _ in range(100):
        status = call("GET", f"/api/status?key={key}")[1]
        if status["state"] in ("ready", "failed"):
            return status
        time.sleep(0.05)
    raise AssertionError("still working")


def test_builds_once_and_serves_the_page(app):
    first = app("POST", "/api/build", MAPS)[1]
    app("POST", "/api/build", MAPS)
    status = wait(app, first["key"])
    assert app("GET", status["url"]) == (200, b"<p>page</p>")
    assert app("POST", "/api/build", MAPS)[1]["state"] == "ready"
    assert len(app.calls) == 1


def test_failure_is_reported_and_can_be_retried(app):
    key = app("POST", "/api/build", {**MAPS, "lead": 120})[1]["key"]
    assert "not be published" in wait(app, key)["message"]
    app("POST", "/api/build", {**MAPS, "lead": 120})
    wait(app, key)
    assert len(app.calls) == 2


def test_opening_page_and_choices(app):
    status, page = app("GET", "/")
    assert status == 200 and b"SynopticCharts" in page
    assert set(app("GET", "/api/options")[1]["cycles"]) == {"GFS", "ECMWF", "GEFS"}


@pytest.mark.parametrize("path", ["/page/../../etc/passwd", "/page/none", "/etc/passwd", "/page/a.b"])
def test_serves_nothing_else(app, path):
    assert app("GET", path)[0] == 404


def test_refuses_other_sites(app):
    assert app("GET", "/", Host="evil.example")[0] == 403
    assert app("POST", "/api/build", MAPS, Origin="https://evil.example")[0] == 403
    assert app.calls == []


@pytest.mark.parametrize("change", [
    {"kind": "other"}, {"model": "NAM"}, {"region": "../x"}, {"cycle": "2026139900"}, {"cycle": "x"},
    {"lead": 25}, {"lead": "24"}, {"lead": 500},
])
def test_rejects_bad_requests(app, change):
    assert app("POST", "/api/build", {**MAPS, **change})[0] == 400
    with pytest.raises(InvalidParameterError):
        normalize({**MAPS, **change})


def test_ask_pages_are_shared_between_times():
    def ask(lead):
        return normalize({"kind": "ask", "cycle": "2026122200", "lead": lead})["lead"]

    assert [ask(0), ask(48), ask(51), ask(84), ask(120)] == [48, 48, 60, 84, 120]


def test_trend_pages_are_remade_when_another_model_arrives():
    def trend(lead, hour):
        return normalize({"kind": "trend", "cycle": "2026122200", "lead": lead}, datetime(2026, 12, 22, hour))

    assert [trend(h, 12)["lead"] for h in (0, 24, 27, 51, 120)] == [6, 24, 30, 54, 120]
    assert len({trend(24, h)["ready"] for h in (5, 7, 9)}) == 3
    assert trend(24, 9) == trend(24, 20)


def test_latest_run_is_one_that_is_out():
    now = datetime(2026, 12, 22, 4, 30)
    assert recent_cycles("GFS", now)[0] == datetime(2026, 12, 21, 18)
    assert recent_cycles("GFS", datetime(2026, 12, 22, 5))[0] == datetime(2026, 12, 22, 0)
    assert options(now)["models"]["ECMWF"][-1] == 120
