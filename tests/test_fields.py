"""Sorting downloaded records into fields, without downloading."""

from datetime import datetime

import numpy as np
import pytest

from synoptic_charts.data import fields
from synoptic_charts.data.fields import Record, collect, cut_axes, levels_needed, split_messages
from synoptic_charts.exceptions import DataFetchError

CYCLE = datetime(2026, 12, 22)
LAT, LON = np.arange(30, 40.0), np.arange(-90, -78.0)


@pytest.mark.parametrize("first_lat, lat_step, rows, first_lon", [
    (90, -0.25, 721, 0), (90, -0.25, 721, 180), (14, 0.25, 185, 223),
])
def test_every_grid_is_cut_to_the_same_axes(first_lat, lat_step, rows, first_lon):
    columns = 1440 if rows == 721 else 325
    i, j, lat, lon = cut_axes(first_lat, lat_step, rows, first_lon, 0.25, columns)
    np.testing.assert_allclose(lat, np.arange(14, 60.01, 0.25))
    np.testing.assert_allclose(lon, np.arange(-137, -55.99, 0.25))
    # The indexes must point at those same places.
    np.testing.assert_allclose(first_lat + lat_step * i, lat)
    np.testing.assert_allclose((first_lon + 0.25 * j + 180) % 360 - 180, lon)


def message(size):
    return b"GRIB" + bytes(4) + size.to_bytes(8, "big") + bytes(size - 20) + b"7777"


def test_messages_are_split_and_a_short_one_is_refused():
    data = message(40) + message(64)
    assert [len(m) for m in split_messages(data)] == [40, 64]
    with pytest.raises(DataFetchError):
        list(split_messages(data[:-10]))


def records(model):
    shape = (LAT.size, LON.size)

    def record(name, value, level=0, steps=(48, 48)):
        return Record(name, level, steps, np.full(shape, float(value)), LAT, LON)

    out = [record(n, v, p) for p in levels_needed(model) for n, v in (("gh", 10 * p), ("t", 280), ("q", 0.004), ("u", 9), ("v", 2))]
    ecmwf = model == "ECMWF"
    out += [record("msl" if ecmwf else "prmsl", 101300), record("sp", 100000), record("2t", 285),
            record("2d", 280) if ecmwf else record("2sh", 0.006), record("10u", 5), record("10v", 1),
            record("tp", 0.02 if ecmwf else 20, steps=(0, 48))]
    return out


@pytest.mark.parametrize("model", ["GFS", "ECMWF"])
def test_units_agree_between_models(model):
    out = collect(records(model), model, CYCLE, 48)
    assert out.near["mslp"][0, 0] == 1013 and out.near["pressure"][0, 0] == 100000
    # A 280 K dew point at 1000 hPa is a humidity of about 6.2 g/kg.
    assert abs(out.near["q"][0, 0] - 0.0062) < 0.0003
    assert fields._run_total(records(model), model, 48)[0, 0] == pytest.approx(20)
    assert out.aloft[("height", 500)][0, 0] == 5000


def test_cloud_from_either_model():
    def cloud(name, value, steps=(48, 48)):
        return Record(name, 0, steps, np.full((LAT.size, LON.size), float(value)), LAT, LON)

    # The average over past hours comes first in the file, and must not be used.
    layers = [cloud("lcc", 99, (42, 48)), cloud("lcc", 50), cloud("mcc", 0), cloud("hcc", 100)]
    assert collect(records("GFS") + layers, "GFS", CYCLE, 48).near["cloud"][0, 0] == pytest.approx(75)
    assert collect(records("ECMWF") + [cloud("tcc", 0.4)], "ECMWF", CYCLE, 48).near["cloud"][0, 0] == pytest.approx(40)
    assert "cloud" not in collect(records("ECMWF"), "ECMWF", CYCLE, 48).near


def test_a_missing_field_is_named():
    short = [r for r in records("GFS") if (r.name, r.level) != ("gh", 500)]
    with pytest.raises(DataFetchError, match="height at 500 mb.*not be published"):
        collect(short, "GFS", CYCLE, 48)


def test_a_trickle_is_cut_off():
    """A server that keeps sending a little never trips an ordinary timeout."""
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Server(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", str(3 << 20))
            self.end_headers()
            try:
                for _ in range(48):
                    self.wfile.write(bytes(1 << 16))
                    time.sleep(0.1 if self.path == "/slow" else 0)
            except OSError:
                pass

    web = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{web.server_address[1]}"
    try:
        assert len(fields._get(base + "/", limit=2)) == 3 << 20
        begun = time.monotonic()
        with pytest.raises(fields.ServerSlow):
            fields._get(base + "/slow", tries=1, patience=5, limit=1)
        assert time.monotonic() - begun < 3
    finally:
        web.shutdown()
        web.server_close()


def test_a_hanging_server_is_left_alone_for_a_while(monkeypatch):
    asked, clock = [], [1000.0]

    def hangs(cycle, lead):
        asked.append(lead)
        raise fields.ServerSlow("Download failed: ReadTimeout")

    def absent(cycle, lead):
        asked.append(lead)
        raise DataFetchError("Not available (404)")

    monkeypatch.setattr(fields, "_filter_rests_until", 0.0)
    monkeypatch.setattr(fields.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(fields, "_source", lambda *a: None)
    monkeypatch.setattr(fields, "_ranges", lambda source, search: "global")
    monkeypatch.setattr(fields, "decode", lambda data: records("GFS"))
    recent = datetime.now().replace(minute=0, second=0, microsecond=0)
    monkeypatch.setattr(fields, "_filtered", absent)
    for lead in (0, 3):  # a file that is not there yet says nothing about the server
        assert fields.fetch_time("GFS", recent, lead, None).near["mslp"][0, 0] == 1013
    monkeypatch.setattr(fields, "_filtered", hangs)
    for lead in (6, 9):
        assert fields.fetch_time("GFS", recent, lead, None).near["mslp"][0, 0] == 1013
    clock[0] += fields.REST_S + 1
    fields.fetch_time("GFS", recent, 12, None)
    assert asked == [0, 3, 6, 12]


@pytest.mark.parametrize("before, expected, hours", [(12.0, 8.0, 3), (20.5, 0.0, 3), (None, None, 0)])
def test_rain_since_the_time_before(monkeypatch, before, expected, hours):
    """The difference of two run totals; without the earlier one, unknown rather than dry."""
    earlier = [] if before is None else [Record("tp", 0, (0, 45), np.full((10, 12), before), LAT, LON)]
    monkeypatch.setattr(fields, "datetime", type("Clock", (), {"now": staticmethod(lambda tz: datetime(2026, 12, 23, tzinfo=tz))}))
    monkeypatch.setattr(fields, "_filtered", lambda cycle, lead: "now")
    monkeypatch.setattr(fields, "_source", lambda *a: None)
    monkeypatch.setattr(fields, "_ranges", lambda source, search: "before")
    monkeypatch.setattr(fields, "decode", lambda data: records("GFS") if data == "now" else earlier)
    out = fields.fetch_time("GFS", CYCLE, 48, None)
    assert out.hours == hours
    assert (out.precipitation is None) if expected is None else out.precipitation[0, 0] == pytest.approx(expected)
