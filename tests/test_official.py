"""Warnings must be the place's own, and a failure must never look like calm."""

import pytest

from synoptic_charts import official
from synoptic_charts.official import places_to_ask, rank, warnings_at


@pytest.fixture(autouse=True)
def fresh():
    official._kept.clear()
    places_to_ask.cache_clear()


def alert(event, zones=("NYZ177",), **more):
    return {"id": event, "properties": {"id": event, "event": event, "severity": "Severe", "messageType": "Alert", "sent": "2026-12-24T02:00:00-05:00",
                                        "onset": "2026-12-24T05:00:00-05:00", "expires": "2026-12-24T17:00:00-05:00", "ends": "2026-12-25T00:00:00-05:00",
                                        "senderName": "NWS Upton NY", "description": "* WHAT...South winds\n20 to 30 mph.\n\n* WHERE...Here.",
                                        "instruction": None, "geocode": {"UGC": list(zones)}, **more}}


def service(monkeypatch, kind, alerts):
    """A stand-in: ``kind(lat, lon)`` and ``alerts(lat, lon)``."""
    asked = []

    def get(path):
        asked.append(path)
        lat, lon = map(float, path.split("=")[-1].split("/")[-1].split(","))
        if path.startswith("/points/"):
            k = kind(lat, lon)
            return None if k is None else {"properties": {"type": k, "county": "x" if k == "land" else None}}
        return {"features": alerts(lat, lon)}

    monkeypatch.setattr(official, "_get", get)
    return asked


def test_a_town_whose_middle_is_in_the_water_gets_the_warnings_for_land(monkeypatch):
    """Glen Cove: its point is in Long Island Sound, and land begins to the south and east."""
    land = lambda lat, lon: "land" if lat < 40.885 or lon > -73.62 else "marine"  # noqa: E731
    service(monkeypatch, land, lambda lat, lon: [alert("Wind Advisory"), alert("Flood Watch")] if land(lat, lon) == "land"
            else [alert("Gale Warning", ["ANZ335"])])
    found = warnings_at(40.891, -73.651)
    assert found["state"] == "ok"
    # What applies on land first, however serious it is on the water.
    assert [(a["event"], a["water"]) for a in found["alerts"]] == [("Flood Watch", False), ("Wind Advisory", False), ("Gale Warning", True)]


def test_most_serious_first_and_as_issued(monkeypatch):
    service(monkeypatch, lambda *p: "land", lambda *p: [alert("Flood Advisory"), alert("High Wind Warning"), alert("Flood Watch"),
                                                       alert("Old Warning", messageType="Cancel"), alert("Special Weather Statement", ends=None)])
    alerts = warnings_at(41.048, -71.946)["alerts"]
    assert [a["event"] for a in alerts] == ["High Wind Warning", "Flood Watch", "Flood Advisory", "Special Weather Statement"]
    assert alerts[0]["text"] == "* WHAT...South winds 20 to 30 mph.\n* WHERE...Here." and alerts[0]["advice"] == ""
    assert alerts[0]["end"] == "2026-12-25T00:00:00-05:00"  # when it ends, not when the message lapses
    assert alerts[3]["end"] == "2026-12-24T17:00:00-05:00"
    assert [rank(e) for e in ("Tornado Warning", "Civil Emergency", "Heat Advisory", "Air Quality Alert", "")] == [0, 0, 2, 3, 3]


def test_a_failure_is_not_calm(monkeypatch):
    def broken(path):
        raise OSError("no connection")

    monkeypatch.setattr(official, "_get", broken)
    assert warnings_at(41.0, -72.0)["state"] == "failed"
    service(monkeypatch, lambda *p: "land", lambda *p: [])
    calm = warnings_at(41.0, -72.0)  # the failure was not kept
    assert calm["state"] == "ok" and calm["alerts"] == []


def test_half_an_answer_is_a_failure(monkeypatch):
    service(monkeypatch, lambda *p: "land", lambda *p: [])
    whole = official._get
    monkeypatch.setattr(official, "_get", lambda path: None if "alerts" in path else whole(path))
    assert warnings_at(41.0, -72.0)["state"] == "failed"


def test_outside_the_country(monkeypatch):
    asked = service(monkeypatch, lambda *p: None, lambda *p: [])
    assert warnings_at(45.5, -73.6)["state"] == "outside" and not any("alerts" in a for a in asked)


def test_answers_are_kept_for_a_while(monkeypatch):
    asked = service(monkeypatch, lambda *p: "land", lambda *p: [])
    warnings_at(41.0, -72.0), warnings_at(41.0, -72.0)
    assert sum("alerts" in a for a in asked) == 1
