"""Airport readings, and what they say of a model's error around them."""

import gzip
from datetime import datetime, timedelta

import numpy as np
import pytest

from synoptic_charts import below
from synoptic_charts import radar as R
from synoptic_charts.data import airports as A
from synoptic_charts.exceptions import DataFetchError

NOW = datetime(2026, 12, 25, 21, 0)
HEAD = "raw_text,station_id,observation_time,latitude,longitude,temp_c,dewpoint_c,wind_dir_degrees,metar_type,elevation_m"
FILE = "\n".join(["No errors", "5 results", HEAD,
                  '"METAR KAAA, 252053Z",KAAA,2026-12-25T20:53:00.000Z,40.90,-73.60,2.2,-3.9,70,METAR,20',
                  "SPECI KAAA,KAAA,2026-12-25T20:58:00.000Z,40.90,-73.60,1.7,-2.8,70,SPECI,20",
                  "METAR KBBB,KBBB,2026-12-25T19:00:00.000Z,41.90,-73.60,2.2,-3.9,70,METAR,20",  # too old
                  "METAR KQEW,KQEW,2026-12-25T20:53:00.000Z,-99.99,-99.99,-8,-16,280,METAR,9999",  # nowhere
                  "METAR KCCC,KCCC,2026-12-25T20:53:00.000Z,39.70,-105.00,5,,70,METAR,1650",  # no dew point
                  "METAR KDDD,KDDD,2026-12-25T20:53:00.000Z,39.70,-104.70,10,-5,70,METAR,1650"])


def test_the_newest_reading_of_each_airport_is_used(monkeypatch):
    monkeypatch.setattr(A, "_read", lambda url, timeout=60: gzip.compress(FILE.encode()))
    r = A.newest(NOW)
    assert len(r) == 2 and r.celsius.tolist() == [1.7, 10.0]
    assert r.wet[0] == pytest.approx(0.0, abs=0.15)
    # Thinner air at 1650 m gives a lower wet bulb than at sea level.
    low = A.make_readings([(40.0, -80.0, 0, NOW, 10, -5)], NOW)
    assert r.wet[1] < low.wet[0] - 0.2


def test_no_minus_zero():
    assert R.degrees(-3) == "31°F (0°C)" and R.degrees(-15) == "29°F (−2°C)"


def test_useless_replies_are_refused(monkeypatch):
    monkeypatch.setattr(A, "_read", lambda url, timeout=60: gzip.compress(b"<html>busy</html>"))
    with pytest.raises(DataFetchError):
        A.newest(NOW)
    with pytest.raises(DataFetchError):
        A.make_readings([(40.0, -80.0, 0, NOW - timedelta(hours=3), 10, -5)], NOW)


def field(lat, lon):
    return np.stack([1.5 * np.sin(np.radians(12 * lat)) + 1, np.cos(np.radians(9 * lon))], axis=-1)


def test_neighbors_recover_a_smooth_error_and_one_bad_sensor_is_dropped():
    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(36, 44, 900), rng.uniform(-90, -78, 900)
    off = field(lat, lon)
    off[5] += 9
    good = A.sensible(lat, lon, off)
    assert not good[5] and good.mean() > 0.99
    inner = (lat > 37) & (lat < 43) & (lon > -89) & (lon < -79)
    said = A.spread(lat[good], lon[good], off[good], lat, lon, but_itself=True)
    assert np.abs(said - field(lat, lon))[inner].max() < 0.45
    # The airport itself is left out, or not.
    alone = A.spread(np.array([40.0]), np.array([-80.0]), np.array([[2.0, 1.0]]), np.array([40.0, 30.0]), np.array([-80.0, -80.0]))
    np.testing.assert_allclose(alone, [[2 / 1.1, 1 / 1.1], [0, 0]], atol=1e-9)
    assert not A.spread(np.array([40.0]), np.array([-80.0]), np.array([[2.0, 1.0]]), np.array([40.0]), np.array([-80.0]), but_itself=True).any()


def test_a_model_too_warm_everywhere_is_brought_down_and_the_correction_fades():
    shape = (R.CHANCE_LAT.size, R.CHANCE_LON.size)
    zero = np.zeros(shape, np.float32)
    columns = [below.Column(zero, zero, zero, np.stack([zero + 90, zero, zero, zero + t]), np.stack([zero + 20, zero, zero, zero + t - 2])) for t in (3.0, 5.0)]
    b = R.Below(NOW, [NOW - timedelta(hours=1), NOW + timedelta(hours=1)], columns)
    la, lo = (a.ravel() for a in np.meshgrid(np.arange(36, 44, 0.4), np.arange(-90, -78, 0.4), indexing="ij"))
    n = len(la)
    # Halfway in time the model has 4 and 2 C; airports read 2.5 and 1.
    r = A.Readings(la, lo, np.full(n, np.datetime64(NOW, "s")), np.full(n, 2.5), np.full(n, 1.0))
    judged = b.judged_by(r)
    assert judged.airports == (n, NOW) and b.off is None and b.airports_say(0) is None
    i, j = int((40 - 20) / 0.08), int((-84 + 130) / 0.08)
    np.testing.assert_allclose(judged.airports_say(0)[:, i, j], [-1.5, -1.0], atol=0.12)
    np.testing.assert_allclose(judged.airports_say(540), 0.5 * judged.airports_say(300), atol=1e-6)
    assert not judged.airports_say(720).any()
    assert np.nanmax(below.chance_of_ice(b.at(NOW), judged.airports_say(0))) > np.nanmax(below.chance_of_ice(b.at(NOW), judged.off * 0))
