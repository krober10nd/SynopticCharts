"""Pairing forecasts with station reports, and scoring them."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from synoptic_charts.check import (
    Comparison,
    Station,
    compare,
    observed_peak,
    observed_temperature,
    parse_reports,
    summarize,
    write_check_page,
)
from synoptic_charts.mixing import KNOTS, Columns, mix

NOON = datetime(2023, 12, 18, 12)
CSV = """station,valid,lon,lat,tmpf,sknt,gust,peak_wind_gust,peak_wind_time
ISP,2023-12-18 10:56,-73.1,40.8,59.0,25.00,38.00,44.00,2023-12-18 10:20
ISP,2023-12-18 11:56,-73.1,40.8,60.8,27.00,41.00,52.00,2023-12-18 11:31
ISP,2023-12-18 12:56,-73.1,40.8,M,20.00,M,M,M
MTP,2023-12-18 11:54,-71.9,41.1,55.4,M,M,M,M
"""


def test_reads_reports_and_peaks_at_their_own_time():
    stations = parse_reports(CSV)
    isp = stations["ISP"]
    assert (isp.lat, isp.lon, len(isp.reports)) == (40.8, -73.1, 3)
    # 52 kt at 11:31 is within 90 minutes of noon; 44 kt at 10:20 is not.
    assert observed_peak(isp, NOON) == 52
    assert observed_temperature(isp, NOON) == pytest.approx(16.0)
    assert observed_temperature(isp, datetime(2023, 12, 18, 13)) is None


def test_too_few_reports_give_no_peak():
    assert observed_peak(parse_reports(CSV)["MTP"], NOON) is None
    assert observed_peak(parse_reports(CSV)["ISP"], NOON + timedelta(hours=9)) is None


def test_unexpected_reply_is_refused():
    with pytest.raises(ValueError, match="Unexpected reply"):
        parse_reports("ERROR: unknown station")


def columns():
    z = np.array([10.0, 100, 300, 500, 700, 1000, 1500, 3200])[:, None, None] * np.ones((1, 3, 4))
    speed = 10 + 25 * np.exp(-(((z - 700) / 350) ** 2))
    zero = np.zeros(z.shape)
    return Columns(np.array([40.5, 40.75, 41.0]), np.array([-73.25, -73.0, -72.75, -72.5]), z,
                   285 + 0.006 * z, speed, zero, zero + 60, zero, gust=np.full((3, 4), 22.0))


def test_comparison_uses_the_observed_temperature_error():
    c = columns()
    row = compare(c, np.full((3, 4), 273.15 + 14.0), parse_reports(CSV)["ISP"], NOON)
    assert (row.observed, row.temperature, row.observed_temperature) == (52, 14.0, 16.0)
    assert row.low == pytest.approx(mix(c).low[1, 1] * KNOTS, abs=0.06)
    assert row.low_corrected == pytest.approx(mix(c, 2.0).low[1, 1] * KNOTS, abs=0.06)
    assert row.low_corrected > row.low and row.gust == pytest.approx(22 * KNOTS, abs=0.06)


def row(observed, low=20.0, high=60.0, jet=60.0, gust=40.0, corrected=30.0, hour=0):
    return Comparison("ISP", NOON + timedelta(hours=hour), low, high, jet, gust, observed, 10.0, 11.0, corrected, high)


def test_scores():
    s = summarize([row(30), row(50, hour=3), row(70, hour=6), row(10, hour=9), row(5, jet=20, hour=12)])
    assert (s["times"], s["tested"], s["inside"], s["above"], s["below"]) == (5, 4, 2, 1, 1)
    assert s["width"] == 40 and s["place"] == 0.5
    assert s["errors"]["gust"] == {"bias": 0.0, "typical": 20.0}


def test_calm_weather_is_not_counted_as_success():
    assert "inside" not in summarize([row(5, jet=20)])


def test_page(tmp_path):
    path = tmp_path / "check.html"
    write_check_page([row(30), row(50, hour=3)], "GFS test", path)
    text = path.read_text(encoding="utf-8")
    assert '"inside": 2' in text and "$data" not in text and "https://" not in text
