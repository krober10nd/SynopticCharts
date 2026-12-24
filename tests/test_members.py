"""Counts must match what was planted, member by member."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from synoptic_charts import members
from synoptic_charts.data.fields import DataFetchError, ServerSlow
from synoptic_charts.members import FEWEST, MEMBERS, agreement, derive, read, save_time, url

CYCLE = datetime(2026, 12, 24, 6)
LEADS = list(range(6, 121, 6))
NEW_YORK = timezone(timedelta(hours=-5))
LAT, LON = np.arange(38, 43.1, 0.25), np.arange(-76, -69.9, 0.25)


def fields(**change):
    base = {"gust": 8, "tmax": 280, "tmin": 276, "2r": 60, "10u": 3, "10v": 4, "tp": 0, "csnow": 0, "cicep": 0, "cfrzr": 0, "crain": 0, "cape": 0}
    return {k: np.full((LAT.size, LON.size), float(v)) for k, v in {**base, **change}.items()}


def value(name, **change):
    return float(derive(fields(**change))[name][0, 0])


def test_precipitation_is_shared_between_its_kinds():
    # Half of the wet time snow, a quarter each freezing rain and sleet, whatever part of the 6 hours was wet.
    mixed = dict(tp=8, csnow=0.2, cfrzr=0.1, cicep=0.1)
    assert [round(value(k, **mixed), 3) for k in ("snow", "ice", "rain")] == [4, 4, 0]
    assert value("rain", tp=8, crain=1) == 8
    # A trace that the model gave no kind.
    assert value("snow", tp=1, tmax=270) == 1 and value("rain", tp=1) == 1


def test_wind_heat_cold_and_storms():
    assert value("gust", gust=22) == pytest.approx(42.8, abs=0.1)
    assert value("gust", gust=2) == pytest.approx(9.7, abs=0.1)  # never less than the wind itself
    assert value("cold", tmin=255.37, **{"10u": 6.7056, "10v": 0}) == pytest.approx((-19 - 32) / 1.8, abs=0.4)  # 0 F and 15 mph feel like -19 F
    assert value("hot", tmax=305.37, **{"2r": 70}) == pytest.approx((106 - 32) / 1.8, abs=0.8)
    assert value("storm", cape=900, tp=5, crain=1) == 1 and value("storm", cape=900) == 0 and value("storm", cape=100, tp=5, crain=1) == 0


def planted(cycle, lead, name):
    """Ten members bring wind on the 25th, in New York; four of those bring snow as well."""
    n, change = MEMBERS.index(name), {}
    if n < 10 and lead == 36:
        change["gust"] = 25
    if n < 4 and lead in (24, 36, 42):
        change.update(tp=1.5, csnow=1)
    return derive(fields(**change)), LAT, LON


def test_members_are_counted_by_day(tmp_path):
    paths = []
    for lead in LEADS:
        paths.append(str(tmp_path / f"members-{lead}.npz"))
        save_time(CYCLE, lead, paths[-1], planted)
    days = agreement(paths, LEADS, CYCLE, 40.9, -73.6, NEW_YORK)
    christmas = days["2026-12-25"]
    assert christmas["of"] == 31 and christmas["ready"] == christmas["total"] == 4
    assert {k: v for k, v in christmas["counts"].items() if v} == {"wind": 10, "snow": 4, "rain": 4}
    assert set(days["2026-12-26"]["counts"].values()) == {0}
    # The snow at 24 h fell around 10 PM on the 24th, New York time, and is too little to count alone.
    assert days["2026-12-24"]["counts"]["snow"] == 0
    late = agreement([*paths[:5], None, *paths[6:]], LEADS, CYCLE, 40.9, -73.6, NEW_YORK)["2026-12-25"]
    assert late["ready"] == 3 and "counts" not in late


def test_what_is_stored_is_close_enough(tmp_path):
    save_time(CYCLE, 6, tmp_path / "m.npz", lambda c, h, n: (derive(fields(gust=20.3, tp=3.3, csnow=1, tmin=250.2, tmax=255)), LAT, LON))
    got, truth = read(str(tmp_path / "m.npz"), 40.0, -72.0)["gep07"], derive(fields(gust=20.3, tp=3.3, csnow=1, tmin=250.2, tmax=255))
    for name, step in members.STEPS.items():
        assert got[name] == pytest.approx(truth[name][0, 0], abs=step / 2 + 1e-6)


def test_missing_members(tmp_path):
    tries = []

    def flaky(cycle, lead, name):
        tries.append(name)
        if name == "gep05" and tries.count(name) == 1:
            raise ServerSlow("hung")  # worth another try
        if name in ("gep10", "gep11"):
            raise DataFetchError("Not available (404)")
        return planted(cycle, lead, name)

    save_time(CYCLE, 36, tmp_path / "m.npz", flaky)
    got = read(str(tmp_path / "m.npz"), 40.9, -73.6)
    assert len(got) == 29 and "gep05" in got and "gep10" not in got and got["gep09"]["gust"] > 40 > got["gep12"]["gust"]

    def poor(cycle, lead, name):
        if MEMBERS.index(name) >= FEWEST - 1:
            raise ServerSlow("hung")
        return planted(cycle, lead, name)

    with pytest.raises(DataFetchError, match="Only 24 of 31"):
        save_time(CYCLE, 24, tmp_path / "n.npz", poor)
    calls = []

    def unpublished(cycle, lead, name):
        calls.append(name)
        raise DataFetchError("Not available (404)")

    with pytest.raises(DataFetchError, match="no data at 24 hours yet"):
        save_time(CYCLE, 24, tmp_path / "n.npz", unpublished)
    assert calls == ["gec00"]  # not 31 times


def test_address():
    text = url(CYCLE, 48, "gep03")
    assert "gefs.20261224%2F06%2Fatmos%2Fpgrb2sp25&file=gep03.t06z.pgrb2s.0p25.f048" in text and "toplat=54&leftlon=229&rightlon=299&bottomlat=20" in text
