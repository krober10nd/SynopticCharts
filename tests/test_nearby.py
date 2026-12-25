"""What happened near a place and time: planted reports must count at the right distance and delay, and no nearer."""

import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))
import nearby as N  # noqa: E402

from synoptic_charts import past  # noqa: E402

DAY = date(2026, 1, 10)
BEGIN = datetime(2026, 1, 10, 5)  # midnight in New York


def reports(change=lambda hour, r: None):
    """Hourly reports at 51 past, from 40 hours before the day to 60 after it begins."""
    out = []
    for hour in range(-40, 60):
        at = BEGIN + timedelta(hours=hour, minutes=-9)
        r = {"time": at, "tmpf": 40.0, "relh": 80.0, "sknt": 10.0, "winds": [(at, 10.0)], "peaks": [], "liquid": 0.0, "codes": ""}
        change(hour, r)
        out.append(r)
    return out


def bits(hazard, change, official=None):
    return N.observed("X", reports(change), official or {}, [DAY])[hazard][0]


@pytest.mark.parametrize("hour, expected", [(12, 0b111), (24, 0b111), (28, 0b110), (-3, 0b110), (35, 0b100), (-10, 0b100), (37, 0), (-13, 0)])
def test_gusts_count_within_the_slack(hour, expected):
    assert N.midnight(DAY) == BEGIN
    assert bits("wind", lambda h, r: r["winds"].append((r["time"], 45.0)) if h == hour else None) == expected
    assert bits("storm", lambda h, r: r.update(codes="+TSRA") if h == hour else None) == expected


def rain(first, last, inches):
    def change(hour, r):
        if first <= hour <= last:
            r.update(liquid=inches, codes="RA")
    return change


def test_amounts_are_never_collected_for_longer_than_a_day():
    # 1.2 inches across midnight belong to one storm, though neither day has an inch.
    assert bits("downpour", rain(-2, 3, 0.2)) == 0b110
    # Steady light rain gives 0.96 in in any 24 hours, however wide the window.
    assert bits("downpour", rain(-40, 60, 0.04)) == 0


def test_a_lone_impossible_peak_is_a_sensor_error():
    def peak(kt):
        return lambda h, r: r["peaks"].append((r["time"], kt)) if h == 5 else None

    assert bits("gale", peak(121.0)) == 0
    assert bits("gale", lambda h, r: (peak(121.0)(h, r), r.update(codes="TS") if h == 6 else None)) == 0b111


def test_official_snowfall_decides():
    snow = lambda h, r: r.update(tmpf=28.0, codes="SN", liquid=0.01) if 5 <= h <= 8 else None  # noqa: E731
    assert bits("snow", snow) == 0  # the gauge caught too little
    assert bits("snow", snow, {"2026-01-10": {"precip": 0.3, "snow": 3.0}}) == 0b111


def test_a_day_with_few_reports_is_unknown():
    few = [r for r in reports() if r["time"].hour % 2]
    assert N.observed("X", few, {}, [DAY])["wind"] == [-1]


def test_grid_points_around_the_airports():
    points, owner, km = N.spots()
    assert np.bincount(owner).min() > 25 and km.max() <= 80 and (np.bincount(owner[km == 0]) == 1).all()
    lat, lon = 90 - points[0] / 4, points[1] / 4 - 360
    for n, at in enumerate(N.STATIONS.values()):
        assert N.distance_km(*at, lat[owner == n], lon[owner == n]).max() <= 80 + 1e-6


def test_the_shipped_archive_only_grows_with_distance_and_time():
    a = past.Archive()
    unknown = 0
    for hazard in past.HAZARDS:
        wide = [a.nearby("seen", hazard, km, h) for km, h in ((0, 0), (0, 6), (40, 6), (80, 6), (80, 12))]
        for x, y in zip(wide, wide[1:]):
            assert not (x > y).any()
        both = np.isfinite(wide[0]) & np.isfinite(a.exactly[hazard])
        unknown += 1 - both.mean()
        # At no distance and no slack it says what the archive always said.
        assert (wide[0] == a.exactly[hazard])[both].mean() > 0.995, hazard
        said = a.nearby("said", hazard, 0, 0)
        assert (said == past.said_so(a.said)[hazard])[np.isfinite(said)].mean() > 0.999, hazard
        assert np.array_equal(a.happened[hazard], a.nearby("seen", hazard, *past.WITHIN), equal_nan=True)
    assert unknown / len(past.HAZARDS) < 0.02


def test_claims_say_how_near():
    a = past.Archive()
    match = past.find(a, "wind", 1, {**{k: 0.0 for k in a.said}, "gust": 42.0, "jet": 55.0}, 350.0)
    assert "followed within 25 miles and 6 hours after" in past.words(a, match, 1)[0]
    assert "within 40 km and 6 hours" in past.words(a, match, 1, metric=True)[0]
