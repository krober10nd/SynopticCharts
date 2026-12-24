"""Days must say what was planted: the kind of precipitation, the hour, and the cause."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from synoptic_charts.daily import (
    Moment, bearing, clock, days_at, direction, feels_like, precipitation_kind, profile_temperature, read_moment, wet_bulb,
)
from synoptic_charts.frames import save
from synoptic_charts.mixing import LEVELS, make_columns, saturation_vapor_pressure
from test_explain import with_mixing

CYCLE = datetime(2026, 12, 24)
NEW_YORK = timezone(timedelta(hours=-5))
LEADS = list(range(0, 121, 3))
QUIET = {"ascent": 0.0, "q_vector": 0.0, "waves": 0.0, "temperature_advection": 0.0, "frontogenesis": 0.0}


@pytest.mark.parametrize("model, ps", [("GFS", 1022.0), ("GFS", 868.0), ("ECMWF", 995.0)])
def test_temperature_comes_back_from_a_stored_profile(model, ps):
    p = np.array(sorted(LEVELS[model], reverse=True), dtype=float)
    kelvin = 275 - 38 * np.log(1000 / p) + 6 * (np.abs(p - 850) < 60)
    rh = np.linspace(98, 55, p.size)
    vapor = rh / 100 * saturation_vapor_pressure(kelvin)
    q = 0.622 * vapor / (p - 0.378 * vapor)
    e = 0.9 * saturation_vapor_pressure(271.0)
    surface = {"pressure": np.full((1, 1), ps * 100), "temperature": np.full((1, 1), 271.0),
               "q": np.full((1, 1), 0.622 * e / (ps - 0.378 * e)), "u": np.zeros((1, 1)), "v": np.zeros((1, 1))}

    def tall(x):
        return x[:, None, None]

    c = make_columns([40.0], [-75.0], list(p), tall(p * 0), tall(kelvin), tall(q), tall(p * 0), tall(p * 0), surface)
    got, pressure = profile_temperature(model, c.height[:, 0, 0], c.theta_v[:, 0, 0], c.humidity[:, 0, 0])
    assert pressure[0] == pytest.approx(ps, abs=0.3) and got[0] == pytest.approx(271.0, abs=0.05)
    above = np.isfinite(c.height[1:, 0, 0])
    np.testing.assert_allclose(got[1:][above], kelvin[above], atol=0.05)


Z = np.array([10, 200, 500, 900, 1400, 2000, 3000.0])


@pytest.mark.parametrize("celsius, kind", [
    ([-3, -4, -5, -6, -8, -12, -18], "snow"),
    ([8, 7, 5, 3, 0.5, -4, -10], "rain"),
    ([0.6, -0.5, -2, -4, -7, -11, -17], "snow"),  # too shallow to melt it
    ([-1, -1, 1, 4, 3, -2, -8], "freezing rain"),
    ([-6, -8, -8, -4, 3, -2, -8], "sleet"),
    ([4, 2, -1, 2, 3, -2, -8], "rain"),  # melts again near the ground
    ([1.2, 0.4, -1, 2, 3, -2, -8], "rain"),  # freezes on nothing: the surface is above freezing
    ([0.6, -7, -8, -4, 3, -2, -8], "sleet"),  # already frozen when it gets there
    ([-2, -3, -2, 0.2, -1, -5, -10], "snow"),  # a warm layer that hardly melts anything
])
def test_kind_of_precipitation(celsius, kind):
    assert precipitation_kind(Z, np.array(celsius, dtype=float)) == kind


def test_levels_below_ground_are_ignored():
    z, t = Z.copy(), np.array([-3, 30, -5, -6, -8, -12, -18.0])
    z[1] = np.nan
    assert precipitation_kind(z, t) == "snow"


def test_published_values():
    assert wet_bulb(20.0, 50.0) == pytest.approx(13.7, abs=0.1)  # Stull's own example
    assert feels_like(-17.78, 15 / 1.15078, 50) == pytest.approx((-19 - 32) / 1.8, abs=0.4)  # National Weather Service charts
    assert feels_like(32.22, 5, 70) == pytest.approx((106 - 32) / 1.8, abs=0.6)
    assert feels_like(15.0, 20, 50) == pytest.approx(15.0)
    assert [direction(bearing(40, -75, *p)) for p in ((45, -75), (40, -70), (35, -80), (42, -78))] == ["north", "east", "southwest", "northwest"]
    assert [clock(datetime(2026, 1, 1, h)) for h in (0, 1, 12, 16)] == ["midnight", "1 AM", "noon", "4 PM"]


def make(change, metric=False, missing=(), leads=LEADS):
    """Days from invented times; ``change(hours, moment)`` alters a quiet one."""
    def read(path, lat, lon):
        lead = int(path)
        m = dict(lead=lead, valid=CYCLE + timedelta(hours=lead), temperature=5.0, feels=5.0, wind=8.0, gust=12.0, jet=20.0,
                 cloud=0.1, cape=0.0, precipitation=0.0, hours=3 if lead else 0, kind="rain", advection=0.0, dynamics=dict(QUIET), sinking=0.0, parts=(0.0, 0.0), systems=[])
        change(lead, m)
        return Moment(**m)

    return days_at([None if t in missing else str(t) for t in leads], leads, CYCLE, 40.9, -73.6, metric, NEW_YORK, read)


def on(days, date):
    return next(d for d in days if d["date"] == date)


def test_a_quiet_week():
    days = make(lambda h, m: m.update(temperature=5 + 5 * np.sin((h - 14) * np.pi / 12), systems=[("H", 310.0, 268.0, 1031.6)]))
    assert [d["date"][-2:] for d in days] == ["24", "25", "26", "27", "28"]  # one stray time on the 23rd is not a day
    friday = on(days, "2026-12-25")
    assert friday["icon"] == "sun" and friday["also"] == "" and friday["panel"] == "surface" and not friday["partial"]
    assert friday["wet"] == "" and friday["gust"] is None
    assert friday["text"].startswith("Mostly clear and dry. A 1032 hPa high is closest at") and "310 km to the west" in friday["text"]
    # 3 PM in New York is 20 UTC, between the times at 18 and 21 UTC.
    assert friday["lead"] in (42, 45)


def test_precipitation_belongs_to_the_day_it_fell():
    """Three hours ending at local midnight are the end of that day."""
    days = make(lambda h, m: m.update(precipitation=5.0 if h == 29 else 0.0), leads=list(range(2, 60, 3)))  # 5 UTC is midnight
    assert on(days, "2026-12-24")["wet"] and not on(days, "2026-12-25")["wet"]


def snow_to_rain(h, m):
    if 33 <= h <= 45:
        m.update(precipitation=4.0, kind="snow" if h <= 36 else "rain", cloud=1.0)
        m.update(dynamics={**QUIET, "ascent": 15.0, "q_vector": 15.0, "waves": 6.0}, parts=(12.0, 8.0))
        m["systems"] = [("L", 100.0 + 20 * abs(h - 42), 135.0, 988.0)]
    if h == 39:
        m.update(precipitation=7.0)
    if h == 42:
        m.update(gust=44.0)


def test_a_storm_day_says_what_when_and_why():
    day = on(make(snow_to_rain), "2026-12-25")
    assert day["icon"] == "snow" and day["also"] == "wind"
    text = day["text"]
    assert text.startswith("Snow, then rain between 1 AM and 4 PM, a total of 0.9 in, with roughly 3 in of snow at 10 to 1.")
    assert "Gusts near 44 kt around 1 PM." in text
    assert "A 988 hPa low is closest at 1 PM, 100 km to the southeast." in text
    assert "the large-scale flow makes the air rise, from cyclonic vorticity advection increasing with height and warm advection together" in text
    assert "Q-vector" not in text  # the same forcing again, not another reason
    # The chart opens on the heaviest of the snow, on the map that explains it.
    assert day["panel"] == "ascent" and day["lead"] in (33, 36) and day["trend"] == "precip"
    assert "a total of 23 mm, with roughly 8 cm" in on(make(snow_to_rain, metric=True), "2026-12-25")["text"]


@pytest.mark.parametrize("change, icon, panel", [
    (dict(precipitation=0.2, kind="freezing rain"), "ice", "surface"),
    (dict(precipitation=5.0), "downpour", "surface"),
    (dict(precipitation=2.0, cape=1500.0), "storm", "surface"),
    (dict(gust=55.0, jet=62.0), "wind", "mixing"),
    (dict(feels=-30.0, temperature=-20.0, wind=15.0), "cold", "temperature_advection"),
    (dict(feels=41.0, temperature=35.0), "hot", "temperature_advection"),
    (dict(precipitation=0.3), "rain", "surface"),
    (dict(cloud=0.9), "cloud", "surface"),
])
def test_the_icon_is_what_affects_people_most(change, icon, panel):
    day = on(make(lambda h, m: m.update(change)), "2026-12-25")
    assert (day["icon"], day["panel"]) == (icon, panel)
    assert day["hazard"] == (icon not in ("rain", "cloud"))
    assert day["text"] and "nan" not in day["text"] and "  " not in day["text"]


def test_a_blurb_names_the_kind_it_means():
    text = on(make(snow_to_rain), "2026-12-25")["text"]
    assert "When snow is heaviest, around" in text

    def sleet_after(h, m):  # the lift is over by the time it turns to sleet
        if 33 <= h <= 45:
            m.update(precipitation=9.0 if h == 36 else 3.0, kind="sleet" if h >= 42 else "rain")
            if h <= 39:
                m.update(dynamics={**QUIET, "ascent": 15.0}, parts=(20.0, -8.0))

    day = on(make(sleet_after), "2026-12-25")
    assert day["icon"] == "ice" and day["lead"] == 36 and day["panel"] == "ascent"
    assert "When rain is heaviest, around 7 AM, the large-scale flow makes the air rise, mostly from cyclonic vorticity advection increasing with height, with temperature advection working against it." in day["text"]


def test_no_cause_is_claimed_without_one():
    text = on(make(lambda h, m: m.update(precipitation=3.0)), "2026-12-25")["text"]
    assert "does little to lift the air" in text and "low is" not in text


def test_sinking_air_on_a_dry_day():
    day = on(make(lambda h, m: m.update(sinking=9.0)), "2026-12-25")
    assert "makes the air sink" in day["text"] and day["panel"] == "ascent"
    assert "sink" not in on(make(lambda h, m: m.update(sinking=9.0, precipitation=2.0)), "2026-12-25")["text"]


def test_bands_from_a_front():
    day = on(make(lambda h, m: m.update(precipitation=2.0, kind="snow", dynamics={**QUIET, "frontogenesis": 2.0})), "2026-12-25")
    assert "frontogenesis at 850 mb can lift the air in bands" in day["text"] and day["panel"] == "frontogenesis"


def test_cold_that_is_arriving_and_cold_in_place():
    def cold(rate):
        return lambda h, m: m.update(feels=-30.0, temperature=-20.0, advection=rate)

    assert "Cold advection at 850 mb has averaged 6.0 K per 6 hours" in on(make(cold(-6.0)), "2026-12-26")["text"]
    assert "already in place" in on(make(cold(0.1)), "2026-12-26")["text"]


def test_distant_days_say_so():
    storm = make(lambda h, m: m.update(precipitation=5.0))
    assert "details will change" in on(storm, "2026-12-28")["text"] and "details will change" not in on(storm, "2026-12-25")["text"]
    assert "details will change" not in on(make(lambda h, m: None), "2026-12-28")["text"]


def test_a_day_waits_until_all_its_times_are_ready():
    day = on(make(lambda h, m: None, missing=(36,)), "2026-12-25")
    assert day["ready"] == 7 and day["total"] == 8 and "icon" not in day


def test_reading_a_stored_time(tmp_path, monkeypatch):
    path = tmp_path / "gfs-2026122200-48.npz"
    storm = with_mixing()
    save(storm, path, {"extent": [-100.0, -50.0, 25.0, 57.0]})
    monkeypatch.setitem(LEVELS, storm.model, LEVELS["GFS"][:9])  # it has nine levels above ground
    m = read_moment(str(path), 41.0, -72.0)
    grid = storm.grid
    i, j = np.argmin(abs(grid.lat - 41)), np.argmin(abs(grid.lon + 72))
    assert m.gust == pytest.approx(max(storm.mixed.wind[i, j], 0) * 1.943844, abs=0.2) and m.jet > 50
    assert m.precipitation == pytest.approx(storm.surface.precipitation[i, j], abs=0.01) and m.hours == 3
    q = next(p for p in storm.panels if p.spec.key == "ascent")
    assert 0 < m.dynamics["ascent"] < np.nanmax(q.result.total) * 1e18
    assert sum(m.parts) >= 0.99 * m.dynamics["ascent"]  # the parts add up, where it is strongest
    assert m.advection < m.dynamics["temperature_advection"]  # an average, and the stronger parts
    assert m.cloud > 0.9  # its air is at 97 percent humidity
    low = min(km for kind, km, _, _ in m.systems if kind == "L")
    assert low < 600
    assert read_moment(str(path), 41.0, -72.0) is m  # kept
