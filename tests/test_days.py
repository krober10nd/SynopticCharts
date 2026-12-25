"""Scoring the day view: reading an airport's day, and counting what was right."""

import importlib.util
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("days", Path(__file__).parent.parent / "evaluation" / "days.py")
days = importlib.util.module_from_spec(spec)
spec.loader.exec_module(days)

DAY = date(2025, 1, 10)
HEADER = "station,valid,tmpf,relh,sknt,gust,peak_wind_gust,peak_wind_time,p01i,wxcodes\n"


def day_of(changes=None, extra=""):
    """Hourly reports at 51 past, from 1951 local the day before, with some hours changed (UTC times)."""
    text = HEADER
    for h in range(34):
        t = datetime(2025, 1, 10, 0, 51) + timedelta(hours=h)
        row = {"tmpf": "30.0", "relh": "80", "sknt": "10", "gust": "M", "peak": "M", "at": "M", "p01i": "0.00", "wx": "M"}
        row.update((changes or {}).get(h, {}))
        text += f"BOS,{t:%Y-%m-%d %H:%M},{row['tmpf']},{row['relh']},{row['sknt']},{row['gust']},{row['peak']},{row['at']},{row['p01i']},{row['wx']}\n"
    return days.read_reports(text + extra)["BOS"]


def test_a_day_runs_from_local_midnight():
    # 0451 UTC is 11:51 PM the day before; 0451 UTC a day later is still this day.
    seen = days.observed_day(day_of({4: {"tmpf": "60", "p01i": "0.50"}, 28: {"tmpf": "20"}, 29: {"tmpf": "0"}}), DAY, {})
    assert (seen["high"], seen["low"]) == (30, 20) and sum(seen["amounts"].values()) == 0


def test_an_hours_precipitation_is_counted_once():
    special = "BOS,2025-01-10 15:20,30.0,80,10,M,M,M,0.06,-SN\n"
    seen = days.observed_day(day_of({15: {"p01i": "0.10", "wx": "-SN BR"}, 16: {"p01i": "T", "wx": "-SN"}}, special), DAY, {})
    assert seen["amounts"]["snow"] == pytest.approx(2.54) and sum(seen["amounts"].values()) == pytest.approx(2.54)


@pytest.mark.parametrize("codes, celsius, kinds", [
    ("-FZRA BR", -1, {"freezing rain"}), ("RASN", 1, {"rain", "snow"}), ("-PL -SN", -1, {"sleet", "snow"}), ("+TSRA", 20, {"rain"}),
    ("UP", -3, {"snow"}), ("", 5, {"rain"}), ("BLSN -SN", -4, {"snow"}), ("BR FG", 5, {"rain"})])
def test_kinds(codes, celsius, kinds):
    assert days._kinds(codes, celsius) == kinds


def test_peak_wind_belongs_to_its_own_time():
    late = {5: {"peak": "55", "at": "2025-01-10 04:55"}}  # before midnight
    assert days.observed_day(day_of(late), DAY, {})["gust"] == 10
    on_time = {5: {"peak": "55", "at": "2025-01-10 05:20", "gust": "40"}}
    assert "wind" in days.observed_day(day_of(on_time), DAY, {})["icons"]


def test_an_impossible_peak_is_dropped():
    bad = {15: {"peak": "121", "at": "2025-01-10 15:20", "gust": "52"}}
    seen = days.observed_day(day_of(bad), DAY, {})
    assert seen["gust"] == 52 and seen["dropped"] == [121]
    # Thunderstorm gusts do jump like this.
    assert days.observed_day(day_of({15: {**bad[15], "peak": "110", "wx": "+TSRA"}}), DAY, {})["gust"] == 110


def test_official_snowfall_decides_snow():
    light = {15: {"p01i": "0.02", "wx": "SN"}}
    assert "snow" in days.observed_day(day_of(light), DAY, {"snow": 3.0})["icons"]
    assert "snow" not in days.observed_day(day_of(light), DAY, {})["icons"]


def test_the_official_total_is_divided_between_kinds():
    wet = {15: {"p01i": "0.30", "wx": "FZRA"}, 16: {"p01i": "0.10", "wx": "SN"}}
    amounts = days.observed_day(day_of(wet), DAY, {"precip": 0.2})["amounts"]
    assert amounts["freezing rain"] == pytest.approx(0.15 * 25.4) and amounts["snow"] == pytest.approx(0.05 * 25.4)
    # A gauge that caught nothing still leaves the kinds that were reported.
    amounts = days.observed_day(day_of({15: {"wx": "+SN BLSN"}}), DAY, {"precip": 1.0})["amounts"]
    assert amounts["snow"] == pytest.approx(25.4) and sum(amounts.values()) == pytest.approx(25.4)
    assert sum(days.observed_day(day_of(wet), DAY, {"precip": 0.0})["amounts"].values()) == 0


def test_looking_every_3_hours_misses_a_peak():
    # The report at 1951 UTC falls between the looks at 18 and 21 UTC; the one at 2051 is taken for 21 UTC.
    seen = days.observed_day(day_of({19: {"tmpf": "45"}, 20: {"tmpf": "40"}}), DAY, {})
    assert seen["high"] == 45 and seen["looks"] == [40, 30]


def test_a_day_with_gaps_is_left_out():
    assert days.observed_day(day_of({h: {"tmpf": "M"} for h in range(8, 14)}), DAY, {}) is None


def test_scores(tmp_path, capsys):
    def one(icons, gust, snow, high):
        return {"high": high, "low": 20, "gust": gust, "amounts": {"rain": 0, "snow": snow, "sleet": 0, "freezing rain": 0},
                "felt": [-10, 0], "storm": False, "icons": icons}

    def seen(icons, gust, snow, high, snowfall):
        return {**one(icons, gust, snow, high), "snowfall": snowfall, "measured": snow, "dropped": [], "looks": [high, 20], "official": {"high": high, "low": 21, "precip": snow / 25.4, "snow": snowfall}}

    rows = [
        {"day": "2024-02-13", "ahead": 1, "station": "BOS", "forecast": one(["snow", ""], 30, 25.4, 33), "observed": seen(["snow", ""], 45, 12.7, 35, 6.0)},
        {"day": "2024-02-13", "ahead": 1, "station": "PVD", "forecast": one(["snow", ""], 30, 25.4, 33), "observed": seen([""], 20, 0, 35, 0.0)},
        {"day": "2024-12-10", "ahead": 1, "station": "BOS", "forecast": one([""], 10, 0, 33), "observed": seen([""], 10, 0, 30, 0.0)},
    ]
    (tmp_path / "2024-02-13.json").write_text(json.dumps(rows))
    result = days.score(tmp_path)
    storm, plain = result["STORMS", 1], result["ORDINARY", 1]
    assert storm["flags"]["snow"] == {"said": 2, "happened": 1, "both": 1, "said dates": 1, "dates": 1}
    assert storm["flags"]["wind"]["happened"] == 0  # 45 kt, but the icons given here leave it out
    assert storm["errors"]["snowfall"]["bias"] == pytest.approx((4 + 10) / 2) and storm["errors"]["high"]["bias"] == -2
    assert plain["errors"]["high"]["bias"] == 3 and plain["errors"]["gust"]["n"] == 0
    assert "ROW 2024-02-13 1 BOS" in capsys.readouterr().out


def test_days_do_not_overlap():
    assert not set(days.STORMS) & set(days.ORDINARY) and len(days.ORDINARY) == 24
    assert len(set(days.DAYS)) == len(days.DAYS)
