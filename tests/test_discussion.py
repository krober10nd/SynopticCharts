"""Discussions as offices really write them, and evidence planted where it must be found."""

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from synoptic_charts.app import Library, make_handler, recent_cycles
from synoptic_charts.daily import Units
from synoptic_charts.discussion import offices
from synoptic_charts.discussion.desk import Desk, for_page
from synoptic_charts.discussion.evidence import (
    MEASURES, SUBJECT_MEASURE, SYSTEMS, Found, Members, Runs, System, describe_trend, find_all, find_evidence, hold_against, pick_system, read_members,
)
from synoptic_charts.discussion.link import AREAS, STATES, SUBJECTS, Where, find_claim, find_places, find_subjects, find_time, link
from synoptic_charts.discussion.text import parse, split_sentences
from synoptic_charts.frames import save
from synoptic_charts.uncertainty import pack, write_ask_page
from test_explain import with_mixing
from test_uncertainty import ensemble

SAMPLES = Path(__file__).parent / "discussions"
read = lambda name: parse((SAMPLES / f"{name}.txt").read_text())  # noqa: E731
TUESDAY = datetime(2026, 12, 29, 8, 16)


# ---------------------------------------------------------------- the text


def test_all_offices_are_there():
    assert len(offices()) == 122 and sum(o.charted for o in offices().values()) == 116
    okx = offices()["OKX"]
    assert (okx.name, okx.state) == ("New York", "NY") and abs(okx.lat - 40.9) < 0.2


@pytest.mark.parametrize("name, titles, issued, offset", [
    ("okx", ["What has changed", "Key messages", "Discussion", "Key message 1", "Key message 2", "Aviation"], datetime(2026, 12, 29, 13, 16), -5),
    ("fwd", ["Key messages", "Short term", "Long term", "Aviation"], datetime(2026, 12, 29, 11, 34), -6),
    ("sew", ["Synopsis", "Short term", "Long term", "Marine"], datetime(2026, 12, 29, 11), -8),
    ("lwx", ["Key messages", "Discussion", "Aviation"], datetime(2026, 12, 29, 15, 30), -5),
    ("made_up_severe", ["Near term", "Short term", "Long term"], datetime(2026, 5, 6, 19, 30), -5),
])
def test_sections_of_each_layout(name, titles, issued, offset):
    d = read(name)
    assert [s.title for s in d.sections][: len(titles)] == titles and (d.issued, d.offset) == (issued, offset)
    assert d.sections[-1].kind == "headlines" and not d.sections[-1].paragraphs[0].prose


@pytest.mark.parametrize("name", ["okx", "fwd", "sew", "lwx", "made_up_severe"])
def test_nothing_is_left_out(name):
    """Every word between the first title and the end is somewhere on the page."""
    raw = (SAMPLES / f"{name}.txt").read_text().split("$$")[0]
    raw = raw[re.search(r"^\.[A-Z]", raw, re.M).start():]
    d = read(name)
    kept = " ".join(f"{s.title} {s.span} " + " ".join(p.heading + " " + (" ".join(p.sentences) if p.prose else p.text) for p in s.paragraphs) for s in d.sections)
    words = lambda t: set(re.findall(r"[a-z]{4,}", t.lower()))  # noqa: E731
    assert words(raw) - words(kept) <= {"issued"} | ({"watches", "warnings", "advisories"} if name else set())


def test_a_section_can_have_its_own_time():
    d = read("fwd")
    assert d.sections[1].issued == datetime(2026, 12, 29, 6, 22) and d.sections[1].span == "Tonight through Wednesday"


def test_sentences():
    assert split_sentences("Rain in the U.S. Virgin Islands. Highs near 0.5 in. Lows fall.") == ["Rain in the U.S. Virgin Islands.", "Highs near 0.5 in.", "Lows fall."]
    p = read("sew").sections[1].paragraphs[1]
    assert p.heading == "Wind" and p.sentences[0].startswith("The strongest winds")


def test_key_messages_inside_a_paragraph():
    first, *_, last, _ = read("lwx").sections[1].paragraphs
    assert first.heading == "Key message 1" and first.sentences[0].startswith("Another round")
    assert last.heading == "Key message 2" and not read("lwx").sections[0].paragraphs[0].text.startswith("1)")


def test_text_without_titles_is_still_read():
    d = parse("AFDXXX\n\nArea Forecast Discussion\nNational Weather Service Nowhere\n100 PM EDT Mon Jul 6 2026\n\nThunderstorms develop this afternoon with gusts to 60 mph.\n\n$$\n")
    assert [s.title for s in d.sections] == ["Discussion"] and link(d)[0].subjects[0] in ("wind", "thunder")
    assert parse("").sections == [] or not link(parse(""))


# ---------------------------------------------------------------- what, when and where


@pytest.mark.parametrize("text, first", [
    ("A shortwave trough ejects from the Four Corners.", "trough"),
    ("Strong upper level low digs into the Plains.", "trough"),
    ("Low pressure tracks along the coast.", "low"),
    ("A deepening surface low will drag a Pacific front east.", "low"),
    ("A Pacific front follows the surface low.", "front"),
    ("High pressure builds in from the Great Lakes.", "high"),
    ("Strong forcing for ascent overspreads the region.", "lift"),
    ("Isentropic lift increases overnight.", "lift"),
    ("Warm air advection continues aloft.", "advection"),
    ("Frontogenesis supports a heavy snow band.", "band"),
    ("Northwest gusts of 40 to 50 mph.", "wind"),
    ("MLCAPE near 2000 J/kg with 50 kt of deep layer shear.", "severe"),
    ("Scattered thunderstorms are possible.", "thunder"),
    ("Snow accumulations of 3 to 5 inches.", "snow"),
    ("A period of freezing rain before the change to rain.", "ice"),
    ("Rainfall of 1 to 2 inches.", "rain"),
    ("Highs in the upper 60s.", "temperature"),
    ("Patchy dense fog.", "cloud"),
    ("Seas build to 12 ft.", "sea"),
    ("High surface pressure builds overhead.", "high"),
    ("This likely brings dry, benign weather.", "rain"),
    ("Winds will remain elevated.", "wind"),
])
def test_what_a_sentence_is_about(text, first):
    assert find_subjects(text)[0] == first, find_subjects(text)


@pytest.mark.parametrize("text, absent", [
    ("The low will lift to the northeast.", "lift"), ("Surface winds turn southwest.", "sea"), ("Snow levels fall to 3000 ft.", "snow"), ("An upper low spins overhead.", "low"),
    ("Lows fall into the 20s over the Blue Ridge.", "trough"), ("Rain spreads up the Ohio River Valley.", "river"),
])
def test_words_that_look_alike(text, absent):
    assert absent not in find_subjects(text)


@pytest.mark.parametrize("text, start, end", [
    ("tonight", (29, 18), (30, 6)),
    ("late tonight into early Wednesday", (30, 0), (30, 10)),
    ("this afternoon", (29, 12), (29, 18)),
    ("Wednesday night", (30, 18), (31, 6)),
    ("late Saturday night into Sunday", (34, 0), (35, 0)),
    ("the latter half of the upcoming weekend", (34, 0), (35, 0)),
    ("through tonight", (29, 8), (30, 6)),
    ("A cold front moves through Thursday morning", (31, 6), (31, 12)),
    ("Friday through Wednesday", (32, 0), (38, 0)),
    ("early next week", (35, 0), (37, 0)),
    ("New Year’s Day", (32, 0), (33, 0)),
    ("after 18Z", (29, 12), (29, 14)),
    ("by 06Z Wednesday", (30, 0), (30, 2)),
    ("between 21-00z", (29, 16), (29, 19)),
    ("next week and into next weekend", (35, 0), (42, 0)),
    ("the next few hours", (29, 8), (29, 13)),
    ("Saturday afternoon to early evening hours", (33, 12), (33, 21)),
    ("Quiet through the upcoming workweek", (29, 8), (33, 0)),
    ("the rest of the work week", (29, 8), (33, 0)),
    ("showers this week", (29, 8), (35, 0)),
    ("later this week", (31, 12), (33, 0)),
    ("fog early this morning", (29, 0), (29, 9)),
    ("late this afternoon", (29, 15), (29, 18)),
    ("the outlook for Jan 3-7th", (34, 0), (39, 0)),
    ("rain on December 31st", (31, 0), (32, 0)),
])
def test_when(text, start, end):
    """Given as day of December and hour, by the clock of an office in the East, written on a Tuesday morning."""
    span = find_time(text, TUESDAY, -5)
    at = lambda day, hour: datetime(2026, 12, 1) + timedelta(days=day - 1, hours=hour)  # noqa: E731
    assert abs(span.start - at(*start)) <= timedelta(hours=1) and abs(span.end - at(*end)) <= timedelta(hours=1), (span.start, span.end)


def test_days_gone_by_are_not_taken_for_days_to_come():
    assert find_time("impacts from the Christmas Eve storm", TUESDAY) is None and find_time("the Fourth of July", TUESDAY) is None
    late = find_time("Waves today will be lower than during the Christmas Eve storm", TUESDAY)
    assert late.end == datetime(2026, 12, 29, 18)
    front = next(p for p in link(read("fwd")) if "pushed through" in p.text)
    assert front.past and front.start == datetime(2026, 12, 29, 6, 22)  # the present, as it was written
    for name in ("okx", "fwd", "sew", "lwx", "made_up_severe"):
        assert all(timedelta(0) < p.end - p.start < timedelta(days=14) for p in link(read(name)))


def written(*sentences, section="LONG TERM /Friday through Tuesday/"):
    """Sentences as an office would send them on Tuesday morning."""
    return link(parse("Area Forecast Discussion\nNational Weather Service New York NY\n816 AM EST Tue Dec 29 2026\n\n." + section + "...\n" + "\n".join(sentences) + "\n\n&&\n\n$$\n"))


def test_what_models_have_been_showing_is_still_ahead():
    shown, gone = written("Models have been showing stronger winds by Saturday.", "The rain has ended and the front has moved offshore.")
    assert not shown.past and shown.start == datetime(2027, 1, 2, 5) and gone.past
    assert not written("A wind advisory has been issued for Thursday.")[0].past


def test_continuing_into_next_week_goes_on_from_the_time_under_discussion():
    _, later = written("Rain arrives Sunday.", "Active weather may continue well into next week.")
    assert later.start == datetime(2027, 1, 3, 5) and later.end > datetime(2027, 1, 8)
    now, = written("Dry weather lasts into Thursday.", section="SHORT TERM")
    assert now.start == datetime(2026, 12, 29, 13, 16)  # nothing later was spoken of, so from now


def test_no_time_is_made_up():
    for text in ("winds may 10 to 15 mph", "similar to October 2021", "the storm of 10/26/2021", "warm for this time of year", "rain earlier this week"):
        assert find_time(text, TUESDAY) is None, text
    assert find_time("Gusts of 40 mph.", TUESDAY) is None
    assert find_time("The latest 00z guidance shows snow.", TUESDAY, -5) is None  # a model run, not a time
    # Written just after midnight, tonight is the night going on; before dawn it is the one to come.
    assert find_time("tonight", datetime(2026, 12, 29, 0, 22)).end == datetime(2026, 12, 29, 6)
    assert find_time("tonight", datetime(2026, 12, 29, 3, 0)).start == datetime(2026, 12, 29, 18)


def test_where():
    names = lambda text: [w.words for w in find_places(text)]  # noqa: E731
    assert names("low over the Ohio Valley moves to southern New England") == ["Ohio Valley", "southern New England"]
    assert names("a 990 mb low northeast of the region") == [] and names("the Southwest") == ["Southwest"]
    west, whole = find_places("western Washington")[0], find_places("Washington")[0]
    assert west.lon < whole.lon and west.km < whole.km
    for lat, lon, km in AREAS.values():
        assert 24 <= lat <= 56 and -145 <= lon <= -60 and 80 <= km <= 1000
    assert len(STATES) == 48


@pytest.mark.parametrize("text, subject, of, low, high", [
    ("gusts to 45-50 mph in these areas", "wind", "gust", 39.1, 43.4),
    ("gusts of 20-25 kt this morning", "wind", "gust", 20, 25),
    ("WNW-NW wind gusts 20-25 kt.", "wind", "gust", 20, 25),
    ("Highs in the mid 40s to low 50s", "temperature", "high", (44 - 32) / 1.8, (53 - 32) / 1.8),
    ("Overnight lows in the upper 20s", "temperature", "low", (27 - 32) / 1.8, (29 - 32) / 1.8),
    ("1.5 to 2.5 inches of rain", "rain", "rain", 38.1, 63.5),
    ("Snow of 3 to 5 inches", "snow", "snow", 7.62, 12.7),
    ("MUCAPE of 1000 to 1500 J/kg", "severe", "cape", 1000, 1500),
    ("bulk shear of 40 to 50 kt", "severe", "shear", 40, 50),
    ("A 990 mb low", "low", "center", 990, 990),
])
def test_numbers(text, subject, of, low, high):
    claim = find_claim(text, subject)
    assert claim["of"] == of and (claim["low"], claim["high"]) == pytest.approx((low, high), abs=0.1)


def test_a_sentence_goes_on_with_the_one_before():
    passages = link(read("okx"))
    p = next(p for p in passages if p.text.startswith("Some light accumulation"))
    assert p.follows and p.subjects[0] == "snow" and p.when == ""
    severe = link(read("made_up_severe"))
    assert severe[1].start == datetime(2026, 5, 6, 17) and severe[1].claim["of"] == "cape"  # noon in Oklahoma
    ridge = next(p for p in link(read("fwd")) if p.text.startswith("Broad mid/upper ridging"))
    assert ridge.places[0].words == "Southern Plains" and ridge.start == datetime(2026, 12, 30, 21)


def test_every_subject_has_its_chart_or_a_reason():
    from synoptic_charts.explain import SPECS

    maps = {"surface", "mixing", "severe"} | {s.key for s in SPECS}
    for key, s in SUBJECTS.items():
        assert s.chart in maps or (s.chart == "" and s.why.endswith("."))
        assert s.chart == "" or key in SYSTEMS or SUBJECT_MEASURE[key] in MEASURES


# ---------------------------------------------------------------- evidence

CYCLE = datetime(2026, 12, 22)
OFFICE = Where(41.0, -72.0, 200, "")


def stored(folder, model, cycle, lead, wind=1.0):
    """The planted storm of the other tests, as one time of a run."""
    from dataclasses import replace

    from synoptic_charts.explain import Ground

    e = with_mixing()
    e.columns, e.mixed = replace(e.columns, gust=e.columns.gust * wind), replace(e.mixed, wind=e.mixed.wind * wind, jet=e.mixed.jet * wind)
    e.model, e.cycle, e.lead_time = model, cycle, lead
    e.ground = Ground(np.full(e.grid.lat.shape + e.grid.lon.shape, 5.0 + wind), e.surface.precipitation * 0.5, e.surface.precipitation * 0)
    path = folder / f"{model.lower()}-{cycle:%Y%m%d%H}-{lead}.npz"
    save(e, path, {"extent": [-100.0, -50.0, 25.0, 57.0]})
    return path


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("runs")
    cycles = {"GFS": [CYCLE - timedelta(hours=6 * k) for k in range(3)], "ECMWF": [CYCLE]}
    for k, cycle in enumerate(cycles["GFS"]):
        for t in (45, 48):
            stored(folder, "GFS", cycle, t + 6 * k, 1 - 0.1 * k)
    stored(folder, "ECMWF", CYCLE, 48)

    def ready(key):
        path = folder / f"{key}.npz"
        return str(path) if path.exists() else None

    return Runs(ready, cycles, {m: list(range(0, 121, 3)) for m in cycles})


@pytest.fixture(scope="module")
def members():
    fields, lat, lon = ensemble()
    fields = {(name, lead * 2): v for (name, lead), v in fields.items()}  # 0 and 48 hours
    for lead in (0, 48):
        fields[("gust", lead)] = fields[("wind925", lead)] * 0.9
    return Members(pack(fields, lat, lon, CYCLE, stride=1))


def passage(text, subject=None, **change):
    d = parse(f"AFDOKX\n\n700 PM EST Mon Dec 21 2026\n\n.DISCUSSION...\n{text}\n\n&&\n\n$$\n")
    p = link(d)[0]
    for k, v in {"start": CYCLE + timedelta(hours=44), "end": CYCLE + timedelta(hours=48), **change}.items():
        setattr(p, k, v)
    return p, subject or p.subjects[0]


def test_wind_is_measured_over_the_area_for_each_run(runs, members):
    e = find_evidence(*passage("Gusts of 60 to 70 mph on Thursday."), OFFICE, runs, members)
    assert e["chart"]["panel"] == "mixing" and e["chart"]["view"] == "Mixed down" and e["chart"]["time"].startswith("gfs-2026122200-")
    assert abs(e["focus"]["lat"] - 41) < 1.5 and abs(e["focus"]["lon"] + 72) < 1.5 and "kt" in e["focus"]["label"]
    series = {s["model"]: [p["value"] for p in s["points"]] for s in e["trend"]["series"]}
    assert len(series["GFS"]) == 3 and series["GFS"] == sorted(series["GFS"])  # planted: stronger with every run
    assert "up with every run" in e["trend"]["text"][0] and "only one run" in e["trend"]["text"][1]
    assert e["spread"]["of"] == 31 and len(e["spread"]["values"]) == 31 and e["spread"]["mark"] == pytest.approx([52.1, 60.8], abs=0.1)
    assert e["claim"]["words"].startswith("Gusts of 60") and "GFS" in e["claim"]["text"]
    assert e["ask"] == {"cycle": "2026122200", "text": "What drives the uncertainty in gusts at the ground at 41.0N 72.0W at 48 hours?"}
    assert e["region"]["km"] == 400


def test_a_low_is_found_and_followed(runs, members):
    e = find_evidence(*passage("A surface low passes to the east."), OFFICE, runs, None)
    assert e["chart"]["panel"] == "surface" and "hPa" in e["focus"]["label"] and "of the office" in e["said"]
    assert "little change" in e["trend"]["text"][0] and e["region"].get("km") == 1000
    trough = find_evidence(*passage("The shortwave trough arrives."), OFFICE, runs, members)
    assert trough["chart"]["panel"] == "waves" and abs(trough["focus"]["lon"] + 80) < 4  # where it was planted


def test_a_low_elsewhere_is_not_taken_for_the_one_named(runs):
    e = find_evidence(*passage("Low pressure forms in the lee of the southern Rockies."), OFFICE, runs, None)
    assert e["focus"] is None and "No surface low stands out" in e["said"] and e["chart"]


def test_each_view_of_the_surface_map_keeps_its_own_scale(runs):
    """The temperature's colors once replaced those of precipitation, and painted dry land as wet."""
    from synoptic_charts.app import map_data
    from test_explain import REGION

    panel = map_data(Path(runs.path("GFS", CYCLE, CYCLE + timedelta(hours=48))), "surface", REGION)
    assert [v["name"] for v in panel["views"]] == ["Precipitation", "Snow", "Freezing rain and sleet", "Temperature"]
    assert panel["levels"][0] == 0.25 and panel["units"] == "mm" and "levels" not in panel["views"][0]
    for v in panel["views"]:
        look = {**panel, **v}
        assert len(look["colors"]) == len(look["levels"]) + 1 and look["levels"] == sorted(look["levels"])
        dry = panel["fields"][v["field"]]
        assert dry["data"]


def test_what_has_no_chart_says_so(runs):
    e = find_evidence(*passage("Dense fog is likely."), OFFICE, runs, None)
    assert e["none"] and e["chart"]["background"] and not e["focus"] and not e["trend"] and not e["claim"]


def test_nothing_is_shown_for_times_beyond_the_runs(runs):
    p, subject = passage("Gusts to 60 mph.", start=CYCLE + timedelta(days=9), end=CYCLE + timedelta(days=10))
    assert find_evidence(p, subject, OFFICE, runs, None)["chart"] is None


def test_rain_over_part_of_the_hours_is_not_called_a_total(runs):
    p, subject = passage("Rain, with 1 to 2 inches.", start=CYCLE + timedelta(hours=40), end=CYCLE + timedelta(hours=60))
    e = find_evidence(p, subject, OFFICE, runs, None)
    assert "not ready yet" in e["said"]
    assert len(e["trend"]["series"][0]["points"]) == 1  # the older runs saw other hours


def test_snow_and_temperature_have_their_own_views(runs):
    snow = find_evidence(*passage("Snow, with 1 to 2 inches."), OFFICE, runs, None)
    warm = find_evidence(*passage("Highs in the 40s."), OFFICE, runs, None)
    assert (snow["chart"]["panel"], snow["chart"]["view"]) == ("surface", "Snow") and (warm["chart"]["panel"], warm["chart"]["view"]) == ("surface", "Temperature")
    assert "43°" in warm["said"] and warm["claim"]["verdict"] == "in line"  # 6 degrees Celsius


def test_air_aloft_is_in_degrees_and_ridges_are_ridges(runs):
    front = find_evidence(*passage("A cold front crosses the region."), OFFICE, runs, None)
    values = [p["value"] for s in front["trend"]["series"] for p in s["points"]]
    assert all(-40 < v < 40 for v in values), values  # stored in kelvin
    ridge = find_evidence(*passage("Persistent ridging and southerly low-level flow."), OFFICE, runs, None)
    assert "ridge" in ridge["said"]


def test_pressures_are_held_to_a_few_hectopascals():
    claim = {"low": 990, "high": 990, "words": "990 mb", "of": "center"}
    from dataclasses import replace

    pressure = replace(MEASURES["gust"], unit="hPa", small=4)
    assert hold_against(claim, [found(998)], pressure, Units())["verdict"] == "higher" and hold_against(claim, [found(993)], pressure, Units())["verdict"] == "in line"


def found(value, back=0, lat=40.0, lon=-70.0, kind=None):
    c = CYCLE - timedelta(hours=back)
    return Found("GFS", c, value, CYCLE, "", System(kind, lat, lon, value) if kind else None)


def test_words_for_a_trend():
    say = lambda *values: describe_trend([found(v, 6 * k) for k, v in enumerate(values)], MEASURES["gust"], Units(), "GFS")  # noqa: E731
    assert "little change" in say(40, 41, 40, 39) and "up with every run, from 30 kt 18 hours ago to 45 kt" in say(45, 40, 36, 30)
    assert "down, from" in say(30, 29, 37, 42) or "down with" in say(30, 32, 37, 42)
    assert "back and forth" in say(40, 30, 41, 38)
    low = describe_trend([found(990, 0, 41, -69, "low"), found(996, 18, 40, -72, "low")], None, Units(), "GFS")
    assert "farther east" in low or "farther northeast" in low
    assert "6 hPa lower" in low and "18 hours ago" in low


def test_a_difference_is_not_called_a_mistake():
    claim = {"low": 40, "high": 45, "words": "gusts of 40 to 45 kt", "of": "gust"}
    say = lambda a, b: hold_against(claim, [found(a), Found("ECMWF", CYCLE, b, CYCLE, "")], MEASURES["gust"], Units())["verdict"]  # noqa: E731
    assert [say(42, 38), say(20, 25), say(60, 70), say(20, 70), say(42, 20)] == ["in line", "lower", "higher", "in between", "in line with one"]


def test_the_system_meant_is_the_one_with_that_pressure():
    lows = [System("low", 41, -70, 1004), System("low", 44, -66, 990)]
    near = Where(41, -72, 300, "")
    assert pick_system(lows, "low", near, 990).value == 990
    assert pick_system(lows, "low", near).value in (990, 1004) and pick_system(lows, "high", near) is None


def test_highs_and_ridges_too():
    from test_explain import storm

    fields, lat, lon = storm()
    kinds = {s.kind for s in find_all(lat, lon, fields[("height", 500)] / 10, fields[("mslp", None)])}
    assert {"trough", "ridge"} <= kinds


def test_the_ensemble_comes_back_from_its_page(tmp_path):
    fields, lat, lon = ensemble()
    write_ask_page(pack(fields, lat, lon, CYCLE, stride=1), tmp_path / "ask.html", lines=[])
    m = read_members((tmp_path / "ask.html").read_text())
    assert m.cycle == CYCLE and m.count == 31 and m.nearest(CYCLE + timedelta(hours=20)) == 24 and m.nearest(CYCLE + timedelta(hours=60)) is None
    got = m.values("mslp", 24)
    assert got.shape == (31, lat.size, lon.size) and np.abs(got.mean(axis=0) - fields[("mslp", 24)].mean(axis=0)).max() < 1
    with pytest.raises(ValueError):
        read_members("<p>page</p>")


# ---------------------------------------------------------------- over the web


def service(path):
    if path.startswith("/products?"):
        return {"@graph": [{"issuingOffice": "KOKX", "issuanceTime": "2026-12-29T13:16:00+00:00"}, {"issuingOffice": "KOKX", "issuanceTime": "2026-12-29T07:00:00+00:00"},
                           {"issuingOffice": "KWNO", "issuanceTime": "2026-12-29T07:00:00+00:00"}]}
    if path.endswith("/locations/OKX"):
        return {"@graph": [{"id": "old", "issuanceTime": "2026-12-29T07:00:00+00:00"}, {"id": "new", "issuanceTime": "2026-12-29T13:16:00+00:00"}]}
    if path == "/products/new":
        return {"productText": (SAMPLES / "okx.txt").read_text()}
    if "BOX" in path:
        raise OSError("unreachable")
    return {"@graph": []}


@pytest.fixture
def call(tmp_path):
    with ThreadPoolExecutor(1) as executor:
        library = Library(tmp_path / "library", tmp_path, executor, 1, lambda *a: None)
        library.pause(True)
        cycle = recent_cycles("GFS", datetime.now(timezone.utc).replace(tzinfo=None))[0]
        for lead in range(0, 13, 3):
            library.done.add(stored(library.folder, "GFS", cycle, lead).stem)
        web = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(library, discussions=Desk(service)))
        threading.Thread(target=web.serve_forever, daemon=True).start()

        def get(path):
            c = HTTPConnection("127.0.0.1", web.server_address[1])
            c.request("GET", path)
            r = c.getresponse()
            body = r.read()
            return r.status, json.loads(body) if "json" in r.getheader("Content-Type") else body.decode()

        yield get
        web.shutdown()
        web.server_close()


def test_the_reader_over_the_web(call):
    status, listed = call("/discussion/offices")
    assert status == 200 and len(listed["offices"]) == 122
    assert next(o for o in listed["offices"] if o["code"] == "OKX")["issued"] == "2026-12-29T13:16:00+00:00"
    status, d = call("/discussion/text?office=OKX")
    assert status == 200 and d["id"] == "new" and d["zone"] == "EST" and d["charted"]
    linked = [q["passage"] for s in d["sections"] for p in s["paragraphs"] if p["prose"] for q in p["sentences"]]
    assert sorted(x for x in linked if x is not None) == list(range(len(d["passages"])))
    assert all(len(p["subjects"]) == len(p["names"]) == len(p["charts"]) for p in d["passages"])
    n, subject = next((n, p["subjects"][0]) for n, p in enumerate(d["passages"]) if p["subjects"])
    status, e = call(f"/discussion/evidence?office=OKX&id=new&passage={n}&subject={subject}")
    assert status == 200 and {"chart", "said", "trend", "spread", "waiting", "beyond"} <= set(e)
    status, page = call("/discussion")
    assert status == 200 and "ChartMap" in page and "$mapjs" not in page and "https://" not in page


@pytest.mark.parametrize("path, status", [
    ("/discussion/text?office=XYZ", 400), ("/discussion/text?office=../x", 400), ("/discussion/text?office=ALY", 404), ("/discussion/text?office=BOX", 502),
    ("/discussion/evidence?office=OKX&id=old&passage=0&subject=sea", 400), ("/discussion/evidence?office=OKX&id=new&passage=9999&subject=sea", 400),
    ("/discussion/evidence?office=OKX&id=new&passage=0&subject=nothing", 400),
])
def test_bad_requests_are_told_why(call, path, status):
    got, body = call(path)
    assert got == status and body["message"].endswith(("office", "now", "minute.", "text.", "sentence"))


def test_the_list_works_without_the_service():
    def down(path):
        raise OSError("unreachable")

    listed = Desk(down).latest()
    assert listed["state"] == "failed" and len(listed["offices"]) == 122


def test_an_older_text_stands_while_the_service_is_down(monkeypatch):
    calls = []

    def flaky(path):
        calls.append(path)
        if len(calls) > 2:
            raise OSError("unreachable")
        return service(path)

    desk = Desk(flaky)
    first = desk.get("OKX")
    monkeypatch.setattr("synoptic_charts.discussion.desk.KEEP_S", -1)
    assert desk.get("OKX")[0] == first[0] and len(calls) == 3


def test_times_are_given_by_the_offices_clock():
    d = read("okx")
    page = for_page("OKX", "x", d, link(d))
    p = next(p for p in page["passages"] if p["said"] == "tonight" and p["subjects"][0] == "trough")
    assert p["when"] == "Tue 6 PM to Wed 6 AM"
