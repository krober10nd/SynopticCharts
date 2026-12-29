"""What a sentence of a discussion is about, when and where, by rule.

Each subject has words that show it, a chart that shows it best, and a measure (see ``evidence``).
A sentence can touch several; the first in ``SUBJECTS`` that it names leads, since the list runs from
the narrow to the broad: "gusts" says more than "low pressure". A sentence with no subject of its own is
read as going on with the one before.
"""

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from .text import Discussion


@dataclass(frozen=True)
class Subject:
    name: str  # on the page
    chart: str  # the map that shows it, or "" where there is none
    words: str
    ask: str = ""  # what to ask the ensemble
    trend: str = ""  # the field of the Trend view
    why: str = ""  # why there is no chart


# Narrow subjects first.
SUBJECTS: Dict[str, Subject] = {
    "severe": Subject("Severe thunderstorm ingredients", "severe",
                      r"supercells?|tornad\w+|large hail|hail|(?:deep.layer |bulk |effective |wind |low.level )+shear|shear|helicity|srh|(?:ml|mu|sb|surface.based )?cape|"
                      r"instability|destabiliz\w+|cap(?:ping)?(?= (?:should|will|may|inversion|erod\w+|holds?|breaks?|is))|\bcin\b|inhibition|"
                      r"severe (?:weather|thunderstorms?|storms?|threat|potential|risk)|lapse rates|damaging winds?", "severe thunderstorm potential", "precip"),
    "band": Subject("Frontogenesis and banding", "frontogenesis", r"frontogen\w+|fgen|deformation|(?:meso(?:scale)?|snow|heavy|heavier|intense|narrow)\s?-?band\w*|banding|banded",
                    "precipitation", "precip"),
    "ice": Subject("Freezing rain and sleet", "surface", r"freezing (?:rain|drizzle)|sleet|ice accretion|ice accumulations?|ice storm|icing|wintry mix|ice pellets", "freezing rain", "precip"),
    "snow": Subject("Snow", "surface", r"snow(?!pack| cover| ?melt)\w*|blizzard\w*|flurr\w+|accumulating", "snow", "precip"),
    "lift": Subject("Rising and sinking air", "ascent",
                    r"ascent|omega|q.?vector\w*|\bqg\b|quasi.geostrophic|[dp]?[cp]va\b|height falls|isentropic (?:lift|ascent|upglide)|upglide|"
                    r"(?:strong|weak|modest|large.scale|synoptic(?:.scale)?|upper.level|dynamic|forced|frontal|ample|enough|sufficient|broad|forcing for|source of|and|or) (?:synoptic |large.scale )?lift\b(?! (?:to|north|out|east))|"
                    r"\blift (?:along|ahead|associated|from|with|over)|forcing|subsidence|sinking air|large.scale descent", "precipitation", "precip"),
    "advection": Subject("Temperature advection", "temperature_advection",
                         r"(?:warm|cold|cool|thermal|temperature)[- ](?:air[- ])?advection|\b[wc]aa\b|overrunning|cold air (?:surge|damming)|(?:850|925) ?(?:mb|hpa) temps?\w*|h85|"
                         r"(?:arctic|colder|cooler|warmer|cold|warm) (?:air ?mass|air)\b", "850 mb temperature", "t850"),
    "wind": Subject("Wind near the ground", "mixing",
                    r"gust\w*|wind advisory|high wind\w*|windy|breezy|blustery|gales?|low.level jet|\bllj\b|mix(?:ing)? down|momentum|sustained winds|winds? (?:will |may |should |to )?(?:remain|increas|pick|diminish|strengthen|eas|peak|gust)\w*|(?:strong\w*|damaging|gusty|brisk) (?:\w+ ){0,3}winds?",
                    "gusts at the ground", "wind10"),
    "trough": Subject("Waves at 500 mb", "waves",
                      r"short ?-?waves?|\bs/w\b|vort(?:icity)?(?: ?max\w*)?|(?:upper|mid|mid/upper|upper/mid|500 ?mb|h5)[-/ ]?(?:level)?s? (?:level )?(?:trough\w*|low|ridg\w+|disturbance|energy|wave|pattern|heights?)|"
                      r"trough\w*(?! of low)|cut-?off low|closed low|longwave|ridg(?:e|es|ing)\b|500 ?mb|height(?:s| rises)\b", "500 mb height", "z500"),
    "front": Subject("Fronts", "temperature_advection",
                     r"(?:cold|warm|stationary|occluded|arctic|pacific|back ?-?door|polar|frontal|surface) (?:front\w*|boundar\w+)|fronts?\b|frontal|fropa|dry ?line|baroclin\w+|warm sector", "850 mb temperature", "t850"),
    "thunder": Subject("Thunderstorms", "severe", r"thunder\w*|\bt-?storms?\b|convecti\w+|lightning|unstable", "instability", "precip"),
    "rain": Subject("Rain and other precipitation", "surface",
                    r"rain\w*|showers?|precip\w*|qpf|\bpops?\b|drizzle|flash flood\w*|excessive|downpours?|(?:dry|benign|quiet|tranquil)[\w, ]{0,12} (?:weather|conditions)|drying out|rain.free|wet(?:ter)?\b", "precipitation", "precip"),
    "temperature": Subject("Temperature at the ground", "surface",
                           r"highs|lows (?:in|will|near|around|from|drop|fall|on|tonight|mainly)|temperatures?|temps|(?:wind|cold) chills?|heat (?:ind\w+|advisory|wave)|apparent|warmth|"
                           r"(?:warmer|cooler|colder|milder|chilly|hot|mild|warming|cooling)\b|freeze|frost|(?:above|below|near|close to) (?:normal|average)|near-normal|(?:\d0s|\d\d degrees)", "temperature at the ground", "t2m"),
    "low": Subject("Surface low", "surface",
                   r"(?:surface|sfc|coastal|parent|secondary|deepening|developing|area of|clipper|triple.point|lee)[- ](?:\w+ )?(?:low|cyclone)\b|low pressure|cyclogenesis|cyclone|nor.?easter|coastal storm|"
                   r"\d{3,4} ?-?(?:mb|hpa|millibars?) (?:\w+ )?low|lows?(?= (?:passes|tracks|moves|deepens|lifts|pressure))|clipper|storm(?: system)?(?= (?:tracks?|moves?|moving|pulls?|lifts?|exits?|departs?|will bring))|storm system|pressure falls",
                   "sea-level pressure", "mslp"),
    "high": Subject("Surface high", "surface", r"high (?:surface )?pressure|surface high|sfc high|anticyclone|surface ridg\w+", "sea-level pressure", "mslp"),
    "moisture": Subject("Moisture", "", r"moisture|precipitable water|\bpwat?s?\b|dew ?points?|atmospheric river|dry air ?mass|humid\w*|dry air", "precipitable water", "precip",
                        why="There is no moisture chart yet. The ensemble does hold precipitable water."),
    "jet": Subject("Upper jet", "", r"(?:upper|polar|subtropical|250|300|200)[- ]?(?:mb |level )?jet\w*|jet (?:streak|max|stream|core)\w*|(?:left|right)[- ](?:exit|entrance)", why="There is no chart above 500 mb yet."),
    "cloud": Subject("Cloud, fog and visibility", "", r"\bfog\w*|clouds?|cloudy|cirrus|stratus|ceilings?|\bcigs?\b|visibilit\w+|\bvsbys?\b|[mvl]*[vi]fr\b|sunny|skies|haze|smoke", why="Cloud and visibility are not on these charts."),
    "sea": Subject("Sea, surf and tides", "", r"\bseas?\b|waves|surf\b|tid(?:e|al)\w*|coastal flood\w*|small craft|\bscas?\b|rip currents?|erosion|swells?|water levels?|surge", why="Seas and tides are not on these charts."),
    "fire": Subject("Fire weather", "", r"fire weather|red flag|relative humidit\w+|\brhs?\b|fuels|critical fire", why="Fire weather is not on these charts."),
    "river": Subject("Rivers", "", r"rivers?|streams?|flood(?:ing| stage| watch| warning)?|snow ?melt|runoff|hydro\w*", why="Rivers are not on these charts."),
}
_RULES = {key: re.compile(r"(?<![A-Za-z])(?:" + s.words + r")", re.I) for key, s in SUBJECTS.items()}
# Sections about one thing: what is left out there, and what leads whatever the order above.
_ONLY = {"aviation": ("cloud",), "marine": ("sea",), "fire": ("fire",), "rivers": ("river",)}
UNSURE = re.compile(r"uncertain\w*|confidence|differ\w*|disagree\w*|spread|depend\w*|timing|remains to be seen|difficult|models? (?:are|is|continue|show)|guidance|ensembles?|solutions?|outliers?|trend\w*", re.I)

# ---------------------------------------------------------------- when

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_DAY = r"(?:mon|tues|wednes|thurs|fri|satur|sun)day|today|tonight|tomorrow|christmas eve|christmas day|christmas|new year.?s eve|new year.?s day"
_PART = r"early morning|pre-?dawn|daybreak|sunrise|morning|midday|noon|afternoon|evening|night|overnight|midnight"
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
# In capitals only, so that "may 10" of "winds may 10 to 15" is no date.
_MONTH = r"(?-i:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_WHEN = re.compile(
    rf"(?:\b(?P<zfrom>\d{{2}})(?:00)?z? ?- ?)?(?P<zulu>\b\d{{2}}(?:00)?z)(?!\s*(?:guidance|runs?|models?|gfs|nam|ecmwf|euro|hrrr|rap|href|refs|ensembles?|soundings?|data|cycles?|tafs?|bufkit|upper))(?:\s+(?P<zday>{_DAY}))?"
    rf"|(?P<half>latter|second|first|last) (?:half|part) of (?:the |this |next |upcoming )*(?P<halfof>weekend|week|work week)"
    rf"|\b(?P<month>{_MONTH})\.? (?P<date>\d{{1,2}})(?:st|nd|rd|th)?(?:\s*(?:-|–|to|through)\s*(?P<last>\d{{1,2}})(?:st|nd|rd|th)?)?(?![\d%/]| ?percent)"
    rf"|(?:\b(?P<end>end of the (?:work ?)?week|(?:rest|remainder) of (?:the|this) (?:work ?)?week|midweek|mid-week|later? (?:this )?week|early next week|late next week|next week(?!end)|next weekend|(?:this |the |upcoming |coming )*weekend"
    rf"|(?:this |the |upcoming |coming )*work ?week|(?<!earlier )(?:this|(?:the )?(?:upcoming|coming)) week))\b"
    rf"|(?:\b(?P<mod>early|late|mid|next|midday) (?:next )?)?\b(?P<day>{_DAY})\b(?:\s*(?:,\s*)?(?P<pmod>early|late|mid to late|mid|early to mid)?\s*(?P<part>{_PART}))?"
    rf"|\b(?:(?P<before>early|later?) )?this (?P<thismod>early |late )?(?P<this>morning|afternoon|evening)s?\b"
    rf"|\b(?P<alone>overnight|this hour|currently(?! (?:in the|forecast|expected))|at this time|right now|next (?P<few>\d|few|several|couple)(?:-\d)?(?: of)? hours|(?:the )?(?:mid to late |early |late |mid )?(?:morning|afternoon|evening|overnight)(?=(?: to| hours|,| and| into| before|\.)))\b", re.I)
_HOURS = {"early morning": (0, 9), "predawn": (3, 7), "pre-dawn": (3, 7), "daybreak": (5, 9), "sunrise": (5, 9), "morning": (6, 12), "midday": (10, 14), "noon": (11, 13),
          "afternoon": (12, 18), "evening": (18, 24), "night": (18, 30), "overnight": (24, 30), "midnight": (23, 25)}
# "Models have been showing" and "a watch has been issued" are about what is to come.
_PAST = re.compile(r"\b(?:has|have) (?:come to an end|ended|been(?! (?:\w+ly )?(?:show|trend|hint|indicat|suggest|advertis|consistent|in \w* ?agreement|issued|posted|added|extended|expanded|upgraded|raised|lowered|increased|adjusted|introduced|included))|moved|pushed|seen|cleared)|\bpushed (?:through|east|south)|\blatest radar|\bradar (?:shows|continues)|\bcurrently\b(?! (?:forecast|expected|expecting|anticipat|have|in the forecast))|\bobserved\b|\bsatellite\b", re.I)


@dataclass
class Span:
    start: datetime  # local clock of the office
    end: datetime
    words: str = ""  # as written; empty where it is taken from the context


def _date(word: str, ref: datetime, following: bool = False) -> datetime:
    """Midnight at the start of a named day, on or after the reference."""
    midnight, word = ref.replace(hour=0, minute=0, second=0, microsecond=0), word.lower().replace("’", "'")
    if word in ("today", "tonight"):
        # Just after midnight, "tonight" is the night going on; "today" is the day about to begin.
        return midnight - timedelta(days=1) if word == "tonight" and ref.hour < 3 else midnight
    if word == "tomorrow":
        return midnight + timedelta(days=1)
    fixed = {"christmas eve": (12, 24), "christmas day": (12, 25), "christmas": (12, 25), "new year's eve": (12, 31), "new years eve": (12, 31),
             "new year's day": (1, 1), "new years day": (1, 1)}.get(word)
    if fixed:
        # The nearest one, so that "the Christmas Eve storm" a few days on is not a year away.
        return min((datetime(ref.year + k, *fixed) for k in (-1, 0, 1)), key=lambda d: abs(d - midnight))
    ahead = (DAYS.index(word) - ref.weekday()) % 7
    return midnight + timedelta(days=ahead + (7 if following and ahead == 0 else 0))


def _hours(day: datetime, first: float, last: float) -> Tuple[datetime, datetime]:
    return day + timedelta(hours=first), day + timedelta(hours=last)


def _narrow(first: float, last: float, mod: Optional[str]) -> Tuple[float, float]:
    third = (last - first) / 3
    return {"early": (first, first + 1.5 * third), "early to mid": (first, last - third), "late": (last - 1.5 * third, last), "mid to late": (first + third, last),
            "mid": (first + third, last - third)}.get((mod or "").strip().lower(), (first, last))


def _one(m: re.Match, ref: datetime, offset: int) -> Tuple[datetime, datetime]:
    g = {k: (v.lower().strip() if v else None) for k, v in m.groupdict().items()}
    week = _date("monday", ref) if ref.weekday() else _date("monday", ref) + timedelta(days=7)  # the next one
    saturday = _date("saturday", ref) if ref.weekday() != 6 else ref.replace(hour=0, minute=0) - timedelta(days=1)
    if g["zulu"]:
        hour = int(g["zulu"][:2]) + offset
        base = _date(g["zday"], ref) if g["zday"] else ref.replace(hour=0, minute=0)
        at = base + timedelta(hours=hour)
        while not g["zday"] and at < ref - timedelta(hours=1):
            at += timedelta(days=1)
        if g["zfrom"]:  # "21-00z" ends on the next day by that clock
            return at - timedelta(hours=(int(g["zulu"][:2]) - int(g["zfrom"])) % 24 or 24), at
        return at - timedelta(hours=1), at + timedelta(hours=1)
    if g["half"]:
        late = g["half"] != "first"
        if g["halfof"] == "weekend":
            return _hours(saturday, 24 if late else 0, 48 if late else 24)
        monday = week - timedelta(days=7)
        return _hours(monday, 72 if late else 0, 120 if late else 72)
    if g["end"]:
        w = g["end"].replace("-", "")
        if w == "next weekend":
            return _hours(saturday, 168, 216)
        if w.endswith("weekend"):
            return _hours(saturday, 0, 48)
        if w == "early next week":
            return _hours(week, 0, 48)
        if w == "late next week":
            return _hours(week, 72, 120)
        if w == "next week":
            return _hours(week, 0, 120)
        this = week - timedelta(days=7)
        if w.endswith(("workweek", "work week")) and not w.startswith(("rest", "remainder", "end")):
            return _hours(week, 0, 120) if ref.weekday() > 4 else (ref, this + timedelta(days=5))
        if w.endswith(("this week", "coming week")) and not w.startswith(("rest", "remainder", "end", "late")):
            return ref, this + timedelta(days=7)
        if w == "midweek":
            wednesday = _date("wednesday", ref)
            return _hours(wednesday, -12, 36)
        if w.startswith(("rest", "remainder")):
            return ref, this + timedelta(days=5)
        friday = this + timedelta(days=4) if ref.weekday() <= 4 else this + timedelta(days=11)
        return _hours(friday, -12 if w.startswith("late") else 0, 24)
    if g["day"]:
        day, part = _date(g["day"], ref, g["mod"] == "next"), g["part"]
        if g["day"] == "tonight":
            return _hours(day, *_narrow(18, 30, g["mod"]))
        if part:
            return _hours(day, *_narrow(*_HOURS[part], g["mod"] if g["mod"] != "next" else None or g["pmod"]))
        if g["day"] == "today":
            return max(ref, day + timedelta(hours=6)), day + timedelta(hours=18 if ref.hour < 17 else 24)
        return _hours(day, *{"early": (0, 10), "late": (15, 24), "mid": (9, 15), "midday": (10, 14)}.get(g["mod"] or "", (0, 24)))
    midnight = ref.replace(hour=0, minute=0, second=0, microsecond=0)
    if g["month"]:
        month, first = _MONTHS.index(g["month"][:3]) + 1, int(g["date"])
        try:  # the nearest such date, whatever the year
            day = min((datetime(ref.year + k, month, first) for k in (-1, 0, 1)), key=lambda d: abs(d - midnight))
        except ValueError:  # "Feb 31"
            return midnight - timedelta(days=30), midnight - timedelta(days=29)
        days = int(g["last"]) - first if g["last"] else 0
        return _hours(day, 0, 24 * (days + 1 if 0 <= days < 31 else 1))
    if g["this"]:
        mod = (g["before"] or g["thismod"] or "").strip().replace("later", "late")
        if g["this"] == "morning" and mod == "early":  # before dawn too, which is when many are written
            return _hours(midnight, *_HOURS["early morning"])
        return _hours(midnight, *_narrow(*_HOURS[g["this"]], mod))
    words = g["alone"]
    if "hours" in words and words.startswith("next"):
        count = int(g["few"]) if g["few"].isdigit() else {"few": 4, "couple": 2, "several": 6}[g["few"]]
        return ref, ref + timedelta(hours=count + 1)
    if words == "overnight":
        return _hours(midnight - timedelta(days=ref.hour < 4), 24, 30)
    for part in ("morning", "afternoon", "evening"):
        if part in words:
            first, last = _narrow(*_HOURS[part], next((w for w in ("mid to late", "early", "late", "mid") if w in words), None))
            day = midnight + timedelta(days=1) if midnight + timedelta(hours=last) <= ref else midnight
            return _hours(day, first, last)
    return ref, ref + timedelta(hours=1)


def find_time(text: str, ref: datetime, offset: int = 0) -> Optional[Span]:
    """The time a sentence speaks of, by the office's clock: from the first time named to the last.

    Args:
        ref: When it was written.
        offset: Hours of that clock from UTC, for times given in "Z".
    """
    found = [(m, *_one(m, ref, offset)) for m in _WHEN.finditer(text)]
    # A holiday gone by names a past storm, and one far ahead is beyond any forecast.
    found = [f for f in found if ref - timedelta(hours=36) < f[2] and f[1] < ref + timedelta(days=12)]
    if not found:
        return None
    # A part of a day named right after another day belongs to that day: "Saturday afternoon to early evening hours".
    for k in range(1, len(found)):
        m, start, end = found[k]
        if m["alone"] and any(p in m["alone"].lower() for p in ("morning", "afternoon", "evening")) and found[k - 1][0]["day"]:
            day = found[k - 1][1].replace(hour=0, minute=0)
            shift = day - start.replace(hour=0, minute=0)
            found[k] = (m, start + shift, end + shift)
    # Days run forward: in "Friday through Wednesday" the Wednesday is the one after.
    for k in range(1, len(found)):
        m, start, end = found[k]
        between = text[found[k - 1][0].end(): m.start()]
        if (m["day"] or "").lower() in DAYS and start < found[k - 1][1] and re.fullmatch(r"\s*(?:,\s*)?(?:and )?(?:on )?(?:through|thru|into|to|until|-)\s+(?:the )?(?:next )?", between, re.I):
            found[k] = (m, start + timedelta(days=7), end + timedelta(days=7))
    start = min(f[1] for f in found)
    # "Through tonight" and "until Friday" begin now.
    first = found[0][0]
    ahead = text[: first.start()]
    if len(found) == 1 and re.search(r"\b(?:through|until|thru|into)\s+(?:the\s+)?$", ahead, re.I) and not re.search(
            r"\b(?:mov|push|pass|sweep|slid|track|com|swing|progress|cross|work|press|roll|dig)\w*\s+(?:on )?through\s+(?:the\s+)?$", ahead, re.I):
        start = min(start, max(ref, start - timedelta(days=7)))
    words = first[0] if len(found) == 1 else text[first.start(): found[-1][0].end()] if found[-1][0].end() - first.start() < 60 else first[0]
    return Span(start, max(f[2] for f in found), words.strip(" ,."))


# ---------------------------------------------------------------- where

# Middle and reach (km) of areas that discussions name. Rough on purpose: they say where to look for a feature.
AREAS = {
    "great lakes": (44.5, -84.5, 550), "upper great lakes": (46.5, -87, 400), "lower great lakes": (42.8, -81, 350), "ohio valley": (39, -84.5, 400), "tennessee valley": (35.6, -86.5, 300),
    "mississippi valley": (37, -90.3, 600), "upper mississippi valley": (44, -91.5, 400), "mid mississippi valley": (38.8, -90.6, 300), "lower mississippi valley": (33, -91, 350),
    "missouri valley": (42, -96.5, 450), "mid-atlantic": (39, -76.5, 350), "mid atlantic": (39, -76.5, 350), "new england": (43.7, -71.3, 350), "northern new england": (45, -70.3, 280), "southern new england": (41.9, -71.7, 180),
    "northeast": (42.5, -74, 550), "southeast": (33, -83, 650), "carolinas": (34.7, -79.6, 350), "gulf coast": (30, -90, 700), "northern gulf": (29, -89, 450), "gulf of mexico": (26.5, -90, 700), "gulf of america": (26.5, -90, 700),
    "florida panhandle": (30.5, -86, 220), "florida peninsula": (28, -81.7, 350), "appalachians": (37.5, -80.8, 500), "central appalachians": (38.6, -80, 300), "southern appalachians": (35.6, -83, 250),
    "central plains": (40, -99, 500), "northern plains": (46.5, -100, 550), "southern plains": (34, -99, 500), "high plains": (39.5, -102.5, 600), "plains": (39.5, -99, 850), "midwest": (41.5, -90, 650),
    "upper midwest": (45, -92, 450), "rockies": (41, -108, 750), "northern rockies": (46, -112, 450), "central rockies": (39.8, -106.5, 350), "southern rockies": (36.2, -105.7, 300), "four corners": (37, -109, 300),
    "great basin": (39.8, -116, 450), "desert southwest": (33.5, -112.5, 450), "southwest": (34.5, -110, 600), "intermountain west": (41, -113, 600), "pacific northwest": (46, -121, 500), "west coast": (40, -122.5, 900),
    "southern california": (34, -117.8, 300), "northern california": (40, -122, 300), "central california": (36.8, -120, 250), "baja": (29.5, -114.5, 400), "sierra": (38, -119.5, 250), "cascades": (45.5, -121.8, 400), "gulf of alaska": (54, -140, 900),
    "ne pacific": (46, -131, 900), "northeast pacific": (46, -131, 900), "northeastern pacific": (46, -131, 900), "eastern pacific": (36, -128, 900), "british columbia": (53, -124, 500), "alberta": (53.5, -114.5, 400), "saskatchewan": (52.5, -106, 400),
    "manitoba": (52.5, -98, 400), "ontario": (47.5, -83, 600), "quebec": (47.5, -73, 500), "maritimes": (46, -64, 450), "nova scotia": (45, -63, 300), "hudson bay": (53, -83, 600), "eastern canada": (48, -72, 700), "canadian prairies": (52.5, -106, 800),
    "western atlantic": (36, -70, 700), "bermuda": (32.3, -64.8, 400), "delmarva": (38.5, -75.5, 150), "chesapeake bay": (38, -76.2, 170), "long island": (40.8, -73, 120), "cape cod": (41.7, -70.2, 100), "outer banks": (35.4, -75.6, 150), "cape hatteras": (35.2, -75.5, 200),
    "arklatex": (32.9, -93.8, 200), "ozarks": (36.6, -92.8, 230), "texas panhandle": (35.4, -101.4, 200), "panhandles": (36.2, -101, 250), "big bend": (29.8, -103, 200), "permian basin": (31.9, -102.2, 200), "rio grande": (28.5, -99.5, 350),
    "mid-south": (35, -90, 300), "deep south": (32, -88, 500), "ks/ne": (39.9, -98.5, 300), "corn belt": (41.5, -91, 500), "puget sound": (47.6, -122.4, 130), "olympic peninsula": (47.8, -123.8, 130), "haida gwaii": (53.2, -131.5, 350),
    "adirondacks": (44.1, -74.2, 130), "catskills": (42.1, -74.4, 90), "hudson valley": (42, -73.9, 130), "lake erie": (42.2, -81.2, 220), "lake ontario": (43.6, -77.8, 180), "lake michigan": (43.9, -87, 260), "lake superior": (47.7, -87.5, 320), "lake huron": (44.8, -82.4, 220),
}
STATES = {
    "alabama": (32.8, -86.8), "arizona": (34.3, -111.7), "arkansas": (34.8, -92.4), "california": (37.2, -119.5), "colorado": (39, -105.5), "connecticut": (41.6, -72.7), "delaware": (39, -75.5), "florida": (28.6, -82.4),
    "georgia": (32.6, -83.4), "idaho": (44.4, -114.6), "illinois": (40, -89.2), "indiana": (39.9, -86.3), "iowa": (42, -93.5), "kansas": (38.5, -98.4), "kentucky": (37.5, -85.3), "louisiana": (31, -92), "maine": (45.3, -69.2),
    "maryland": (39, -76.8), "massachusetts": (42.3, -71.8), "michigan": (44.3, -85.4), "minnesota": (46.3, -94.3), "mississippi": (32.7, -89.7), "missouri": (38.4, -92.5), "montana": (47, -109.6), "nebraska": (41.5, -99.8), "nevada": (39.3, -116.6),
    "new hampshire": (43.7, -71.6), "new jersey": (40.2, -74.7), "new mexico": (34.4, -106.1), "new york": (42.9, -75.5), "north carolina": (35.5, -79.4), "north dakota": (47.4, -100.5), "ohio": (40.3, -82.8), "oklahoma": (35.6, -97.5),
    "oregon": (43.9, -120.6), "pennsylvania": (40.9, -77.8), "rhode island": (41.7, -71.6), "south carolina": (33.9, -80.9), "south dakota": (44.4, -100.2), "tennessee": (35.9, -86.4), "texas": (31.5, -99.3), "utah": (39.3, -111.7),
    "vermont": (44.1, -72.7), "virginia": (37.5, -78.8), "washington": (47.4, -120.4), "west virginia": (38.6, -80.6), "wisconsin": (44.6, -90), "wyoming": (43, -107.5),
}
_AREA = re.compile(r"(?<![A-Za-z])(?:(?P<side>northern|southern|eastern|western|central|northwest(?:ern)?|northeast(?:ern)?|southwest(?:ern)?|southeast(?:ern)?|interior|coastal|upstate)\s+(?:and \w+ )?)?(?P<name>"
                   + "|".join(sorted((re.escape(k) for k in [*AREAS, *STATES]), key=len, reverse=True)) + r")(?![A-Za-z])", re.I)
_SIDES = {"northern": (1, 0), "southern": (-1, 0), "eastern": (0, 1), "western": (0, -1), "northwest": (1, -1), "northeast": (1, 1), "southwest": (-1, -1), "southeast": (-1, 1)}
_LOCAL = re.compile(r"\b(?:the|our) (?:region|area|cwa|forecast area|local area|terminals|metro)\b|\boverhead\b|\blocally\b", re.I)


@dataclass
class Where:
    lat: float
    lon: float
    km: float
    words: str  # as written; empty for the office's own area


def find_places(text: str) -> List[Where]:
    """Areas a sentence names, in order."""
    out = []
    for m in _AREA.finditer(text):
        name, side = m["name"].lower(), (m["side"] or "").lower()
        whole = f"{side} {name}"
        if whole in AREAS:
            lat, lon, km = AREAS[whole]
        elif name in AREAS:
            lat, lon, km = AREAS[name]
        else:
            # "Northwest" and "Southwest" alone are regions, but a state name in lower case is not a place.
            if not m["name"][0].isupper():
                continue
            lat, lon = STATES[name]
            km = 90 if name in ("rhode island", "delaware", "connecticut", "new jersey") else 330 if name in ("texas", "california", "montana") else 220
        if side and whole not in AREAS:
            up, right = next((v for k, v in _SIDES.items() if side.startswith(k)), (0, 0))
            lat, lon, km = lat + up * km / 222, lon + right * km / 170, km * 0.65
        if name in ("northeast", "southeast", "southwest", "plains", "midwest", "rockies") and not m["name"][0].isupper():
            continue  # "northeast of the region" is a direction
        out.append(Where(round(lat, 2), round(lon, 2), km, m[0]))
    return out


# ---------------------------------------------------------------- numbers that can be held against the models

_SPREAD = r"(\d+(?:\.\d+)?)(?:\s*(?:-|–|to)\s*(\d+(?:\.\d+)?))?"
_GUSTS = re.compile(rf"gust\w*[^.;\d]{{0,40}}?\b(?:(?:to|of|near|up to|between|around|from|exceeding|above|over)\s+)?(?:around |near |about |up to |between |as high as )?{_SPREAD}\s*(mph|kt|kts|knots)|{_SPREAD}\s*(mph|kt|kts|knots)\s+(?:wind )?gusts", re.I)
_INCHES = re.compile(rf"{_SPREAD}\s*(?:inch\w*|in\.|\")(?:\s+(?:of|per))?", re.I)
_DEGREES = re.compile(r"\b(lower|low to mid|mid to upper|mid to high|low to upper|low|mid|middle|upper|high)?(?:\s*(?:and|to)\s*(?:the )?)?\s*(?:the )?(-?\d0)s(?:\s+to\s+(?:the )?(low|lower|mid|upper)?\s*(?:the )?(\d0)s)?", re.I)
_PRESSURE = re.compile(r"\b(9[2-9]\d|10[0-4]\d) ?-?(?:mb|hpa|millibars?)\b|\bsub[- ](9\d0)\b", re.I)
_ENERGY = re.compile(rf"{_SPREAD}\s*j ?/ ?kg", re.I)
_SHEAR = re.compile(rf"(?:shear[^.;]{{0,40}}?{_SPREAD}\s*(?:kt|kts|knots))|{_SPREAD}\s*(?:kt|kts|knots) of (?:\w+[- ])*shear", re.I)
_THIRD = {"low": (0, 3), "lower": (0, 3), "low to mid": (0, 6), "mid": (4, 6), "middle": (4, 6), "mid to upper": (4, 9), "mid to high": (4, 9), "upper": (7, 9), "high": (7, 9), "low to upper": (0, 9), "": (0, 9)}


def find_claim(text: str, subject: str) -> Optional[dict]:
    """A number in the sentence that the subject's measure can be held against, in the page's units."""
    def pair(*found):
        numbers = [float(x) for x in found if x is not None]
        return min(numbers), max(numbers)

    if subject in ("wind", "severe") and (m := _GUSTS.search(text)) and (subject == "wind" or "gust" in text.lower()):
        a, b, unit = (m[1], m[2], m[3]) if m[3] else (m[4], m[5], m[6])
        low, high = (v * (0.868976 if unit.lower() == "mph" else 1) for v in pair(a, b))
        return {"of": "gust", "low": low, "high": high, "unit": "kt", "words": m[0]}
    if subject == "severe" and (m := _ENERGY.search(text)):
        low, high = pair(m[1], m[2])
        return {"of": "cape", "low": low, "high": high, "unit": "J/kg", "words": m[0]}
    if subject == "severe" and (m := _SHEAR.search(text)):
        low, high = pair(m[1], m[2], m[3], m[4])
        return {"of": "shear", "low": low, "high": high, "unit": "kt", "words": m[0]}
    if subject in ("rain", "snow", "ice", "band") and (m := _INCHES.search(text)) and "per hour" not in text[m.end(): m.end() + 12]:
        low, high = pair(m[1], m[2])
        if subject == "snow" or (subject == "band" and "snow" in text.lower()):
            return {"of": "snow", "low": low * 2.54, "high": high * 2.54, "unit": "mm", "words": m[0]}  # as liquid, 10 to 1
        return {"of": "ice" if subject == "ice" else "rain", "low": low * 25.4, "high": high * 25.4, "unit": "mm", "words": m[0]}
    if subject == "temperature" and (m := _DEGREES.search(text)) and int(m[2]) <= 110:
        first = (m[1] or "").lower()
        low = int(m[2]) + _THIRD[first][0]
        high = (int(m[4]) + _THIRD[(m[3] or "").lower()][1]) if m[4] else int(m[2]) + _THIRD[first][1]
        cold = re.search(r"\blows\b|overnight|low temp|morning temp|tonight|chill", text, re.I) and not re.search(r"\bhighs?\b(?! (?:clouds?|pressure))", text, re.I)
        return {"of": "low" if cold else "high", "low": (low - 32) / 1.8, "high": (high - 32) / 1.8, "unit": "°C", "words": m[0].strip()}
    if subject == "low" and (m := _PRESSURE.search(text)):
        value = float(m[1] or m[2])
        return {"of": "center", "low": value - (10 if m[2] else 0), "high": value, "unit": "hPa", "words": m[0]}
    return None


# ---------------------------------------------------------------- the whole discussion


@dataclass
class Passage:
    """One sentence, and what it was taken to mean."""

    section: int
    paragraph: int
    sentence: int
    text: str
    subjects: List[str]  # the leading one first; empty if none was recognized here or before it
    start: datetime  # UTC
    end: datetime
    when: str  # the words for the time, or "" if taken from the context
    places: List[Where] = field(default_factory=list)
    claim: Optional[dict] = None
    unsure: bool = False  # it speaks of uncertainty or of differences between models
    past: bool = False
    follows: bool = False  # its subject comes from the sentence before


def find_subjects(text: str, kind: str = "weather") -> List[str]:
    """Subjects in a sentence, the leading one first."""
    text = re.sub(r"\b[A-Z][\w’]+ Ridges?\b|\bRiver Valleys?\b", " ", text)  # names of places: the Blue Ridge is no ridge aloft
    found = [key for key, rule in _RULES.items() if rule.search(text)]
    if "snow" in found and re.search(r"snow (?:levels?|melt|pack|cover)", text, re.I) and not re.search(r"(?:inch|accumul|shower|heavy|light|new) ?\w* ?snow|snow (?:shower|accumul|total|amount)", text, re.I):
        found.remove("snow")
    # "Surface low" also reads as a front's "surface boundary" does not; "upper low" is not a surface low.
    if "low" in found and "trough" in found and re.search(r"(?:upper|closed|cut-?off|mid)[-/ ]?(?:level)? low", text, re.I) and not re.search(r"surface|sfc|low pressure", text, re.I):
        found.remove("low")
    if "river" in found and "rain" in found and not re.search(r"\brivers?|streams?\b", text, re.I):
        found.remove("river")
    # Of the parts of the pattern, the one named first leads: a low that drags a front is about the low.
    places = [k for k, key in enumerate(found) if key in ("trough", "front", "low", "high")]
    for k, key in zip(places, sorted((found[k] for k in places), key=lambda key: _RULES[key].search(text).start())):
        found[k] = key
    for own in _ONLY.get(kind, ()):
        if own in found:
            found.remove(own)
            found.insert(0, own)
    return found


def link(discussion: Discussion) -> List[Passage]:
    """Read every sentence of prose."""
    out: List[Passage] = []
    offset = timedelta(hours=discussion.offset)
    issued = (discussion.issued or datetime(1970, 1, 1)) + offset
    for s, section in enumerate(discussion.sections):
        ref = section.issued + offset if section.issued else issued
        span = find_time(section.span or section.title, ref, discussion.offset)
        default = Span(span.start, span.end) if span else Span(ref, ref + timedelta(hours=30))
        if span and re.match(r"\s*(?:through|until)\b", section.span, re.I):
            default.start = ref
        for p, paragraph in enumerate(section.paragraphs):
            if not paragraph.prose or section.kind in ("headlines", "table", "records"):
                continue
            headed = find_time(paragraph.heading, ref, discussion.offset) if paragraph.heading else None
            time, subjects = Span(headed.start, headed.end) if headed else default, find_subjects(paragraph.heading, section.kind)
            for n, sentence in enumerate(paragraph.sentences):
                if not re.search(r"[a-z]{3}", sentence):
                    continue  # the forecaster's initials or number
                own = find_subjects(sentence, section.kind)
                said = find_time(sentence, ref, discussion.offset)
                past = bool(_PAST.search(sentence)) and not re.search(r"\bwill\b|\bexpected\b", sentence, re.I)
                if past and said and said.start > ref + timedelta(hours=1):
                    said = None  # "pushed through late Monday" is the Monday gone by: the present shows what it left
                if said:
                    # "Continuing into next week" goes on from the time under discussion, if that is still ahead.
                    if said.start <= ref and time.start < said.end and re.search(r"\binto\b", sentence, re.I) and time.start > ref:
                        said.start = time.start
                    time = said
                heading_leads = subjects and n == 0 and paragraph.heading and subjects[0] in own
                now = [subjects[0], *(k for k in own if k != subjects[0])] if heading_leads else own or subjects
                start, end = (ref, ref + timedelta(hours=1)) if past and not said else (time.start, time.end)
                out.append(Passage(
                    s, p, n, sentence, now, start - offset, max(end, start + timedelta(hours=1)) - offset, said.words if said else "",
                    find_places(sentence), next((c for c in (find_claim(sentence, k) for k in now) if c), None), bool(UNSURE.search(sentence)), past, not own and bool(now)))
                if own:
                    subjects = own
    return out
