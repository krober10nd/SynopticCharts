"""Draw the README's charts of how far to trust the app.

    python docs/make_charts.py scores docs/images          # radar, trends, wind mixing and tropical cyclones
    python docs/make_charts.py record folder [added.npz]   # the days, and similar past forecasts

``scores`` reads what the scoring printed, kept in ``evaluation/scores``. After scoring again, replace
that text (``python evaluation/radar.py score results > evaluation/scores/radar.txt``) and draw.
``record`` works from the record of past days, and ``.github/workflows/record.yml`` runs it every Monday.
Each chart is written twice, for light and dark pages.
"""

import json
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).parent.parent
SCORES = ROOT / "evaluation" / "scores"
WIDTH = 760
# Three hues that stay apart for color-blind readers, and three steps of one hue for things in order.
THEMES = {
    "light": {"page": "#ffffff", "ink": "#191919", "soft": "#5c5c5c", "grid": "#e7e7e7", "axis": "#b5b5b5",
              "hues": ["#257de0", "#f47230", "#00b894"], "steps": ["#84b9f3", "#257de0", "#0e3d7e"]},
    "dark": {"page": "#0d1117", "ink": "#efefef", "soft": "#a3a8ae", "grid": "#262c34", "axis": "#4a515a",
             "hues": ["#338ced", "#e76624", "#00a888"], "steps": ["#1757ac", "#519ced", "#b6d5f8"]},
}


class Drawing:
    def __init__(self, theme: str, height: float, title: str, under: str = ""):
        self.c, self.height, self.title, self.parts = THEMES[theme], height, title, []
        self.text(16, 30, title, size=18, weight=600)
        for n, line in enumerate(under.split("\n") if under else []):
            self.text(16, 53 + 19 * n, line, soft=True)

    def text(self, x, y, words, size=14, soft=False, at="start", weight=400, turn=False):
        spin = f' transform="rotate(-90 {x:.1f} {y:.1f})"' if turn else ""
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" text-anchor="{at}"'
                          f' fill="{self.c["soft" if soft else "ink"]}"{spin}>{escape(words)}</text>')

    def line(self, points, color, width=2.0, dash=""):
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{extra}/>')

    def dot(self, x, y, color, hollow=False, r=5.0, ring=None):
        """A ring in the page's color keeps dots apart where they meet; one on its own range has none."""
        fill, ring = (self.c["page"], color) if hollow else (color, ring or self.c["page"])
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{ring}" stroke-width="2"/>')

    def legend(self, x, y, entries):
        """Entries are (words, color, "dot", "hollow", "line" or "dash")."""
        for words, color, kind in entries:
            if kind in ("line", "dash"):
                self.line([(x, y - 5), (x + 18, y - 5)], color, 2 if kind == "line" else 1.5, "" if kind == "line" else "5 4")
            else:
                self.dot(x + 9, y - 5, color, kind == "hollow")
            self.text(x + 25, y, words)
            x += 25 + 7.4 * len(words) + 24

    def save(self, folder, name, theme):
        body = "\n".join(self.parts)
        (Path(folder) / f"{name}-{theme}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {self.height}" width="{WIDTH}" height="{self.height}" role="img" aria-label="{escape(self.title)}"'
            f' font-family="system-ui,-apple-system,\'Segoe UI\',Helvetica,Arial,sans-serif">\n'
            f'<rect width="{WIDTH}" height="{self.height}" rx="8" fill="{self.c["page"]}"/>\n{body}\n</svg>\n', encoding="utf-8")


class Panel:
    """A plot area, with grid lines and labels where asked."""

    def __init__(self, d, box, x, y, xticks=(), yticks=(), xname="", yname="", xwords=str, ywords=str):
        self.d, (self.left, self.top, self.right, self.bottom), self.xr, self.yr = d, box, x, y
        for v in yticks:
            d.line([(self.left, self.y(v)), (self.right, self.y(v))], d.c["axis"] if v == 0 else d.c["grid"], 1)
            d.text(self.left - 7, self.y(v) + 5, ywords(v), size=13, soft=True, at="end")
        for v in xticks:
            if not yticks:
                d.line([(self.x(v), self.top), (self.x(v), self.bottom)], d.c["axis"] if v == 0 else d.c["grid"], 1)
            d.text(self.x(v), self.bottom + 18, xwords(v), size=13, soft=True, at="middle")
        if xname:
            d.text((self.left + self.right) / 2, self.bottom + 38, xname, size=13, soft=True, at="middle")
        if yname:
            d.text(self.left - 44, (self.top + self.bottom) / 2, yname, size=13, soft=True, at="middle", turn=True)

    def x(self, v):
        return self.left + (v - self.xr[0]) / (self.xr[1] - self.xr[0]) * (self.right - self.left)

    def y(self, v):
        return self.bottom - (v - self.yr[0]) / (self.yr[1] - self.yr[0]) * (self.bottom - self.top)

    def curve(self, points, color, dots=True, width=2.0, dash=""):
        at = [(self.x(a), self.y(b)) for a, b in points]
        self.d.line(at, color, width, dash)
        for p in at if dots else []:
            self.d.dot(*p, color, r=4.5)


def percent(v) -> str:
    return f"{100 * v:.0f}%"


def spoken(day) -> str:
    return f"{day.day} {day:%B %Y}"


# ---------------------------------------------------------------- from the record of past days

NAMES = {"snow": "Snow, 1 in or more", "ice": "Freezing rain or sleet", "wind": "Gusts of 40 kt", "gale": "Gusts of 50 kt",
         "downpour": "Rain, 1 in or more", "storm": "Thunderstorms", "cold": "Dangerous cold", "hot": "Dangerous heat"}


def draw_days(theme, a, rates, within=(40, 6)):
    top, row = 166, 44
    bottom = top + row * len(NAMES)
    d = Drawing(theme, bottom + 40, f"GFS days against airports, within {within[0]} km and {within[1]} hours",
                f"Every day from {spoken(a.first)} to {spoken(a.last)}: {a.days:,} days, 20 Northeast airports.\nLines: 90% ranges, by storm.")
    blue = d.c["hues"][0]
    d.legend(16, 112, [("1 day ahead", blue, "dot"), ("4 days ahead", blue, "hollow")])
    d.line([(284, 101), (284, 113)], d.c["soft"], 2)
    d.text(294, 112, "Exactly there, that day")
    for n, (kind, words) in enumerate((("right", "Happened, when said"), ("caught", "Said, when it happened"))):
        left = 196 + 286 * n
        p = Panel(d, (left, top, left + 200, bottom), (0, 1), (0, 1), xticks=(0, 0.25, 0.5, 0.75, 1), xwords=percent)
        d.text(left, top - 14, words, weight=600)
        d.text(left + 260, top - 14, "Storms", size=13, soft=True, at="end")
        for r, hazard in enumerate(NAMES):
            middle = top + row * (r + 0.5)
            for ahead, off, hollow in ((1, -8, False), (4, 8, True)):
                share, low, high, *_ = rates[within][hazard][ahead][kind]
                exact = p.x(rates[0, 0][hazard][ahead][kind][0])
                d.line([(exact, middle + off - 5), (exact, middle + off + 5)], d.c["soft"], 2)
                d.line([(p.x(low), middle + off), (p.x(high), middle + off)], blue, 2)
                d.dot(p.x(share), middle + off, blue, hollow, r=4, ring=blue)
            d.text(left + 260, middle + 5, f"{rates[within][hazard][1][kind][3]}", at="end")
            if n == 0:
                d.text(16, middle + 5, NAMES[hazard])
    return d


def draw_wider(theme, rates):
    size, gap, left, first = 134, 48, 54, 162
    d = Drawing(theme, first + 2 * size + 112, "How much a wider net changes the score, 1 day ahead",
                "Dashed: what luck alone would give at that time of year. The gap between is what the forecast adds.")
    colors = {"right": d.c["hues"][0], "caught": d.c["hues"][1]}
    d.legend(16, 82, [("Happened, when said", colors["right"], "line"), ("Said, when it happened", colors["caught"], "line"), ("By luck", d.c["soft"], "dash")])
    d.text(16, 106, "Exact, then within " + ", then ".join(f"{km} km and {hours} hours" for km, hours in list(rates)[1:]) + ".", soft=True)
    for n, hazard in enumerate(NAMES):
        x, y = left + (size + gap) * (n % 4), first + (size + 74) * (n // 4)
        p = Panel(d, (x, y, x + size, y + size), (-0.15, len(rates) - 0.85), (0, 1), xticks=range(len(rates)), yticks=(0, 0.5, 1),
                  xwords=lambda v: "Exact" if v == 0 else f"{list(rates)[v][0]} km", ywords=percent)
        d.text(x, y - 12, NAMES[hazard], weight=600)
        for what, color in colors.items():
            found = [r[hazard][1][what] for r in rates.values()]
            p.curve([(k, f[4]) for k, f in enumerate(found)], color, dots=False, width=1.5, dash="5 4")
            p.curve([(k, f[0]) for k, f in enumerate(found)], color)
    return d


def draw_similar(theme, a, tested):
    shown = [h for h in NAMES if h != "gale" and tested.get(h, {}).get("bands")]
    size, gap, left, first = 134, 48, 54, 170
    d = Drawing(theme, first + 2 * size + 134, "Rates from similar past forecasts, against how often it then happened",
                f"Forecasts from January 2025 to {a.last:%B %Y}, compared only with forecasts from before 2025.\nHappened: within 40 km and 6 hours.")
    blue = d.c["hues"][0]
    d.legend(16, 102, [("10 storms or more, with 90% range", blue, "dot"), ("Fewer", blue, "hollow"), ("Perfect", d.c["soft"], "dash")])
    for n, hazard in enumerate(shown):
        x, y = left + (size + gap) * (n % 4), first + (size + 92) * (n // 4)
        p = Panel(d, (x, y, x + size, y + size), (0, 1), (0, 1), xticks=(0, 0.5, 1), yticks=(0, 0.5, 1), xwords=percent, ywords=percent)
        d.text(x, y - 28, NAMES[hazard], weight=600)
        d.text(x, y - 10, f"{tested[hazard]['storms']} storms", size=13, soft=True)
        p.curve([(0, 0), (1, 1)], d.c["soft"], dots=False, width=1.5, dash="5 4")
        for said, came, low, high, storms in tested[hazard]["bands"]:
            if storms >= 10:
                d.line([(p.x(said), p.y(low)), (p.x(said), p.y(high))], blue, 2)
            d.dot(p.x(said), p.y(came), blue, storms < 10, r=4, ring=blue)
    x, y = left + (size + gap) * 3, first + size + 92
    for k, words in enumerate(("Across: the rate", "the app would give.", "Up: how often it", "then happened.", "Above the line, it", "happened more often", "than said.")):
        d.text(x, y + 8 + 20 * k, words, soft=True)
    return d


def record(folder, added=None):
    sys.path[:0] = [str(ROOT / "evaluation"), str(ROOT)]
    import similar
    from synoptic_charts.past import Archive

    a = Archive(added=added)
    rates, tested = similar.rates(a), similar.test(a)
    write(folder, {"days": lambda t: draw_days(t, a, rates), "wider": lambda t: draw_wider(t, rates), "similar": lambda t: draw_similar(t, a, tested)})


# ---------------------------------------------------------------- from printed scores


def read_radar(text: str) -> dict:
    out = {"dates": int(re.search(r"'test': (\d+)", text)[1]), "overlap": {}, "said": {}}
    for level, name, row in re.findall(r"ROW test (\d+) dBZ overlap +(.+?)  +(1 h .*)", text):
        out["overlap"][int(level), name] = [(int(h), float(v)) for h, v in re.findall(r"(\d+) h ([\d.]+)", row)]
    for level, hours, pairs in re.findall(r"ROW test (\d+) dBZ (\d+) h: skill .*percent said/happened (.*)", text):
        out["said"][int(level), int(hours)] = [(int(a) / 100, int(b) / 100) for a, b in (p.split("/") for p in pairs.split())]
    return out


def draw_radar(theme, found):
    d = Drawing(theme, 404, "Radar forecasts, against what radar then showed", f"{found['dates']} past dates over the lower 48, fixed in advance and kept for testing.")
    bottom, (blue, orange, aqua) = 344, d.c["hues"]
    lines = [("Blend (used)", "blend", blue), ("Echoes carried along", "carried", orange), ("HRRR", "HRRR", aqua)]
    d.text(66, 98, "Where echoes will be", weight=600)
    p = Panel(d, (66, 116, 322, bottom), (0, 12), (0, 0.5), xticks=(0, 2, 4, 6, 8, 10, 12), yticks=(0, 0.1, 0.2, 0.3, 0.4, 0.5), ywords=lambda v: f"{v:.1f}",
              xname="Hours ahead", yname="Overlap of 20 dBZ areas")
    for _, name, color in reversed(lines):
        p.curve(found["overlap"][20, name], color)
    for n, (words, _, color) in enumerate(lines):
        d.legend(140, 138 + 21 * n, [(words, color, "line")])
    hours, left, size = (1, 3, 8), 396, 158
    d.text(left, 98, "How often a chance came true", weight=600)
    d.legend(left, 124, [("1 hour", d.c["steps"][0], "line"), ("3 hours", d.c["steps"][1], "line"), ("8 hours ahead", d.c["steps"][2], "line")])
    for k, level in enumerate((20, 35)):
        x = left + (size + 28) * k
        p = Panel(d, (x, bottom - size, x + size, bottom), (0, 1), (0, 1), xticks=(0, 0.5, 1) if k == 0 else (0.5, 1), yticks=(0, 0.5, 1),
                  xwords=percent, ywords=percent if k == 0 else lambda v: "", xname="Chance said")
        d.text(x, bottom - size - 12, f"{level} dBZ or more", soft=True)
        p.curve([(0, 0), (1, 1)], d.c["soft"], dots=False, width=1.5, dash="5 4")
        for n, h in enumerate(hours):
            p.curve(found["said"][level, h], d.c["steps"][n], dots=False, width=2.5)
    return d


def read_ground(text: str) -> dict:
    out = {"dates": int(re.search(r"dates test (\d+)", text)[1]), "right": {}, "said": {}}
    for hours, name, exact, near in re.findall(r"ROW (\d+) h, calls by (.+?): right at the airport (\d+)%, within 40 km and an hour (\d+)%", text):
        for net, share in (("exact", exact), ("near", near)):
            out["right"].setdefault((name, net), []).append((int(hours), int(share) / 100))
    for hours, pairs in re.findall(r"ROW (\d+) h percent said/landed: (.*)", text):
        out["said"][int(hours)] = [(int(a) / 100, int(b) / 100) for a, b in (p.split("/") for p in pairs.split())]
    return out


def draw_ground(theme, found):
    d = Drawing(theme, 404, "What reaches the ground, against airport reports", f"Airports under an echo on {found['dates']} past dates over the lower 48, fixed in advance and kept for testing.")
    bottom, (blue, orange, _) = 344, d.c["hues"]
    d.text(66, 98, "Lands or evaporates: calls that were right", weight=600)
    d.legend(66, 124, [("The app", blue, "line"), ("Echo strength alone", orange, "line")])
    p = Panel(d, (66, 144, 322, bottom), (0, 6), (0.5, 1), xticks=(0, 1, 2, 3, 6), yticks=(0.5, 0.6, 0.7, 0.8, 0.9, 1), xwords=lambda v: "Now" if v == 0 else str(v),
              ywords=percent, xname="Hours ahead")
    for name, color in (("echo alone", orange), ("the app", blue)):
        p.curve(found["right"][name, "exact"], color, dots=False, dash="5 4")
        p.curve(found["right"][name, "near"], color)
    d.text(330, p.y(found["right"]["the app", "near"][-1][1]) + 5, "Within 40 km", size=13, soft=True)
    d.text(330, p.y(found["right"]["the app", "near"][-1][1]) + 21, "and an hour", size=13, soft=True)
    d.text(330, p.y(found["right"]["the app", "exact"][-1][1]) + 5, "Exactly there", size=13, soft=True)
    left = 484
    d.text(left, 98, "How often a chance came true", weight=600)
    d.legend(left, 124, [("Now", d.c["steps"][0], "line"), ("3 hours", d.c["steps"][1], "line"), ("6 hours", d.c["steps"][2], "line")])
    p = Panel(d, (left, 144, left + 200, bottom), (0, 1), (0, 1), xticks=(0, 0.5, 1), yticks=(0, 0.5, 1), xwords=percent, ywords=percent, xname="Chance said")
    p.curve([(0, 0), (1, 1)], d.c["soft"], dots=False, width=1.5, dash="5 4")
    for n, h in enumerate((0, 3, 6)):
        p.curve(found["said"][h], d.c["steps"][n], dots=False, width=2.5)
    return d


def read_ice(text: str) -> dict:
    out = {"cases": re.search(r"tested on (\d+) on (\d+)", text).groups(), "record": [], "calls": {}}
    for low, high, count, dates, share, said in re.findall(r"ROW ice record \((\d+), (\d+), (\d+), (\d+), (\d+)\); said (\d+)", text):
        out["record"].append((int(said) / 100, int(share) / 100, int(count)))
    for name, right, found in re.findall(r"ROW ice calls, (.+?): .*?right (\d+)%.*?found (\d+)%", text):
        out["calls"][name] = int(right) / 100, int(found) / 100
    return out


def draw_ice(theme, found):
    count, dates = found["cases"]
    d = Drawing(theme, 404, "When evaporation turns rain to ice or snow, against airport reports",
                f"{int(count):,} times rain was due to begin, on {dates} winter dates since July 2024 kept for testing. Within 3 hours.")
    blue, orange, aqua = d.c["hues"]
    left, bottom = 66, 344
    d.text(left, 98, "How often a chance came true", weight=600)
    p = Panel(d, (left, 144, left + 200, bottom), (0, 1), (0, 1), xticks=(0, 0.5, 1), yticks=(0, 0.5, 1), xwords=percent, ywords=percent, xname="Chance said")
    p.curve([(0, 0), (1, 1)], d.c["soft"], dots=False, width=1.5, dash="5 4")
    p.curve([(said, came) for said, came, _ in found["record"]], blue)
    left = 336
    d.text(left, 98, "Calls that ice or snow could follow", weight=600)
    kinds = [("With airports, chance of 30% or more", "with airports, 30% or more", blue), ("Model alone, chance of 30% or more", "without airports, 30% or more", aqua),
             ("The first version's yes or no", "the rule it replaces", orange)]
    for n, (words, _, color) in enumerate(kinds):
        d.legend(left, 124 + 21 * n, [(words, color, "dot")])
    p = Panel(d, (left + 130, 200, 730, bottom), (0, 1), (0, 1), xticks=(0, 0.25, 0.5, 0.75, 1), xwords=percent)
    for row, words in enumerate(("Came true", "Of all cases, found")):
        y = 200 + (bottom - 200) * (row + 0.5) / 2
        d.text(left, y + 5, words)
        shares = [found["calls"][key][row] for _, key, _ in kinds]
        d.line([(p.x(min(shares)), y), (p.x(max(shares)), y)], d.c["axis"], 1.5)
        for n, ((_, _, color), share) in reversed(list(enumerate(zip(kinds, shares)))):
            d.dot(p.x(share), y + (n - 1) * 9, color, r=5)
    return d


FIELDS = {"z500": "500 mb height", "mslp": "Sea-level pressure", "t850": "850 mb temperature"}


def read_trends(text: str) -> dict:
    out, value = {"dates": int(re.search(r"in both (\d+)", text)[1])}, r"([+-][\d.]+) \(([+-][\d.]+) to ([+-][\d.]+)\)"
    for field in FIELDS:
        part = text.split(f"#### {field}, runs 6 hours apart")[1].split("####")[0]
        for what, label in (("carried", "all"), ("extended", "extrapolated")):
            for system, lead, *numbers in re.findall(rf"(GFS|ECMWF) +(\d+) h +{label} {value}", part):
                out.setdefault((field, what, system), []).append((int(lead), *map(float, numbers)))
    return out


def draw_trends(theme, found):
    d = Drawing(theme, 560, "Does a trend from run to run carry on?", f"{found['dates']} past dates over North America, runs 6 hours apart. Lines: 90% ranges.")
    d.legend(16, 82, [("American (GFS)", d.c["hues"][0], "dot"), ("European (ECMWF)", d.c["hues"][1], "dot")])
    signed = lambda v: f"{v:+.0f}%".replace("-", "−") if v else "0%"  # noqa: E731
    rows = (("extended", "Change in error if the last change is extended", 154, 304, (0, 40), (0, 10, 20, 30, 40), -1),
            ("carried", "Share of the last change that carried on (up) or was undone (down)", 394, 514, (-40, 30), (-40, -20, 0, 20), 100))
    for what, words, top, bottom, span, ticks, scale in rows:
        d.text(16, top - 34, words, weight=600)
        for n, (field, name) in enumerate(FIELDS.items()):
            x = 66 + 236 * n
            p = Panel(d, (x, top, x + 204, bottom), (6, 138), span, xticks=(24, 48, 72, 96, 120), yticks=ticks, ywords=signed if n == 0 else lambda v: "")
            d.text(x, top - 10, name, soft=True)
            if what == "carried":
                d.text(x + 204, bottom + 36, "Hours ahead", size=13, soft=True, at="end")
            for system, color, off in (("GFS", d.c["hues"][0], -6), ("ECMWF", d.c["hues"][1], 6)):
                for lead, middle, low, high in found[field, what, system]:
                    at = p.x(lead) + off
                    d.line([(at, p.y(scale * low)), (at, p.y(scale * high))], color, 2)
                    d.dot(at, p.y(scale * middle), color, r=4, ring=color)
    return d


def read_storms(text: str) -> dict:
    row = re.compile(r"^(.+?) +n= *(\d+) estimate +([\d.]+) .*?model gust +([\d.]+) .*?share of jet +([\d.]+)", re.M)
    new = text.split("FIRST: estimate better")[1]
    return {m[1].strip(): (int(m[2]), *map(float, m.groups()[2:])) for m in row.finditer(new)}


def draw_wind(theme, found):
    from datetime import date

    storms = [k for k in found if re.fullmatch(r"\d{4}-\d\d-\d\d", k)]
    d = Drawing(theme, 510, "Average error in peak gusts, in past Northeast windstorms", f"{len(storms)} storms at 8 airports, chosen before any was scored. A day ahead.")
    kinds = [("Wind mixing (used)", d.c["hues"][0]), ("GFS gust", d.c["hues"][1]), ("56% of the wind aloft", d.c["hues"][2])]
    d.legend(16, 82, [(words, color, "dot") for words, color in kinds])
    groups = [("All", [("All storms", "NEW, all")]),
              ("By strongest wind aloft", [("35 to 50 kt", "NEW, 35-50 kt aloft"), ("50 to 65 kt", "NEW, 50-65 kt aloft"), ("65 kt or more", "NEW, 65-200 kt aloft")]),
              ("By storm", [(spoken(date.fromisoformat(s)), s) for s in storms])]
    p = Panel(d, (196, 104, 660, 466), (4, 15), (0, 1), xticks=(4, 6, 8, 10, 12, 14), xname="Average error, kt (left is better)")
    d.text(744, 100, "Reports", size=13, soft=True, at="end")
    y = 122
    for title, rows in groups:
        if title != "All":
            d.text(16, y, title, soft=True, size=13)
            y += 24
        for words, key in rows:
            n, *errors = found[key]
            d.text(16, y, words, weight=600 if title == "All" else 400)
            d.line([(p.x(min(errors)), y - 5), (p.x(max(errors)), y - 5)], d.c["axis"], 1.5)
            for error, (_, color) in reversed(list(zip(errors, kinds))):
                d.dot(p.x(error), y - 5, color, r=6)
            d.text(744, y, str(n), at="end")
            y += 24
        y += 8
    return d


def draw_tropics(theme, found):
    d = Drawing(theme, 452, "How far off the strongest wind of tropical cyclones was", f"{found['total storms']} storms of 2024 to 2026. The intensity model was fitted to earlier ones only.\n"
                "Each side compares the same forecasts. Bars: 90% range of the intensity model, by storm.")
    blue, orange, aqua = d.c["hues"]
    own, chips, still = ("Intensity model", "this model", blue, ""), ("CHIPS", "CHIPS", orange, ""), ("No change", "persistence", d.c["soft"], "5 4")
    sides = (("All oceans", "all oceans", 66, (still, chips, own)),
             ("Atlantic, eastern and central Pacific", "American waters", 432, (still, chips, ("HAFS-A", "HAFS-A", aqua, ""), ("Official", "official", d.c["ink"], ""), own)))
    for n, (words, key, left, models) in enumerate(sides):
        scores = found[key]
        d.text(left, 104, words, weight=600)
        p = Panel(d, (left, 122, left + 224, 360), (0, 126), (0, 41), xticks=(24, 48, 72, 96, 120), yticks=(0, 10, 20, 30, 40), xname="Hours ahead", yname="Average error, kt" if n == 0 else "")
        for name, source, color, dash in models:
            errors = scores[source]["error"]
            if source == "this model":
                for k, (low, high) in enumerate(zip(*scores[source]["range"])):
                    d.line([(p.x(12 * k + 12), p.y(low)), (p.x(12 * k + 12), p.y(high))], color, 1.5)
            p.curve([(12 * k + 12, e) for k, e in enumerate(errors)], color, dots=source == "this model", dash=dash, width=2.5 if source in ("this model", "official") else 2)
        ends = sorted((scores[source]["error"][-1], name) for name, source, *_ in models)
        y = [p.y(e) + 5 for e, _ in ends]
        for k in range(1, len(y)):  # names keep apart where the lines end close together
            y[k] = min(y[k], y[k - 1] - 16)
        for at, (_, name) in zip(y, ends):
            d.text(p.x(126) + 4, at, name, size=13)
        for k in (1, 3, 5, 7, 9):
            d.text(p.x(12 * k + 12), 424, str(scores["storms"][k]), size=13, soft=True, at="middle")
        d.text(p.x(126) + 4, 424, "storms", size=13, soft=True)
    return d


def draw_radii(theme, found):
    """The reach of 34 kt wind, days ahead."""
    storms = found["ahead, all oceans"]["storms"][0]
    d = Drawing(theme, 452, "How far off the reach of 34 kt wind was", f"{storms} storms of 2024 to 2026, average of the four quadrants. This app's sizes here use no official radii.\n"
                "Each side compares the same forecasts. Bars: 90% range of this app, by storm.")
    blue, orange, _ = d.c["hues"]
    own, still = ("This app", "this app", blue, ""), ("No change", "left as it is", d.c["soft"], "5 4")
    sides = (("All oceans", "ahead, all oceans", 66, (still, own)),
             ("Atlantic, eastern and central Pacific", "ahead, American waters, with the official forecast", 432, (still, ("GFS", "GFS", orange, ""), ("Official", "official", d.c["ink"], ""), own)))
    for n, (words, key, left, models) in enumerate(sides):
        scores = found[key]
        d.text(left, 104, words, weight=600)
        p = Panel(d, (left, 122, left + 224, 360), (0, 126), (0, 110), xticks=(24, 48, 72, 96, 120), yticks=(0, 25, 50, 75, 100), xname="Hours ahead", yname="Average error, km" if n == 0 else "")
        for name, source, color, dash in models:
            if source == "this app":
                for k, (low, high) in enumerate(zip(*scores[source]["range"])):
                    d.line([(p.x(24 * k + 24), p.y(low)), (p.x(24 * k + 24), p.y(high))], color, 1.5)
            p.curve([(24 * k + 24, e) for k, e in enumerate(scores[source]["error"])], color, dots=source == "this app", dash=dash, width=2.5 if source in ("this app", "official") else 2)
        ends = sorted((scores[source]["error"][-1], name) for name, source, *_ in models)
        y = [p.y(e) + 5 for e, _ in ends]
        for k in range(1, len(y)):
            y[k] = min(y[k], y[k - 1] - 16)
        for at, (_, name) in zip(y, ends):
            d.text(p.x(126) + 4, at, name, size=13)
        for k, count in enumerate(scores["storms"]):
            d.text(p.x(24 * k + 24), 424, str(count), size=13, soft=True, at="middle")
        d.text(p.x(126) + 4, 424, "storms", size=13, soft=True)
    return d


def write(folder, charts):
    Path(folder).mkdir(parents=True, exist_ok=True)
    for name, draw in charts.items():
        for theme in THEMES:
            draw(theme).save(folder, name, theme)


def scores(folder):
    found = {name: read((SCORES / f"{name}.txt").read_text()) for name, read in (("radar", read_radar), ("trends", read_trends), ("storms", read_storms), ("ground", read_ground))}
    found["ice"] = read_ice((SCORES / "ground.txt").read_text())
    write(folder, {"trust-radar": lambda t: draw_radar(t, found["radar"]), "trust-trends": lambda t: draw_trends(t, found["trends"]),
                   "trust-ground": lambda t: draw_ground(t, found["ground"]), "trust-ice": lambda t: draw_ice(t, found["ice"]),
                   "trust-wind": lambda t: draw_wind(t, found["storms"]),
                   "trust-tropics": lambda t: draw_tropics(t, json.loads((SCORES / "cyclones.json").read_text())),
                   "trust-radii": lambda t: draw_radii(t, json.loads((SCORES / "radii.json").read_text()))})


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "scores":
        scores(sys.argv[2])
    elif len(sys.argv) in (3, 4) and sys.argv[1] == "record":
        record(*sys.argv[2:])
    else:
        sys.exit(__doc__)
