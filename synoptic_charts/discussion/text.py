"""Split an Area Forecast Discussion into sections, paragraphs and sentences.

Offices write them in several ways: by time ("NEAR TERM"), by key message, or as one long discussion.
Sections begin with a dot and end in three; "&&" closes one and "$$" ends the product. Nothing is left
out: what cannot be read as prose, such as a table, is kept line by line.
"""

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import List, Optional

# Hours from UTC of the time zones that offices sign with.
ZONES = {"AST": -4, "EST": -5, "EDT": -4, "CST": -6, "CDT": -5, "MST": -7, "MDT": -6, "PST": -8, "PDT": -7,
         "AKST": -9, "AKDT": -8, "HST": -10, "SST": -11, "CHST": 10, "UTC": 0, "GMT": 0, "Z": 0}
_ISSUED = re.compile(r"\b(\d{1,2}?):?(\d{2})\s*(AM|PM)\s+([A-Za-z]{2,4})\s+(?:\w{3}\s+)?(\w{3})\s+(\d{1,2})\s+(\d{4})", re.I)
_HEADER = re.compile(r"^\.(?!\.)\s?([A-Za-z][^\n]{1,110}?)\s?\.{3,}\s*(.*)$")
_SPAN = re.compile(r"(?:^|(?<=\s))/([^/]{4,60})/|\(([^)]{4,60})\)")
_BULLET = re.compile(r"^\s*(?:(?:[-*•]|\(?\d{1,2}[).])\s+)+")
_MARK = "\u2024"  # stands for a dot that does not end a sentence
_SHORT = re.compile(r"\b(U\.S|N\.M|D\.C|Ft|St|Mt|Mts|Dr|vs|approx|e\.g|i\.e|a\.m|p\.m|No|Co|Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec|Is|Pt|Hwy|Gov|Rd)\.(?=\s)")
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()

# What a section is, from its title. The first that fits.
KINDS = [
    ("headlines", r"WATCHES|WARNINGS|ADVISORIES"),
    ("table", r"POINT TEMPS|TEMPS/POPS|PRELIMINARY POINT"),
    ("aviation", r"AVIATION|TAF"),
    ("marine", r"MARINE|BEACH|SURF|LAKE MICHIGAN|TIDES|COASTAL|COASTAL FLOOD"),
    ("fire", r"FIRE"),
    ("rivers", r"HYDRO|FLOODING"),
    ("records", r"CLIMATE|RECORD|EQUIPMENT|SPOTTER|SKYWARN"),
    ("weather", r""),
]


@dataclass
class Paragraph:
    text: str
    sentences: List[str]
    prose: bool = True  # false for tables, lists of counties and signatures
    bullet: bool = False
    heading: str = ""  # "Wind", from "Wind: The strongest…"


@dataclass
class Section:
    title: str  # as it is best read: "Short term"
    kind: str
    span: str = ""  # the time it says it covers, as written
    issued: Optional[datetime] = None  # its own time, UTC, if it gives one
    depth: int = 0  # 1 inside a section that only introduces others
    paragraphs: List[Paragraph] = field(default_factory=list)


@dataclass
class Discussion:
    issued: Optional[datetime]  # UTC
    offset: int  # hours of the office's clock from UTC
    zone: str
    sections: List[Section]


def read_issued(text: str):
    """(UTC time, hours from UTC, zone) of the first "816 AM EST Tue Dec 29 2026", or None."""
    for m in _ISSUED.finditer(text):
        hour, minute, half, zone, month, day, year = m.groups()
        if zone.upper() not in ZONES or month.lower() not in _MONTHS or not 1 <= int(hour) <= 12:
            continue
        try:
            local = datetime(int(year), _MONTHS.index(month.lower()) + 1, int(day), int(hour) % 12 + 12 * (half.upper() == "PM"), int(minute))
        except ValueError:
            continue
        return local - timedelta(hours=ZONES[zone.upper()]), ZONES[zone.upper()], zone.upper()
    return None


def split_sentences(text: str) -> List[str]:
    held = _SHORT.sub(lambda m: m[0].replace(".", _MARK), text)
    parts = re.split(r"(?<=[.!?])[\"”)]?\s+(?=[A-Z0-9“\"(~])", held)
    return [p.replace(_MARK, ".").strip() for p in parts if p.strip()]


def _nice(title: str) -> str:
    """"SHORT TERM" to "Short term", keeping what is not a plain word."""
    words = re.sub(r"\s+", " ", title).strip(" .-/")
    return words[:1].upper() + words[1:].lower() if words.isupper() or re.sub(r"[^A-Za-z]", "", words).isupper() else words


def _is_prose(lines: List[str]) -> bool:
    text = " ".join(lines)
    letters, numbers = len(re.findall(r"[A-Za-z]", text)), len(re.findall(r"\d", text))
    if len(text) < 25 or letters < 2 * numbers:
        return bool(re.search(r"[a-z]{3,}.*[.!]$", text)) and letters >= 2 * numbers
    # Several wide gaps in a row are columns.
    return sum(bool(re.search(r"\S {3,}\S", x)) for x in lines) < max(2, len(lines) / 2)


def _join(lines: List[str]) -> str:
    out = ""
    for line in lines:
        line = line.strip()
        # "low-" at the end of a line goes on without a space.
        out += line if not out or (out.endswith("-") and out[-2:-1].isalpha()) else " " + line
    return re.sub(r"\s+", " ", out).replace("`", "’").replace("'", "’")


def _paragraphs(lines: List[str]) -> List[Paragraph]:
    blocks: List[List[str]] = [[]]
    for line in lines:
        if not line.strip():
            blocks.append([])
        elif _BULLET.match(line) and blocks[-1]:
            blocks.append([line])
        else:
            blocks[-1].append(line)
    out = []
    for block in (b for b in blocks if b):
        if not _is_prose(block) or re.fullmatch(r"\s*\.\.\.[^.]+(?:\.[^.]+)*\.\.\.\s*", " ".join(block)):
            out.append(Paragraph("\n".join(x.rstrip() for x in block), [], prose=False))
            continue
        bullet = bool(_BULLET.match(block[0]))
        text = _join([_BULLET.sub("", block[0]), *block[1:]] if bullet else block)
        heading = ""
        lead = re.match(r"^(?:\.\.\.)?([A-Z][A-Za-z/ ]{2,38}?|KEY MESSAGE \d+)(?:\.\.\.|:)\s*(?=\S)", text)
        if lead and len(lead[1].split()) <= 5:
            heading, text = _nice(lead[1]) if lead[1].isupper() else lead[1].strip(), text[lead.end():]
        out.append(Paragraph(text, split_sentences(text), bullet=bullet, heading=heading))
    return out


def parse(raw: str) -> Discussion:
    """Read a whole product."""
    lines = raw.replace("\r", "").split("\n")
    issued = read_issued("\n".join(lines[:25]))
    sections: List[Section] = []
    body: List[str] = []
    before: List[str] = []

    def close():
        # Text after "&&" and before the next title belongs to nothing in particular; it is kept with the last section.
        if not sections or not any(x.strip() for x in body):
            body.clear()
            return
        section, found = sections[-1], []
        for line in body:
            stamp = re.match(r"^\s*(?:\(?issued|updated?|.{0,12}issued) (?:at )?", line, re.I) and read_issued(line)
            if stamp and len(line.strip()) < 60:
                section.issued = stamp[0]
                continue
            # The time covered may stand on a line of its own under the title.
            alone = re.match(r"^\s*[(/]([^()/]{4,60})[)/]\s*\.*\s*$", line)
            if alone and not section.span and not any(x.strip() for x in found):
                section.span = alone[1]
                continue
            found.append(line)
        if section.kind == "headlines":  # a list, by state, that is not to be run together
            section.paragraphs += [Paragraph("\n".join(x.rstrip() for x in found).strip("\n"), [], prose=False)]
        else:
            section.paragraphs += _paragraphs(found)
        body.clear()

    for line in lines:
        if line.strip() == "$$":
            break
        if line.strip() == "&&":
            close()
            continue
        header = _HEADER.match(line)
        if header:
            close()
            title, rest = header[1], header[2]
            span = _SPAN.search(title) or _SPAN.match(rest)
            if span and span.string is rest:
                rest = rest[span.end():].lstrip(" .")
            title = _SPAN.sub("", title)
            kind = next(k for k, rule in KINDS if re.search(rule, title.upper()))
            if kind == "headlines":
                title = "Watches, warnings and advisories"
            if title.upper().startswith("OUTLOOK") and sections and sections[-1].kind == "aviation":
                kind = "aviation"
            section = Section(_nice(title), kind, (span[1] or span[2]).strip() if span else "")
            # A title with nothing under it introduces the ones that follow.
            if sections and not sections[-1].paragraphs and kind == sections[-1].kind and sections[-1].depth == 0:
                section.depth = 1
            elif sections and sections[-1].depth == 1 and title.upper().startswith("KEY MESSAGE"):
                section.depth = 1
            sections.append(section)
            if rest:
                body.append(rest)
        elif sections:
            body.append(line)
        else:
            before.append(line)
    close()
    sections = [s for k, s in enumerate(sections) if s.paragraphs or (k + 1 < len(sections) and sections[k + 1].depth)]
    if not any(s.paragraphs for s in sections):
        # A discussion without titles, such as a short update.
        start = next((k for k, x in enumerate(before) if _ISSUED.search(x)), -1)
        sections = [Section("Discussion", "weather", paragraphs=_paragraphs(before[start + 1:]))]
    when, offset, zone = issued or (None, 0, "UTC")
    return Discussion(when, offset, zone, sections)


def utc(t: datetime) -> str:
    return t.replace(tzinfo=timezone.utc).isoformat()
