"""Fetch the discussions of every office, and answer the page."""

import logging
import time
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from string import Template
from threading import Lock
from typing import Callable, Dict, List, Optional

from . import offices
from .link import SUBJECTS, Passage, Where, link
from .text import Discussion, parse, utc

logger = logging.getLogger("synoptic_charts.discussion")

KEEP_S = 300  # a discussion, and the list of the latest, are asked for again after this long


def _fetch(path: str) -> Optional[dict]:
    from ..official import _get

    return _get(path)


class Desk:
    """The latest discussion of each office, fetched when somebody looks."""

    def __init__(self, fetch: Callable[[str], Optional[dict]] = _fetch):
        self.fetch, self.kept, self.lock = fetch, {}, Lock()
        self.read: Dict[str, tuple] = {}  # product id: (discussion, passages)

    def _held(self, key: str, make: Callable[[], object]):
        when, value = self.kept.get(key, (0.0, None))
        if value is None or time.time() - when > KEEP_S:
            try:
                value = make()
                self.kept[key] = (time.time(), value)
            except Exception as error:
                logger.warning(f"Discussions: {error}")
                if value is None:
                    raise
                # What there was still stands; its own time says how old it is.
        return value

    def latest(self) -> dict:
        """When each office last wrote, or that this is not known."""
        def make():
            found = self.fetch("/products?type=AFD&limit=500") or {}
            out: Dict[str, str] = {}
            for p in found.get("@graph", []):
                code = str(p.get("issuingOffice", ""))[-3:]
                if code in offices() and p.get("issuanceTime", "") > out.get(code, ""):
                    out[code] = p["issuanceTime"]
            return out

        try:
            times, state = self._held("latest", make), "ok"
        except Exception:
            times, state = {}, "failed"
        return {"state": state, "offices": [{**o._asdict(), "charted": o.charted, "issued": times.get(o.code)} for o in offices().values()]}

    def get(self, code: str) -> tuple:
        """(product id, discussion, passages) of an office.

        Raises:
            LookupError: If it has none.
        """
        def make():
            listed = (self.fetch(f"/products/types/AFD/locations/{code}") or {}).get("@graph", [])
            if not listed:
                raise LookupError("The National Weather Service has no discussion from this office now")
            newest = max(listed, key=lambda p: p.get("issuanceTime", ""))
            product = self.fetch(f"/products/{newest['id']}")
            if not product or not product.get("productText"):
                raise LookupError("The discussion could not be read")
            return newest["id"], product["productText"]

        with self.lock:
            key, raw = self._held(code, make)
            if key not in self.read:
                if len(self.read) > 60:
                    self.read.clear()
                discussion = parse(raw)
                self.read[key] = (discussion, link(discussion))
        return (key, *self.read[key])


def office_area(code: str) -> Where:
    from .evidence import LOCAL_KM

    office = offices()[code]
    return Where(office.lat, office.lon, LOCAL_KM, "")


def for_page(code: str, key: str, discussion: Discussion, passages: List[Passage]) -> dict:
    """A discussion with what each sentence was taken to mean."""
    at = {(p.section, p.paragraph, p.sentence): n for n, p in enumerate(passages)}
    clock = timedelta(hours=discussion.offset)
    sections = []
    for s, section in enumerate(discussion.sections):
        paragraphs = []
        for p, paragraph in enumerate(section.paragraphs):
            entry = {"prose": paragraph.prose, "bullet": paragraph.bullet, "heading": paragraph.heading}
            entry.update(text=paragraph.text) if not paragraph.prose else entry.update(
                sentences=[{"text": text, "passage": at.get((s, p, n))} for n, text in enumerate(paragraph.sentences)])
            paragraphs.append(entry)
        sections.append({"title": section.title, "kind": section.kind, "span": section.span.lower() if section.span.isupper() else section.span,
                         "depth": section.depth, "paragraphs": paragraphs})
    return {
        "office": offices()[code]._asdict(), "charted": offices()[code].charted, "id": key, "issued": utc(discussion.issued) if discussion.issued else None,
        "zone": discussion.zone, "sections": sections,
        "passages": [{"subjects": p.subjects, "names": [SUBJECTS[k].name for k in p.subjects], "charts": [bool(SUBJECTS[k].chart) for k in p.subjects],
                      "when": _hours(p.start + clock, p.end + clock), "said": p.when, "places": [w.words for w in p.places], "unsure": p.unsure, "follows": p.follows}
                     for p in passages],
    }


def _hours(start: datetime, end: datetime) -> str:
    """"Tue 6 PM to Wed 6 AM", by the office's clock."""
    def at(t, closing=False):
        if t.hour == 0 and closing:
            t -= timedelta(minutes=1)
            return f"{t:%a} midnight"
        return f"{t:%a} " + {0: "midnight", 12: "noon"}.get(t.hour, f"{t.hour % 12 or 12} {'AM' if t.hour < 12 else 'PM'}")

    if start.hour == 0 and end.hour == 0:
        last = end - timedelta(days=1)
        return f"{start:%A}" if last <= start else f"{start:%A} to {last:%A}"
    return f"{at(start)} to {at(end, True)}"




@lru_cache(maxsize=1)
def render_page() -> str:
    here = Path(__file__).parent
    return Template((here / "discussion.html").read_text(encoding="utf-8")).substitute(mapjs=(here.parent / "map.js").read_text(encoding="utf-8"))
