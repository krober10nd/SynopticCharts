"""Official warnings, watches and advisories from the National Weather Service.

These are shown as issued, never worked out here. Failing to reach the service is
reported as just that: it must never look like "nothing in effect".
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger("synoptic_charts.official")

SERVICE = "https://api.weather.gov"
HEADERS = {"User-Agent": "SynopticCharts (github.com/krober10nd/SynopticCharts)", "Accept": "application/geo+json"}
KEEP_S = 120  # an answer is used again for this long
RINGS_KM = (2, 4, 7, 11)
# Forecast zones over water start with these letters.
WATER = {"AM", "AN", "GM", "LC", "LE", "LH", "LM", "LO", "LS", "PH", "PK", "PM", "PS", "PZ", "SL"}


def _get(path: str) -> Optional[dict]:
    """An answer, or None where the service has no data."""
    import requests

    for attempt in range(2):
        try:
            reply = requests.get(SERVICE + path, headers=HEADERS, timeout=12)
        except requests.RequestException:
            if attempt:
                raise
            continue
        if reply.status_code in (400, 404):
            return None
        if reply.status_code < 500 or attempt:
            reply.raise_for_status()
            return reply.json()
    raise RuntimeError("The service did not answer")


def _point(lat: float, lon: float) -> str:
    return f"{round(lat, 4):g},{round(lon, 4):g}"


def _kind(lat: float, lon: float) -> Optional[str]:
    """"land", "marine", or None outside the area the service covers."""
    found = _get("/points/" + _point(lat, lon))
    if found is None:
        return None
    about = found.get("properties", {})
    return "land" if about.get("county") else about.get("type") or "marine"


@lru_cache(maxsize=200)
def places_to_ask(lat: float, lon: float) -> Tuple[Tuple[float, float], ...]:
    """Where to ask about a place: itself, and if that is on water, the nearest land as well.

    A town on a bay can have its middle in the water, where only marine warnings apply.
    """
    kind = _kind(lat, lon)
    if kind is None:
        return ()
    if kind != "marine":
        return ((lat, lon),)
    for km in RINGS_KM:
        around = [(lat + km / 111.2 * np.cos(a), lon + km / 111.2 / np.cos(np.radians(lat)) * np.sin(a)) for a in np.arange(8) * np.pi / 4]
        with ThreadPoolExecutor(8) as pool:
            kinds = list(pool.map(lambda p: _kind(*p), around))
        for p, k in zip(around, kinds):
            if k == "land":
                return ((float(p[0]), float(p[1])), (lat, lon))
    return ((lat, lon),)


def rank(event: str) -> int:
    """0 for warnings, then watches, advisories and the rest."""
    last = event.split()[-1].lower() if event else ""
    return {"warning": 0, "emergency": 0, "watch": 1, "advisory": 2}.get(last, 3)


def _tidy(text: Optional[str]) -> str:
    """The service wraps lines at 70 characters; keep only the breaks between paragraphs."""
    return "\n".join(" ".join(p.split()) for p in (text or "").replace("\r", "").split("\n\n") if p.strip())


def _alert(properties: dict) -> dict:
    zones = (properties.get("geocode") or {}).get("UGC") or []
    start = properties.get("onset") or properties.get("effective") or properties.get("sent")
    return {
        "event": properties["event"], "rank": rank(properties["event"]), "severity": properties.get("severity"),
        # "expires" is when the message lapses, which is often before the event ends.
        "start": start, "end": properties.get("ends") or properties.get("expires"), "sent": properties.get("sent"),
        "from": properties.get("senderName"), "text": _tidy(properties.get("description")),
        "advice": _tidy(properties.get("instruction")), "water": bool(zones) and all(z[:2] in WATER for z in zones),
    }


_kept: dict = {}


def warnings_at(lat: float, lon: float) -> dict:
    """What is in effect at a place, most serious first.

    Returns:
        "state" is "ok", "outside" or "failed"; with "ok", "alerts" may be empty.
    """
    key = (round(lat, 3), round(lon, 3))
    when, answer = _kept.get(key, (0.0, None))
    if answer and time.time() - when < KEEP_S:
        return answer
    checked = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        asked = places_to_ask(*key)
        if not asked:
            answer = {"state": "outside", "checked": checked, "alerts": []}
        else:
            found = {}
            for place in asked:
                reply = _get("/alerts/active?status=actual&point=" + _point(*place))
                if reply is None:
                    raise RuntimeError("The service refused the place")
                for feature in reply["features"]:
                    about = feature["properties"]
                    if about.get("messageType") != "Cancel":
                        found[about.get("id") or feature.get("id")] = _alert(about)
            alerts: List[dict] = sorted(found.values(), key=lambda a: (a["water"], a["rank"], a["start"] or ""))
            answer = {"state": "ok", "checked": checked, "alerts": alerts}
    except Exception as error:
        logger.warning(f"Official warnings: {error}")
        return {"state": "failed", "checked": checked, "alerts": []}  # not kept, so the next look tries again
    if len(_kept) > 200:
        _kept.clear()
    _kept[key] = (time.time(), answer)
    return answer
