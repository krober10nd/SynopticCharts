"""Finding a town by name. Data made by ``docs/make_places.py``."""

import gzip
import re
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

Place = Tuple[str, str, float, float]  # name, state or country, latitude, longitude


@lru_cache(maxsize=1)
def _all() -> List[Tuple[str, Place]]:
    """Every place with its name in plain lower case, largest first."""
    with gzip.open(Path(__file__).parent / "places.csv.gz", "rt", encoding="utf-8") as file:
        rows = (line.rstrip("\n").split("|") for line in file)
        return [(_plain(n), (n, area, float(lat), float(lon))) for n, area, lat, lon in rows]


def _plain(text: str) -> str:
    import unicodedata

    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"\bst\b\.?", "saint", text)
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text).split())


def find(query: str, count: int = 8) -> List[Place]:
    """Places whose name starts with the query; "Glen Cove, NY" narrows by state."""
    name, _, area = query.partition(",")
    name, area = _plain(name), _plain(area)
    if not name:
        return []
    found = [(plain != name, place) for plain, place in _all()
             if plain.startswith(name) and place[1].lower().startswith(area)]
    found.sort(key=lambda f: f[0])  # exact names first; otherwise the order stays, largest first
    return [place for _, place in found[:count]]
