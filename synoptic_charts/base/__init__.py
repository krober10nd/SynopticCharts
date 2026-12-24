"""The base map under every chart. Data made by ``docs/make_base.py``.

It ships with the package, so it is there at once, and without a connection.
"""

import gzip
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

NAMES = ("coarse", "fine")


def packed(name: str) -> bytes:
    """A file as it is stored: gzipped JSON."""
    return (Path(__file__).parent / f"{name}.json.gz").read_bytes()


@lru_cache(maxsize=2)
def load(name: str) -> Dict[str, list]:
    return json.loads(gzip.decompress(packed(name)))


def degrees(line: Sequence[int]) -> np.ndarray:
    """Longitude and latitude of each point of a stored line."""
    return np.cumsum(np.reshape(line, (-1, 2)), axis=0) / 1000


def crop(name: str, extent: Sequence[float], margin: float = 1.0) -> Dict[str, list]:
    """The lines that reach a region, whole."""
    west, east, south, north = extent

    def reaches(item):
        x, y = degrees(item[1] if isinstance(item[0], str) else item).T
        return x.max() > west - margin and x.min() < east + margin and y.max() > south - margin and y.min() < north + margin

    return {layer: [item for item in items if reaches(item)] for layer, items in load(name).items()}


def outlines(extent: Sequence[float]) -> List[List[List[float]]]:
    """Coast, lakes and borders as plain lists of [longitude, latitude]."""
    return [degrees(line).round(3).tolist() for lines in crop("coarse", extent).values() for line in lines]
