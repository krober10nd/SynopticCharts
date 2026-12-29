"""The forecast discussions of the National Weather Service, read beside the charts.

``text`` splits a discussion into sections, paragraphs and sentences. ``link`` says what each sentence
is about, when and where. ``evidence`` finds the chart and the feature that go with it, how that changed
from run to run, and how far the ensemble members differ. ``desk`` fetches the discussions.

Everything is done by rule. No language model is involved, so a sentence can be misread, and the page
shows what it was taken to mean.
"""

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, NamedTuple


class Office(NamedTuple):
    code: str
    name: str
    state: str
    lat: float
    lon: float

    @property
    def charted(self) -> bool:
        """Whether the maps cover it: the lower 48, not Alaska, Hawaii, Guam or Puerto Rico."""
        return self.state not in ("AK", "HI", "GU", "PR")


@lru_cache(maxsize=1)
def offices() -> Dict[str, Office]:
    rows = json.loads((Path(__file__).parent / "offices.json").read_text(encoding="utf-8"))
    return {row[0]: Office(*row) for row in rows}
