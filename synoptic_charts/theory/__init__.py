"""The documents behind "Remind me": the derivation, meaning and limits of each map.

The pages are built from ``docs/theory/source/*.md`` by ``docs/make_theory.py``. Change the text there, not here.
"""

import re
from pathlib import Path

HERE = Path(__file__).parent


def keys() -> list:
    """The maps that have a document."""
    return sorted(p.stem for p in HERE.glob("*.html"))


def page(key: str, alone: bool = False) -> str:
    """One document as a complete page; ``alone`` drops the links to the others, for use without the app."""
    if key not in keys():
        raise KeyError(key)
    text = (HERE / f"{key}.html").read_text(encoding="utf-8")
    return re.sub(r'<a href="[a-z_]+">(.*?)</a>', r"\1", text) if alone else text
