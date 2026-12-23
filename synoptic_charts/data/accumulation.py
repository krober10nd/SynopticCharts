"""Choosing GRIB accumulation records that do not overlap.

The Global Forecast System writes several accumulated-precipitation records in
each file. A 9-hour file, for example, holds both a "6-9 hour" bucket and a
"0-9 hour" run total, and the buckets restart every 6 hours. Adding "the
record at every lead time" therefore counts some hours twice. The helpers here
read each record's time window and build a set that covers the period from
initialization to the lead time exactly once.
"""

import re
from typing import Callable, Iterable, List, Optional, Tuple

Window = Tuple[int, int]

_WINDOW = re.compile(r":(\d+)-(\d+) (hour|day) acc")


def parse_accumulation_window(record: str) -> Optional[Window]:
    """Return (start_hour, end_hour) for an inventory line, or None.

    wgrib2 switches to days when both ends are whole days, so a 24-hour run
    total is written "0-1 day acc fcst".
    """
    match = _WINDOW.search(record)
    if match is None:
        return None
    scale = 24 if match.group(3) == "day" else 1
    return int(match.group(1)) * scale, int(match.group(2)) * scale


def window_search_string(window: Window) -> str:
    """Regular expression matching one window, in hour or day notation."""
    start, end = window
    forms = [f"{start}-{end} hour"]
    if start % 24 == 0 and end % 24 == 0:
        forms.append(f"{start // 24}-{end // 24} day")
    return f":APCP:surface:(?:{'|'.join(forms)}) acc"


def plan_windows(
    lead_time: int, windows_at: Callable[[int], Iterable[Window]]
) -> Optional[List[Window]]:
    """Cover 0..lead_time with windows that neither overlap nor leave gaps.

    Works backwards from ``lead_time`` using the longest window ending at each
    step, so a run total is used on its own whenever the file has one.

    Args:
        lead_time: Forecast hour at the end of the accumulation.
        windows_at: Returns the windows available in the file for an hour.

    Returns:
        Windows in time order, or None if the period cannot be covered.
    """
    plan: List[Window] = []
    end = int(lead_time)
    while end > 0:
        starts = [s for s, e in windows_at(end) if e == end and 0 <= s < end]
        if not starts:
            return None
        plan.append((min(starts), end))
        end = min(starts)
    return plan[::-1]
