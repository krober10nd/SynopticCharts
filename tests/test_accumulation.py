"""Accumulated precipitation must count every hour exactly once."""

import re

import pytest

from synoptic_charts.data.accumulation import (
    parse_accumulation_window,
    plan_windows,
    window_search_string,
)


def bucket(t):
    """The short bucket in a GFS file: restarts every 6 hours."""
    return ((t - 1) // 6 * 6, t)


@pytest.mark.parametrize("line, expected", [
    (":APCP:surface:6-9 hour acc fcst:", (6, 9)),
    (":APCP:surface:0-1 day acc fcst:", (0, 24)),
    (":APCP:surface:18-24 hour acc fcst:", (18, 24)),
    (":PRMSL:mean sea level:24 hour fcst:", None),
])
def test_parse_window(line, expected):
    assert parse_accumulation_window(line) == expected


def test_run_total_is_used_alone():
    assert plan_windows(27, lambda t: [bucket(t), (0, t)]) == [(0, 27)]


@pytest.mark.parametrize("lead", range(3, 73, 3))
def test_buckets_cover_period_once(lead):
    plan = plan_windows(lead, lambda t: [bucket(t)])
    assert plan[0][0] == 0 and plan[-1][1] == lead
    assert all(a[1] == b[0] for a, b in zip(plan, plan[1:]))
    # Steady rain of 1 mm/h must total `lead` mm.
    assert sum(end - start for start, end in plan) == lead


def test_gap_gives_no_total():
    assert plan_windows(12, lambda t: [(6, 12)] if t == 12 else []) is None


@pytest.mark.parametrize("window, line", [
    ((0, 24), ":APCP:surface:0-1 day acc fcst:"),
    ((0, 27), ":APCP:surface:0-27 hour acc fcst:"),
])
def test_search_string_matches_only_its_record(window, line):
    pattern = window_search_string(window)
    assert re.search(pattern, line)
    assert not re.search(pattern, ":APCP:surface:18-24 hour acc fcst:")
