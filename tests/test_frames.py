"""A stored time must come back as it was, and show the same thing."""

import numpy as np
import pytest

from synoptic_charts.explain import mark
from synoptic_charts.frames import GAP, load, quantize, restore, save
from test_explain import REGION, with_mixing


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    original = with_mixing()
    path = tmp_path_factory.mktemp("frames") / "time.npz"
    save(original, path, {"extent": [-100.0, -50.0, 25.0, 57.0]})
    return original, load(path), path


def test_quantizing_keeps_gaps_and_precision():
    values = np.array([[-3.0, np.nan], [1234.5, 0.25]])
    whole, scale, offset = quantize(values)
    assert whole[0, 1] == GAP and (whole != GAP).sum() == 3
    np.testing.assert_allclose(restore(whole, scale, offset), values, atol=1237.5 / 60000)
    flat = quantize(np.full((2, 2), 7.0))
    np.testing.assert_allclose(restore(*flat), 7.0)


def test_round_trip(pair):
    original, stored, path = pair
    i = np.isin(original.grid.lat, stored.grid.lat)
    j = np.isin(original.grid.lon, stored.grid.lon)
    for a, b in zip(original.panels, stored.panels):
        cut = a.result.total[np.ix_(i, j)]
        np.testing.assert_allclose(b.result.total, cut, atol=np.nanmax(np.abs(cut)) * 1e-4)
        assert list(a.result.terms) == list(b.result.terms) and (a.result.vector is None) == (b.result.vector is None)
    assert (stored.model, stored.cycle, stored.lead_time) == (original.model, original.cycle, original.lead_time)
    assert stored.surface.hours == original.surface.hours


def test_same_examples_after_storing(pair):
    original, stored, _ = pair
    mark(stored, REGION)
    for a, b in zip(original.panels, stored.panels):
        assert [(e.lat, e.lon) for e in a.examples] == [(e.lat, e.lon) for e in b.examples]
        assert [e.sentence for e in a.examples] == [e.sentence for e in b.examples]
    assert [e.sentence for e in original.mixing_examples] == [e.sentence for e in stored.mixing_examples]
