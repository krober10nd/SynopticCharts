from synoptic_charts.places import find
from synoptic_charts.viewer import load_cities


def test_finds_small_and_large_places():
    assert find("Glen Cove, NY")[0][:2] == ("Glen Cove", "NY")
    assert find("montauk")[0][1] == "NY"
    assert find("Boston")[0][:2] == ("Boston", "MA")
    assert find("montreal")[0][0] == "Montréal"


def test_saint_and_state_and_nothing():
    assert find("st louis")[0] == find("Saint Louis, MO")[0]
    assert {p[1] for p in find("Springfield, IL")} == {"IL"}
    assert find("") == find("zzzzqq") == []


def test_labels_start_with_the_most_prominent():
    ranks = [c[3] for c in load_cities()]
    assert ranks == sorted(ranks) and len(ranks) > 500
    assert "New York" in [c[0] for c in load_cities()[:8]]
