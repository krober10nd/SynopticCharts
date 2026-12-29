"""evaluation/discussions.py: what is saved, and what is kept away from training."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))
import discussions  # noqa: E402
import reading  # noqa: E402

TEXT = """
Area Forecast Discussion
National Weather Service New York NY
816 AM EST Mon Jan 4 2027

.SHORT TERM /Through Tuesday/...
Gusts reach 40 mph this afternoon. {more}

&&

$$
"""


def service(products, broken=()):
    def ask(path):
        if path.startswith("/products/types/"):
            code = path.rsplit("/", 1)[1]
            return {"@graph": [{"id": k, "issuanceTime": "2027-01-04T13:16:00+00:00"} for k, office in products.items() if office == code]}
        key = path.rsplit("/", 1)[1]
        if key in broken:
            raise RuntimeError("busy")
        return {"productText": TEXT.format(more=f"Snow follows in the {key} hills on Tuesday.")}
    return ask


def test_each_run_saves_only_what_is_new(tmp_path):
    kept = tmp_path / "kept"
    assert discussions.collect(kept, kept, service({"a": "OKX", "b": "BOX"}), "2027-01-04") == 2
    assert discussions.collect(kept, kept, service({"a": "OKX", "b": "BOX", "c": "BOX"}), "2027-01-07") == 1
    assert discussions.collect(kept, kept, service({"c": "BOX"}), "2027-01-11") == 0
    assert [p.name for p in sorted(kept.iterdir())] == ["2027-01-04.jsonl.xz", "2027-01-07.jsonl.xz"]
    assert {p["id"] for p in discussions.load(kept)} == {"a", "b", "c"}


def test_one_that_failed_is_asked_for_again_and_many_are_noticed(tmp_path):
    products = {f"p{k}": "OKX" for k in range(20)}
    assert discussions.collect(tmp_path, tmp_path, service(products, {"p3"}), "1") == 19
    assert discussions.collect(tmp_path, tmp_path, service(products), "2") == 1

    def down(path):
        raise RuntimeError("down")

    with pytest.raises(SystemExit):
        discussions.collect(tmp_path, tmp_path, down, "3")


def product(text, office="OKX", issued="2027-01-04T13:16:00+00:00", key="x"):
    return {"id": key, "office": office, "issued": issued, "text": text}


def test_a_sentence_is_given_once_with_what_stands_before_it():
    twice = [product(TEXT.format(more="Snow follows on Tuesday."), key=k) for k in ("x", "y")]
    rows = list(discussions.training_sentences(twice))
    assert [r["text"] for r in rows] == ["Gusts reach 40 mph this afternoon.", "Snow follows on Tuesday."]
    assert rows[1]["before"] == ["Gusts reach 40 mph this afternoon."] and rows[1]["rules"]["subjects"] == ["snow"]


def test_nothing_from_the_test_is_trained_on():
    tested = reading.sentences()
    said = next(s["text"] for s in tested if s["rules"]["subjects"])
    elsewhere = list(discussions.training_sentences([product(TEXT.format(more=said))]))
    assert [r["text"] for r in elsewhere] == ["Gusts reach 40 mph this afternoon."]
    office = tested[0]["office"]
    assert not list(discussions.training_sentences([product(TEXT.format(more=""), office, "2026-12-29T08:00:00+00:00")]))
    assert list(discussions.training_sentences([product(TEXT.format(more=""), office, "2027-01-04T08:00:00+00:00")]))
    samples = [product(p.read_text(), p.stem, "2027-01-04T08:00:00+00:00", p.stem) for p in (reading.HERE / "discussions").glob("*.txt")]
    assert not list(discussions.training_sentences(samples))
