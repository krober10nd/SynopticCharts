"""The labels, the judging and the page of evaluation/reading.py."""

import io
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))
import reading  # noqa: E402

LABEL = {"subjects": ["snow", "wind"], "from": 4, "to": 7, "denied": False}


def answer(**change):
    return {**LABEL, "subjects": ["snow"], **change}


@pytest.mark.parametrize("change, wrong", [
    ({}, set()),
    ({"subjects": ["wind", "rain"]}, set()),  # the one opened first is among those labeled
    ({"subjects": ["rain", "snow"]}, {"subject"}),
    ({"subjects": []}, {"subject"}),
    ({"from": 4, "to": 5}, set()),  # half of the hours
    ({"from": 7, "to": 9}, {"time"}),
    ({"denied": True}, {"denial"}),
])
def test_a_sentence_is_judged_by_its_parts(change, wrong):
    found = reading.judge_sentence(LABEL, answer(**change))
    assert {k for k, v in found.items() if v == 0} == wrong | ({"wholly"} if wrong else set())


MORE = {"stance": "possible", "places": ["Ohio Valley", "New Jersey"], "uncertainty": ["track"], "causes": [{"cause": "trough", "effect": "low"}]}


@pytest.mark.parametrize("change, wrong", [
    ({}, set()),
    ({"places": ["the Ohio Valley", "off New Jersey"]}, set()),
    ({"places": ["New Jersey"]}, set()),  # half of them
    ({"places": []}, {"place"}),
    ({"places": ["New Jersey", "Maine", "Texas"]}, {"place"}),
    ({"stance": "expected"}, {"stance"}),
    ({"uncertainty": ["track", "timing"]}, set()),
    ({"uncertainty": ["amount"]}, {"doubt"}),
    ({"causes": [{"cause": "low", "effect": "trough"}]}, {"cause"}),  # the wrong way round
])
def test_the_parts_added_later_have_no_say_in_the_verdict(change, wrong):
    found = reading.judge_sentence({**LABEL, **MORE}, {**answer(), **MORE, **change})
    assert {k for k, v in found.items() if v == 0} == wrong and found["wholly"] == 1


def test_a_part_that_was_not_labeled_or_cannot_be_read_does_not_count():
    parts = ("place", "stance", "doubt", "cause")
    old, rules = reading.judge_sentence(LABEL, {**answer(), **MORE}), reading.judge_sentence({**LABEL, **MORE}, {**answer(), "places": ["Ohio Valley", "New Jersey"]})
    assert all(old[k] is None for k in parts) and rules["place"] == 1 and all(rules[k] is None for k in parts[1:])


def test_answers_off_the_form_are_failures(monkeypatch):
    item = reading.sentences()[0]
    system, user, form = reading.sentence_request(item)
    names = form["from"]["enum"]
    good = {"subjects": ["snow"], "from": names[4], "to": names[5], **MORE}

    def given(content):
        reply = io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())
        monkeypatch.setattr(reading.urllib.request, "urlopen", lambda *a, **k: reply)
        return reading.ask("http://here", "m", system, user, form)

    assert given(json.dumps(good))["causes"] == MORE["causes"]
    for bad in ({"stance": "maybe"}, {"uncertainty": "track"}, {"causes": [{"cause": "ghost", "effect": "low"}]}, {"causes": ["low"]}, {"subjects": ["ghost"]}):
        assert "failed" in given(json.dumps({**good, **bad})), bad
    assert "failed" in given("sorry")


def test_no_clear_time_is_not_counted_and_nothing_can_be_right():
    found = reading.judge_sentence({"subjects": [], "from": None, "to": None, "denied": False}, answer(subjects=[]))
    assert {k: found[k] for k in ("subject", "time", "denial", "wholly")} == {"subject": 1, "time": None, "denial": 1, "wholly": 1}
    assert reading.judge_sentence(LABEL, {"failed": "off the list"})["wholly"] == 0


def test_questions():
    label = {"kind": "uncertainty", "field": "gust", "place": "New York City", "also": ["NYC"], "leads": [48, 60]}
    right = {"kind": "uncertainty", "field": "gust", "place": "nyc", "lead": 60}
    assert reading.judge_question(label, right)["wholly"] == 1
    assert reading.judge_question(label, {**right, "lead": None})["wholly"] == 0
    assert reading.judge_question({**label, "place": None}, right)["place"] == 0  # a place that nobody named
    # What is asked for decides alone where the page has no answer.
    assert reading.judge_question({**label, "kind": "forecast"}, {**right, "kind": "forecast", "field": "snow"})["wholly"] == 1


def test_items_are_whole_and_none_was_seen_before():
    found = reading.sentences()
    assert len({s["id"] for s in found}) == len(found) >= 200 and len({s["office"] for s in found}) == 21
    seen = " ".join(" ".join(p.read_text().split()) for p in (Path(__file__).parent / "discussions").glob("*.txt"))
    assert not [s for s in found if s["text"] in seen]
    ids = [q["id"] for q in reading.questions()]
    assert len(set(ids)) == len(ids) == 50
    assert all(q["after"] is None or q["after"] in ids for q in reading.questions())
    assert all(q["field"] in (None, *reading.FIELDS) and q["kind"] in reading.KINDS and set(q["leads"] or []) <= set(reading.LEADS) for q in reading.questions())


def test_the_page_does_not_give_the_rules_away(tmp_path):
    reading.make_page(tmp_path / "label.html")
    data = json.loads(re.search(r'id="data">(.*?)</script>', (tmp_path / "label.html").read_text(), re.S)[1])
    assert len(data["sentences"]) == len([s for s in reading.sentences() if not reading.STAMP.match(s["text"])]) and "rules" not in data["sentences"][0] and "gave_up" not in json.dumps(data)
    # The parts are named alike on the page and in the form that a model fills in.
    page = (tmp_path / "label.html").read_text()
    assert all(re.search(rf"\b{k}: \"", page) for k in [*reading.STANCES, *reading.DOUBTS])
    first = data["sentences"][0]
    assert first["id"].split("-")[1] and data["paragraphs"][first["p"]][first["at"]]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_a_few_labels_give_no_verdict():
    rules = {"reader": "rules", "sentences": {s["id"]: s["rules"] for s in reading.sentences()}, "questions": reading.rules_on_questions()}
    some = {q["id"]: q for q in reading.questions()[:5]}
    other = {"reader": "other", "sentences": {}, "questions": {k: {"failed": "no", "seconds": 1.0} for k in some}}
    text = reading.score({"questions": some}, {"rules": rules, "other": other})
    assert "Too few for a verdict" in text and "too few to say" in text and "none labeled yet" in text


def test_sentences_the_rules_were_mended_with_count_toward_nothing():
    rules = {"reader": "rules", "sentences": {s["id"]: s["rules"] for s in reading.sentences()}, "questions": {}}
    labels = json.loads((reading.HERE / "labels.json").read_text())
    used = json.loads((reading.HERE / "used.json").read_text())
    assert set(used) <= set(labels["sentences"]) and set(labels["sentences"]) <= set(rules["sentences"])
    text = reading.score({"sentences": {k: labels["sentences"][k] for k in used}}, {"rules": rules}, used)
    assert f"Set aside: {len(used)}" in text and "Sentences: none labeled since" in text


def test_the_second_key_is_whole_and_apart_from_the_first():
    key = json.loads((reading.HERE / "labels-claude.json").read_text())
    text = {s["id"]: s["text"] for s in reading.sentences()}
    assert not set(key["sentences"]) & set(json.loads((reading.HERE / "used.json").read_text()))
    assert set(key["questions"]) == {q["id"] for q in reading.questions()}
    for k, label in key["sentences"].items():
        assert label["stance"] in reading.STANCES and set(label["uncertainty"]) <= set(reading.DOUBTS)
        assert label["denied"] == (label["stance"] == "ruled_out") and all(c["cause"] in label["subjects"] and c["effect"] in label["subjects"] for c in label["causes"])
        assert all(word.lower() in text[k].lower() for place in label["places"] for word in place.split()), k
        assert (label["from"] is None) == (label["to"] is None) and (label["from"] is None or 0 <= label["from"] <= label["to"] < 32)


def test_a_range_comes_from_groups():
    low, high = reading.spread([1] * 10 + [0] * 10, ["a"] * 10 + ["b"] * 10)
    assert (low, high) == (0, 1)  # two groups say little, however many items are in them
