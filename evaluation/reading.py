"""Experimental. Who reads better, the app's rules or a small language model? No verdict yet.

    python evaluation/reading.py page                          # the labeling page, from the texts in reading/
    python evaluation/reading.py read rules                    # what the app's rules make of every item
    python evaluation/reading.py read qwen3.5:2b               # the same from a model on this computer
    python evaluation/reading.py score                         # everything read so far, against Claude's answers
    python evaluation/reading.py score --labels labels.json    # the same against the labels made by hand

A model is asked through the interface that Ollama, llama.cpp and LM Studio share. ``--url`` says where it
listens; the default is Ollama's. It sees the same text as the person who labels, and its answer is held to a
fixed form. It never sees the weather, the labels or what the rules said.

Settled before any label or result was seen:

* Sentences: 21 offices drawn at random in five bands of longitude, without the four real ones in tests/. From each,
  the first and last paragraph of the forecast sections, and the middle one if those hold fewer than 8 sentences;
  at most the first 8 sentences of a paragraph. All were written on 28 or 29 December 2026.
* Subject: right if the subject the app would open first is among those labeled. Nothing found is right only
  where nothing was labeled.
* Time: right if the hours read and the hours labeled share at least half of all the hours in either, in blocks
  of 6 hours. Sentences labeled as having no clear time are left out.
* Denial: right if it is seen that the sentence says something will not happen. The rules cannot see this.
* A sentence is wholly right if all of these are.
* Place, stance, uncertainty and cause were added after the first 40 labels, and before any label of them or any
  model was seen. Each has a column of its own and no part in "wholly" or in a verdict, since the rules read only
  the place. Places, kinds of uncertainty and causes are right if at least half of all those read or labeled are in
  both; a place is the same if the words of one hold those of the other. Stance has to be the same.
* Questions: right if the kind is, and for questions on uncertainty also the variable, place and time. Something
  missing from the question has to be found missing. A question that the rules turn away counts as "other".
* "Rules, then model" uses the model only where the rules found nothing (sentences) or gave up (questions).
* A model is better, or worse, than the rules only if the 90% range of the difference leaves out zero. Offices
  are drawn again for that, since sentences of one office are alike, and questions one by one.
* No verdict below 60 labeled sentences or 25 questions.

So far: 40 sentences labeled by hand, no question, and no model run. On those 40 the rules had the subject right
in 34, the time in 9 of 21, and all of it in 24. The rules for time were then mended with those sentences in
view, so ``used.json`` sets them aside: they are shown on a line of their own and count toward no verdict.

There are two keys. ``labels.json`` was made by hand. ``labels-claude.json`` holds Claude's answers to the other 172
sentences, given without seeing what the rules read, and for the 50 questions the readings it proposed when it wrote
them. Against those the mended rules have the subject right in 151 of 172, the time in 101 of 146, all of a sentence
in 110 (64%, 90% range 56 to 72), and 27 of 50 questions. How often Claude and a meteorologist agree is not known
yet. These answers are for testing only: nothing may be trained on them, since Anthropic's terms limit that.

Every sentence is from one winter week, so nothing here says how summer thunderstorms are read. The questions
were written by Claude, with a proposed reading that the labeler confirms or changes, so they may be easier or
harder than what people really type.
"""

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent / "reading"
sys.path.insert(0, str(ROOT))

RUN = datetime(2026, 12, 29)  # the run that the questions are asked of, UTC
LEADS = list(range(0, 121, 12))
PARTS = ("night", "morning", "afternoon", "evening")  # from 00, 06, 12 and 18
DAYS = 8
FIELDS = {
    "gust": "wind gusts at the ground", "wind925": "wind at 925 mb", "precip": "precipitation or rain", "snow": "snow", "ice": "freezing rain or sleet",
    "t2m": "temperature at the ground", "t850": "temperature at 850 mb", "z500": "500 mb height, troughs and ridges", "mslp": "sea-level pressure, surface lows",
    "pwat": "moisture, precipitable water", "cape": "instability, thunderstorms", "severe": "severe thunderstorm potential",
}
KINDS = {
    "uncertainty": "asks what drives, explains or controls the uncertainty, spread or disagreement in a forecast value",
    "forecast": "asks what the weather will be, or how likely it is",
    "other": "anything else: a variable not in the list, a time out of range, a definition, how a model did, a trend between runs",
}
STANCES = {
    "expected": "it is expected, or stated as what will happen",
    "possible": "it may happen: a chance, a risk, or only in some models",
    "ruled_out": "it will not happen, or is not expected",
    "not_forecast": "no forecast: weather now or before, how models compare, or a remark",
}
DOUBTS = {
    "timing": "when it comes or ends", "track": "where a low, trough, front or band goes", "amount": "how much, how strong or how warm",
    "type": "rain, snow or ice", "whether": "whether it happens at all", "general": "low confidence or differences between models without saying in what",
}
# Lines that say when a part was written. The page leaves them out.
STAMP = re.compile(r"^As of \d{1,4} ?[AP]M", re.I)
LEAST = {"sentences": 60, "questions": 25}
AGAIN = 4000


# ---------------------------------------------------------------- the items


def slots(day: datetime) -> list:
    """Names of the 6-hour blocks from the day of writing."""
    return [f"{day + timedelta(days=d):%a} {(day + timedelta(days=d)).day} {day + timedelta(days=d):%b} {part}" for d in range(DAYS) for part in PARTS]


def sentences() -> list:
    """Every sentence the app would light, with the paragraph around it and what the rules make of it."""
    from synoptic_charts.discussion import offices
    from synoptic_charts.discussion.link import SUBJECTS, find_places, link
    from synoptic_charts.discussion.text import parse

    out = []
    for path in sorted((HERE / "discussions").glob("*.txt")):
        discussion, office = parse(path.read_text(encoding="utf-8")), offices()[path.stem]
        clock = timedelta(hours=discussion.offset)
        issued = discussion.issued + clock
        day = issued.replace(hour=0, minute=0)
        for p in link(discussion):
            section = discussion.sections[p.section]
            paragraph = section.paragraphs[p.paragraph]
            # The first with a chart is what the page opens.
            shown = sorted(p.subjects, key=lambda k: not SUBJECTS[k].chart)
            first, last = ((t + clock - day).total_seconds() / 21600 for t in (p.start, p.end))
            blocks = [max(0, int(np.floor(first + 1 / 6))), min(DAYS * 4 - 1, int(np.ceil(last - 1 / 6)) - 1)]
            out.append({
                "id": f"{path.stem}-{hashlib.sha1(p.text.encode()).hexdigest()[:6]}", "office": path.stem, "name": f"{office.name}, {office.state}",
                "issued": f"{issued:%a} {issued.day} {issued:%b}, {issued.hour % 12 or 12}:{issued:%M %p}", "day": f"{day:%Y-%m-%d}",
                "section": section.title + (f" ({section.span.lower()})" if section.span else ""), "heading": paragraph.heading,
                "written": f"{section.issued + clock:%a} {(section.issued + clock).hour % 12 or 12}:{section.issued + clock:%M %p}" if section.issued else "",
                "paragraph": paragraph.sentences, "at": p.sentence, "text": p.text,
                "rules": {"subjects": shown, "from": blocks[0], "to": max(blocks), "denied": False, "places": [w.words for w in find_places(p.text)], "gave_up": not p.subjects or p.follows},
            })
    return out


def questions() -> list:
    return json.loads((HERE / "questions.json").read_text(encoding="utf-8"))


def shuffled(items: list) -> list:
    """The same mixed order every time, so that whatever has been labeled so far is a fair sample."""
    return random.Random(2026).sample(items, len(items))


# ---------------------------------------------------------------- the page


def make_page(path: Path) -> None:
    keep = ("id", "name", "issued", "day", "section", "heading", "written", "at")
    items, paragraphs = [s for s in shuffled(sentences()) if not STAMP.match(s["text"])], []
    for s in items:  # each paragraph once, since its sentences share it
        if s["paragraph"] not in paragraphs:
            paragraphs.append(s["paragraph"])
    # What the rules said is left out, so that it cannot sway the labels.
    data = {"paragraphs": paragraphs, "sentences": [{**{k: s[k] for k in keep}, "p": paragraphs.index(s["paragraph"])} for s in items], "questions": shuffled(questions()), "fields": FIELDS,
            "used": json.loads((HERE / "used.json").read_text(encoding="utf-8")), "goal": LEAST,
            "leads": [[h, f"{RUN + timedelta(hours=h - 5):%a} {(RUN + timedelta(hours=h - 5)).hour % 12 or 12} {RUN + timedelta(hours=h - 5):%p}"] for h in LEADS]}
    text = (HERE / "label.html").read_text(encoding="utf-8")
    path.write_text(text.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")), encoding="utf-8")
    print(f"{len(data['sentences'])} sentences and {len(data['questions'])} questions in {path}")


# ---------------------------------------------------------------- the readers


def rules_on_questions() -> dict:
    """The app's own reader, run by Node."""
    import synoptic_charts

    items = questions()
    before = {q["id"]: q for q in items}
    asked = []
    for q in items:
        last = before.get(q["after"])
        asked.append({"id": q["id"], "text": q["text"], "last": last and {"field": last["field"], "place": last["place"], "lead": last["leads"][len(last["leads"]) // 2]}})
    script = """
const Q = require(process.argv[1]), asked = JSON.parse(require("fs").readFileSync(0, "utf8")), out = {};
for (const a of asked.items) {
  let last = null;
  if (a.last) { const p = Q.PLACES[a.last.place.toLowerCase()]; last = {...a.last, lat: p[0], lon: p[1]}; }
  const r = Q.read(a.text, last, asked.leads, asked.cycle), k = r.keep || r;
  out[a.id] = r.problem && !r.keep ? {kind: "other", field: null, place: null, lead: null, gave_up: true, said: r.problem}
    : {kind: "uncertainty", field: k.field || null, place: k.place || null, lead: k.lead || null, gave_up: !!r.problem};
}
console.log(JSON.stringify(out));"""
    given = {"items": asked, "leads": LEADS, "cycle": (RUN - datetime(1970, 1, 1)).total_seconds() * 1000}
    done = subprocess.run(["node", "-e", script, str(Path(synoptic_charts.__file__).parent / "questions.js")], input=json.dumps(given), capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def sentence_request(item: dict) -> tuple:
    """(instructions, text, form of the answer) for one sentence."""
    from synoptic_charts.discussion.link import SUBJECTS

    names = slots(datetime.fromisoformat(item["day"]))
    system = (
        "You read one sentence of a National Weather Service forecast discussion, to choose the weather chart to show beside it.\n"
        "subjects: what the sentence is about, the main one first, from this list only; empty if none fits.\n"
        + "\n".join(f"- {k}: {s.name}" for k, s in SUBJECTS.items())
        + "\nfrom, to: the first and last 6-hour block of the time it speaks of, on the office's clock. Night is midnight to 6 AM, morning 6 AM to noon, "
        "afternoon noon to 6 PM, evening 6 PM to midnight. Use the text around it if the sentence gives no time.\n"
        "stance: how the sentence puts the weather it is about, one of\n" + "\n".join(f"- {k}: {v}" for k, v in STANCES.items())
        + "\nplaces: the places that the sentence itself names, in its own words; empty if it names none.\n"
        "uncertainty: what the sentence says is uncertain; empty if it speaks of no uncertainty. A chance alone, such as 30 percent, is none.\n" + "\n".join(f"- {k}: {v}" for k, v in DOUBTS.items())
        + "\ncauses: where the sentence says that one of the subjects brings about, strengthens or prevents another, the two of them; else empty."
    )
    before = " ".join(item["paragraph"][: item["at"]])
    user = (f"Office: {item['name']}\nWritten: {item['written'] or item['issued']} (discussion of {item['issued']})\nSection: {item['section']}\n"
            + (f"Heading: {item['heading']}\n" if item["heading"] else "") + (f"Before it: {before}\n" if before else "") + f"Sentence: {item['text']}")
    form = {"subjects": {"type": "array", "items": {"type": "string", "enum": list(SUBJECTS)}, "maxItems": 5},
            "from": {"type": "string", "enum": names}, "to": {"type": "string", "enum": names},
            "stance": {"type": "string", "enum": list(STANCES)}, "places": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
            "uncertainty": {"type": "array", "items": {"type": "string", "enum": list(DOUBTS)}, "maxItems": len(DOUBTS)},
            "causes": {"type": "array", "maxItems": 4, "items": {"type": "object", "properties": {k: {"type": "string", "enum": list(SUBJECTS)} for k in ("cause", "effect")},
                                                                 "required": ["cause", "effect"], "additionalProperties": False}}}
    return system, user, form


def question_request(q: dict) -> tuple:
    before = {x["id"]: x for x in questions()}.get(q["after"])
    system = (
        "You turn a question about an ensemble weather forecast into a request. You never answer it.\n"
        "kind: one of\n" + "\n".join(f"- {k}: {v}" for k, v in KINDS.items())
        + "\nfield: the forecast value asked about, or null if none is named:\n" + "\n".join(f"- {k}: {v}" for k, v in FIELDS.items())
        + "\nplace: the full name of the place, or null if none is named.\nlead: hours after the start of the run, or null if no time is given. The times are:\n"
        + "\n".join(f"- {h}: {RUN + timedelta(hours=h - 5):%A %d %B, %I %p} Eastern" for h in LEADS)
        + "\nIt is now Tuesday 29 December 2026. A question that follows another keeps from it whatever it does not change."
    )
    user = (f"Question before: {before['text']}\nIt was read as: " + json.dumps({"field": before["field"], "place": before["place"], "lead": before["leads"][len(before["leads"]) // 2]}) + "\n" if before else "") + f"Question: {q['text']}"
    form = {"kind": {"type": "string", "enum": list(KINDS)}, "field": {"enum": [*FIELDS, None]}, "place": {"type": ["string", "null"]}, "lead": {"enum": [*LEADS, None]}}
    return system, user, form


def ask(url: str, model: str, system: str, user: str, form: dict) -> dict:
    """One answer in the form asked for, or {"failed": why}. Answers off the form are kept as failures, not repaired."""
    schema = {"type": "object", "properties": form, "required": list(form), "additionalProperties": False}
    body = {"model": model, "temperature": 0, "seed": 1, "max_tokens": 2000, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "reading", "strict": True, "schema": schema}}}
    # Models that think first are asked not to: it takes far longer. Checked against a stand-in server only.
    body["reasoning_effort"] = "none"
    request = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    began = time.time()
    with urllib.request.urlopen(request, timeout=600) as reply:
        text = json.load(reply)["choices"][0]["message"].get("content") or ""
    took = round(time.time() - began, 2)
    try:
        answer = json.loads(re.sub(r"^```(?:json)?|```$", "", text.strip()).strip())
        for key, rule in form.items():
            listed = rule.get("type") == "array"
            if listed and not isinstance(answer[key], list):
                raise ValueError(f"{key} is not a list")
            for value in answer[key] if listed else [answer[key]]:
                pairs = [(value[k], r.get("enum")) for k, r in rule["items"]["properties"].items()] if listed and "properties" in rule["items"] else [(value, (rule["items"] if listed else rule).get("enum"))]
                if any(allowed is not None and v not in allowed for v, allowed in pairs):
                    raise ValueError(f"{key} is off the list")
        return {**{k: answer[k] for k in form}, "seconds": took}
    except (ValueError, KeyError, TypeError) as error:
        return {"failed": str(error), "text": text[:400], "seconds": took}


def read_all(reader: str, url: str) -> Path:
    path = HERE / "answers" / (re.sub(r"[^\w.-]+", "-", reader) + ".json")
    path.parent.mkdir(exist_ok=True)
    if reader == "rules":
        out = {"reader": reader, "sentences": {s["id"]: s["rules"] for s in sentences()}, "questions": rules_on_questions()}
    else:
        # What was read before is kept, so a long run can be stopped and taken up again.
        out = json.loads(path.read_text()) if path.exists() else {"reader": reader, "sentences": {}, "questions": {}}
        for part, items, request in (("sentences", shuffled(sentences()), sentence_request), ("questions", shuffled(questions()), question_request)):
            for n, item in enumerate(items, 1):
                if item["id"] in out[part]:
                    continue
                system, user, form = request(item)
                try:
                    answer = ask(url, reader, system, user, form)
                except (urllib.error.URLError, TimeoutError, KeyError) as error:
                    detail = error.read().decode(errors="replace")[:300] if isinstance(error, urllib.error.HTTPError) else ""
                    raise SystemExit(f"No answer from {url} for {reader}: {error} {detail}\nIs the server running, and the model downloaded?") from error
                if part == "sentences" and "failed" not in answer:
                    names = slots(datetime.fromisoformat(item["day"]))
                    first, last = names.index(answer["from"]), names.index(answer["to"])
                    answer.update({"from": min(first, last), "to": max(first, last), "denied": answer["stance"] == "ruled_out"})
                out[part][item["id"]] = answer
                path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
                if n % 20 == 0 or n == len(items):
                    print(f"{part}: {n} of {len(items)}", flush=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return path


# ---------------------------------------------------------------- the score


def plain(place) -> str:
    return re.sub(r"[^a-z0-9.]", "", str(place).lower())


def alike(said: list, meant: list, same=lambda a, b: a == b) -> bool:
    """Whether at least half of all that was said or meant is in both. Nothing is only like nothing."""
    if not said or not meant:
        return not said and not meant
    both = min(sum(any(same(a, b) for b in meant) for a in said), sum(any(same(a, b) for a in said) for b in meant))
    return both >= 0.5 * (len(said) + len(meant) - both)


def same_place(a: str, b: str) -> bool:
    a, b = (set(re.findall(r"[a-z0-9]+", x.lower())) - {"the", "of", "and", "in", "over", "across"} for x in (a, b))
    return bool(a and b) and (a <= b or b <= a)


def judge_more(label: dict, answer: dict) -> dict:
    """Place, stance, uncertainty and cause; None where the label or the reader has no such part."""
    out = {}
    for key, part in (("place", "places"), ("stance", "stance"), ("doubt", "uncertainty"), ("cause", "causes")):
        if label.get(part) is None or (part not in answer and "failed" not in answer):
            out[key] = None
        elif "failed" in answer:
            out[key] = 0
        elif part == "stance":
            out[key] = int(answer[part] == label[part])
        else:
            out[key] = int(alike(answer[part], label[part], same_place if part == "places" else lambda a, b: a == b))
    return out


def judge_sentence(label: dict, answer: dict) -> dict:
    """What is right about one reading; None where it does not count."""
    more = judge_more(label, answer)
    if "failed" in answer:
        timed = label["from"] is not None
        return {"subject": 0, "time": 0 if timed else None, "denial": 0, "wholly": 0, **more}
    said, meant = answer["subjects"], label["subjects"]
    subject = said[0] in meant if said and meant else not said and not meant
    hours = None
    if label["from"] is not None:
        a, b = set(range(answer["from"], answer["to"] + 1)), set(range(label["from"], label["to"] + 1))
        hours = len(a & b) >= 0.5 * len(a | b)
    denial = answer["denied"] == label["denied"]
    return {"subject": int(subject), "time": None if hours is None else int(hours), "denial": int(denial), "wholly": int(subject and hours is not False and denial), **more}


def judge_question(label: dict, answer: dict) -> dict:
    if "failed" in answer:
        return {"kind": 0, "variable": 0, "place": 0, "time": 0, "wholly": 0}
    kind = answer["kind"] == label["kind"]
    parts = {
        "variable": answer["field"] == label["field"],
        "place": (not answer["place"]) if not label["place"] else bool(answer["place"]) and plain(answer["place"]) in {plain(p) for p in [label["place"], *label.get("also", [])]},
        "time": answer["lead"] in label["leads"] if label["leads"] else answer["lead"] is None,
    }
    if label["kind"] != "uncertainty":  # the rest is not used then
        return {"kind": int(kind), **dict.fromkeys(parts), "wholly": int(kind)}
    return {"kind": int(kind), **{k: int(v) for k, v in parts.items()}, "wholly": int(kind and all(parts.values()))}


def spread(rows: list, groups: list) -> tuple:
    """Middle 90% of the mean when groups are drawn again."""
    names = sorted(set(groups))
    total = np.array([sum(r for r, g in zip(rows, groups) if g == n) for n in names], float)
    count = np.array([sum(g == n for g in groups) for n in names], float)
    draw = np.random.default_rng(1).integers(0, len(names), (AGAIN, len(names)))
    return tuple(np.percentile(total[draw].sum(1) / count[draw].sum(1), [5, 95]))


def score(labels: dict, readers: dict, used: list = ()) -> str:
    """The table and the verdicts. ``used`` are items that a reader was changed with, which no longer test it."""
    lines = []
    office = {s["id"]: s["office"] for s in sentences()}
    for part, judge, columns in (("sentences", judge_sentence, ("wholly", "subject", "time", "denial", "place", "stance", "doubt", "cause")), ("questions", judge_question, ("wholly", "kind", "variable", "place", "time"))):
        known = {k: v for k, v in labels.get(part, {}).items() if not v.get("skipped")}
        spent = {k: known.pop(k) for k in used if k in known}
        if spent and "rules" in readers:
            found = [judge(label, readers["rules"][part][k])["wholly"] for k, label in spent.items()]
            lines.append(f"\nSet aside: {len(spent)} {part} that the rules were mended with. They get {sum(found)} of them wholly right now, which proves nothing.")
        if not known:
            lines.append(f"\n{part.capitalize()}: none labeled {'since' if spent else 'yet'}.")
            continue
        every = {name: answers[part] for name, answers in readers.items() if set(known) <= set(answers[part])}
        for name in [n for n in readers if n not in every]:
            lines.append(f"\n{name} has not read every labeled item in {part}, so it is left out. Run it again to finish.")
        for name in [n for n in every if n != "rules" and "rules" in every]:
            every[f"rules, then {name}"] = {k: every[name][k] if a.get("gave_up") else a for k, a in every["rules"].items() if k in every[name]}
        enough = len(known) >= LEAST[part]
        lines.append(f"\n{part.capitalize()}: {len(known)} labeled" + (f", {sum(v['denied'] for v in known.values())} of them denials" if part == "sentences" else "")
                     + ("" if enough else f". Too few for a verdict, which takes {LEAST[part]}") + ".")
        lines.append(f"{'':38}" + "".join(f"{c:>10}" for c in columns) + f"{'90% range':>14}{'seconds':>10}")
        judged = {name: {k: judge(label, answers[k]) for k, label in known.items()} for name, answers in every.items()}
        groups = [office[k] if part == "sentences" else k for k in known]
        for name, found in judged.items():
            shares = [[found[k][c] for k in known if found[k][c] is not None] for c in columns]
            low, high = spread([found[k]["wholly"] for k in known], groups)
            took = [every[name][k]["seconds"] for k in known if "seconds" in every[name][k]]
            lines.append(f"{name[:37]:38}" + "".join(f"{100 * np.mean(s):9.0f}%" if s else f"{'–':>10}" for s in shares) + f"{100 * low:8.0f}–{100 * high:.0f}%" + (f"{np.median(took):10.1f}" if took else f"{'–':>10}"))
        for name, found in judged.items():
            if name == "rules" or "rules" not in judged:
                continue
            change = [found[k]["wholly"] - judged["rules"][k]["wholly"] for k in known]
            low, high = spread(change, groups)
            verdict = "too few to say" if not enough else "better than the rules" if low > 0 else "worse than the rules" if high < 0 else "no clear difference from the rules"
            lines.append(f"{name}: {100 * np.mean(change):+.0f} points ({100 * low:+.0f} to {100 * high:+.0f}), {verdict}. "
                         f"It fixed {sum(c > 0 for c in change)} and broke {sum(c < 0 for c in change)}.")
    return "\n".join(lines).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    page = commands.add_parser("page")
    page.add_argument("path", nargs="?", default="label.html", type=Path)
    read = commands.add_parser("read")
    read.add_argument("reader", help="rules, or the name of a model")
    read.add_argument("--url", default="http://localhost:11434/v1")
    commands.add_parser("score").add_argument("--labels", default="labels-claude.json", help="a file in evaluation/reading")
    given = parser.parse_args()
    if given.command == "page":
        make_page(given.path)
    elif given.command == "read":
        print(f"Written to {read_all(given.reader, given.url)}")
    else:
        labels = HERE / given.labels
        if not labels.exists():
            raise SystemExit(f"There are no labels yet. Save them from the labeling page as {labels}.")
        readers = {a["reader"]: a for a in (json.loads(p.read_text(encoding="utf-8")) for p in sorted((HERE / "answers").glob("*.json")))}
        if not readers:
            raise SystemExit("Nothing has been read yet. Start with: python evaluation/reading.py read rules")
        key = json.loads(labels.read_text(encoding="utf-8"))
        print(f"Answers by: {key.get('by', 'hand')}\n")
        print(score(key, dict(sorted(readers.items(), key=lambda x: x[0] != "rules")), json.loads((HERE / "used.json").read_text(encoding="utf-8"))))


if __name__ == "__main__":
    main()
