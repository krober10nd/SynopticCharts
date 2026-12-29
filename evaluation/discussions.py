"""Experimental. Saves forecast discussions as they are written, as text to train a small reader with.

    python evaluation/discussions.py collect new/ --before before/   # whatever the service has that before/ does not
    python evaluation/discussions.py download discussions/           # everything saved so far, from GitHub
    python evaluation/discussions.py sentences discussions/ out.jsonl.xz
    python evaluation/discussions.py count discussions/

The National Weather Service keeps a discussion for about a week. ``.github/workflows/discussions.yml`` collects
on Mondays and Thursdays, so that one run can fail without a gap. Each run adds one file, named for its day,
to the release "discussions" on GitHub and changes none of those before: a line of JSON for each discussion,
compressed. They are kept there and not in a branch, where every clone of the repository would carry them.

``sentences`` makes the training text: each sentence once, with what stands before it and what the app's rules
make of it. The rules' reading is there to compare with. To train on it would teach a model their mistakes.
What the test in ``reading.py`` holds is left out, and so is all that its 21 offices wrote from 28 to 30 December
2026, since a discussion is often sent again with a few words changed.
"""

import argparse
import json
import lzma
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

RELEASE = "https://api.github.com/repos/krober10nd/SynopticCharts/releases/tags/discussions"
AT_ONCE = 4  # requests; the service is shared
TRIES = 5
TESTED = ("2026-12-28", "2026-12-31")  # from, and up to but without


def get(path: str, wait: float = 2.0):
    """An answer of the service, or None where it has nothing. Waits longer each time that it is busy."""
    import requests

    from synoptic_charts.official import HEADERS, SERVICE

    for attempt in range(TRIES):
        try:
            reply = requests.get(SERVICE + path, headers=HEADERS, timeout=30)
            if reply.status_code == 404:
                return None
            if reply.status_code == 200:
                return reply.json()
            problem = f"status {reply.status_code}"
        except (requests.RequestException, ValueError) as error:
            problem = str(error)
        if attempt < TRIES - 1:
            time.sleep(wait * 2**attempt)
    raise RuntimeError(f"{path}: {problem}")


def load(folder: Path):
    """Every discussion saved in a folder, once, oldest first."""
    found = {}
    for path in sorted(Path(folder).glob("*.jsonl.xz")):
        with lzma.open(path, "rt", encoding="utf-8") as file:
            for line in file:
                product = json.loads(line)
                found.setdefault(product["id"], product)
    return sorted(found.values(), key=lambda p: (p["issued"], p["office"]))


def save(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with lzma.open(path, "wt", encoding="utf-8", preset=9) as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def collect(folder: Path, before: Path, ask=get, today: str = "") -> int:
    """Save the discussions that are not in ``before``. Fails if much of what is listed could not be had."""
    from synoptic_charts.discussion import offices

    known, problems = {p["id"] for p in load(before)} if before else set(), []

    def attempt(path):
        try:
            return ask(path)
        except Exception as error:
            problems.append(str(error))
            return None

    with ThreadPoolExecutor(AT_ONCE) as pool:
        codes = sorted(offices())
        lists = pool.map(lambda code: (code, (attempt(f"/products/types/AFD/locations/{code}") or {}).get("@graph", [])), codes)
        wanted = [(code, p["id"], p["issuanceTime"]) for code, listed in lists for p in listed if p["id"] not in known]
        texts = pool.map(lambda w: (attempt(f"/products/{w[1]}") or {}).get("productText"), wanted)
        rows = [{"id": key, "office": code, "issued": issued, "text": text} for (code, key, issued), text in zip(wanted, texts) if text]
    rows.sort(key=lambda p: (p["office"], p["issued"]))  # those much alike side by side, so they take little room
    print(f"{len(rows)} new discussions from {len({p['office'] for p in rows})} offices, {len(known)} known before, {len(problems)} failures")
    for problem in problems[:10]:
        print("  " + problem)
    if rows:
        path = Path(folder) / f"{today or datetime.now(timezone.utc).strftime('%Y-%m-%d-%H%M')}.jsonl.xz"
        save(rows, path)
        print(f"{path}: {path.stat().st_size / 1e6:.1f} MB")
    # What is missing now is asked for again next time, but a service that mostly fails has to be noticed.
    if len(problems) > 0.1 * (len(codes) + len(wanted)) or (not rows and not known):
        raise SystemExit("Too much could not be fetched.")
    return len(rows)


def download(folder: Path) -> None:
    """The files of the release that are not here yet."""
    import requests

    reply = requests.get(RELEASE, timeout=30)
    reply.raise_for_status()
    folder.mkdir(parents=True, exist_ok=True)
    for asset in reply.json()["assets"]:
        path = folder / Path(asset["name"]).name
        if path.name.endswith(".jsonl.xz") and not path.exists():
            file = requests.get(asset["browser_download_url"], timeout=300)
            file.raise_for_status()
            part = path.with_suffix(".part")
            part.write_bytes(file.content)
            part.rename(path)
            print(path)


def plain(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def training_sentences(products):
    """Each different sentence of forecasts, with its context, without anything the test holds."""
    import reading
    from synoptic_charts.discussion import offices
    from synoptic_charts.discussion.link import link
    from synoptic_charts.discussion.text import parse, utc

    tested = reading.sentences()
    held, theirs = {plain(s["text"]) for s in tested}, {s["office"] for s in tested}
    seen = set(held)
    for product in products:
        if product["office"] in theirs and TESTED[0] <= product["issued"][:10] < TESTED[1]:
            continue
        discussion = parse(product["text"])
        if discussion.issued is None:
            continue
        for p in link(discussion):
            key = plain(p.text)
            if key in seen or len(key.split()) < 4:
                continue
            seen.add(key)
            section = discussion.sections[p.section]
            paragraph = section.paragraphs[p.paragraph]
            office = offices()[product["office"]]
            yield {
                "id": f"{product['id']}/{p.section}.{p.paragraph}.{p.sentence}", "office": f"{office.name}, {office.state}", "issued": utc(section.issued or discussion.issued),
                "clock": discussion.offset, "section": section.title, "span": section.span, "kind": section.kind, "heading": paragraph.heading,
                "before": paragraph.sentences[: p.sentence], "text": p.text,
                "rules": {"subjects": p.subjects, "start": utc(p.start), "end": utc(p.end), "given": bool(p.when)},
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("collect")
    one.add_argument("folder", type=Path)
    one.add_argument("--before", type=Path)
    commands.add_parser("download").add_argument("folder", type=Path)
    commands.add_parser("count").add_argument("folder", type=Path)
    text = commands.add_parser("sentences")
    text.add_argument("folder", type=Path)
    text.add_argument("out", type=Path)
    given = parser.parse_args()
    if given.command == "collect":
        collect(given.folder, given.before)
    elif given.command == "download":
        download(given.folder)
    else:
        products = load(given.folder)
        if not products:
            raise SystemExit(f"No discussions in {given.folder}. Start with: python evaluation/discussions.py download {given.folder}")
        rows = list(training_sentences(products))
        kinds = Counter(r["kind"] for r in rows)
        print(f"{len(products)} discussions from {len({p['office'] for p in products})} offices, {products[0]['issued'][:10]} to {products[-1]['issued'][:10]}")
        print(f"{len(rows)} different sentences to train on: " + ", ".join(f"{n} {k}" for k, n in kinds.most_common()))
        if given.command == "sentences":
            save(rows, given.out)


if __name__ == "__main__":
    main()
