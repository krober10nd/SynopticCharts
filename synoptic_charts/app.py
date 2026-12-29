"""The SynopticCharts app: a small local web server that opens in the browser.

It listens on this computer only, and uses nothing beyond the standard library.
Times are downloaded and worked out ahead of need, in separate processes, and
kept in the cache: first every time of the latest runs, then of the three before.
Whatever is being looked at goes first. The browser draws the maps.
"""

import json
import logging
import multiprocessing
import os
import re
import shutil
import threading
import time
import webbrowser
from collections import deque
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from .config import Config
from .constants import MODELS, REGIONS
from .exceptions import InvalidParameterError

logger = logging.getLogger("synoptic_charts.app")

DEFAULT_PORT = 8765
# Hours after the run time when its files are normally complete.
DELAY = {"GFS": 5, "ECMWF": 9, "GEFS": 7}
ASK_INTERVAL = 12
MEMBER_RUNS = 3  # ensemble runs kept for counting
PAGES = ("ask-", "trend-")  # kept as whole pages; the rest are maps the browser draws
MAX_LEAD = 120
EARLIER_RUNS = 3  # prepared after the latest one
OFFERED_RUNS = 8
RADII_KM = [150, 250, 400, 600, 1000]
DEFAULT_RADIUS_KM = 400
PLACE_LIMITS = (24.0, 50.0, -127.0, -65.0)  # south, north, west, east
TREND_LEADS = list(range(6, MAX_LEAD + 1, 6))  # runs are 6 hours apart, so these are in all of them
RETRY_S, TRIES = 300, 6  # for times not published yet


def recent_cycles(model: str, now: datetime, count: int = OFFERED_RUNS) -> list:
    """Latest runs that should be published, newest first."""
    ready = now - timedelta(hours=DELAY[model])
    latest = ready.replace(hour=ready.hour // 6 * 6, minute=0, second=0, microsecond=0)
    return [latest - timedelta(hours=6 * i) for i in range(count)]


def lead_times(model: str) -> List[int]:
    return [t for t in MODELS[model]["forecast_hours"] if t <= MAX_LEAD]


def normalize(request: dict) -> dict:
    """Check a request and reduce it to what decides the result.

    Raises:
        InvalidParameterError: If anything is not one of the offered choices.
    """
    kind = request.get("kind")
    cycle = str(request.get("cycle", ""))
    if not re.fullmatch(r"\d{10}", cycle):
        raise InvalidParameterError("The run must be given as YYYYMMDDHH")
    try:
        datetime.strptime(cycle, "%Y%m%d%H")
    except ValueError:
        raise InvalidParameterError("The run is not a valid date") from None
    if kind == "ask":
        return {"kind": kind, "cycle": cycle, "lead": MAX_LEAD}  # one page covers every time
    lead = request.get("lead")
    if kind == "trend":
        if type(lead) is not int or lead not in TREND_LEADS:
            raise InvalidParameterError("Runs can be compared every 6 hours, from 6 to 120")
        return {"kind": kind, "cycle": cycle, "lead": lead}
    if kind == "members" and type(lead) is int and lead in TREND_LEADS:
        return {"kind": kind, "cycle": cycle, "lead": lead}
    if kind != "maps":
        raise InvalidParameterError("Unknown kind of request")
    model = request.get("model")
    if model not in MODELS:
        raise InvalidParameterError("Unknown model")
    if type(lead) is not int or lead not in lead_times(model):
        raise InvalidParameterError(f"{model} has no {lead}-hour forecast here")
    return {"kind": kind, "model": model, "cycle": cycle, "lead": lead}


def key_of(wanted: dict) -> str:
    return "-".join(str(wanted[k]) for k in (("model",) if wanted["kind"] == "maps" else ("kind",)) + ("cycle", "lead")).lower()


def build(request: dict, output: str, cache_dir: str) -> str:
    """Work out one time, or one page. Runs in a worker process."""
    import tempfile

    cycle = datetime.strptime(request["cycle"], "%Y%m%d%H")
    if request["kind"] == "members":
        from .members import save_time

        partial = Path(output).with_suffix(".partial")
        save_time(cycle, request["lead"], partial)
        partial.replace(output)
        return output
    # A result appears only once complete, even if the process is stopped.
    partial = Path(output).with_suffix(".partial")
    # Downloads are large and not needed again.
    with tempfile.TemporaryDirectory(dir=cache_dir, prefix="download-") as folder:
        config = Config(cache_dir=Path(folder), output_dir=Path(output).parent)
        if request["kind"] == "maps":
            from .data.fields import fetch_time
            from .explain import explain_time
            from .frames import DISPLAY, save

            fetched = fetch_time(request["model"], cycle, request["lead"], config)
            save(explain_time(fetched, DISPLAY, request["model"], cycle, request["lead"]), partial)
        elif request["kind"] == "trend":
            from .trend import create_trend_page

            create_trend_page(cycle, partial, request["lead"], config=config, in_app=True)
        else:
            from .uncertainty import create_ask_page

            create_ask_page(cycle, partial, request["lead"], ASK_INTERVAL, config)
    partial.replace(output)
    return output


class Library:
    """Finished results on disk, and the queue of those still to make."""

    def __init__(self, folder: Path, cache_dir: Path, executor: Executor, workers: int = 1, builder: Callable = build):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.cache_dir, self.executor, self.workers, self.builder = cache_dir, executor, workers, builder
        self.requests: Dict[str, dict] = {}
        self.wanted: Deque[str] = deque()  # asked for by the reader
        self.planned: Deque[str] = deque()  # prepared ahead
        self.running: Dict[str, Future] = {}
        self.failed: Dict[str, Tuple[str, float, int]] = {}  # message, when, how often
        self.started: Dict[str, float] = {}
        self.stages: List[Tuple[str, List[str]]] = []
        self.paused = False
        self.counting = False  # ensemble members, once somebody looks at the days of a place
        self.lock = threading.RLock()
        self.done = {p.stem for p in self.folder.iterdir() if p.suffix in (".npz", ".html")}

    def path(self, key: str) -> Path:
        return self.folder / f"{key}{'.html' if key.startswith(PAGES) else '.npz'}"

    def _outdated(self, key: str, now: datetime) -> bool:
        """Whether a comparison of runs was begun before another model's newest run came out."""
        if not key.startswith("trend-"):
            return False
        if not self.path(key).exists():
            return True
        begun = datetime.fromtimestamp(self.path(key).stat().st_mtime, timezone.utc).replace(tzinfo=None)
        cycle = datetime.strptime(key.split("-")[1], "%Y%m%d%H")
        return any(begun < cycle + timedelta(hours=h) <= now for h in DELAY.values())

    def _drop(self, key: str) -> None:
        self.path(key).unlink(missing_ok=True)
        self.done.discard(key)

    def request(self, raw: dict, now: Optional[datetime] = None) -> str:
        """Put a result at the front of the queue, unless it exists; returns its key.

        The other times of the same run follow, ahead of anything else planned.
        """
        wanted = normalize(raw)
        key = key_of(wanted)
        with self.lock:
            if key in self.done and self._outdated(key, now or datetime.now(timezone.utc).replace(tzinfo=None)):
                self._drop(key)
            self.failed.pop(key, None)
            self._add(key, wanted, self.wanted)
            if wanted["kind"] == "maps":
                near = sorted(lead_times(wanted["model"]), key=lambda t: abs(t - wanted["lead"]))
                for lead in reversed(near):
                    other = {**wanted, "lead": lead}
                    self._add(key_of(other), other, self.planned, front=True)
            self._fill()
        return key

    def plan(self, now: datetime) -> None:
        """Queue the latest runs, then the ones before, and drop runs no longer offered."""
        def whole(model, cycle):
            return [{"kind": "maps", "model": model, "cycle": f"{cycle:%Y%m%d%H}", "lead": t} for t in lead_times(model)]

        runs = {m: recent_cycles(m, now) for m in DELAY}
        latest = [r for m in MODELS for r in whole(m, runs[m][0])]
        latest.append({"kind": "ask", "cycle": f"{runs['GEFS'][0]:%Y%m%d%H}", "lead": MAX_LEAD})
        earlier = [r for i in range(1, 1 + EARLIER_RUNS) for m in MODELS for r in whole(m, runs[m][i])]
        oldest = min(f"{min(r):%Y%m%d%H}" for r in runs.values())
        members = [{"kind": "members", "cycle": f"{runs['GEFS'][0]:%Y%m%d%H}", "lead": t} for t in TREND_LEADS] if self.counting else []
        oldest_members = f"{runs['GEFS'][MEMBER_RUNS - 1]:%Y%m%d%H}"
        with self.lock:
            self.stages = [("Latest runs", [key_of(r) for r in latest]), ("Earlier runs", [key_of(r) for r in earlier])]
            if members:
                self.stages.insert(1, ("Ensemble members for the days", [key_of(r) for r in members]))
            for key, (_, when, tries) in list(self.failed.items()):
                if time.time() - when > RETRY_S and tries < TRIES:
                    self.failed[key] = ("", 0.0, tries)  # keeps the count, allows another try
            for wanted in latest + earlier:
                self._add(key_of(wanted), wanted, self.planned)
            # After the latest runs and before the earlier ones, nearest day first.
            first = {key_of(r) for r in latest}
            for wanted in members:
                self._add(key_of(wanted), wanted, self.planned)
            waiting = [k for k in self.planned if k.startswith("members-")]
            others = [k for k in self.planned if not k.startswith("members-")]
            place = max((n + 1 for n, k in enumerate(others) if k in first), default=0)
            self.planned = deque(others[:place] + sorted(waiting, key=lambda k: int(k.split("-")[2])) + others[place:])
            for key in [k for k in self.done if k.split("-")[1] < (oldest_members if k.startswith("members-") else oldest) or self._outdated(k, now)]:
                self._drop(key)
            self._fill()

    def _add(self, key: str, wanted: dict, queue: Deque[str], front: bool = False) -> None:
        if key in self.done or key in self.running or key in self.wanted or self.failed.get(key, ("",))[0]:
            return
        self.requests[key] = wanted
        if key in self.planned:
            if queue is self.planned and not front:
                return
            self.planned.remove(key)
        queue.appendleft(key) if front else queue.append(key)

    def count_members(self, now: datetime) -> None:
        """Start counting ensemble members, if that has not begun."""
        with self.lock:
            begin, self.counting = not self.counting, True
        if begin:
            self.plan(now)

    def _next(self) -> Optional[str]:
        if self.wanted:
            return self.wanted.popleft()
        if self.paused:
            return None
        # Members are fetched one by one, slowly, so they never take every process.
        full = sum(k.startswith("members-") for k in self.running) >= max(1, min(2, self.workers - 1))
        for key in self.planned:
            if not (full and key.startswith("members-")):
                self.planned.remove(key)
                return key
        return None

    def _fill(self) -> None:
        """Give free processes the next work."""
        while len(self.running) < self.workers:
            key = self._next()
            if key is None:
                return
            self.started[key] = time.time()
            try:
                job = self.executor.submit(self.builder, self.requests[key], str(self.path(key)), str(self.cache_dir))
            except RuntimeError:  # the app is closing
                return
            self.running[key] = job
            job.add_done_callback(lambda job, key=key: self._finished(key, job))

    def _finished(self, key: str, job: Future) -> None:
        with self.lock:
            self.running.pop(key, None)
            if job.cancelled():
                return
            error = job.exception()
            if error is None and self.path(key).exists():
                if key.startswith("trend-"):  # what it holds is as old as its start
                    os.utime(self.path(key), (self.started[key],) * 2)
                self.done.add(key)
                self.failed.pop(key, None)
            else:
                tries = self.failed.get(key, ("", 0, 0))[2] + 1
                self.failed[key] = (str(error) if error else "The result could not be written.", time.time(), tries)
                logger.info(f"{key}: {error}")
            self._fill()

    def pause(self, paused: bool) -> None:
        with self.lock:
            self.paused = paused
            self._fill()

    def state(self, key: str) -> str:
        if key in self.done:
            return "ready"
        if key in self.running:
            return "working"
        return "failed" if self.failed.get(key, ("",))[0] else "waiting" if key in self.requests else "none"

    def status(self, key: str) -> dict:
        with self.lock:
            state = self.state(key)
            if state == "ready":
                # The time tells the browser when a page has been made again.
                return {"state": state, "url": f"/page/{key}?{self.path(key).stat().st_mtime:.0f}"}
            if state == "failed":
                return {"state": state, "message": self.failed[key][0]}
            if state == "none":
                return {"state": "failed", "message": "That was not requested."}
            return {"state": state, "seconds": round(time.time() - self.started.get(key, time.time()))}

    def progress(self) -> dict:
        """What is ready, for the progress bar and the time bar."""
        with self.lock:
            stages = [{"name": name, "done": sum(k in self.done for k in keys), "total": len(keys),
                       "failed": sum(self.state(k) == "failed" for k in keys)} for name, keys in self.stages]
            times: Dict[str, Dict[str, str]] = {}
            for key in {*self.done, *self.running, *self.failed, *self.wanted, *self.planned}:
                run, _, lead = key.rpartition("-")
                times.setdefault(run, {})[lead] = self.state(key)
            return {"paused": self.paused, "busy": bool(self.running), "working": sorted(self.running), "stages": stages,
                    "times": times, "messages": {k: f[0] for k, f in self.failed.items() if f[0]}}


def build_radar(folder: str, cache_dir: str) -> str:
    """Work out the newest radar forecast. Runs in a worker process."""
    from .radar import make_scene, save_scene

    scene = make_scene(folder, Config(cache_dir=Path(cache_dir)))
    path = Path(folder) / f"radar-{scene.time:%Y%m%d%H%M%S}.npz"
    partial = path.with_suffix(".partial")
    save_scene(scene, partial)
    partial.replace(path)
    return str(path)


class RadarDesk:
    """The newest radar forecast. Made only while somebody looks at it, every 10 minutes."""

    NAME, SUFFIX, STAMP = "radar", ".npz", "%Y%m%d%H%M%S"
    KEPT = 2  # the page may still be reading the one before
    REST_S = {True: 120, False: 60}  # before trying again, after success or failure

    def __init__(self, folder: Path, cache_dir: Path, executor: Executor, builder: Callable = build_radar):
        self.folder, self.cache_dir, self.executor, self.builder = Path(folder), cache_dir, executor, builder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.job: Optional[Future] = None
        self.started = self.finished = 0.0
        self.message = ""
        self.lock = threading.Lock()

    def newest(self) -> Optional[Path]:
        return max(self.folder.glob(f"{self.NAME}-*{self.SUFFIX}"), default=None)

    def path(self, key: str) -> Path:
        return self.folder / f"{key}{self.SUFFIX}"

    def when(self, path: Path) -> datetime:
        return datetime.strptime(self.key(path).split("-")[1], self.STAMP)

    def key(self, path: Path) -> str:
        return path.name[: -len(self.SUFFIX)]

    def due(self, made: datetime, now: datetime) -> bool:
        from .radar import newest_mark

        return newest_mark(now) - made > timedelta(minutes=5)

    def look(self, now: Optional[datetime] = None) -> dict:
        """What there is, and begin on something newer if it is out."""
        now = now or datetime.now(timezone.utc).replace(tzinfo=None)
        with self.lock:
            newest = self.newest()
            made = self.when(newest) if newest else None
            due = made is None or self.due(made, now)
            if due and self.job is None and time.time() - self.finished > (self.REST_S[not self.message] if self.finished else 0):
                try:
                    self.job, self.started = self.executor.submit(self.builder, str(self.folder), str(self.cache_dir)), time.time()
                    self.job.add_done_callback(self._finished)
                except RuntimeError:  # the app is closing
                    pass
            return {"key": self.key(newest) if newest else None, "age": round((now - made).total_seconds() / 60) if made else None,
                    "working": self.job is not None, "seconds": round(time.time() - self.started) if self.job else 0, "message": self.message}

    def _finished(self, job: Future) -> None:
        if job.cancelled():
            return
        error = job.exception()
        if error:
            logger.info(f"{self.NAME}: {error}")
        # Outside look(), unless the job was over before the callback was added.
        self.job, self.finished, self.message = None, time.time(), str(error) if error else ""
        for old in sorted(self.folder.glob(f"{self.NAME}-*{self.SUFFIX}"))[: -self.KEPT]:
            old.unlink(missing_ok=True)


def build_tropics(folder: str, cache_dir: str) -> str:
    """Work out every tropical cyclone there is now. Runs in a worker process."""
    from .tropics.scene import make_scenes, save_scenes

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    scenes = make_scenes(Config(cache_dir=Path(cache_dir)), now)
    path = Path(folder) / f"tropics-{now:{TropicsDesk.STAMP}}{TropicsDesk.SUFFIX}"
    partial = path.with_suffix(".partial")
    save_scenes(scenes, partial)
    partial.replace(path)
    return str(path)


class TropicsDesk(RadarDesk):
    """Tropical cyclones. Made only while somebody looks, when a new run is out and every 3 hours for new positions."""

    NAME, SUFFIX, STAMP = "tropics", ".json.gz", "%Y%m%d%H%M"
    REST_S = {True: 600, False: 120}

    def __init__(self, folder: Path, cache_dir: Path, executor: Executor, builder: Callable = build_tropics):
        super().__init__(folder, cache_dir, executor, builder)

    def due(self, made: datetime, now: datetime) -> bool:
        from .tropics.scene import cycles

        return now - made > timedelta(hours=3) or cycles(now)[0] > cycles(made)[0]


@lru_cache(maxsize=2)
def _load_tropics(path: str) -> dict:
    from .tropics.scene import load_scenes

    return load_scenes(path)


def tropics_list(path: str) -> dict:
    """The storms there are, without their winds."""
    scenes = _load_tropics(path)
    return {**{k: scenes[k] for k in ("time", "note", "failed")}, "storms": [{k: s[k] for k in ("code", "name", "basin", "wind")} for s in scenes["storms"]]}


@lru_cache(maxsize=4)
def tropics_data(path: str, code: str) -> bytes:
    """One storm for the page, as gzipped JSON; empty if there is none by that code."""
    import gzip

    from .tropics.scene import for_page

    found = [s for s in _load_tropics(path)["storms"] if s["code"] == code]
    return gzip.compress(json.dumps(for_page(found[0]), ensure_ascii=False).encode("utf-8"), 5, mtime=0) if found else b""


@lru_cache(maxsize=2)
def _load_radar(path: str):
    from .radar import load_scene

    return load_scene(path)


@lru_cache(maxsize=8)
def radar_data(path: str, region: str) -> bytes:
    """One region of a radar forecast, as gzipped JSON."""
    import gzip

    from .radar import view

    return gzip.compress(json.dumps(view(_load_radar(path), read_region(json.loads(region)))).encode(), 5, mtime=0)


def options(now: Optional[datetime] = None) -> dict:
    """Choices offered by the controls."""
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    return {
        "models": {m: lead_times(m) for m in MODELS},
        "trend": TREND_LEADS,
        "regions": {key: region["name"] for key, region in REGIONS.items()},
        "cycles": {m: [c.strftime("%Y%m%d%H") for c in recent_cycles(m, now)] for m in DELAY},
        "radii": RADII_KM, "radius": DEFAULT_RADIUS_KM,
    }


def read_region(query: Dict[str, str]) -> dict:
    """The region or place a map is for.

    Raises:
        InvalidParameterError: If it is unknown, or outside the data.
    """
    from .explain import place_region

    if "region" in query:
        if query["region"] not in REGIONS:
            raise InvalidParameterError("Unknown region")
        return REGIONS[query["region"]]
    lat, lon = read_point(query)
    try:
        km = int(query.get("km", ""))
    except ValueError:
        km = 0
    if km not in RADII_KM:
        raise InvalidParameterError("Unknown radius")
    return place_region(lat, lon, km)


def read_point(query: Dict[str, str]) -> Tuple[float, float]:
    try:
        lat, lon = float(query["lat"]), float(query["lon"])
    except (KeyError, ValueError):
        raise InvalidParameterError("A place needs a latitude and longitude") from None
    south, north, west, east = PLACE_LIMITS
    if not (south <= lat <= north and west <= lon <= east):
        raise InvalidParameterError("That place is outside the lower 48 states and nearby Canada and Mexico")
    return lat, lon


@lru_cache(maxsize=16)
def _load(path: str):
    from .frames import load

    return load(Path(path))


def map_data(path: Path, panel: str, region: dict) -> dict:
    """One map of a stored time, for a region or place."""
    from .explain import mark
    from .viewer import LambertMap, describe_panel, panel_keys

    stored = _load(str(path))
    if panel not in panel_keys(stored):
        raise InvalidParameterError("This map is not available for this time")
    # Marking writes to the explanation, and other requests share the stored one.
    mine = replace(stored, panels=[replace(p) for p in stored.panels], surface=stored.surface and replace(stored.surface))
    mark(mine, region, only=panel)
    return describe_panel(mine, panel, LambertMap(region))


def profile_data(path: Path, lat: float, lon: float) -> dict:
    from .mixing import pack_columns

    stored = _load(str(path))
    if stored.columns is None:
        raise InvalidParameterError("No profiles for this time")
    return pack_columns(stored.columns, {"extent": [lon - 0.1, lon + 0.1, lat - 0.1, lat + 0.1]}, stored.coarse_levels)


def days(library: Library, model: str, cycle: str, lat: float, lon: float, metric: bool) -> dict:
    """Each day of a run at a place, from the times that are ready."""
    from concurrent.futures import ThreadPoolExecutor

    from . import past
    from .daily import days_at, read_moment

    if model not in MODELS:
        raise InvalidParameterError("Unknown model")
    leads = lead_times(model)
    keys = [key_of(normalize({"kind": "maps", "model": model, "cycle": cycle, "lead": t})) for t in leads]
    paths = [str(library.path(k)) if library.state(k) == "ready" else None for k in keys]
    # Unpacking is most of the work, and runs side by side; the results are kept.
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda p: read_moment(p, round(lat, 3), round(lon, 3)), [p for p in paths if p]))
    covered = past.archive().covers(lat, lon)
    compare = (lambda day: past.compare(day, past.days_ahead([m.lead for m in day.moments]), metric)) if covered and model == "GFS" else None
    found = days_at(paths, leads, datetime.strptime(cycle, "%Y%m%d%H"), lat, lon, metric, compare=compare)
    counts = member_counts(library, cycle, lat, lon)
    for day in found:
        day["members"] = counts.get(day["date"])
    # Say why there is no record, rather than leave it out.
    unscored = "" if compare else (
        "No past forecasts have been collected here yet, only in the Northeast, so there is no record of how often this comes true."
        if not covered else "Past forecasts of the European model have not been collected, so there is no record of how often this comes true.")
    return {"ready": sum(p is not None for p in paths), "days": found, "unscored": unscored}


def member_counts(library: Library, cycle: str, lat: float, lon: float) -> dict:
    """Agreement by date, from the newest ensemble run that is no newer than the maps."""
    from .members import agreement

    runs = sorted({k.split("-")[1] for k in list(library.done) + list(library.requests) if k.startswith("members-")}, reverse=True)
    out: dict = {}
    for run in [r for r in runs if r <= cycle][:2]:
        paths = [str(library.path(k)) if library.state(k) == "ready" else None for k in (f"members-{run}-{t}" for t in TREND_LEADS)]
        for date, entry in agreement(paths, TREND_LEADS, datetime.strptime(run, "%Y%m%d%H"), lat, lon).items():
            # Until the newest run is counted, the one before it stands in.
            if date not in out or ("of" in entry and "of" not in out[date]):
                out[date] = entry
    return out


def discussion_runs(library: Library, now: Optional[datetime] = None):
    """The runs that a discussion can be read against: the latest of each model, and those before."""
    from .discussion.evidence import Runs

    now = now or datetime.now(timezone.utc).replace(tzinfo=None)

    def ready(key: str) -> Optional[str]:
        return str(library.path(key)) if library.state(key) == "ready" else None

    # A run counts from its first finished time, so a new one takes over as it is prepared.
    cycles = {m: [c for c in recent_cycles(m, now, 1 + EARLIER_RUNS + 1) if any(ready(f"{m.lower()}-{c:%Y%m%d%H}-{t}") for t in lead_times(m))] for m in MODELS}
    return Runs(ready, cycles, {m: lead_times(m) for m in MODELS})


def newest_members(library: Library):
    """The ensemble of the newest Ask page, or None."""
    from .discussion.evidence import load_members

    done = sorted((k for k in library.done if k.startswith("ask-")), reverse=True)
    for key in done:
        path = library.path(key)
        try:
            return load_members(str(path), path.stat().st_mtime)
        except (OSError, ValueError, KeyError) as error:  # removed meanwhile, or made by hand
            logger.info(f"{key}: {error}")
    return None


def discussion_evidence(library: Library, desk, query: Dict[str, str]) -> dict:
    """What goes with one sentence of a discussion."""
    from .discussion.desk import office_area
    from .discussion.evidence import find_evidence

    code = read_office(query)
    key, _, passages = desk.get(code)
    if key != query.get("id"):
        raise InvalidParameterError("There is a newer discussion. Check for it above the text.")
    number = query.get("passage", "")
    if not number.isdigit() or int(number) >= len(passages) or query.get("subject") not in passages[int(number)].subjects:
        raise InvalidParameterError("There is no such sentence")
    runs, passage = discussion_runs(library), passages[int(number)]
    found = find_evidence(passage, query["subject"], office_area(code), runs, newest_members(library), query.get("units") == "metric")
    # Within reach of the charts, but not made yet.
    reach = max((c[0] for c in runs.cycles.values() if c), default=datetime.now(timezone.utc).replace(tzinfo=None)) + timedelta(hours=MAX_LEAD)
    found["waiting"] = found["chart"] is None and passage.start < reach
    found["beyond"] = passage.start >= reach
    return found


def read_office(query: Dict[str, str]) -> str:
    from .discussion import offices

    if query.get("office") not in offices():
        raise InvalidParameterError("Unknown office")
    return query["office"]


@lru_cache(maxsize=1)
def towns() -> bytes:
    """Every town that can be named when zoomed in, best known first, as gzipped JSON."""
    import gzip

    from . import places

    south, north, west, east = PLACE_LIMITS
    found = [[name, lat, lon] for _, (name, _, lat, lon) in places._all() if south <= lat <= north and west <= lon <= east]
    return gzip.compress(json.dumps(found, ensure_ascii=False).encode("utf-8"), mtime=0)


def make_handler(library: Library, radar: Optional[RadarDesk] = None, tropics: Optional[TropicsDesk] = None, discussions=None):
    """Request handler bound to a library, to the radar, to the tropical cyclones and to the forecast discussions."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "SynopticCharts"

        def log_message(self, format, *args):  # noqa: A002
            logger.debug(format, *args)

        def _send(self, body: bytes, kind: str, status: int = 200, packed: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            if packed:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value, status: int = 200) -> None:
            self._send(json.dumps(value).encode(), "application/json", status)

        def _local(self) -> bool:
            """Refuse other sites that point a name at this computer."""
            port = self.server.server_address[1]
            allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            if self.headers.get("Host") in allowed and (
                origin is None or origin in {f"http://{a}" for a in allowed}
            ):
                return True
            self._json({"message": "Refused"}, 403)
            return False

        def do_GET(self):  # noqa: N802
            if not self._local():
                return
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                self._answer(url.path, query)
            except InvalidParameterError as error:
                self._json({"message": str(error)}, 400)
            except LookupError as error:
                self._json({"message": str(error)}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the reader moved on
            except Exception as error:
                logger.exception("Request failed")
                self._json({"message": f"This could not be shown: {error}"}, 500)

        def _answer(self, path: str, query: Dict[str, str]) -> None:
            from . import base, places, theory, viewer

            here = Path(__file__).parent
            stored = re.fullmatch(r"/(data|profile|page)/([a-z]+-\d{10}-\d{1,3})(?:/([a-z_]+))?", path)
            if path == "/":
                self._send((here / "app.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/view":
                self._send(viewer.render_viewer().encode(), "text/html; charset=utf-8")
            elif path.startswith("/theory/") and path[8:] in theory.keys():
                self._send(theory.page(path[8:]).encode(), "text/html; charset=utf-8")
            elif path == "/favicon.ico":
                self._send(b"", "image/x-icon")
            elif path == "/api/options":
                self._json(options())
            elif path == "/api/progress":
                self._json(library.progress())
            elif path == "/api/status":
                self._json(library.status(query.get("key", "")))
            elif path == "/region":
                self._json(viewer.projection(viewer.LambertMap(read_region(query))))
            elif re.fullmatch(r"/days/[a-z]+-\d{10}", path):
                model, cycle = path[6:].split("-")
                place = read_point(query)
                library.count_members(datetime.now(timezone.utc).replace(tzinfo=None))
                self._json(days(library, model.upper(), cycle, *place, query.get("units") == "metric"))
            elif path == "/radar" and radar:
                from .radar import render_page

                self._send(render_page().encode(), "text/html; charset=utf-8")
            elif path == "/radar/status" and radar:
                self._json(radar.look())
            elif re.fullmatch(r"/radar/radar-\d{14}", path) and radar and radar.path(path[7:]).exists():
                read_region(query)  # refuse a bad place before the work
                wanted = {k: query[k] for k in ("region", "lat", "lon", "km") if k in query}
                self._send(radar_data(str(radar.path(path[7:])), json.dumps(wanted, sort_keys=True)), "application/json", packed=True)
            elif path == "/tropics" and tropics:
                from .tropics.scene import render_page

                self._send(render_page().encode(), "text/html; charset=utf-8")
            elif path == "/tropics/status" and tropics:
                self._json(tropics.look())
            elif re.fullmatch(r"/tropics/tropics-\d{12}(/[A-Z]{2}\d{6})?", path) and tropics and tropics.path(path.split("/")[2]).exists():
                _, _, key, *code = path.split("/")
                body = tropics_data(str(tropics.path(key)), code[0]) if code else json.dumps(tropics_list(str(tropics.path(key)))).encode()
                if body:
                    self._send(body, "application/json", packed=bool(code))
                else:
                    self._json({"message": "There is no such storm now"}, 404)
            elif path == "/discussion" and discussions:
                from .discussion.desk import render_page

                self._send(render_page().encode(), "text/html; charset=utf-8")
            elif path == "/discussion/offices" and discussions:
                self._json(discussions.latest())
            elif path == "/discussion/text" and discussions:
                from .discussion.desk import for_page

                code = read_office(query)
                try:
                    self._json(for_page(code, *discussions.get(code)))
                except LookupError:
                    raise
                except Exception as error:
                    logger.info(f"Discussion of {code}: {error}")
                    self._json({"message": "The National Weather Service could not be reached. Try again in a minute."}, 502)
            elif path == "/discussion/evidence" and discussions:
                self._json(discussion_evidence(library, discussions, query))
            elif path == "/official":
                from .official import warnings_at

                self._json(warnings_at(*read_point(query)))
            elif path == "/cities":
                self._json(viewer.load_cities())
            elif path == "/places":
                south, north, west, east = PLACE_LIMITS
                self._json([{"name": f"{n}, {a}", "lat": y, "lon": x} for n, a, y, x in places.find(query.get("q", ""), 40)
                            if south <= y <= north and west <= x <= east][:8])
            elif path in ("/base/coarse", "/base/fine"):
                self._send(base.packed(path[6:]), "application/json", packed=True)
            elif path == "/towns":
                self._send(towns(), "application/json", packed=True)
            elif stored and library.state(stored[2]) == "ready":
                kind, key, panel = stored.groups()
                if kind == "page" and key.startswith(PAGES):
                    self._send(library.path(key).read_bytes(), "text/html; charset=utf-8")
                elif kind == "data" and not key.startswith((*PAGES, "members-")):
                    self._json(map_data(library.path(key), panel or "", read_region(query)))
                elif kind == "profile" and not key.startswith((*PAGES, "members-")):
                    self._json(profile_data(library.path(key), *read_point(query)))
                else:
                    self._json({"message": "Not found"}, 404)
            else:
                self._json({"message": "Not found"}, 404)

        def do_POST(self):  # noqa: N802
            if not self._local():
                return
            length = int(self.headers.get("Content-Length") or 0)
            if self.path not in ("/api/build", "/api/pause") or length > 10_000:
                self._json({"message": "Not found"}, 404)
                return
            try:
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("Expected an object")
                if self.path == "/api/pause":
                    library.pause(bool(request.get("paused")))
                    self._json(library.progress())
                    return
                key = library.request(request)
            except (ValueError, InvalidParameterError) as error:
                self._json({"message": str(error)}, 400)
                return
            self._json({"key": key, **library.status(key)})

    return Handler


def run(port: int = DEFAULT_PORT, open_browser: bool = True, config: Optional[Config] = None) -> None:
    """Start the app and wait until it is stopped with Control-C."""
    config = config or Config()
    config.cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)
    except OSError:
        # The usual port is taken, perhaps by another copy; use any free one.
        server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    context = multiprocessing.get_context("spawn")
    workers = max(2, min(4, (os.cpu_count() or 2) - 1))
    stop = threading.Event()
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        from . import __version__

        # Times kept by another version hold other maps.
        for old in (config.cache_dir / "app").glob("*"):
            if old.is_dir() and re.fullmatch(r"\d+(\.\d+)+", old.name) and old.name != __version__:
                shutil.rmtree(old, ignore_errors=True)
        library = Library(config.cache_dir / "app" / __version__, config.cache_dir, executor, workers)
        radar = RadarDesk(config.cache_dir / "radar", config.cache_dir, executor)
        tropics = TropicsDesk(config.cache_dir / "tropics", config.cache_dir, executor)
        from .discussion.desk import Desk

        server.RequestHandlerClass = make_handler(library, radar, tropics, Desk())

        def keep_ready():
            from . import past

            while True:
                library.plan(datetime.now(timezone.utc).replace(tzinfo=None))
                past.refresh(config.cache_dir / "record")
                if stop.wait(60):
                    return

        threading.Thread(target=keep_ready, daemon=True).start()
        address = f"http://127.0.0.1:{server.server_address[1]}/"
        print(f"SynopticCharts is running at {address}\nPress Control-C to stop.", flush=True)
        if open_browser:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopping.")
        finally:
            stop.set()
            server.server_close()
            executor.shutdown(wait=False, cancel_futures=True)
