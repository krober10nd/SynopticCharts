"""The SynopticCharts app: a small local web server that opens in the browser.

It listens on this computer only, and uses nothing beyond the standard library.
Maps and ensembles are built in separate processes, because neither Matplotlib
nor the GRIB decoder is safe to share between threads. Finished pages are kept
in the cache, so going back to a time is immediate.
"""

import json
import logging
import multiprocessing
import re
import threading
import time
import webbrowser
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Dict, Optional
from urllib.parse import parse_qs, urlparse

from .config import Config
from .constants import MODELS, REGIONS
from .exceptions import InvalidParameterError

logger = logging.getLogger("synoptic_charts.app")

DEFAULT_PORT = 8765
# Hours after the run time when its files are normally complete.
DELAY = {"GFS": 5, "ECMWF": 9, "GEFS": 7}
ASK_INTERVAL = 12
MAX_LEAD = 120


def recent_cycles(model: str, now: datetime, count: int = 8) -> list:
    """Latest runs that should be published, newest first."""
    ready = now - timedelta(hours=DELAY[model])
    latest = ready.replace(hour=ready.hour // 6 * 6, minute=0, second=0, microsecond=0)
    return [latest - timedelta(hours=6 * i) for i in range(count)]


def normalize(request: dict, now: Optional[datetime] = None) -> dict:
    """Check a request and reduce it to what decides the page's content.

    Args:
        now: UTC time, used to tell which systems have published a run.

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
    lead = request.get("lead")
    if not isinstance(lead, int) or not 0 <= lead <= MAX_LEAD:
        raise InvalidParameterError(f"The time must be from 0 to {MAX_LEAD} hours")

    if kind == "maps":
        model, region = request.get("model"), request.get("region")
        if model not in MODELS or region not in REGIONS:
            raise InvalidParameterError("Unknown model or region")
        if lead not in MODELS[model]["forecast_hours"]:
            raise InvalidParameterError(f"{model} has no {lead}-hour forecast")
        return {"kind": kind, "model": model, "cycle": cycle, "lead": lead, "region": region}
    if kind == "ask":
        # One ensemble page covers every time up to its last.
        last = max(48, -(-lead // ASK_INTERVAL) * ASK_INTERVAL)
        return {"kind": kind, "cycle": cycle, "lead": last}
    if kind == "trend":
        # Runs are 6 hours apart, so only times 6 hours apart are in all of them.
        now = now or datetime.now(timezone.utc).replace(tzinfo=None)
        age = now - datetime.strptime(cycle, "%Y%m%d%H")
        # Counting what is out makes a new page once a later system arrives.
        ready = sum(age >= timedelta(hours=h) for h in DELAY.values())
        return {"kind": kind, "cycle": cycle, "lead": min(MAX_LEAD, max(6, (lead + 3) // 6 * 6)), "ready": ready}
    raise InvalidParameterError("Unknown kind of page")


def build(request: dict, output: str, cache_dir: str) -> str:
    """Write one page. Runs in a worker process."""
    config = Config(cache_dir=Path(cache_dir), output_dir=Path(output).parent)
    cycle = datetime.strptime(request["cycle"], "%Y%m%d%H")
    # A page appears only once complete, even if the process is stopped.
    partial = Path(output).with_suffix(".partial")
    if request["kind"] == "maps":
        from .explain import create_explanation

        create_explanation(request["model"], cycle, request["lead"], partial,
                           region=request["region"], config=config)
    elif request["kind"] == "trend":
        from .trend import create_trend_page

        create_trend_page(cycle, partial, request["lead"], config=config)
    else:
        from .uncertainty import create_ask_page

        create_ask_page(cycle, partial, request["lead"], ASK_INTERVAL, config)
    partial.replace(output)
    return output


class Library:
    """Finished pages on disk, and the jobs that are making more."""

    def __init__(self, folder: Path, cache_dir: Path, executor: Executor, builder: Callable = build):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.cache_dir = cache_dir
        self.executor = executor
        self.builder = builder
        self.jobs: Dict[str, Future] = {}
        self.started: Dict[str, float] = {}
        self.lock = threading.Lock()

    def path(self, key: str) -> Path:
        return self.folder / f"{key}.html"

    def request(self, raw: dict) -> str:
        """Start building a page unless it exists or is under way; returns its key."""
        wanted = normalize(raw)
        key = "-".join(str(v) for v in wanted.values()).lower()
        with self.lock:
            job = self.jobs.get(key)
            failed = job is not None and job.done() and job.exception() is not None
            if not self.path(key).exists() and (job is None or failed or job.done()):
                self.started[key] = time.time()
                self.jobs[key] = self.executor.submit(
                    self.builder, wanted, str(self.path(key)), str(self.cache_dir)
                )
        return key

    def status(self, key: str) -> dict:
        if self.path(key).exists():
            return {"state": "ready", "url": f"/page/{key}"}
        job = self.jobs.get(key)
        if job is None:
            return {"state": "failed", "message": "That page was not requested."}
        if job.done():
            error = job.exception()
            return {"state": "failed", "message": str(error) if error else "The page could not be written."}
        return {"state": "working" if job.running() else "waiting",
                "seconds": round(time.time() - self.started[key])}


def options(now: Optional[datetime] = None) -> dict:
    """Choices offered by the controls."""
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    return {
        "models": {m: [t for t in MODELS[m]["forecast_hours"] if t <= MAX_LEAD] for m in MODELS},
        "regions": {key: region["name"] for key, region in REGIONS.items()},
        "cycles": {m: [c.strftime("%Y%m%d%H") for c in recent_cycles(m, now)] for m in DELAY},
    }


def make_handler(library: Library):
    """Request handler bound to a library."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "SynopticCharts"

        def log_message(self, format, *args):  # noqa: A002
            logger.debug(format, *args)

        def _send(self, body: bytes, kind: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value: dict, status: int = 200) -> None:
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
            if url.path == "/":
                page = (Path(__file__).parent / "app.html").read_bytes()
                self._send(page, "text/html; charset=utf-8")
            elif url.path == "/favicon.ico":
                self._send(b"", "image/x-icon")
            elif url.path == "/api/options":
                self._json(options())
            elif url.path == "/api/status":
                self._json(library.status(parse_qs(url.query).get("key", [""])[0]))
            elif re.fullmatch(r"/page/[a-z0-9_-]+", url.path) and library.path(url.path[6:]).exists():
                self._send(library.path(url.path[6:]).read_bytes(), "text/html; charset=utf-8")
            else:
                self._json({"message": "Not found"}, 404)

        def do_POST(self):  # noqa: N802
            if not self._local():
                return
            length = int(self.headers.get("Content-Length") or 0)
            if self.path != "/api/build" or length > 10_000:
                self._json({"message": "Not found"}, 404)
                return
            try:
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("Expected an object")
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
    with ProcessPoolExecutor(max_workers=2, mp_context=context) as executor:
        from . import __version__

        library = Library(config.cache_dir / "pages" / __version__, config.cache_dir, executor)
        server.RequestHandlerClass = make_handler(library)
        address = f"http://127.0.0.1:{server.server_address[1]}/"
        print(f"SynopticCharts is running at {address}\nPress Control-C to stop.", flush=True)
        if open_browser:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopping.")
        finally:
            server.server_close()
            executor.shutdown(wait=False, cancel_futures=True)
