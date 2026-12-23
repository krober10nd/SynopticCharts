"""Compare forecast wind mixing with what airport weather stations measured.

For each forecast time the observed peak wind within 90 minutes either side is
set against the low and high estimates and the model's own gust. The estimates
are then repeated with the surface temperature error removed, which tests
whether surface temperature really controls how much wind comes down.
"""

import csv
import io
import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from string import Template
from typing import Dict, List, Optional, Sequence
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

from .mixing import KNOTS, Columns, mix

logger = logging.getLogger("synoptic_charts.check")

ARCHIVE = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
WINDOW = timedelta(minutes=90)
TEMPERATURE_WINDOW = timedelta(minutes=40)
# With little wind aloft the range is narrow and tests nothing.
TESTING_JET_KT = 35.0


@dataclass
class Station:
    name: str
    lat: float
    lon: float
    reports: List[dict]


@dataclass
class Comparison:
    """One station at one time. Winds in kt, temperatures in Celsius."""

    station: str
    time: datetime
    low: float
    high: float
    jet: float
    gust: Optional[float]  # the model's own
    observed: float
    temperature: float
    observed_temperature: Optional[float]
    low_corrected: Optional[float]
    high_corrected: Optional[float]


def parse_reports(text: str) -> Dict[str, Station]:
    """Read the archive's comma-separated reports."""
    def number(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    stations: Dict[str, Station] = {}
    rows = csv.DictReader(line for line in io.StringIO(text) if not line.startswith("#"))
    needed = {"station", "valid", "lon", "lat", "tmpf", "sknt", "gust", "peak_wind_gust", "peak_wind_time"}
    if not needed.issubset(rows.fieldnames or []):
        raise ValueError(f"Unexpected reply from the observation archive: {text[:200]!r}")
    for row in rows:
        name = row["station"]
        if name not in stations:
            stations[name] = Station(name, float(row["lat"]), float(row["lon"]), [])
        time = datetime.strptime(row["valid"], "%Y-%m-%d %H:%M")
        fahrenheit = number(row["tmpf"])
        winds = [(time, v) for v in (number(row["sknt"]), number(row["gust"])) if v is not None]
        # Hourly reports also give the peak since the last one, with its own time.
        peak = number(row["peak_wind_gust"])
        if peak is not None:
            try:
                winds.append((datetime.strptime(row["peak_wind_time"][:16].replace("T", " "), "%Y-%m-%d %H:%M"), peak))
            except (TypeError, ValueError):
                pass
        stations[name].reports.append({
            "time": time, "winds": winds,
            "temperature": None if fahrenheit is None else (fahrenheit - 32) / 1.8,
        })
    return stations


def fetch_reports(stations: Sequence[str], start: datetime, end: datetime) -> Dict[str, Station]:
    """Download routine and special reports from the Iowa Environmental Mesonet."""
    query = [("station", s) for s in stations]
    query += [("data", d) for d in ("tmpf", "sknt", "gust", "peak_wind_gust", "peak_wind_time")]
    for number, t in ((1, start), (2, end)):
        query += [(f"year{number}", t.year), (f"month{number}", t.month), (f"day{number}", t.day),
                  (f"hour{number}", t.hour), (f"minute{number}", t.minute)]
    query += [("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "yes"), ("missing", "M"),
              ("trace", "T"), ("direct", "no"), ("report_type", 3), ("report_type", 4)]
    request = Request(f"{ARCHIVE}?{urlencode(query)}", headers={"User-Agent": "SynopticCharts"})
    with urlopen(request, timeout=60) as reply:
        return parse_reports(reply.read().decode("utf-8"))


def observed_peak(station: Station, time: datetime) -> Optional[float]:
    """Strongest wind reported within the window, or None if reports are too few."""
    nearby = [r for r in station.reports if abs(r["time"] - time) <= WINDOW]
    # Less than two reports could miss the peak altogether.
    if len(nearby) < 2:
        return None
    winds = [v for r in station.reports for t, v in r["winds"] if abs(t - time) <= WINDOW]
    return max(winds) if winds else None


def observed_temperature(station: Station, time: datetime) -> Optional[float]:
    near = [(abs(r["time"] - time), r["temperature"]) for r in station.reports if r["temperature"] is not None]
    near = [n for n in near if n[0] <= TEMPERATURE_WINDOW]
    return min(near)[1] if near else None


def compare(columns: Columns, temperature: np.ndarray, station: Station, time: datetime) -> Optional[Comparison]:
    """Set one forecast time against one station, at the nearest grid point.

    Args:
        temperature: Forecast 2 m temperature on the columns' grid, K.
    """
    peak = observed_peak(station, time)
    if peak is None:
        return None
    i, j = np.argmin(np.abs(columns.lat - station.lat)), np.argmin(np.abs(columns.lon - station.lon))
    here = (slice(i, i + 1), slice(j, j + 1))
    point = Columns(
        columns.lat[here[0]], columns.lon[here[1]],
        *(getattr(columns, n)[(slice(None),) + here] for n in ("height", "theta_v", "u", "v", "humidity", "allowance")),
    )
    forecast = float(temperature[i, j]) - 273.15
    now, seen = mix(point), observed_temperature(station, time)
    fixed = None if seen is None else mix(point, seen - forecast)

    def kt(values):
        return round(float(values[0, 0]) * KNOTS, 1)

    return Comparison(
        station.name, time, kt(now.low), kt(now.high), kt(now.jet),
        None if columns.gust is None else round(float(columns.gust[i, j]) * KNOTS, 1), peak,
        round(forecast, 1), None if seen is None else round(seen, 1),
        None if fixed is None else kt(fixed.low), None if fixed is None else kt(fixed.high),
    )


def summarize(rows: Sequence[Comparison]) -> dict:
    """Scores over the times with enough wind aloft to test the method."""
    tested = [r for r in rows if r.jet >= TESTING_JET_KT]
    out = {"times": len(rows), "tested": len(tested)}
    if not tested:
        return out

    def error(name):
        pairs = [(getattr(r, name), r.observed) for r in tested if getattr(r, name) is not None]
        if not pairs:
            return None
        d = np.array([a - b for a, b in pairs])
        return {"bias": round(float(d.mean()), 1), "typical": round(float(np.abs(d).mean()), 1)}

    out["inside"] = sum(r.low <= r.observed <= r.high for r in tested)
    out["above"] = sum(r.observed > r.high for r in tested)
    out["below"] = sum(r.observed < r.low for r in tested)
    out["width"] = round(float(np.mean([r.high - r.low for r in tested])), 1)
    out["errors"] = {n: error(n) for n in ("low", "high", "gust", "low_corrected")}
    # Where in the range the observed peak fell: 0 is the low estimate, 1 the high.
    places = [(r.observed - r.low) / (r.high - r.low) for r in tested if r.high - r.low >= 5]
    out["place"] = round(float(np.median(places)), 2) if places else None
    # If surface temperature is in control, warmer than forecast should mean windier than the low estimate.
    pairs = [(r.low_corrected - r.low, r.observed - r.low) for r in tested if r.low_corrected is not None]
    if len(pairs) >= 5 and np.std([p[0] for p in pairs]) > 0 and np.std([p[1] for p in pairs]) > 0:
        out["temperature_link"] = round(float(np.corrcoef(np.array(pairs).T)[0, 1]), 2)
    return out


def write_check_page(rows: Sequence[Comparison], title: str, path) -> None:
    names = list(dict.fromkeys(r.station for r in rows))
    data = {
        "stations": [{"name": n, "rows": [{**asdict(r), "time": r.time.strftime("%Y-%m-%dT%H:%MZ")}
                                          for r in rows if r.station == n],
                      "summary": summarize([r for r in rows if r.station == n])} for n in names],
        "all": summarize(rows), "jet": TESTING_JET_KT,
    }
    page = Template((Path(__file__).parent / "check.html").read_text(encoding="utf-8")).substitute(
        title=title, data=json.dumps(data).replace("</", "<\\/")
    )
    Path(path).write_text(page, encoding="utf-8")


def collect(
    model: str, cycle: datetime, stations: Sequence[str], start: datetime, end: datetime, config=None
) -> List[Comparison]:
    """Download observations and forecasts and pair them up.

    Raises:
        InvalidParameterError: If the period is not covered by the run.
        DataFetchError: If a station has no reports, or nothing can be compared.
    """
    from .config import Config
    from .constants import MODELS
    from .data import ModelDownloader
    from .exceptions import DataFetchError, InvalidParameterError
    from .explain import fetch_columns

    if start >= end:
        raise InvalidParameterError("The end must be after the start")
    leads = [t for t in MODELS[model]["forecast_hours"] if start <= cycle + timedelta(hours=t) <= end]
    if not leads:
        raise InvalidParameterError("This run has no forecast times in that period")
    # The archive drops the K from American airport codes.
    codes = [s.upper()[1:] if len(s) == 4 and s.upper().startswith("K") else s.upper() for s in stations]
    try:
        found = fetch_reports(codes, start - WINDOW, end + WINDOW)
    except (OSError, ValueError) as error:
        raise DataFetchError(f"Could not read the observations: {error}") from error
    missing = [c for c in codes if c not in found]
    if missing:
        raise DataFetchError(f"No reports from {', '.join(missing)} in that period. If it has only just "
                             "happened, try again in an hour.")
    lats, lons = [s.lat for s in found.values()], [s.lon for s in found.values()]

    def crop(data):
        data = data.sortby("lat").sel(lat=slice(min(lats) - 1, max(lats) + 1), lon=slice(min(lons) - 1, max(lons) + 1))
        return np.asarray(data.values, dtype=float), data["lat"].values, data["lon"].values

    rows: List[Comparison] = []
    for lead in leads:
        time = cycle + timedelta(hours=lead)
        # Later times of a storm still under way have nothing to compare yet.
        if all(observed_peak(s, time) is None for s in found.values()):
            continue
        downloader = ModelDownloader(model, cycle, config or Config(), lead)
        columns = fetch_columns(downloader, model, crop)
        temperature = downloader.fetch_near_surface("temperature")
        if columns is None or temperature is None:
            logger.warning(f"No {model} profile at {lead} hours; leaving it out")
            continue
        rows += [r for s in found.values() if (r := compare(columns, crop(temperature)[0], s, time)) is not None]
    if not rows:
        raise DataFetchError("There is nothing to compare yet")
    return sorted(rows, key=lambda r: (codes.index(r.station), r.time))


def create_check(model, cycle, stations, start, end, output_path, config=None) -> str:
    """Write the comparison page; returns its path."""
    rows = collect(model, cycle, stations, start, end, config)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_check_page(rows, f"{model} wind mixing against observations, {cycle:%d %b %Y %H} UTC run", path)
    return str(path)
