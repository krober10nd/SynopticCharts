"""Remake the place data in synoptic_charts/places. Both sources are public domain.

- Labels and Canadian and Mexican cities: Natural Earth populated places.
- Towns to search for: the U.S. Census Bureau's gazetteer of places.

    python docs/make_places.py
"""

import csv
import gzip
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

from cartopy.io import shapereader

FOLDER = Path(__file__).parent.parent / "synoptic_charts" / "places"
GAZETTEER = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/{0}_Gazetteer/{0}_Gaz_place_national.zip"
KIND = re.compile(r"\s+(?:city and borough|consolidated government|metropolitan government|unified government|metro government"
                  r"|urban county|municipality|corporation|borough|village|city|town|CDP|comunidad|zona urbana)(?:\s+\(balance\))?$")
STATES = dict(pair.split(":") for pair in (
    "Alabama:AL,Arizona:AZ,Arkansas:AR,California:CA,Colorado:CO,Connecticut:CT,Delaware:DE,District of Columbia:DC,Florida:FL,"
    "Georgia:GA,Idaho:ID,Illinois:IL,Indiana:IN,Iowa:IA,Kansas:KS,Kentucky:KY,Louisiana:LA,Maine:ME,Maryland:MD,Massachusetts:MA,"
    "Michigan:MI,Minnesota:MN,Mississippi:MS,Missouri:MO,Montana:MT,Nebraska:NE,Nevada:NV,New Hampshire:NH,New Jersey:NJ,"
    "New Mexico:NM,New York:NY,North Carolina:NC,North Dakota:ND,Ohio:OH,Oklahoma:OK,Oregon:OR,Pennsylvania:PA,Rhode Island:RI,"
    "South Carolina:SC,South Dakota:SD,Tennessee:TN,Texas:TX,Utah:UT,Vermont:VT,Virginia:VA,Washington:WA,West Virginia:WV,"
    "Wisconsin:WI,Wyoming:WY").split(","))


def natural_earth():
    path = shapereader.natural_earth(resolution="10m", category="cultural", name="populated_places")
    for record in shapereader.Reader(path).records():
        a = {k.upper(): v for k, v in record.attributes.items()}
        lat, lon = float(a["LATITUDE"]), float(a["LONGITUDE"])
        if 20 <= lat <= 54 and -131 <= lon <= -61 and a["ADM0_A3"] in ("USA", "CAN", "MEX"):
            area = STATES.get(a["ADM1NAME"]) if a["ADM0_A3"] == "USA" else a["ADM1NAME"]
            if area:
                yield " ".join(a["NAME"].split()), area, lat, lon, int(a["SCALERANK"]), int(a["POP_MAX"])


def census():
    for year in (2026, 2025, 2024):
        try:
            data = urllib.request.urlopen(GAZETTEER.format(year), timeout=60).read()
            break
        except OSError as error:
            print(year, error)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        text = archive.read(archive.namelist()[0]).decode("utf-8-sig")
    for row in csv.DictReader(io.StringIO(text), delimiter="|" if "|" in text[:200] else "\t"):
        row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
        if row["USPS"] in STATES.values():
            yield KIND.sub("", row["NAME"]), row["USPS"], float(row["INTPTLAT"]), float(row["INTPTLONG"]), int(row["ALAND"])


def main():
    cities = sorted(natural_earth(), key=lambda c: (c[4], -c[5]))
    FOLDER.mkdir(exist_ok=True)
    labels = [[n, round(lat, 3), round(lon, 3), rank] for n, _, lat, lon, rank, _ in cities]
    (FOLDER / "cities.json").write_text(json.dumps(labels, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # Best known first, then by land area; the order decides which match is offered first.
    places, seen = [], set()
    towns = [(n, a, lat, lon) for n, a, lat, lon, _ in sorted(census(), key=lambda t: -t[4])]
    for name, area, lat, lon in [c[:4] for c in sorted(cities, key=lambda c: -c[5])] + towns:
        if (name, area) not in seen:
            seen.add((name, area))
            places.append(f"{name}|{area}|{lat:.3f}|{lon:.3f}")
    with open(FOLDER / "places.csv.gz", "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as file:
        file.write(("\n".join(places) + "\n").encode("utf-8"))
    print(len(labels), "labels,", len(places), "places")


if __name__ == "__main__":
    main()
