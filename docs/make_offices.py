"""Make the list of National Weather Service forecast offices: python docs/make_offices.py

The offices and the towns they are in are from the public list of 122 forecast offices; where each town is comes
from the package's own places, or from AT for those it does not hold. An office's place on the map is its town,
not the middle of the area it forecasts for.
"""

import json
from pathlib import Path

from synoptic_charts import places

OFFICES = """
AFC|Anchorage|Anchorage, AK;AFG|Fairbanks|Fairbanks, AK;AJK|Juneau|Juneau, AK;BOU|Denver/Boulder|Boulder, CO;GJT|Grand Junction|Grand Junction, CO
PUB|Pueblo|Pueblo, CO;LOT|Chicago|Romeoville, IL;ILX|Lincoln|Lincoln, IL;IND|Indianapolis|Indianapolis, IN;IWX|Northern Indiana|Syracuse, IN
DVN|Quad Cities|Davenport, IA;DMX|Des Moines|Johnston, IA;DDC|Dodge City|Dodge City, KS;GLD|Goodland|Goodland, KS;TOP|Topeka|Topeka, KS
ICT|Wichita|Wichita, KS;JKL|Jackson|Jackson, KY;LMK|Louisville|Louisville, KY;PAH|Paducah|Paducah, KY;DTX|Detroit/Pontiac|White Lake, MI
APX|Gaylord|Gaylord, MI;GRR|Grand Rapids|Grand Rapids, MI;MQT|Marquette|Negaunee, MI;DLH|Duluth|Duluth, MN;MPX|Twin Cities|Chanhassen, MN
EAX|Kansas City|Pleasant Hill, MO;SGF|Springfield|Springfield, MO;LSX|St. Louis|St. Charles, MO;GID|Hastings|Hastings, NE;LBF|North Platte|North Platte, NE
OAX|Omaha|Valley, NE;BIS|Bismarck|Bismarck, ND;FGF|Grand Forks|Grand Forks, ND;ABR|Aberdeen|Aberdeen, SD;UNR|Rapid City|Rapid City, SD
FSD|Sioux Falls|Sioux Falls, SD;GRB|Green Bay|Green Bay, WI;ARX|La Crosse|La Crosse, WI;MKX|Milwaukee|Dousman, WI;CYS|Cheyenne|Cheyenne, WY
RIW|Riverton|Riverton, WY;CAR|Caribou|Caribou, ME;GYX|Gray/Portland|Gray, ME;BOX|Boston|Norton, MA;PHI|Philadelphia/Mount Holly|Mount Holly, NJ
ALY|Albany|Albany, NY;BGM|Binghamton|Johnson City, NY;BUF|Buffalo|Cheektowaga, NY;OKX|New York|Upton, NY;MHX|Newport/Morehead City|Newport, NC
RAH|Raleigh|Raleigh, NC;ILM|Wilmington|Wilmington, NC;CLE|Cleveland|Brooklyn Heights, OH;ILN|Cincinnati/Wilmington|Wilmington, OH;PBZ|Pittsburgh|Coraopolis, PA
CTP|State College|State College, PA;CHS|Charleston|North Charleston, SC;CAE|Columbia|West Columbia, SC;GSP|Greenville-Spartanburg|Greer, SC;BTV|Burlington|South Burlington, VT
LWX|Baltimore/Washington|Sterling, VA;RNK|Blacksburg/Roanoke|Blacksburg, VA;AKQ|Wakefield|Wakefield, VA;RLX|Charleston|South Charleston, WV;GUM|Guam|Barrigada, GU
HFO|Honolulu|Honolulu, HI;BMX|Birmingham|Calera, AL;HUN|Huntsville|Huntsville, AL;MOB|Mobile/Pensacola|Mobile, AL;LZK|Little Rock|North Little Rock, AR
JAX|Jacksonville|Jacksonville, FL;KEY|Key West|Key West, FL;MLB|Melbourne|Melbourne, FL;MFL|Miami|Miami, FL;TAE|Tallahassee|Tallahassee, FL
TBW|Tampa Bay|Ruskin, FL;FFC|Atlanta|Peachtree City, GA;LCH|Lake Charles|Lake Charles, LA;LIX|New Orleans/Baton Rouge|Slidell, LA;SHV|Shreveport|Shreveport, LA
JAN|Jackson|Flowood, MS;ABQ|Albuquerque|Albuquerque, NM;OUN|Norman/Oklahoma City|Norman, OK;TSA|Tulsa|Tulsa, OK;SJU|San Juan|Carolina, PR
MEG|Memphis|Memphis, TN;MRX|Morristown/Knoxville|Morristown, TN;OHX|Nashville|Old Hickory, TN;AMA|Amarillo|Amarillo, TX;EWX|Austin/San Antonio|New Braunfels, TX
BRO|Brownsville|Brownsville, TX;CRP|Corpus Christi|Corpus Christi, TX;EPZ|El Paso|Santa Teresa, NM;FWD|Fort Worth/Dallas|Fort Worth, TX;HGX|Houston/Galveston|Dickinson, TX
LUB|Lubbock|Lubbock, TX;MAF|Midland/Odessa|Midland, TX;SJT|San Angelo|San Angelo, TX;FGZ|Flagstaff|Bellemont, AZ;PSR|Phoenix|Phoenix, AZ
TWC|Tucson|Tucson, AZ;EKA|Eureka|Eureka, CA;LOX|Los Angeles|Oxnard, CA;STO|Sacramento|Sacramento, CA;SGX|San Diego|San Diego, CA
MTR|San Francisco Bay Area|Monterey, CA;HNX|San Joaquin Valley|Hanford, CA;BOI|Boise|Boise, ID;PIH|Pocatello|Pocatello, ID;BYZ|Billings|Billings, MT
GGW|Glasgow|Glasgow, MT;TFX|Great Falls|Great Falls, MT;MSO|Missoula|Missoula, MT;LKN|Elko|Elko, NV;VEF|Las Vegas|Las Vegas, NV
REV|Reno|Reno, NV;MFR|Medford|Medford, OR;PDT|Pendleton|Pendleton, OR;PQR|Portland|Portland, OR;SLC|Salt Lake City|Salt Lake City, UT
SEW|Seattle|Seattle, WA;OTX|Spokane|Spokane, WA
"""
AT = {"Anchorage, AK": (61.22, -149.90), "Fairbanks, AK": (64.84, -147.72), "Juneau, AK": (58.30, -134.42), "Honolulu, HI": (21.31, -157.86),
      "Barrigada, GU": (13.47, 144.80), "Carolina, PR": (18.38, -65.96), "Old Hickory, TN": (36.25, -86.57), "Upton, NY": (40.87, -72.87),
      "Bellemont, AZ": (35.24, -111.83), "Mount Holly, NJ": (39.99, -74.79), "St. Charles, MO": (38.78, -90.48), "Gray, ME": (43.89, -70.33),
      "White Lake, MI": (42.70, -83.47), "Norton, MA": (41.95, -71.14)}


def main() -> None:
    out, unknown = [], []
    for entry in OFFICES.replace("\n", ";").split(";"):
        if not entry:
            continue
        code, name, town = entry.split("|")
        if town in AT:
            lat, lon = AT[town]
        else:
            city, state = town.split(", ")
            found = [p for p in places.find(town) if p[0].lower() == city.lower() and p[1] == state]
            if not found:
                unknown.append(town)
                continue
            lat, lon = found[0][2:]
        out.append([code, name, town.split(", ")[1], round(lat, 2), round(lon, 2)])
    if unknown:
        raise SystemExit(f"Not among the places; add them to AT: {unknown}")
    if len({o[0] for o in out}) != 122:
        raise SystemExit(f"{len(out)} offices, not 122")
    path = Path(__file__).parent.parent / "synoptic_charts" / "discussion" / "offices.json"
    path.write_text("[\n" + ",\n".join(json.dumps(o) for o in sorted(out)) + "\n]\n", encoding="utf-8")
    print(len(out), "offices")


if __name__ == "__main__":
    main()
