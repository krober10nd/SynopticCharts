// Turns a typed question into a forecast value, a place and a time. It only
// reads the question; it never says anything about the weather itself.
(function (root) {
"use strict";

const VARIABLES = [
  ["severe", /\b(severe|supercell\w*|tornado\w*|hail|shear|squall\w*|derecho\w*)\b/],
  ["cape", /\b(cape|instability|unstable|thunder\w*|convecti\w*)\b/],
  ["ice", /\b(ice|icing|sleet|freezing rain|freezing drizzle|glaze)\b/],
  ["snow", /\b(snow\w*|blizzard)\b/],
  ["precip", /\b(precip\w*|rain\w*|qpf|wet|totals?|amounts?)\b/],
  ["gust", /\b(gust\w*|surface winds?|winds? at the (?:ground|surface)|10 ?m winds?)\b/],
  ["wind925", /\b(wind\w*|llj|jet|925)\b/],
  ["pwat", /\b(moisture|precipitable|pwat|humid\w*|vapou?r)\b/],
  ["t2m", /\b(2 ?m temp\w*|surface temp\w*|temp\w* at the (?:ground|surface)|heat|chill\w*|t2m)\b/],
  ["t850", /\b(temp\w*|warm\w*|cold\w*|cool\w*|thermal|t850|850)\b/],
  ["z500", /\b(heights?|upper|trough\w*|ridge\w*|shortwaves?|vort\w*|500|z500)\b/],
  ["mslp", /\b(pressure|mslp|slp|surface low|low|cyclone|deep\w*)\b/],
];

const HELD = "gusts, snow, freezing rain and sleet, all precipitation, temperature at the ground, instability and severe thunderstorm potential; and aloft, " +
  "925 mb wind, 850 mb temperature, 500 mb height, sea-level pressure and precipitable water";

const PLACES = {
  "new york city": [40.7, -74.0], "new york": [40.7, -74.0], "nyc": [40.7, -74.0], "long island": [40.8, -73.0],
  "glen cove": [40.9, -73.6], "islip": [40.8, -73.1], "montauk": [41.05, -71.95], "boston": [42.4, -71.0],
  "providence": [41.8, -71.4], "hartford": [41.8, -72.7], "new haven": [41.3, -72.9], "nantucket": [41.3, -70.1],
  "cape cod": [41.7, -70.2], "portland maine": [43.7, -70.3], "bangor": [44.8, -68.8], "burlington": [44.5, -73.2],
  "albany": [42.7, -73.8], "syracuse": [43.0, -76.1], "buffalo": [42.9, -78.9], "binghamton": [42.1, -75.9],
  "philadelphia": [40.0, -75.2], "atlantic city": [39.4, -74.4], "pittsburgh": [40.4, -80.0], "baltimore": [39.3, -76.6],
  "washington": [38.9, -77.0], "norfolk": [36.9, -76.3], "richmond": [37.5, -77.4], "raleigh": [35.8, -78.6],
  "cape hatteras": [35.2, -75.5], "charlotte": [35.2, -80.8], "charleston": [32.8, -79.9], "atlanta": [33.7, -84.4],
  "miami": [25.8, -80.2], "tampa": [28.0, -82.5], "jacksonville": [30.3, -81.7], "new orleans": [30.0, -90.1],
  "houston": [29.8, -95.4], "dallas": [32.8, -96.8], "oklahoma city": [35.5, -97.5], "kansas city": [39.1, -94.6],
  "st louis": [38.6, -90.2], "nashville": [36.2, -86.8], "memphis": [35.1, -90.0], "louisville": [38.3, -85.8],
  "cincinnati": [39.1, -84.5], "cleveland": [41.5, -81.7], "detroit": [42.3, -83.0], "chicago": [41.9, -87.6],
  "milwaukee": [43.0, -87.9], "minneapolis": [45.0, -93.3], "omaha": [41.3, -95.9], "denver": [39.7, -105.0],
  "salt lake city": [40.8, -111.9], "phoenix": [33.4, -112.1], "las vegas": [36.2, -115.1], "los angeles": [34.1, -118.2],
  "san diego": [32.7, -117.2], "san francisco": [37.8, -122.4], "portland": [45.5, -122.7], "seattle": [47.6, -122.3],
  "halifax": [44.6, -63.6], "montreal": [45.5, -73.6], "toronto": [43.7, -79.4],
};
const NAMES = Object.keys(PLACES).sort((a, b) => b.length - a.length);
const DAYS = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"];
// A day in full or shortened, and nothing longer: not "thunderstorms", "sunny", "month" or "Montauk".
const DAY = /\b(sun|mon|tue|wed|thu|fri|sat)(?:day|s|sday|nesday|rs?|rsday|urday)?s?\b/;

// `last` is the previous question, so that "what about rain?" keeps the rest.
// Returns {field, place, lat, lon, lead, from, notes} or {problem}.
function read(text, last, leads, cycle) {
  let s = " " + text.toLowerCase().replace(/[’']/g, "").replace(/\bst\./g, "st").replace(/\bd\.?c\.?\b/g, "washington").replace(/[?!,;]/g, " ").replace(/\s+/g, " ") + " ";
  const q = Object.assign({}, last || {}, {notes: []});
  delete q.from;
  let changed = false;

  const point = s.match(/(-?\d+(?:\.\d+)?)\s*°?\s*([ns])\s*(-?\d+(?:\.\d+)?)\s*°?\s*([ew])\b/);
  if (point) {
    q.lat = +point[1] * (point[2] === "s" ? -1 : 1); q.lon = +point[3] * (point[4] === "w" ? -1 : 1);
    q.place = Math.abs(q.lat) + "°" + point[2].toUpperCase() + " " + Math.abs(q.lon) + "°" + point[4].toUpperCase();
    s = s.replace(point[0], " "); changed = true;
  } else {
    const name = NAMES.find(n => s.includes(" " + n + " "));
    if (name) {
      [q.lat, q.lon] = PLACES[name];
      q.place = name === "nyc" ? "New York City" : name.replace(/\b[a-z]/g, c => c.toUpperCase());
      s = s.replace(name, " "); changed = true;
    } else {
      const other = text.match(/\b(?:at|near|in|over|around|for)\s+((?:[A-Z][a-z]+\s?)+)/);
      if (other && !DAY.test(other[1].trim().toLowerCase()))
        return {problem: "I don’t have a location for “" + other[1].trim() + "”. Tap it on the map, or give a latitude and longitude such as 41.1N 72.0W."};
    }
  }

  // "24 hours earlier" asks where to look for drivers, not when the value is valid.
  const back = s.match(/(\d+)\s*(?:h|hr|hrs|hours?)\s*(?:earlier|before|prior|back)/);
  if (back) { q.back = +back[1]; s = s.replace(back[0], " "); changed = true; } else delete q.back;

  const nearest = h => leads.reduce((a, b) => Math.abs(b - h) < Math.abs(a - h) ? b : a);
  const hours = s.match(/\bf(\d{2,3})\b|\b(?:hour|day)\s*(\d+)\b|\b(\d+)\s*-?\s*(h|hr|hrs|hours?|days?)\b/);
  const day = s.match(DAY), clock = s.match(/\b(\d{1,2})(?:00)?\s*(?:z|utc)\b/);
  let wanted = null;
  if (hours) {
    const n = +(hours[1] || hours[2] || hours[3]);
    wanted = /day/.test(hours[0]) ? n * 24 : n;
    s = s.replace(hours[0], " ");
  } else if (day || clock) {
    const options = leads.filter(h => {
      const t = new Date(cycle + h * 3600e3);
      return h > 0 && (!day || t.getUTCDay() === DAYS.indexOf(day[1])) && (!clock || t.getUTCHours() === +clock[1] % 24);
    });
    if (!options.length) return {problem: "This forecast has no time matching that. Pick one from the list of times."};
    wanted = options[0];
    if (day && !clock && options.length > 1) { wanted = options[Math.floor(options.length / 2)]; q.notes.push("You gave a day without an hour, so I took one time within it."); }
    if (day) s = s.replace(day[0], " ");
    if (clock) s = s.replace(clock[0], " ");
  }
  if (wanted !== null) {
    if (wanted > Math.max(...leads)) return {problem: "This page stops at " + Math.max(...leads) + " hours."};
    q.lead = nearest(wanted); changed = true;
    if (q.lead !== wanted) q.notes.push("The nearest time on this page to " + wanted + " hours is " + q.lead + ".");
  }

  // Whichever variable is named first is taken as the subject.
  // "Wind gusts", "wind shear" and "temperature at the ground" name the narrower thing, though the wider word comes first.
  const has = key => VARIABLES.find(v => v[0] === key)[1].test(s), wider = new Set();
  if (!/\b925\b/.test(s) && (has("gust") || has("severe"))) wider.add("wind925");
  if (!/\b850\b/.test(s) && has("t2m")) wider.add("t850");
  const named = VARIABLES.filter(v => !wider.has(v[0])).map(([key, rule]) => [key, s.search(rule)]).filter(v => v[1] >= 0).sort((a, b) => a[1] - b[1]);
  if (named.length) {
    const before = named.filter(v => v[1] === named[0][1]);
    q.field = before[0][0]; changed = true;
  } else if (/\b(fog|visib\w*|ceiling|cloud\w*|surge|waves?|flood\w*)\b/.test(s)) {
    return {problem: "This page does not hold that variable. It has " + HELD + "."};
  }

  if (!changed) return {problem: "I couldn’t find a variable, place or time in that. Try “What drives the uncertainty in rain near Boston at 48 hours?”"};
  if (!q.field) return {problem: "Which variable? This page has " + HELD + ".", keep: q};
  if (q.lat === undefined) return {problem: "Where? Name a city, tap the map, or give a latitude and longitude.", keep: q};
  if (!q.lead) return {problem: "At what time? For example “at 48 hours” or “Thursday 12Z”.", keep: q};
  return q;
}

const api = {read, PLACES, HELD};
if (typeof module !== "undefined") module.exports = api; else root.Questions = api;
})(this);
