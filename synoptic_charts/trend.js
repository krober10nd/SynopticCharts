// Run-to-run arithmetic on forecasts valid at the same time. Runs in the page
// and under Node.
(function (root) {
"use strict";

const EARTH_KM = 6371;
// Changes smaller than this say nothing, whatever their pattern.
const SMALL = {z500: 1, mslp: 1, t850: 0.7, pwat: 1.5, wind925: 3, precip: 2};

function unpack(block, points) {
  let raw;
  if (typeof Buffer !== "undefined") { const b = Buffer.from(block.q, "base64"); raw = b.buffer.slice(b.byteOffset, b.byteOffset + b.length); }
  else { const s = atob(block.q), out = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i); raw = out.buffer; }
  const whole = new Int16Array(raw), maps = [];
  for (let start = 0; start < whole.length; start += points) {
    const map = new Float32Array(points);
    for (let p = 0; p < points; p++) map[p] = whole[start + p] < 0 ? NaN : block.low + block.step * whole[start + p];
    maps.push(map);
  }
  return maps;
}

function load(data) {
  const points = data.lat.length * data.lon.length, systems = {};
  const all = (blocks, n) => Object.fromEntries(Object.entries(blocks).map(([k, b]) => [k, unpack(b, n)]));
  for (const [key, s] of Object.entries(data.systems)) {
    systems[key] = Object.assign({}, s, {fields: all(s.fields, points), spread: all(s.spread, points)});
    if (s.origin) {
      const n = s.origin.lat.length * s.origin.lon.length;
      systems[key].origin = Object.assign({}, s.origin, all({height: s.origin.height, change: s.origin.change, envelope: s.origin.envelope}, n));
    }
  }
  return Object.assign({}, data, {points, systems});
}

const subtract = (a, b) => a.map((v, p) => v - b[p]);

// Net change over the summed size of the steps: 1 if every step went the same
// way, near 0 if they cancelled. Signed by the net change.
function steadiness(values) {
  let path = 0;
  for (let k = 1; k < values.length; k++) path += Math.abs(values[k] - values[k - 1]);
  return path > 0 ? (values[values.length - 1] - values[0]) / path : 0;
}
// What unrelated steps would give on average, however many runs there are.
const chance = steps => 1 / Math.sqrt(steps);

function steadinessMap(maps, small) {
  return maps[0].map((_, p) => {
    const v = maps.map(m => m[p]);
    let path = 0;
    for (let k = 1; k < v.length; k++) path += Math.abs(v[k] - v[k - 1]);
    return path >= 2 * small ? (v[v.length - 1] - v[0]) / path : NaN;
  });
}

function ratioMap(change, spread) { return change.map((v, p) => spread[p] > 0 ? v / spread[p] : NaN); }

// Bilinear; `grid` is anything with uniform lat and lon axes.
function sample(grid, map, lat, lon) {
  const ny = grid.lat.length, nx = grid.lon.length;
  const y = (lat - grid.lat[0]) / (grid.lat[1] - grid.lat[0]), x = (lon - grid.lon[0]) / (grid.lon[1] - grid.lon[0]);
  const i = Math.min(ny - 2, Math.floor(y)), j = Math.min(nx - 2, Math.floor(x));
  if (!(y >= 0 && x >= 0 && y <= ny - 1 && x <= nx - 1)) return NaN;
  const t = y - i, s = x - j, p = i * nx + j;
  return (map[p] * (1 - s) + map[p + 1] * s) * (1 - t) + (map[p + nx] * (1 - s) + map[p + nx + 1] * s) * t;
}

// One place, one system: the values by run and what they did.
function series(T, system, field, lat, lon) {
  const s = T.systems[system], values = s.fields[field].map(m => sample(T, m, lat, lon));
  if (values.some(v => v !== v)) return null;
  const n = values.length, steps = values.slice(1).map((v, k) => v - values[k]);
  const net = values[n - 1] - values[0], path = steps.reduce((a, v) => a + Math.abs(v), 0), small = SMALL[field];
  const steady = steadiness(values);
  let kind = "mixed";
  if (path < 2 * small) kind = "still";
  else if (Math.abs(steady) >= 0.7 && Math.abs(net) >= small) kind = "steady";
  else if (Math.abs(steady) <= chance(n - 1)) kind = "swinging";
  return {runs: s.runs, values, net, last: steps[n - 2], steady, kind,
    spread: s.spread[field] ? s.spread[field].map(m => sample(T, m, lat, lon)) : null};
}

// The ensemble spread that was forecast before this change happened.
function spreadBefore(T, field, run) {
  const e = T.systems.GEFS;
  if (!e || !e.spread[field]) return null;
  let k = -1;
  e.runs.forEach((r, i) => { if (r < run) k = i; });
  return k < 0 ? null : e.spread[field][k];
}

// Root-mean-square difference of two systems over a box, for each shared run.
function agreement(T, field, a, b, extent) {
  const A = T.systems[a], B = T.systems[b], out = [];
  if (!A || !B) return out;
  A.runs.forEach((run, i) => {
    const j = B.runs.indexOf(run);
    if (j < 0) return;
    let sum = 0, weight = 0;
    T.lat.forEach((lat, y) => T.lon.forEach((lon, x) => {
      if (lon < extent[0] || lon > extent[1] || lat < extent[2] || lat > extent[3]) return;
      const p = y * T.lon.length + x, d = A.fields[field][i][p] - B.fields[field][j][p], w = Math.cos(lat * Math.PI / 180);
      if (d === d) { sum += w * d * d; weight += w; }
    }));
    out.push([run, Math.sqrt(sum / weight)]);
  });
  return out;
}

function distance(lat1, lon1, lat2, lon2) {
  const d = Math.PI / 180;
  const h = Math.sin((lat2 - lat1) * d / 2) ** 2 + Math.cos(lat1 * d) * Math.cos(lat2 * d) * Math.sin((lon2 - lon1) * d / 2) ** 2;
  return 2 * EARTH_KM * Math.asin(Math.min(1, Math.sqrt(h)));
}

const median = map => { const s = Array.from(map).filter(Number.isFinite).sort((a, b) => a - b); return s[Math.floor(s.length / 2)]; };

// Follow a height change back in time. Changes travel mostly eastward, so each
// earlier position is sought to the west, among places where the two runs
// already differed. It stops where the difference no longer stands out.
const DRIFT = 15, WANDER = 12, STANDS_OUT = 1.5, LEAST = 0.3; // m/s, m/s, times the median, dam
function trace(origin, lat, lon) {
  const {envelope, times} = origin, ny = origin.lat.length, nx = origin.lon.length;
  const at = p => [origin.lat[Math.floor(p / nx)], origin.lon[p % nx]];
  const seek = (map, score) => {
    let best = 0, found = -1;
    for (let i = 1; i < ny - 1; i++) for (let j = 1; j < nx - 1; j++) {
      const p = i * nx + j, s = score(map[p], origin.lat[i], origin.lon[j]);
      if (s > best) { best = s; found = p; }
    }
    // Climb to the middle of the area it lies in.
    for (let moved = found >= 0; moved;) {
      moved = false;
      const i = Math.floor(found / nx), j = found % nx;
      for (const a of [-1, 0, 1]) for (const b of [-1, 0, 1]) {
        const y = i + a, x = j + b;
        if (y > 0 && x > 0 && y < ny - 1 && x < nx - 1 && map[y * nx + x] > map[found]) { found = y * nx + x; moved = true; }
      }
    }
    return found;
  };
  const path = [];
  let k = times.length - 1;
  let p = seek(envelope[k], (v, a, o) => { const km = distance(lat, lon, a, o); return km < 1000 ? v * Math.exp(-0.5 * (km / 400) ** 2) : 0; });
  while (p >= 0 && envelope[k][p] >= Math.max(LEAST, STANDS_OUT * median(envelope[k]))) {
    const [a, o] = at(p);
    // The largest change of either sign near the middle of the packet.
    let value = 0;
    origin.change[k].forEach((v, q) => { if (Math.abs(v) > Math.abs(value)) { const [b, c] = at(q); if (distance(a, o, b, c) < 500) value = v; } });
    path.unshift({time: times[k], lat: a, lon: o, value});
    if (k === 0) break;
    const seconds = (times[k] - times[k - 1]) / 1000;
    const west = o - DRIFT * seconds / 1000 / (111.2 * Math.cos(a * Math.PI / 180)), reach = Math.max(300, WANDER * seconds / 1000);
    k--;
    p = seek(envelope[k], (v, b, c) => { const km = distance(a, west, b, c); return km < 3 * reach ? v * Math.exp(-0.5 * (km / reach) ** 2) : 0; });
  }
  return {path, reachedStart: path.length > 0 && path[0].time === times[0]};
}

// Where the forecast changed most since the first run, inside a box.
function mostChanged(T, system, field, extent) {
  const maps = T.systems[system].fields[field], d = subtract(maps[maps.length - 1], maps[0]), nx = T.lon.length;
  let best = -1, place = null;
  d.forEach((v, p) => {
    const lat = T.lat[Math.floor(p / nx)], lon = T.lon[p % nx];
    if (Math.abs(v) > best && lon > extent[0] + 1 && lon < extent[1] - 1 && lat > extent[2] + 1 && lat < extent[3] - 1) { best = Math.abs(v); place = [lat, lon]; }
  });
  return place;
}

const api = {SMALL, load, subtract, steadiness, steadinessMap, chance, ratioMap, sample, series, spreadBefore, agreement, distance, trace, mostChanged};
if (typeof module !== "undefined") module.exports = api; else root.Trend = api;
})(this);
