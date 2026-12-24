// Run-to-run arithmetic on forecasts valid at the same time. Runs in the page
// and under Node.
(function (root) {
"use strict";

const EARTH_KM = 6371;
// Changes smaller than this say nothing, whatever their pattern.
const SMALL = {z500: 1, mslp: 1, t850: 0.7, pwat: 1.5, wind925: 3, precip: 2, t2m: 1, wind10: 3};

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
      systems[key].origin = Object.assign({}, s.origin, all({height: s.origin.height, change: s.origin.change, broad: s.origin.broad}, n));
    }
  }
  return Object.assign({}, data, {points, systems});
}

const subtract = (a, b) => a.map((v, p) => v - b[p]);

// 16-bit whole numbers for map.js: value = scale * whole + offset.
const GAP = -32768;
function quantize(map) {
  let low = Infinity, high = -Infinity;
  for (const v of map) if (v === v) { if (v < low) low = v; if (v > high) high = v; }
  if (low > high) low = high = 0;
  const scale = Math.max((high - low) / 64000, 1e-7), offset = (low + high) / 2;
  return {raw: Int16Array.from(map, v => v === v ? Math.round((v - offset) / scale) : GAP), scale, offset};
}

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

// Follow one center of height change back in time. Centers travel mostly
// eastward, so at each earlier time the same sign is sought a little to the
// west. Where no center of that sign is close enough and strong enough to stand
// out, the search stops rather than jump to another feature.
const DRIFT = 12, REACH_KM = 450, STANDS_OUT = 2, LEAST = 0.3; // m/s, km, times the median size, dam
function trace(origin, lat, lon) {
  const {broad, change, times} = origin, ny = origin.lat.length, nx = origin.lon.length;
  // Middle of the strongest center near a point, allowing for distance.
  const seek = (k, a, o, reach, sign) => {
    const map = broad[k], enough = Math.max(LEAST, STANDS_OUT * median(map.map(Math.abs)));
    let best = 0, found = null;
    for (let i = 1; i < ny - 1; i++) for (let j = 1; j < nx - 1; j++) {
      const p = i * nx + j, s = sign || Math.sign(map[p]), v = s * map[p];
      if (v < enough) continue;
      let top = true;
      for (const q of [p - 1, p + 1, p - nx - 1, p - nx, p - nx + 1, p + nx - 1, p + nx, p + nx + 1]) if (s * map[q] > v) top = false;
      if (!top) continue;
      const km = distance(a, o, origin.lat[i], origin.lon[j]), score = v * Math.exp(-0.5 * (km / (reach / 1.8)) ** 2);
      if (km <= reach && score > best) { best = score; found = {lat: origin.lat[i], lon: origin.lon[j], sign: s}; }
    }
    return found;
  };
  // Its value before the extra smoothing.
  const peak = (k, c) => { let v = 0; change[k].forEach((x, p) => { if (c.sign * x > c.sign * v && distance(c.lat, c.lon, origin.lat[Math.floor(p / nx)], origin.lon[p % nx]) < 300) v = x; }); return v; };
  const path = [];
  let k = times.length - 1, c = seek(k, lat, lon, 700, 0);
  while (c) {
    path.unshift({time: times[k], lat: c.lat, lon: c.lon, value: peak(k, c)});
    if (k === 0) break;
    const km = DRIFT * (times[k] - times[k - 1]) / 1e6, west = c.lon - km / (111.2 * Math.cos(c.lat * Math.PI / 180));
    c = seek(--k, c.lat, west, REACH_KM, c.sign);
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

const api = {SMALL, load, quantize, subtract, steadiness, steadinessMap, chance, ratioMap, sample, series, spreadBefore, agreement, distance, trace, mostChanged};
if (typeof module !== "undefined") module.exports = api; else root.Trend = api;
})(this);
