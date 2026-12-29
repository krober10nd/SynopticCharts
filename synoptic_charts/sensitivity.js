// Ensemble sensitivity: which earlier differences between members go with
// differences in a chosen forecast value. Runs in the page and under Node.
(function (root) {
"use strict";

const FALSE_DISCOVERY_RATE = 0.10;
const MIN_AREA_KM2 = 1.0e5;
const PATTERN_KM = 2000;
const EARTH_KM = 6371;

function bytes(text) {
  if (typeof Buffer !== "undefined") { const b = Buffer.from(text, "base64"); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); }
  const s = atob(text), out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out.buffer;
}

// Each block holds means and scales (one per point) and anomalies as signed
// bytes: anomaly = byte * scale. A scale of 0 marks a point with no usable data.
function load(data) {
  const points = data.lat.length * data.lon.length;
  const blocks = {};
  for (const [key, b] of Object.entries(data.blocks)) {
    blocks[key] = {mean: new Float32Array(bytes(b.mean)), scale: new Float32Array(bytes(b.scale)), q: new Int8Array(bytes(b.q))};
  }
  const dlat = Math.abs(data.lat[1] - data.lat[0]), dlon = Math.abs(data.lon[1] - data.lon[0]);
  const area = data.lat.map(p => (EARTH_KM * Math.PI / 180) ** 2 * dlat * dlon * Math.cos(p * Math.PI / 180));
  return Object.assign({}, data, {points, blocks, area});
}

function distance(lat1, lon1, lat2, lon2) {
  const d = Math.PI / 180;
  const h = Math.sin((lat2 - lat1) * d / 2) ** 2 + Math.cos(lat1 * d) * Math.cos(lat2 * d) * Math.sin((lon2 - lon1) * d / 2) ** 2;
  return 2 * EARTH_KM * Math.asin(Math.min(1, Math.sqrt(h)));
}

// Forecast value for every member, averaged over about 3 by 3 grid cells.
function target(E, field, lead, lat, lon) {
  const b = E.blocks[field + "@" + lead];
  if (!b) return null;
  const nx = E.lon.length, ny = E.lat.length;
  const i0 = Math.round((lat - E.lat[0]) / (E.lat[1] - E.lat[0])), j0 = Math.round((lon - E.lon[0]) / (E.lon[1] - E.lon[0]));
  if (i0 < 1 || j0 < 1 || i0 > ny - 2 || j0 > nx - 2) return null;
  const values = new Float64Array(E.members);
  let weight = 0;
  for (let i = i0 - 1; i <= i0 + 1; i++) for (let j = j0 - 1; j <= j0 + 1; j++) {
    const p = i * nx + j;
    if (!Number.isFinite(b.mean[p])) continue;
    weight += E.area[i];
    for (let m = 0; m < E.members; m++) values[m] += E.area[i] * (b.mean[p] + b.q[m * E.points + p] * b.scale[p]);
  }
  if (!weight) return null;
  return values.map(v => v / weight);
}

function logGamma(x) {
  const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
  let y = x, t = x + 5.5, s = 1.000000000190015;
  t -= (x + 0.5) * Math.log(t);
  for (const v of c) s += v / ++y;
  return -t + Math.log(2.5066282746310005 * s / x);
}

// Regularized incomplete beta function, by continued fraction.
function beta(x, a, b) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  if (x > (a + 1) / (a + b + 2)) return 1 - beta(1 - x, b, a);
  const front = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  let c = 1, d = 1 / (1 - (a + b) * x / (a + 1)), h = d;
  for (let m = 1; m < 200; m++) {
    let n = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m));
    d = 1 / (1 + n * d); c = 1 + n / c; h *= d * c;
    n = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1));
    d = 1 / (1 + n * d); c = 1 + n / c;
    const step = d * c; h *= step;
    if (Math.abs(step - 1) < 1e-12) break;
  }
  return front * h / a;
}

// Two-sided probability of a correlation at least this strong by chance.
const chance = (r, df) => beta(1 - r * r, df / 2, 0.5);

const tables = {};
const BINS = 1000;
function chanceTable(df) {
  if (!tables[df]) tables[df] = Float64Array.from({length: BINS + 1}, (_, i) => chance(i / BINS, df));
  return tables[df];
}

const mean = (x, use) => use.reduce((s, m) => s + x[m], 0) / use.length;

// Remove the mean and earlier drivers from a member series; scale to unit length.
function residual(x, use, basis) {
  const avg = mean(x, use);
  const out = use.map(m => x[m] - avg);
  for (const e of basis) {
    const c = out.reduce((s, v, k) => s + v * e[k], 0);
    for (let k = 0; k < out.length; k++) out[k] -= c * e[k];
  }
  const size = Math.sqrt(out.reduce((s, v) => s + v * v, 0));
  return size > 1e-9 ? out.map(v => v / size) : null;
}

// Correlation of a unit series with every point, given earlier drivers.
function correlate(E, block, unit, use, basis) {
  const P = E.points, n = use.length, K = basis.length;
  const sum = new Float64Array(P), square = new Float64Array(P), cross = new Float64Array(P);
  const project = basis.map(() => new Float64Array(P));
  for (let k = 0; k < n; k++) {
    const start = use[k] * P, w = unit[k], e = basis.map(b => b[k]);
    for (let p = 0; p < P; p++) {
      const v = block.q[start + p];
      sum[p] += v; square[p] += v * v; cross[p] += w * v;
      for (let c = 0; c < K; c++) project[c][p] += e[c] * v;
    }
  }
  const r = new Float32Array(P);
  for (let p = 0; p < P; p++) {
    const total = square[p] - sum[p] * sum[p] / n;
    let left = total;
    for (let c = 0; c < K; c++) left -= project[c][p] ** 2;
    r[p] = block.scale[p] > 0 && left > 1e-6 * total && total > 0 ? cross[p] / Math.sqrt(left) : NaN;
  }
  return r;
}

// Benjamini-Hochberg threshold over all maps together: the weakest correlation
// that keeps the expected share of false points at the chosen rate.
function threshold(maps, df) {
  const count = new Float64Array(BINS + 1), p = chanceTable(df);
  let total = 0;
  for (const r of maps) for (const v of r) if (v === v) { count[Math.min(BINS, Math.floor(Math.abs(v) * BINS))]++; total++; }
  let above = 0, found = Infinity;
  for (let i = BINS; i >= 0; i--) {
    above += count[i];
    if (above && p[i] <= FALSE_DISCOVERY_RATE * above / total) found = i / BINS;
  }
  return found;
}

// Connected area of one sign, at least `limit` strong, around a point.
function region(E, r, start, limit) {
  const nx = E.lon.length, ny = E.lat.length, sign = Math.sign(r[start]);
  const seen = new Uint8Array(E.points), stack = [start], cells = [];
  seen[start] = 1;
  let area = 0;
  while (stack.length) {
    const p = stack.pop(), i = Math.floor(p / nx), j = p % nx;
    cells.push(p); area += E.area[i];
    for (const [a, b] of [[i - 1, j], [i + 1, j], [i, j - 1], [i, j + 1]]) {
      const q = a * nx + b;
      if (a >= 0 && b >= 0 && a < ny && b < nx && !seen[q] && r[q] * sign >= limit) { seen[q] = 1; stack.push(q); }
    }
  }
  return {cells, area};
}

// Strongest coherent area across all state fields, or null.
function strongest(E, lead, unit, use, basis) {
  const df = use.length - 2 - basis.length;
  const maps = E.states.map(f => { const b = E.blocks[f + "@" + lead]; return b ? correlate(E, b, unit, use, basis) : new Float32Array(0); });
  const limit = threshold(maps, df);
  const result = {maps, limit, driver: null};
  if (!Number.isFinite(limit)) return result;
  const work = maps.map(r => Float32Array.from(r, v => v === v ? Math.abs(v) : 0));
  for (let tries = 0; tries < 30; tries++) {
    let best = limit, field = -1, point = -1;
    work.forEach((r, f) => { for (let p = 0; p < r.length; p++) if (r[p] >= best) { best = r[p]; field = f; point = p; } });
    if (field < 0) return result;
    const {cells, area} = region(E, maps[field], point, Math.max(limit, 0.75 * best));
    if (area >= MIN_AREA_KM2) {
      result.driver = {field: E.states[field], index: field, point, cells, r: maps[field][point], cut: Math.max(limit, 0.75 * best)};
      return result;
    }
    for (const p of cells) work[field][p] = 0;
  }
  return result;
}

// Mean anomaly of each member over a driver's outlined area, in its units.
function areaMean(E, driver, lead) {
  const b = E.blocks[driver.field + "@" + lead], nx = E.lon.length;
  const out = new Float64Array(E.members);
  let weight = 0;
  for (const p of driver.cells) {
    const w = E.area[Math.floor(p / nx)];
    weight += w;
    for (let m = 0; m < E.members; m++) out[m] += w * b.q[m * E.points + p] * b.scale[p];
  }
  return out.map(v => v / weight);
}

// How strongly each member shows the whole pattern around a driver, both signs
// included: a feature that shifts leaves opposite anomalies on its two sides.
function patternIndex(E, driver, map, lead) {
  const b = E.blocks[driver.field + "@" + lead], nx = E.lon.length;
  const out = new Float64Array(E.members), sign = Math.sign(driver.r);
  const lat = E.lat[Math.floor(driver.point / nx)], lon = E.lon[driver.point % nx];
  for (let p = 0; p < E.points; p++) {
    if (!(Math.abs(map[p]) >= driver.cut)) continue;
    const i = Math.floor(p / nx);
    if (distance(lat, lon, E.lat[i], E.lon[p % nx]) > PATTERN_KM) continue;
    let s = 0;
    for (let m = 0; m < E.members; m++) s += b.q[m * E.points + p] ** 2;
    const w = E.area[i] * map[p] * sign / Math.sqrt(s);
    for (let m = 0; m < E.members; m++) out[m] += w * b.q[m * E.points + p];
  }
  return out;
}

// Up to `count` drivers, each found after removing the ones before it.
function select(E, lead, values, use, count) {
  const basis = [], drivers = [];
  let first = null;
  for (let k = 0; k < count; k++) {
    const unit = residual(values, use, basis);
    if (!unit) break;
    const found = strongest(E, lead, unit, use, basis);
    first = first || found;
    if (!found.driver) break;
    const map = found.maps[found.driver.index];
    const series = patternIndex(E, found.driver, map, lead), direction = residual(series, use, basis);
    if (!direction) break;
    basis.push(direction);
    drivers.push(Object.assign(found.driver, {series, map, limit: found.limit}));
  }
  return {drivers, basis, maps: first ? first.maps : [], limit: first ? first.limit : Infinity};
}

// Least-squares prediction of a left-out member from the drivers' indices.
function predict(values, use, drivers, left) {
  const rows = use.map(m => [1, ...drivers.map(d => d.series[m])]), k = drivers.length + 1;
  const A = Array.from({length: k}, (_, i) => Array.from({length: k + 1}, (_, j) =>
    rows.reduce((s, row, n) => s + row[i] * (j < k ? row[j] : values[use[n]]), 0)));
  for (let i = 0; i < k; i++) {
    let pivot = i;
    for (let j = i + 1; j < k; j++) if (Math.abs(A[j][i]) > Math.abs(A[pivot][i])) pivot = j;
    [A[i], A[pivot]] = [A[pivot], A[i]];
    if (Math.abs(A[i][i]) < 1e-12) return mean(values, use);
    for (let j = 0; j < k; j++) if (j !== i) { const f = A[j][i] / A[i][i]; for (let c = i; c <= k; c++) A[j][c] -= f * A[i][c]; }
  }
  return [1, ...drivers.map(d => d.series[left])].reduce((s, v, i) => s + v * A[i][k] / A[i][i], 0);
}

// Share of the spread explained for members the search did not see. The whole
// search is repeated without each member, so picking the best of thousands of
// points does not flatter the result.
function skill(E, lead, values, count) {
  const all = Array.from({length: E.members}, (_, m) => m);
  let error = 0, spread = 0;
  for (const left of all) {
    const use = all.filter(m => m !== left);
    const {drivers} = select(E, lead, values, use, count);
    const base = mean(values, use);
    error += (values[left] - (drivers.length ? predict(values, use, drivers, left) : base)) ** 2;
    spread += (values[left] - base) ** 2;
  }
  return spread > 0 ? Math.max(0, 1 - error / spread) : 0;
}

function bearing(lat1, lon1, lat2, lon2) {
  return Math.atan2((lon2 - lon1) * Math.cos((lat1 + lat2) * Math.PI / 360), lat2 - lat1);
}

// What the pattern says about the nearest analyzed feature in the same field.
function relate(E, driver, lead) {
  const nx = E.lon.length;
  const lat = E.lat[Math.floor(driver.point / nx)], lon = E.lon[driver.point % nx];
  const near = (E.features[lead] || []).filter(f => f.field === driver.field)
    .map(f => Object.assign({km: distance(lat, lon, f.lat, f.lon)}, f))
    .sort((a, b) => a.km - b.km)[0];
  if (!near || near.km > 1000) return {lat, lon};
  // Opposite signs on opposite sides of a feature are what a shift looks like.
  let opposite = false;
  const side = bearing(near.lat, near.lon, lat, lon);
  for (let p = 0; p < E.points && near.km > 150; p++) {
    if (!(driver.map[p] * Math.sign(driver.r) <= -driver.limit)) continue;
    const a = E.lat[Math.floor(p / nx)], o = E.lon[p % nx], km = distance(a, o, near.lat, near.lon);
    if (km < 150 || km > 1200) continue;
    const turn = Math.abs(bearing(near.lat, near.lon, a, o) - side);
    if (Math.min(turn, 2 * Math.PI - turn) > 2 * Math.PI / 3) { opposite = true; break; }
  }
  return {lat, lon, feature: near, change: opposite ? "position" : near.km < 350 ? "strength" : "beside"};
}

function analyze(E, field, lead, lat, lon, from, count) {
  const values = target(E, field, lead, lat, lon);
  if (!values) return null;
  const all = Array.from(values, (_, m) => m), average = mean(values, all);
  const deviation = Math.sqrt(values.reduce((s, v) => s + (v - average) ** 2, 0) / (E.members - 1));
  const found = select(E, from, values, all, count || 2);
  for (const d of found.drivers) {
    Object.assign(d, relate(E, d, from));
    const local = areaMean(E, d, from);
    const unit = residual(local, all, []), own = residual(values, all, []);
    d.total = unit && own ? unit.reduce((s, v, k) => s + v * own[k], 0) : 0;
    d.effect = d.total * deviation;
    d.typical = Math.sqrt(local.reduce((s, v) => s + v * v, 0) / (E.members - 1));
  }
  return {values, average, deviation, low: Math.min(...values), high: Math.max(...values),
    drivers: found.drivers, maps: found.maps, limit: found.limit, skill: skill(E, from, values, count || 2)};
}

const api = {load, target, analyze, skill, select, chance, distance, correlate};
if (typeof module !== "undefined") module.exports = api; else root.Sensitivity = api;
})(this);
