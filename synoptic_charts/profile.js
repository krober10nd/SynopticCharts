// The mixing calculation of mixing.py for one place, in the page.
(function (root) {
"use strict";

const G = 9.80665, CRITICAL = 0.25, EXCESS = 0.5, TOP = 3000, JET_TOP = 1500;

function numbers(text, scale, offset) {
  if (!text) return null;
  let b;
  if (typeof Buffer !== "undefined") { const n = Buffer.from(text, "base64"); b = n.buffer.slice(n.byteOffset, n.byteOffset + n.length); }
  else { const s = atob(text), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); b = u.buffer; }
  return Float64Array.from(new Int16Array(b), v => v === -32768 ? NaN : v / scale + (offset || 0));
}

function load(d) {
  return {lat: d.lat, lon: d.lon, levels: d.levels, coarse: d.coarse, z: numbers(d.z, 1), theta: numbers(d.theta, 100, 300),
    u: numbers(d.u, 100), v: numbers(d.v, 100), rh: numbers(d.rh, 10), allowance: numbers(d.allowance, 100), gust: numbers(d.gust, 100), cape: numbers(d.cape, 1)};
}

// The profile at the nearest grid point, lowest level first; null off the grid.
function column(D, lat, lon) {
  const i = Math.round((lat - D.lat[0]) / (D.lat[1] - D.lat[0])), j = Math.round((lon - D.lon[0]) / (D.lon[1] - D.lon[0]));
  const ny = D.lat.length, nx = D.lon.length, p = i * nx + j;
  if (!(i >= 0 && j >= 0 && i < ny && j < nx)) return null;
  const levels = [];
  for (let k = 0; k < D.levels; k++) {
    const q = k * ny * nx + p;
    if (Number.isFinite(D.z[q])) levels.push({z: D.z[q], dry: D.theta[q], theta: D.theta[q] - D.allowance[q], u: D.u[q], v: D.v[q], speed: Math.hypot(D.u[q], D.v[q]), rh: D.rh[q]});
  }
  return {lat: D.lat[i], lon: D.lon[j], levels, gust: D.gust ? D.gust[p] : NaN, cape: D.cape ? D.cape[p] : NaN};
}

// In a level, `dry` is virtual potential temperature and `theta` is the same less
// the rise that condensation makes free. All mixing uses `theta`.

// Depth of, and strongest wind in, the layer below where `measure` passes `limit`.
function layer(levels, measure, limit) {
  let last = levels[0], m0 = 0, wind = last.speed;
  for (const l of levels.slice(1)) {
    const m = measure(l);
    if (m > limit) {
      const part = Math.min(1, Math.max(0, (limit - m0) / (m - m0)));
      return {depth: Math.min(TOP, last.z + part * (l.z - last.z)), wind: Math.max(wind, last.speed + part * (l.speed - last.speed))};
    }
    if (l.z > TOP) return {depth: TOP, wind};
    wind = Math.max(wind, l.speed); last = l; m0 = m;
  }
  return {depth: Math.min(last.z, TOP), wind};
}

function mix(levels, warming) {
  const ground = levels[0], base = ground.theta + (warming || 0);
  const thermal = layer(levels, l => l.theta - base, EXCESS);
  const sheared = layer(levels, l => G / base * (l.theta - base) * l.z / Math.max(l.speed ** 2, 0.01), CRITICAL);
  let jet = ground, needed = 0, warmest = 0, dryNeeded = 0, dryWarmest = 0;
  for (const l of levels) {
    warmest = Math.max(warmest, l.theta - ground.theta); dryWarmest = Math.max(dryWarmest, l.dry - ground.dry);
    if (l.z <= JET_TOP && l.speed > jet.speed) { jet = l; needed = Math.max(0, warmest - EXCESS); dryNeeded = Math.max(0, dryWarmest - EXCESS); }
  }
  return {lowDepth: thermal.depth, low: thermal.wind, highDepth: Math.max(thermal.depth, sheared.depth), high: Math.max(thermal.wind, sheared.wind),
    jet: jet.speed, jetHeight: jet.z, warming: needed, dryWarming: dryNeeded};
}

const api = {load, column, mix};
if (typeof module !== "undefined") module.exports = api; else root.Profile = api;
})(this);
