// Winds of one cyclone at any moment and place, from the profiles and model fields the server gives every 6 hours.
// The map functions repeat those of tropics/vortex.py, and the tests hold the two together. Winds are in kt.
(function (root) {
"use strict";
const RAD = Math.PI / 180, KM = 111.195, KNOTS = 1.943844, MOTION_SHARE = 0.55, MOTION_TURN = 20, FAR = 1400;
const mix = (a, b, s) => a + (b - a) * s;

// The part of the wind that comes from the storm's motion, at its strongest.
function drift(motion, lat) {
  const a = (lat >= 0 ? MOTION_TURN : -MOTION_TURN) * RAD, u = MOTION_SHARE * motion[0], v = MOTION_SHARE * motion[1];
  return [u * Math.cos(a) - v * Math.sin(a), u * Math.sin(a) + v * Math.cos(a)];
}
function polar(lat, lon, center) {
  const north = (lat - center[0]) * KM, east = (((lon - center[1] + 540) % 360 + 360) % 360 - 180) * KM * Math.cos((lat + center[0]) / 2 * RAD);
  return [Math.hypot(north, east), (Math.atan2(east, north) / RAD + 360) % 360];
}
const inflow = x => x < 1 ? 10 * x : x < 1.2 ? 10 + 75 * (x - 1) : 25;
function onMap(speed, r, bearing, peak, radius, lat, motion) {
  const turn = lat >= 0 ? 1 : -1, a = bearing * RAD, i = inflow(r / radius) * RAD, s = Math.sin(a), c = Math.cos(a), d = drift(motion, lat), share = Math.max(0, Math.min(1, speed / peak));
  return [speed * (-Math.cos(i) * c * turn - Math.sin(i) * s) + share * d[0], speed * (Math.cos(i) * s * turn - Math.sin(i) * c) + share * d[1]];
}
const inside = (r, within) => { const x = Math.max(0, Math.min(1, (r / within - 1) / 1.5)); return 1 - x * x * (3 - 2 * x); };

// Which two given times an hour lies between; null if outside.
function between(hours, h) {
  const last = hours.length - 1;
  if (h < hours[0] - 0.01 || h > hours[last] + 0.01) return null;
  let k = 0; while (k < last - 1 && hours[k + 1] <= h) k++;
  return [k, Math.min(last, k + 1), last ? Math.max(0, Math.min(1, (h - hours[k]) / (hours[k + 1] - hours[k]))) : 0];
}

class Winds {
  // storm: as from the server; unpack: turns a packed field into {raw, scale, offset}.
  constructor(storm, unpack) { this.storm = storm; this.unpack = unpack; this.kept = new Map(); }
  sources() { return ["quadrants", "complete", "holland", ...(this.storm.models.GFS ? ["set"] : []), ...Object.keys(this.storm.models)]; }
  hours(source) { return source === "set" ? this.shared() : (this.storm.models[source] || this.storm.vortex).hours; }
  shared() { const v = this.storm.vortex.hours, end = this.storm.models.GFS.hours; return v.filter(h => h >= end[0] && h <= end[end.length - 1]); }

  // Speed against distance on whole kilometers, one row for each quadrant or one for all.
  table(rows, k, n, s) {
    const x = this.storm.vortex.distances, out = rows(k).map((row, q) => {
      const next = rows(n)[q], line = new Float32Array(FAR + 2);
      for (let r = 0, i = 0; r < line.length; r++) {
        while (i < x.length - 2 && x[i + 1] < r) i++;
        const t = Math.min(1, (r - x[i]) / (x[i + 1] - x[i]));
        line[r] = mix(mix(row[i], row[i + 1], t), mix(next[i], next[i + 1], t), s);
      }
      return line;
    });
    return out;
  }

  // The storm at an hour: {center, wind(lat, lon) -> [east, north]}; null when the source has none then.
  at(source, hour) {
    const key = source + "@" + hour;
    if (this.kept.has(key)) return this.kept.get(key);
    const found = source === "set" ? this.set(hour) : this.storm.models[source] ? this.model(source, hour) : this.vortex(source, hour);
    if (this.kept.size > 60) this.kept.delete(this.kept.keys().next().value);
    this.kept.set(key, found);
    return found;
  }

  vortex(source, hour) {
    const v = this.storm.vortex, b = between(v.hours, hour);
    if (!b) return null;
    const [k, n, s] = b, of = list => mix(list[k], list[n], s), center = [of(v.lat), of(v.lon)], peak = of(v.peak) * KNOTS, radius = of(v.radius[source]);
    const motion = [0, 1].map(i => mix(v.motion[k][i], v.motion[n][i], s) * KNOTS), rows = this.table(source === "quadrants" ? i => v.quadrants[i] : i => [v[source][i]], k, n, s);
    const speed = (r, bearing) => {
      if (r >= FAR) return 0;
      const i = Math.floor(r), t = r - i, get = q => rows[q][i] + (rows[q][i + 1] - rows[q][i]) * t;
      if (rows.length === 1) return get(0);
      const at = ((bearing - 45 + 360) % 360) / 90, q = Math.floor(at) % 4;
      return mix(get(q), get((q + 1) % 4), at - Math.floor(at));
    };
    let reach = 0; for (let r = 0; r < FAR; r++) if (rows[0][r] >= 34) reach = r;
    return {center, reach, speed, wind: (lat, lon) => { const [r, a] = polar(lat, lon, center); return onMap(speed(r, a), r, a, peak, radius, center[0], motion); }};
  }

  model(name, hour) {
    const m = this.storm.models[name], b = between(m.hours, hour);
    if (!b) return null;
    const [k, n, s] = b, center = [mix(m.lat[k], m.lat[n], s), mix(m.lon[k], m.lon[n], s)], half = (m.size - 1) / 2;
    const [first, next] = [k, n].map(i => ["east", "north"].map(side => this.unpack(m.frames[i][side])));
    // Read relative to the storm, so that it moves between the times given instead of fading from one place to the next.
    const relative = (up, right) => {
      const y = up / m.step + half, x = right / m.step + half, i = Math.floor(x), j = Math.floor(y);
      if (i < 0 || j < 0 || i >= m.size - 1 || j >= m.size - 1) return [NaN, NaN];
      const p = j * m.size + i, t = x - i, u = y - j;
      const read = f => (mix(mix(f.raw[p], f.raw[p + 1], t), mix(f.raw[p + m.size], f.raw[p + m.size + 1], t), u)) * f.scale + f.offset;
      return [0, 1].map(c => mix(read(first[c]), read(next[c]), s));
    };
    const cos = Math.cos(center[0] * RAD);
    return {center, relative, wind: (lat, lon) => relative(lat - center[0], (((lon - center[1] + 540) % 360 + 360) % 360 - 180) * cos)};
  }

  // The complete profile in the middle, the American model's wind, moved to the same center, around it.
  set(hour) {
    const core = this.at("complete", hour), field = this.at("GFS", hour);
    if (!core || !field) return null;
    const cos = Math.cos(core.center[0] * RAD), within = Math.max(core.reach, 100);
    return {center: core.center, wind: (lat, lon) => {
      const a = core.wind(lat, lon), b = field.relative(lat - core.center[0], (((lon - core.center[1] + 540) % 360 + 360) % 360 - 180) * cos), w = inside(polar(lat, lon, core.center)[0], within);
      return b[0] === b[0] ? [mix(b[0], a[0], w), mix(b[1], a[1], w)] : a;
    }};
  }

  // A field for the map around the storm: speed, and the wind itself for arrows.
  field(source, hour, step = 0.05, half = 7) {
    const now = this.at(source, hour);
    if (!now) return null;
    const wide = half / Math.cos(now.center[0] * RAD), rows = Math.round(2 * half / step) + 1, columns = Math.round(2 * wide / step) + 1;
    const grid = {south: now.center[0] - half, west: now.center[1] - wide, rows, columns, step: [step, step]}, [shown, east, north] = [0, 1, 2].map(() => ({raw: new Int16Array(rows * columns), scale: 0.01, offset: 0}));
    for (let j = 0, p = 0; j < rows; j++) for (let i = 0; i < columns; i++, p++) {
      const [e, n] = now.wind(grid.south + j * step, grid.west + i * step), none = e !== e;
      shown.raw[p] = none ? -32768 : Math.round(100 * Math.hypot(e, n)); east.raw[p] = none ? -32768 : Math.round(100 * e); north.raw[p] = none ? -32768 : Math.round(100 * n);
    }
    return {grid, fields: {shown, east, north}};
  }

  // Over the whole forecast: the strongest wind at each point, and the hour when 34 kt first comes.
  over(source, extent, step = 0.1) {
    const key = "over " + source;
    if (this.kept.has(key)) return this.kept.get(key);
    const [west, east, south, north] = extent, rows = Math.round((north - south) / step) + 1, columns = Math.round((east - west) / step) + 1, hours = this.hours(source);
    const most = new Float32Array(rows * columns), first = new Float32Array(rows * columns).fill(-1), half = 5;
    if (hours.length) for (let h = hours[0]; h <= hours[hours.length - 1] + 0.01; h += 1) {
      const now = this.at(source, h); if (!now) continue;
      const wide = half / Math.cos(now.center[0] * RAD), range = (low, high, from, count) => [Math.max(0, Math.ceil((low - from) / step)), Math.min(count - 1, Math.floor((high - from) / step))];
      const [j0, j1] = range(now.center[0] - half, now.center[0] + half, south, rows), [i0, i1] = range(now.center[1] - wide, now.center[1] + wide, west, columns);
      for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
        const [e, n] = now.wind(south + j * step, west + i * step), v = Math.hypot(e, n), p = j * columns + i;
        if (v > most[p]) most[p] = v; if (v >= 34 && first[p] < 0) first[p] = h;
      }
    }
    const from = this.storm.start, grid = {south, west, rows, columns, step: [step, step]};
    const found = {peak: {grid, fields: {shown: {raw: Int16Array.from(most, v => Math.round(100 * v)), scale: 0.01, offset: 0}}},
      arrival: {grid, fields: {shown: {raw: Int16Array.from(first, h => h < 0 ? 20000 : Math.round(100 * Math.max(0, h - from))), scale: 0.01, offset: 0}}}};
    this.kept.set(key, found);
    return found;
  }

  // Wind at one place through the forecast, every half hour: [[hour, kt], ...].
  place(source, lat, lon) {
    const hours = this.hours(source), out = [];
    if (hours.length) for (let h = hours[0]; h <= hours[hours.length - 1] + 0.01; h += 0.5) { const now = this.at(source, h), v = now ? Math.hypot(...now.wind(lat, lon)) : NaN; if (v === v) out.push([h, v]); }
    return out;
  }

  // Mean around circles, for the chart against distance: [[km, kt], ...].
  ring(source, hour) {
    const now = this.at(source, hour);
    if (!now) return [];
    if (now.speed) return this.storm.vortex.distances.filter(r => r <= 600).map(r => [r, source === "quadrants" ? [45, 135, 225, 315].reduce((sum, a) => sum + now.speed(r, a), 0) / 4 : now.speed(r, 0)]);
    const m = this.storm.models[source], [k, n, s] = between(m.hours, hour);
    return m.rings[k].map((v, i) => [25 * i, v === null || m.rings[n][i] === null ? NaN : mix(v, m.rings[n][i], s)]).filter(q => q[0] <= 600 && q[1] === q[1]);
  }
}
const api = {Winds, polar, onMap, inside, drift, inflow};
if (typeof module !== "undefined") module.exports = api; else root.Vortex = api;
})(this);
