// Draws one map from gridded data, at any zoom. Nothing here knows about weather.
(function (root) {
"use strict";

const RAD = Math.PI / 180, GAP = -32768;

function unpack(field) {
  if (field.raw) return field;
  const text = atob(field.data), bytes = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
  // One byte a number for radar, two for everything else.
  field.raw = field.bytes === 1 ? Int16Array.from(new Int8Array(bytes.buffer), v => v === -128 ? GAP : v) : new Int16Array(bytes.buffer);
  field.data = null;
  return field;
}

// Mercator, for the tropics, where it is the natural choice. Longitudes may run past 180 degrees.
function mercator(p) {
  const up = lat => Math.log(Math.tan(Math.PI / 4 + lat * RAD / 2));
  return {
    aspect: p.width / p.height,
    forward: (lat, lon) => [(lon - p.lon0) * RAD / p.width + 0.5, 1 - (up(lat) - p.y0) / p.height],
    inverse: (x, y) => [2 * Math.atan(Math.exp((1 - y) * p.height + p.y0)) / RAD - 90, p.lon0 + (x - 0.5) * p.width / RAD],
    turn: () => 0,
    kilometers: p.width * 6371 * Math.cos(p.middle * RAD),  // in the middle of the map
  };
}

// Lambert conformal conic, to 0..1 across and down the region's picture.
function lambert(p) {
  if (p.kind === "mercator") return mercator(p);
  return {
    aspect: p.width / p.height,
    forward(lat, lon) {
      const r = p.f / Math.tan(Math.PI / 4 + lat * RAD / 2) ** p.n, a = p.n * (lon - p.lon0) * RAD;
      return [(r * Math.sin(a) - p.x0) / p.width, 1 - (-r * Math.cos(a) - p.y0) / p.height];
    },
    inverse(x, y) {
      const px = x * p.width + p.x0, py = (1 - y) * p.height + p.y0, r = Math.hypot(px, py);
      return [2 * Math.atan((p.f / r) ** (1 / p.n)) / RAD - 90, p.lon0 + Math.atan2(px, -py) / RAD / p.n];
    },
    turn: lon => p.n * (lon - p.lon0) * RAD,
    // The projection is in units of the Earth's radius.
    kilometers: p.width * 6371,
  };
}

// The projection that fits a region: {extent: [west, east, south, north], center, parallels}.
function fit({extent: [west, east, south, north], center, parallels}) {
  const tan = p => Math.tan(Math.PI / 4 + p / 2), [p1, p2] = parallels.map(p => p * RAD);
  const n = Math.log(Math.cos(p1) / Math.cos(p2)) / Math.log(tan(p2) / tan(p1)), f = Math.cos(p1) * tan(p1) ** n / n;
  let left = Infinity, right = -Infinity, bottom = Infinity, top = -Infinity;
  const reach = (lat, lon) => {
    const r = f / tan(lat * RAD) ** n, a = n * (lon - center) * RAD, x = r * Math.sin(a), y = -r * Math.cos(a);
    left = Math.min(left, x); right = Math.max(right, x); bottom = Math.min(bottom, y); top = Math.max(top, y);
  };
  for (let k = 0; k <= 200; k++) {
    const lon = west + (east - west) * k / 200, lat = south + (north - south) * k / 200;
    reach(south, lon); reach(north, lon); reach(lat, west); reach(lat, east);
  }
  return {n, f, lon0: center, x0: left, y0: bottom, width: right - left, height: top - bottom};
}

// The base map, bottom layer first: name, drawn below this many km per pixel, pale edge, width, color.
const ROAD = "#64508f";
const LAYERS = [
  ["counties", 1, 0, 0.7, "rgba(63,61,56,.5)"], ["rivers", 1, 0, 0.9, "#4a7fb0"], ["highways", 0.42, 0, 0.9, "rgba(100,80,143,.6)"],
  ["interstates", 1.1, 1.4, 1.2, ROAD], ["states", Infinity, 1.6, 1, "#5a574e"], ["nations", Infinity, 2, 1.7, "#3a3832"],
  ["lakes", Infinity, 1.8, 1.1, "#3a3832"], ["coast", Infinity, 2, 1.4, "#3a3832"],
];

// Contour lines on the grid, joined end to end: arrays of column, row, column, row...
function contours(raw, columns, rows, levels) {
  const links = levels.map(() => new Map());
  const join = (map, a, b) => { for (const [p, q] of [[a, b], [b, a]]) { const l = map.get(p); l ? l.push(q) : map.set(p, [q]); } };
  for (let j = 0; j < rows - 1; j++) for (let i = 0; i < columns - 1; i++) {
    const k = j * columns + i, a = raw[k], b = raw[k + 1], c = raw[k + columns + 1], d = raw[k + columns];
    if (a === GAP || b === GAP || c === GAP || d === GAP) continue;
    const low = Math.min(a, b, c, d), high = Math.max(a, b, c, d);
    if (low === high) continue;
    for (let n = 0; n < levels.length; n++) {
      const v = levels[n];
      if (v <= low || v > high) continue;
      // An edge is named by its first corner, doubled, plus one if it runs up a column.
      const hit = [];
      if (a >= v !== b >= v) hit.push(2 * k);
      if (b >= v !== c >= v) hit.push(2 * (k + 1) + 1);
      if (c >= v !== d >= v) hit.push(2 * (k + columns));
      if (d >= v !== a >= v) hit.push(2 * k + 1);
      if (hit.length === 2) join(links[n], hit[0], hit[1]);
      else if (hit.length === 4) {
        const same = (a + b + c + d) / 4 >= v === a >= v;
        join(links[n], hit[0], hit[same ? 1 : 3]); join(links[n], hit[2], hit[same ? 3 : 1]);
      }
    }
  }
  return links.map((map, n) => {
    const v = levels[n], lines = [], used = new Set();
    const point = edge => {
      const k = edge >> 1, up = edge & 1, a = raw[k], b = raw[k + (up ? columns : 1)], t = (v - a) / (b - a);
      return [k % columns + (up ? 0 : t), Math.floor(k / columns) + (up ? t : 0)];
    };
    const follow = start => {
      const line = [];
      let at = start;
      while (at !== undefined) {
        used.add(at); line.push(...point(at));
        const next = map.get(at).find(e => !used.has(e));
        if (next === undefined && line.length > 4 && map.get(at).includes(start) && map.get(start).length === 2) line.push(...point(start));
        at = next;
      }
      if (line.length > 2) lines.push(line);
    };
    for (const [edge, ends] of map) if (ends.length === 1 && !used.has(edge)) follow(edge);
    for (const edge of map.keys()) if (!used.has(edge)) follow(edge);
    return lines;
  });
}

// How much a color is washed out when it is this many percent sure. Even the least sure stays visible.
const veiled = sure => 0.8 * (1 - Math.max(0, Math.min(1, (sure - 5) / 80)));

class ChartMap {
  constructor(box, events) {
    this.box = box; this.events = events || {};
    this.canvas = document.createElement("canvas"); this.canvas.setAttribute("role", "img");
    box.prepend(this.canvas);
    this.fill = document.createElement("canvas");
    this.k = 1; this.x = 0.5; this.y = 0.5;  // zoom, and the center in 0..1
    this.base = null; this.cities = []; this.towns = []; this.named = null; this.quick = false;
    this.listen();
    new ResizeObserver(() => this.resize()).observe(box);
  }

  region(projection) {
    this.view = lambert(projection); this.k = 1; this.x = this.y = 0.5;
    this.box.style.aspectRatio = String(this.view.aspect);
    this.paths = null; this.places = null; this.data = null;
    this.resize();
  }

  resize() {
    if (!this.view) return;
    const width = this.box.clientWidth, height = Math.round(width / this.view.aspect);
    if (!width) return;
    this.width = width; this.height = height; this.dense = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(width * this.dense); this.canvas.height = Math.round(height * this.dense);
    this.table = this.second = null; this.draw();
  }

  // The base map, {coarse, fine}; either may come later.
  under(base) { this.base = {...this.base, ...base}; this.paths = null; this.draw(); }

  // What to show: a panel from the server, one of its views, and the outlined example. Null leaves the base map alone.
  show(data, view, outline) {
    if (this.data !== data) { this.data = data; if (data) Object.values(data.fields).forEach(unpack); if (data && data.arrows) { unpack(data.arrows.east); unpack(data.arrows.north); } }
    this.chosen = view; this.outline = outline || [];
    this.draw();
  }

  draw() { if (!this.waiting) this.waiting = requestAnimationFrame(() => { this.waiting = 0; this.paint(); }); }
  screen(lat, lon) { const [u, v] = this.view.forward(lat, lon); return this.place(u, v); }
  place(u, v) { return [((u - this.x) * this.k + 0.5) * this.width, ((v - this.y) * this.k + 0.5) * this.height]; }
  ground(px, py) { return this.view.inverse((px / this.width - 0.5) / this.k + this.x, (py / this.height - 0.5) / this.k + this.y); }
  get scale() { return this.view.kilometers / this.width / this.k; }  // km per pixel

  cell(lat, lon, g) { return [(lon - g.west) / g.step[1], (lat - g.south) / g.step[0]]; }
  sample(field, lat, lon, g = this.data.grid) {
    const [x, y] = this.cell(lat, lon, g), i = Math.floor(x), j = Math.floor(y), raw = field.raw;
    if (i < 0 || j < 0 || i >= g.columns - 1 || j >= g.rows - 1) return NaN;
    const p = j * g.columns + i, a = raw[p], b = raw[p + 1], c = raw[p + g.columns], d = raw[p + g.columns + 1], s = x - i, t = y - j;
    if (a === GAP || b === GAP || c === GAP || d === GAP) return NaN;
    return ((a * (1 - s) + b * s) * (1 - t) + (c * (1 - s) + d * s) * t) * field.scale + field.offset;
  }
  value(px, py) { return this.data ? this.sample(this.data.fields[this.data.views[this.chosen].field], ...this.ground(px, py)) : NaN; }

  // For every pixel, where it falls on the grid. Reused until the view changes.
  locate(w, h, g = this.data.grid, slot = "table") {
    const key = [w, h, this.k, this.x, this.y, g.west, g.south, g.columns, g.rows].join();
    if (this[slot] && this[slot].key === key) return this[slot];
    const at = new Int32Array(w * h), across = new Float32Array(w * h), up = new Float32Array(w * h), S = 8;
    const nx = Math.ceil(w / S) + 1, ny = Math.ceil(h / S) + 1, gx = new Float64Array(nx * ny), gy = new Float64Array(nx * ny);
    // Exact every 8 pixels, straight lines between.
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const [lat, lon] = this.ground((i * S + 0.5) * this.width / w, (j * S + 0.5) * this.height / h);
      [gx[j * nx + i], gy[j * nx + i]] = this.cell(lat, lon, g);
    }
    for (let y = 0; y < h; y++) {
      const j = Math.floor(y / S), t = y / S - j;
      for (let x = 0; x < w; x++) {
        const i = Math.floor(x / S), s = x / S - i, q = j * nx + i, p = y * w + x;
        const cx = (gx[q] * (1 - s) + gx[q + 1] * s) * (1 - t) + (gx[q + nx] * (1 - s) + gx[q + nx + 1] * s) * t;
        const cy = (gy[q] * (1 - s) + gy[q + 1] * s) * (1 - t) + (gy[q + nx] * (1 - s) + gy[q + nx + 1] * s) * t;
        const a = Math.floor(cx), b = Math.floor(cy);
        if (a < 0 || b < 0 || a >= g.columns - 1 || b >= g.rows - 1) at[p] = -1;
        else { at[p] = b * g.columns + a; across[p] = cx - a; up[p] = cy - b; }
      }
    }
    return this[slot] = {key, at, across, up};
  }

  paintFill() {
    const d = this.data, view = d.views[this.chosen], field = d.fields[view.field], raw = field.raw, n = d.grid.columns;
    // A view may be measured in units of its own, with its own colors.
    const steps = view.levels || d.levels;
    const fine = this.quick ? 0.5 : Math.min(this.dense, 1.5);
    const w = Math.round(this.width * fine), h = Math.round(this.height * fine), {at, across, up} = this.locate(w, h);
    // Color for every possible stored number.
    if (!field.colors) {
      field.colors = new Uint32Array(65536);
      const rgb = (view.colors || d.colors).map(c => (255 << 24 | parseInt(c.slice(5, 7), 16) << 16 | parseInt(c.slice(3, 5), 16) << 8 | parseInt(c.slice(1, 3), 16)) >>> 0);
      let bin = 0;
      for (let v = 0; v < 65536; v++) {
        const real = (v - 32768) * field.scale + field.offset;
        while (bin < steps.length && real >= steps[bin]) bin++;
        field.colors[v] = rgb[bin];
      }
    }
    if (this.fill.width !== w || this.fill.height !== h) { this.fill.width = w; this.fill.height = h; }
    const pen = this.fill.getContext("2d"), image = pen.createImageData(w, h), out = new Uint32Array(image.data.buffer), colors = field.colors;
    // Outside the grid: gray for no data, unless the first color is known to hold there.
    const beyond = d.calm ? colors[0] : 0xffd4d8d9;
    for (let p = 0; p < out.length; p++) {
      const q = at[p];
      let color = q < 0 ? beyond : 0xffd4d8d9;  // gray: no data
      if (q >= 0) {
        const a = raw[q], b = raw[q + 1], c = raw[q + n], e = raw[q + n + 1];
        if (a !== GAP && b !== GAP && c !== GAP && e !== GAP) {
          const s = across[p], low = a + (b - a) * s;
          color = colors[(low + (c + (e - c) * s - low) * up[p] + 32768.5) | 0];
        }
      }
      out[p] = color;
    }
    if (d.kinds) this.paintKinds(out, w, h);
    pen.putImageData(image, 0, 0);
  }

  // Colors again by kind, and hatches what is lost on the way: {kind, share, grid, palettes, lost}. The kind is a
  // whole number for each cell, so the nearest is taken; the share, in percent, is smooth.
  paintKinds(out, w, h) {
    const {kind, share, grid, palettes, lost} = this.data.kinds, d = this.data, field = d.fields[d.views[this.chosen].field];
    const number = c => (255 << 24 | parseInt(c.slice(5, 7), 16) << 16 | parseInt(c.slice(3, 5), 16) << 8 | parseInt(c.slice(1, 3), 16)) >>> 0;
    const {at, across, up} = this.locate(w, h), near = this.locate(w, h, grid, "second"), n = d.grid.columns, m = grid.columns;
    const kinds = unpack(kind).raw, shares = unpack(share).raw, raw = field.raw, colors = palettes.map(p => p.map(number)), empty = colors[0][0], stripe = number(lost);
    const wide = Math.max(4, Math.round(7 * w / this.width)), levels = d.levels.map(v => (v - field.offset) / field.scale);
    for (let y = 0, p = 0; y < h; y++) for (let x = 0; x < w; x++, p++) {
      const q = at[p], r = near.at[p];
      if (q < 0 || r < 0 || raw[q] === GAP || raw[q + 1] === GAP || raw[q + n] === GAP || raw[q + n + 1] === GAP) continue;
      const s = across[p], t = up[p], low = raw[q] + (raw[q + 1] - raw[q]) * s, value = low + (raw[q + n] + (raw[q + n + 1] - raw[q + n]) * s - low) * t;
      let bin = 0;
      while (bin < levels.length && value >= levels[bin]) bin++;
      if (!bin) continue;
      const i = near.across[p], j = near.up[p], what = kinds[r + (i >= 0.5 ? 1 : 0) + (j >= 0.5 ? m : 0)];
      const a = shares[r], b = shares[r + 1], c = shares[r + m], e = shares[r + m + 1];
      if (what === GAP || a === GAP || b === GAP || c === GAP || e === GAP) continue;  // the plain colors stay
      const first = a + (b - a) * i, lands = first + (c + (e - c) * i - first) * j;
      out[p] = lands >= 50 ? colors[what][bin] : (x + y) % wide < wide / 2 ? stripe : empty;
    }
  }

  // Washes the colors toward the color of nothing where they are doubtful: {data, grid}, percent sure.
  // Empty areas already have that color, so only what is drawn there grows pale.
  paintVeil(pen) {
    const {data, grid} = this.data.veil, w = Math.max(2, Math.round(this.width / 4)), h = Math.max(2, Math.round(this.height / 4));
    unpack(data);
    this.veil = this.veil || document.createElement("canvas");
    this.veil.width = w; this.veil.height = h;
    const c = this.data.colors[0], brush = this.veil.getContext("2d"), image = brush.createImageData(w, h), out = image.data;
    const rgb = [1, 3, 5].map(k => parseInt(c.slice(k, k + 2), 16));
    for (let y = 0, p = 0; y < h; y++) for (let x = 0; x < w; x++, p += 4) {
      const [lat, lon] = this.ground((x + 0.5) * this.width / w, (y + 0.5) * this.height / h), sure = this.sample(data, lat, lon, grid);
      out[p] = rgb[0]; out[p + 1] = rgb[1]; out[p + 2] = rgb[2];
      out[p + 3] = Number.isFinite(sure) ? 255 * veiled(sure) : 0;
    }
    brush.putImageData(image, 0, 0);
    pen.drawImage(this.veil, 0, 0, this.width, this.height);
  }

  // Contours in 0..1, kept with the data so that zooming only moves them.
  traced(line) {
    if (line.traced) return line.traced;
    // A line may bring its own numbers and grid, and the values to draw.
    const d = this.data, g = line.grid || d.grid, f = line.data ? unpack(line.data) : d.fields[line.field];
    let low = Infinity, high = -Infinity;
    for (const v of f.raw) if (v !== GAP) { if (v < low) low = v; if (v > high) high = v; }
    const real = [], first = Math.ceil((low * f.scale + f.offset) / line.step), last = Math.floor((high * f.scale + f.offset) / line.step);
    if (line.values) real.push(...line.values); else for (let v = first; v <= last; v++) real.push(v * line.step);
    // A hair off whole numbers, so that no grid point sits exactly on a line.
    const found = contours(f.raw, g.columns, g.rows, real.map(v => (v - f.offset) / f.scale + 1e-3));
    return line.traced = real.map((value, n) => ({value, lines: found[n].map(l => {
      const out = new Float32Array(l.length);
      for (let i = 0; i < l.length; i += 2) { const [u, v] = this.view.forward(g.south + l[i + 1] * g.step[0], g.west + l[i] * g.step[1]); out[i] = u; out[i + 1] = v; }
      return out;
    })}));
  }

  paint() {
    if (!this.view || !this.width) return;
    const pen = this.canvas.getContext("2d"), W = this.width, H = this.height;
    pen.setTransform(this.dense, 0, 0, this.dense, 0, 0);
    if (!this.data) {
      pen.fillStyle = "#eceae4"; pen.fillRect(0, 0, W, H);
      this.paintGrid(pen); this.paintBase(pen);
      const named = this.chooseCities(pen);
      this.roadNumbers(pen, named.map(c => c.box)); this.paintCities(pen, named); this.paintScale(pen);
      if (this.events.moved) this.events.moved();
      return;
    }
    this.paintFill();
    pen.imageSmoothingEnabled = true; pen.drawImage(this.fill, 0, 0, W, H);
    if (this.data.veil) this.paintVeil(pen);
    pen.lineJoin = "round"; pen.lineCap = "butt";
    this.paintGrid(pen); this.paintBase(pen);
    const taken = [];
    // Most important lines last, on top, but first to choose their labels.
    const layers = this.data.lines.map(line => [line, this.traced(line)]);
    for (const [line, sets] of layers) for (const {value, lines} of sets) {
      pen.strokeStyle = line.color; pen.lineWidth = line.width * (value === line.bold ? 2.2 : 1) * 1.1; pen.setLineDash(line.dashed ? [5, 3] : []);
      pen.beginPath(); for (const l of lines) this.path(pen, l); pen.stroke();
    }
    pen.setLineDash([]);
    const named = this.chooseCities(pen);
    for (const c of named) taken.push(c.box);
    if (!this.quick) for (const [line, sets] of layers.slice().reverse()) for (const {value, lines} of sets) {
      // A line with a name says it only on its two longest parts.
      const named = line.name ? lines.slice().sort((a, b) => b.length - a.length).slice(0, 2) : lines;
      for (const l of named) this.label(pen, l, line.name || String(value), line.color, taken);
    }
    if (!this.quick) this.roadNumbers(pen, taken);
    this.paintVectors(pen);
    if (this.outline.length) for (const [width, color, dash] of [[6, "#fff", []], [2.5, "#0b0b0b", [8, 4]]]) {
      pen.lineWidth = width; pen.strokeStyle = color; pen.setLineDash(dash); pen.beginPath();
      for (const l of this.outline) for (let i = 0; i < l.length; i += 2) { const [x, y] = this.screen(l[i + 1], l[i]); i ? pen.lineTo(x, y) : pen.moveTo(x, y); }
      pen.stroke();
    }
    pen.setLineDash([]);
    this.paintCities(pen, named); this.paintScale(pen);
    if (this.events.moved) this.events.moved();
  }

  path(pen, l) {
    // Skip lines wholly outside the picture.
    let left = 1, right = 1, top = 1, bottom = 1;
    const W = this.width, H = this.height, a = this.k * W, b = (0.5 - this.x * this.k) * W, c = this.k * H, d = (0.5 - this.y * this.k) * H;
    for (let i = 0; i < l.length; i += 2) { const x = l[i] * a + b, y = l[i + 1] * c + d; left &= x < 0; right &= x > W; top &= y < 0; bottom &= y > H; }
    if (left || right || top || bottom) return;
    pen.moveTo(l[0] * a + b, l[1] * c + d);
    for (let i = 2; i < l.length; i += 2) pen.lineTo(l[i] * a + b, l[i + 1] * c + d);
  }

  // Lines of the base map that matter at this scale, in 0..1 with the box around each.
  layer(set, name) {
    const from = this.base && this.base[set] && this.base[set][name];
    if (!from) return [];
    this.paths = this.paths || {};
    const key = set + name;
    return this.paths[key] || (this.paths[key] = from.map(item => {
      const number = typeof item[0] === "string" ? item[0] : "", l = number || item.length === 2 && Array.isArray(item[1]) ? item[1] : item;
      const path = new Float32Array(l.length);
      let lon = 0, lat = 0, left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
      for (let i = 0; i < l.length; i += 2) {
        lon += l[i]; lat += l[i + 1];
        const [u, v] = this.view.forward(lat / 1000, lon / 1000);
        path[i] = u; path[i + 1] = v;
        left = Math.min(left, u); right = Math.max(right, u); top = Math.min(top, v); bottom = Math.max(bottom, v);
      }
      return {path, number, box: [left, top, right, bottom]};
    }));
  }

  paintBase(pen) {
    if (!this.base) return;
    const room = 0.5 / this.k, seen = b => b[2] > this.x - room && b[0] < this.x + room && b[3] > this.y - room && b[1] < this.y + room;
    const s = this.scale, near = Math.max(0, Math.min(1, (2.5 - s) / 2));
    pen.setLineDash([]);
    for (const [name, below, casing, width, color] of LAYERS) {
      if (s > below) continue;
      const set = s < 1.6 && this.base.fine ? "fine" : "coarse", lines = this.layer(set, name).filter(l => seen(l.box));
      if (!lines.length) continue;
      pen.beginPath();
      for (const l of lines) this.path(pen, l.path);
      // A pale edge keeps the line readable on any color.
      if (casing) { pen.lineWidth = width + casing + near; pen.strokeStyle = "rgba(255,255,255,.6)"; pen.stroke(); }
      pen.lineWidth = width * (1 + 0.35 * near); pen.strokeStyle = color; pen.stroke();
    }
  }

  // Latitude and longitude, so that there is something to go by over open water too.
  paintGrid(pen) {
    const wide = this.width * this.scale / 111, step = [20, 10, 5, 2, 1, 0.5, 0.2, 0.1].find(v => wide / v >= 3) || 0.1, W = this.width, H = this.height;
    const corners = [];
    for (let i = 0; i <= 8; i++) for (const [x, y] of [[W * i / 8, 0], [W * i / 8, H], [0, H * i / 8], [W, H * i / 8]]) corners.push(this.ground(x, y));
    const span = k => { const v = corners.map(c => c[k]); return [Math.floor(Math.min(...v) / step), Math.ceil(Math.max(...v) / step)]; };
    const [south, north] = span(0), [west, east] = span(1), name = (v, a, b) => { v = (v + 540) % 360 - 180; return Math.abs(v).toFixed(step < 1 ? 1 : 0) + "°" + (v < 0 ? b : a); }, marks = [];
    pen.strokeStyle = "rgba(40,40,40,.22)"; pen.lineWidth = 0.8; pen.setLineDash([]); pen.beginPath();
    for (const [first, last, from, to, meridian] of [[west, east, south, north, true], [south, north, west, east, false]]) for (let n = first; n <= last; n++) {
      let was = null, marked = false;
      for (let i = 0; i <= 24; i++) {
        const along = (from + (to - from) * i / 24) * step, now = meridian ? this.screen(along, n * step) : this.screen(n * step, along);
        if (was) {
          pen.moveTo(...was); pen.lineTo(...now);
          // Where it crosses the bottom edge, or the left one.
          const a = meridian ? H - was[1] : -was[0], b = meridian ? H - now[1] : -now[0];
          if (!marked && a !== b && a <= 0 !== b <= 0) {
            const t = a / (a - b), at = meridian ? was[0] + t * (now[0] - was[0]) : was[1] + t * (now[1] - was[1]);
            if (meridian ? at > 150 && at < W - 24 : at > 14 && at < H - 40) marks.push([meridian ? at : 4, meridian ? H - 9 : at, meridian ? name(n * step, "E", "W") : name(n * step, "N", "S"), meridian]);
            marked = true;
          }
        }
        was = now;
      }
    }
    pen.stroke();
    this.marks = marks;
  }

  // Names along the edges, and how far a distance on the ground is.
  paintScale(pen) {
    pen.font = "11px system-ui, sans-serif"; pen.textBaseline = "middle"; pen.lineJoin = "round";
    const write = (text, x, y, align) => { pen.textAlign = align; pen.lineWidth = 3; pen.strokeStyle = "rgba(255,255,255,.85)"; pen.strokeText(text, x, y); pen.fillStyle = "#3f3d38"; pen.fillText(text, x, y); };
    for (const [x, y, text, middle] of this.marks || []) write(text, x, y, middle ? "center" : "left");
    const km = [1000, 500, 200, 100, 50, 20, 10, 5].find(v => v / this.scale <= 110) || 2, long = km / this.scale, y = this.height - 10;
    for (const [width, color] of [[5, "rgba(255,255,255,.85)"], [2, "#0b0b0b"]]) { pen.lineWidth = width; pen.strokeStyle = color; pen.beginPath(); pen.moveTo(8, y - 5); pen.lineTo(8, y); pen.lineTo(8 + long, y); pen.lineTo(8 + long, y - 5); pen.stroke(); }
    write(km + " km (" + (km / 1.609 < 50 ? Math.round(km / 1.609) : Math.round(km / 1.609 / 5) * 5) + " mi)", 10, y - 13, "left");
  }

  // Route numbers, once each where there is room.
  roadNumbers(pen, taken) {
    if (this.scale > 0.9 || !this.base || !this.base.fine) return;
    pen.font = "bold 10px system-ui, sans-serif"; pen.textAlign = "center"; pen.textBaseline = "middle";
    const shown = {};
    for (const {path, number} of this.layer("fine", "interstates").slice().sort((a, b) => b.path.length - a.path.length)) {
      if (!number || (shown[number] || 0) >= 2) continue;
      const inside = [];
      for (let i = 0; i < path.length; i += 2) { const [x, y] = this.place(path[i], path[i + 1]); if (x > 30 && y > 20 && x < this.width - 60 && y < this.height - 30) inside.push([x, y]); }
      if (inside.length < 2) continue;
      const long = inside.reduce((sum, p, i) => i ? sum + Math.hypot(p[0] - inside[i - 1][0], p[1] - inside[i - 1][1]) : 0, 0);
      if (long < 50) continue;
      for (const part of [0.5, 0.25, 0.75]) {
        const [x, y] = inside[Math.floor((inside.length - 1) * part)], half = pen.measureText(number).width / 2 + 4;
        if (taken.some(t => t.length === 4 ? x + half > t[0] && x - half < t[2] && y + 8 > t[1] && y - 8 < t[3] : Math.hypot(t[0] - x, t[1] - y) < 34)) continue;
        pen.fillStyle = "rgba(255,255,255,.92)"; pen.strokeStyle = ROAD; pen.lineWidth = 1.2;
        pen.beginPath(); pen.roundRect(x - half, y - 7, 2 * half, 14, 4); pen.fill(); pen.stroke();
        pen.fillStyle = ROAD; pen.fillText(number, x, y + 0.5);
        taken.push([x, y]); shown[number] = (shown[number] || 0) + 1;
        break;
      }
    }
  }

  label(pen, l, text, color, taken) {
    const W = this.width, H = this.height, points = [];
    let length = 0;
    for (let i = 0; i < l.length; i += 2) {
      const [x, y] = this.place(l[i], l[i + 1]);
      if (x < 24 || y < 14 || x > W - 24 || y > H - 14) continue;
      if (points.length) length += Math.hypot(x - points[points.length - 1][0], y - points[points.length - 1][1]);
      points.push([x, y]);
    }
    if (length < 110 || points.length < 5) return;
    for (const share of length > 700 ? [0.25, 0.75] : [0.5, 0.35, 0.65]) {
      const m = Math.min(points.length - 3, Math.max(2, Math.round(points.length * share))), [x, y] = points[m];
      // Taken: a rectangle around a city's name, or the middle of another label.
      if (taken.some(t => t.length === 4 ? x > t[0] && x < t[2] && y > t[1] && y < t[3] : Math.hypot(t[0] - x, t[1] - y) < 46)) continue;
      const [a, b] = [points[m - 2], points[m + 2]];
      if (Math.hypot(b[0] - a[0], b[1] - a[1]) > 160) continue;  // left the picture in between
      let turn = Math.atan2(b[1] - a[1], b[0] - a[0]);
      if (turn > Math.PI / 2) turn -= Math.PI; else if (turn < -Math.PI / 2) turn += Math.PI;
      pen.save(); pen.translate(x, y); pen.rotate(turn);
      pen.font = "11px system-ui, sans-serif"; pen.textAlign = "center"; pen.textBaseline = "middle";
      pen.lineWidth = 4; pen.strokeStyle = "rgba(255,255,255,.85)"; pen.strokeText(text, 0, 0); pen.fillStyle = color; pen.fillText(text, 0, 0);
      pen.restore(); taken.push([x, y]);
      if (length <= 700) return;
    }
  }

  paintVectors(pen) {
    const d = this.data, longest = d.views[this.chosen].vectors, {east, north, grid} = d.arrows || {...d.fields, grid: d.grid};
    if (!longest) return;
    const gap = Math.max(26, this.width / 28);
    pen.strokeStyle = pen.fillStyle = "rgba(11,11,11,.8)"; pen.lineWidth = 1.2;
    for (let y = gap / 2; y < this.height; y += gap) for (let x = gap / 2; x < this.width; x += gap) {
      const [lat, lon] = this.ground(x, y), e = this.sample(east, lat, lon, grid), n = this.sample(north, lat, lon, grid);
      if (!(Number.isFinite(e) && Number.isFinite(n))) continue;
      const t = this.view.turn(lon), s = gap * 1.15 / longest, dx = (e * Math.cos(t) - n * Math.sin(t)) * s, dy = -(e * Math.sin(t) + n * Math.cos(t)) * s, size = Math.hypot(dx, dy);
      if (size < 2) continue;
      const head = Math.min(5, size * 0.5), a = Math.atan2(dy, dx), X = x + dx, Y = y + dy;
      pen.beginPath(); pen.moveTo(x, y); pen.lineTo(X, Y); pen.stroke();
      pen.beginPath(); pen.moveTo(X, Y); pen.lineTo(X - head * Math.cos(a - 0.45), Y - head * Math.sin(a - 0.45)); pen.lineTo(X - head * Math.cos(a + 0.45), Y - head * Math.sin(a + 0.45)); pen.fill();
    }
  }

  // The most prominent cities that fit; zooming in lets smaller ones through.
  chooseCities(pen) {
    if (!this.cities.length) return [];
    if (!this.places) {
      this.places = this.cities.map(([name, lat, lon, rank]) => ({name, rank, at: this.view.forward(lat, lon)})).sort((a, b) => a.rank - b.rank);
      const known = new Set(this.cities.map(c => c[0] + Math.round(c[1] * 5)));
      this.places.push(...this.towns.filter(t => !known.has(t[0] + Math.round(t[1] * 5))).map(([name, lat, lon]) => ({name, rank: 99, at: this.view.forward(lat, lon)})));
    }
    const most = this.scale < 0.45 ? 99 : Math.max(1, Math.round(3.6 + 2 * Math.log2(2 / this.scale))), chosen = [];
    if (this.named) {  // the place that was asked for is always named
      const [x, y] = this.screen(this.named.lat, this.named.lon), w = pen.measureText(this.named.name).width * 1.1;
      if (x > 0 && y > 0 && x < this.width && y < this.height) chosen.push({name: this.named.name, x: x + 6, y, box: [x - 14, y - 12, x + w + 24, y + 12], main: true});
    }
    pen.font = "12px system-ui, sans-serif";
    // Clear of the scale, and of the names of latitudes and longitudes.
    const kept = [[0, this.height - 38, 130, this.height], ...(this.marks || []).map(([x, y, , middle]) => middle ? [x - 22, y - 8, x + 22, y + 8] : [0, y - 8, 46, y + 8])];
    for (const c of this.places) {
      if (c.rank > most) break;
      const [x, y] = this.place(...c.at);
      if (x < 6 || y < 10 || x > this.width || y > this.height - 10) continue;
      const w = pen.measureText(c.name).width;
      if (x + w + 12 > this.width || kept.some(o => x - 4 < o[2] && x + w + 8 > o[0] && y - 8 < o[3] && y + 8 > o[1])) continue;
      const box = [x - 14, y - 18, x + w + 22, y + 18];
      if (chosen.some(({box: o}) => box[0] < o[2] && box[2] > o[0] && box[1] < o[3] && box[3] > o[1])) continue;
      if ((this.avoid || []).some(([lat, lon]) => { const [a, b] = this.screen(lat, lon); return a > box[0] && a < box[2] && b > box[1] && b < box[3]; })) continue;
      chosen.push({name: c.name, x, y, box, small: c.rank > 90});
    }
    return chosen;
  }

  paintCities(pen, named) {
    pen.textBaseline = "middle"; pen.textAlign = "left";
    for (const {name, x, y, main, small} of named) {
      pen.font = (main ? "bold 13px" : small ? "11px" : "12px") + " system-ui, sans-serif";
      if (!main) { pen.beginPath(); pen.arc(x, y, 2.5, 0, 7); pen.fillStyle = "#0b0b0b"; pen.fill(); pen.lineWidth = 1; pen.strokeStyle = "#fff"; pen.stroke(); }
      pen.lineWidth = 3; pen.strokeStyle = "rgba(255,255,255,.85)"; pen.strokeText(name, x + 6, y); pen.fillStyle = "#0b0b0b"; pen.fillText(name, x + 6, y);
    }
  }

  zoom(factor, px, py) {
    if (!this.view) return;
    if (px === undefined) { px = this.width / 2; py = this.height / 2; }
    const u = (px / this.width - 0.5) / this.k + this.x, v = (py / this.height - 0.5) / this.k + this.y;
    // Closer than about 0.2 km per pixel there is nothing more to see.
    this.k = Math.max(1, Math.min(this.k * factor, Math.max(1, this.view.kilometers / this.width / 0.2)));
    this.x = u - (px / this.width - 0.5) / this.k; this.y = v - (py / this.height - 0.5) / this.k;
    this.moving();
  }
  pan(dx, dy) { this.x -= dx / this.width / this.k; this.y -= dy / this.height / this.k; this.moving(); }
  fit() { this.k = 1; this.moving(); }
  moving() {
    const room = 0.5 / this.k;
    this.x = Math.min(1 - room, Math.max(room, this.x)); this.y = Math.min(1 - room, Math.max(room, this.y));
    this.canvas.style.touchAction = this.k > 1 ? "none" : "pan-y";
    this.quick = true; this.draw();
    clearTimeout(this.rest); this.rest = setTimeout(() => { this.quick = false; this.draw(); }, 140);
  }

  listen() {
    const c = this.canvas, down = new Map();
    let moved = 0, spread = 0;
    const at = e => { const b = c.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
    c.style.touchAction = "pan-y";
    c.addEventListener("wheel", e => { e.preventDefault(); this.zoom(Math.exp(-Math.max(-60, Math.min(60, e.deltaY)) * 0.004), ...at(e)); }, {passive: false});
    c.addEventListener("pointerdown", e => { down.set(e.pointerId, at(e)); if (down.size === 1) moved = 0; spread = 0; c.setPointerCapture(e.pointerId); });
    c.addEventListener("pointermove", e => {
      const now = at(e);
      if (!down.has(e.pointerId)) { if (this.events.hover) this.events.hover(...now); return; }
      const before = down.get(e.pointerId); down.set(e.pointerId, now);
      if (down.size === 2) {
        const [a, b] = [...down.values()], wide = Math.hypot(a[0] - b[0], a[1] - b[1]);
        if (spread) this.zoom(wide / spread, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2);
        spread = wide; moved = 99; return;
      }
      moved += Math.hypot(now[0] - before[0], now[1] - before[1]);
      if (moved > 5 && this.k > 1) this.pan(now[0] - before[0], now[1] - before[1]);
    });
    const up = e => { const was = down.has(e.pointerId); down.delete(e.pointerId); spread = 0; if (was && e.type === "pointerup" && !down.size && moved <= 5 && this.view && this.events.pick) this.events.pick(...this.ground(...at(e))); };
    c.addEventListener("pointerup", up); c.addEventListener("pointercancel", up);
    c.addEventListener("pointerleave", () => { if (this.events.hover) this.events.hover(null); });
  }
}

const api = {ChartMap, contours, fit, lambert, unpack, veiled};
if (typeof module !== "undefined") module.exports = api; else root.Charts = api;
})(this);
