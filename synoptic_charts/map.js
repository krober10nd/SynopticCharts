// Draws one map from gridded data, at any zoom. Nothing here knows about weather.
(function (root) {
"use strict";

const RAD = Math.PI / 180, GAP = -32768;

function unpack(field) {
  if (field.raw) return field;
  const text = atob(field.data), bytes = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
  field.raw = new Int16Array(bytes.buffer); field.data = null;
  return field;
}

// Lambert conformal conic, to 0..1 across and down the region's picture.
function lambert(p) {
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

class ChartMap {
  constructor(box, events) {
    this.box = box; this.events = events || {};
    this.canvas = document.createElement("canvas"); this.canvas.setAttribute("role", "img");
    box.prepend(this.canvas);
    this.fill = document.createElement("canvas");
    this.k = 1; this.x = 0.5; this.y = 0.5;  // zoom, and the center in 0..1
    this.lines = []; this.fine = null; this.cities = []; this.quick = false;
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
    this.table = null; this.draw();
  }

  // What to show: a panel from the server, one of its views, and the outlined example.
  show(data, view, outline) {
    if (this.data !== data) { this.data = data; Object.values(data.fields).forEach(unpack); }
    this.chosen = view; this.outline = outline || [];
    this.draw();
  }

  draw() { if (!this.waiting) this.waiting = requestAnimationFrame(() => { this.waiting = 0; this.paint(); }); }
  screen(lat, lon) { const [u, v] = this.view.forward(lat, lon); return this.place(u, v); }
  place(u, v) { return [((u - this.x) * this.k + 0.5) * this.width, ((v - this.y) * this.k + 0.5) * this.height]; }
  ground(px, py) { return this.view.inverse((px / this.width - 0.5) / this.k + this.x, (py / this.height - 0.5) / this.k + this.y); }
  get scale() { return this.view.kilometers / this.width / this.k; }  // km per pixel

  cell(lat, lon, g) { return [(lon - g.west) / g.step[1], (lat - g.south) / g.step[0]]; }
  sample(field, lat, lon) {
    const g = this.data.grid, [x, y] = this.cell(lat, lon, g), i = Math.floor(x), j = Math.floor(y), raw = field.raw;
    if (i < 0 || j < 0 || i >= g.columns - 1 || j >= g.rows - 1) return NaN;
    const p = j * g.columns + i, a = raw[p], b = raw[p + 1], c = raw[p + g.columns], d = raw[p + g.columns + 1], s = x - i, t = y - j;
    if (a === GAP || b === GAP || c === GAP || d === GAP) return NaN;
    return ((a * (1 - s) + b * s) * (1 - t) + (c * (1 - s) + d * s) * t) * field.scale + field.offset;
  }
  value(px, py) { return this.data ? this.sample(this.data.fields[this.data.views[this.chosen].field], ...this.ground(px, py)) : NaN; }

  // For every pixel, where it falls on the grid. Reused until the view changes.
  locate(w, h) {
    const g = this.data.grid, key = [w, h, this.k, this.x, this.y, g.west, g.south, g.columns, g.rows].join();
    if (this.table && this.table.key === key) return this.table;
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
    return this.table = {key, at, across, up};
  }

  paintFill() {
    const d = this.data, field = d.fields[d.views[this.chosen].field], raw = field.raw, n = d.grid.columns;
    const fine = this.quick ? 0.5 : Math.min(this.dense, 1.5);
    const w = Math.round(this.width * fine), h = Math.round(this.height * fine), {at, across, up} = this.locate(w, h);
    // Color for every possible stored number.
    if (!field.colors) {
      field.colors = new Uint32Array(65536);
      const rgb = d.colors.map(c => (255 << 24 | parseInt(c.slice(5, 7), 16) << 16 | parseInt(c.slice(3, 5), 16) << 8 | parseInt(c.slice(1, 3), 16)) >>> 0);
      let bin = 0;
      for (let v = 0; v < 65536; v++) {
        const real = (v - 32768) * field.scale + field.offset;
        while (bin < d.levels.length && real >= d.levels[bin]) bin++;
        field.colors[v] = rgb[bin];
      }
    }
    if (this.fill.width !== w || this.fill.height !== h) { this.fill.width = w; this.fill.height = h; }
    const pen = this.fill.getContext("2d"), image = pen.createImageData(w, h), out = new Uint32Array(image.data.buffer), colors = field.colors;
    for (let p = 0; p < out.length; p++) {
      const q = at[p];
      let color = 0xffd4d8d9;  // gray: no data
      if (q >= 0) {
        const a = raw[q], b = raw[q + 1], c = raw[q + n], e = raw[q + n + 1];
        if (a !== GAP && b !== GAP && c !== GAP && e !== GAP) {
          const s = across[p], low = a + (b - a) * s;
          color = colors[(low + (c + (e - c) * s - low) * up[p] + 32768.5) | 0];
        }
      }
      out[p] = color;
    }
    pen.putImageData(image, 0, 0);
  }

  // Contours in 0..1, kept with the data so that zooming only moves them.
  traced(line) {
    if (line.traced) return line.traced;
    const d = this.data, g = d.grid, f = d.fields[line.field];
    let low = Infinity, high = -Infinity;
    for (const v of f.raw) if (v !== GAP) { if (v < low) low = v; if (v > high) high = v; }
    const real = [], first = Math.ceil((low * f.scale + f.offset) / line.step), last = Math.floor((high * f.scale + f.offset) / line.step);
    for (let v = first; v <= last; v++) real.push(v * line.step);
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
    if (!this.data) { pen.fillStyle = "#e9e8e3"; pen.fillRect(0, 0, W, H); this.paintCoast(pen); if (this.events.moved) this.events.moved(); return; }
    this.paintFill();
    pen.imageSmoothingEnabled = true; pen.drawImage(this.fill, 0, 0, W, H);
    pen.lineJoin = "round"; pen.lineCap = "butt";
    this.paintCoast(pen);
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
    if (!this.quick) for (const [line, sets] of layers.slice().reverse()) for (const {value, lines} of sets) for (const l of lines) this.label(pen, l, String(value), line.color, taken);
    this.paintVectors(pen);
    if (this.outline.length) for (const [width, color, dash] of [[6, "#fff", []], [2.5, "#0b0b0b", [8, 4]]]) {
      pen.lineWidth = width; pen.strokeStyle = color; pen.setLineDash(dash); pen.beginPath();
      for (const l of this.outline) for (let i = 0; i < l.length; i += 2) { const [x, y] = this.screen(l[i + 1], l[i]); i ? pen.lineTo(x, y) : pen.moveTo(x, y); }
      pen.stroke();
    }
    pen.setLineDash([]);
    this.paintCities(pen, named);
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

  paintCoast(pen) {
    const detailed = this.fine && this.scale < 0.9;
    const wanted = detailed ? this.fine : this.lines;
    if (!this.paths || this.paths.from !== wanted) {
      this.paths = {from: wanted, all: wanted.map(l => {
        const out = new Float32Array(l.length - 1);
        for (let i = 1; i < l.length; i += 2) [out[i - 1], out[i]] = this.view.forward(l[i + 1], l[i]);
        return [l[0], out];
      })};
    }
    pen.strokeStyle = "rgba(82,81,78,.75)"; pen.setLineDash([]);
    for (const width of new Set(this.paths.all.map(l => l[0]))) {
      pen.lineWidth = width * 1.1; pen.beginPath();
      for (const [w, l] of this.paths.all) if (w === width) this.path(pen, l);
      pen.stroke();
    }
    if (!detailed && this.scale < 0.9 && this.events.detail) { const ask = this.events.detail; this.events.detail = null; ask(); }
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
    const d = this.data, longest = d.views[this.chosen].vectors;
    if (!longest) return;
    const gap = Math.max(26, this.width / 28), g = d.grid;
    pen.strokeStyle = pen.fillStyle = "rgba(11,11,11,.8)"; pen.lineWidth = 1.2;
    for (let y = gap / 2; y < this.height; y += gap) for (let x = gap / 2; x < this.width; x += gap) {
      const [lat, lon] = this.ground(x, y), e = this.sample(d.fields.east, lat, lon), n = this.sample(d.fields.north, lat, lon);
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
    if (!this.places) this.places = this.cities.map(([name, lat, lon, rank]) => ({name, rank, at: this.view.forward(lat, lon)})).sort((a, b) => a.rank - b.rank);
    const most = Math.max(0, Math.round(2.4 + 2.2 * Math.log2(2 / this.scale))), chosen = [];
    pen.font = "12px system-ui, sans-serif";
    for (const c of this.places) {
      if (c.rank > most) break;
      const [x, y] = this.place(...c.at), w = pen.measureText(c.name).width;
      if (x < 6 || y < 10 || x + w + 12 > this.width || y > this.height - 10) continue;
      const box = [x - 14, y - 18, x + w + 22, y + 18];
      if (chosen.some(({box: o}) => box[0] < o[2] && box[2] > o[0] && box[1] < o[3] && box[3] > o[1])) continue;
      if ((this.avoid || []).some(([lat, lon]) => { const [a, b] = this.screen(lat, lon); return a > box[0] && a < box[2] && b > box[1] && b < box[3]; })) continue;
      chosen.push({name: c.name, x, y, box});
    }
    return chosen;
  }

  paintCities(pen, named) {
    pen.font = "12px system-ui, sans-serif"; pen.textBaseline = "middle"; pen.textAlign = "left";
    for (const {name, x, y} of named) {
      pen.beginPath(); pen.arc(x, y, 2.5, 0, 7); pen.fillStyle = "#0b0b0b"; pen.fill(); pen.lineWidth = 1; pen.strokeStyle = "#fff"; pen.stroke();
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

const api = {ChartMap, contours, fit, lambert, unpack};
if (typeof module !== "undefined") module.exports = api; else root.Charts = api;
})(this);
