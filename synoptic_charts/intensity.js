// The intensity model of tropics/intensity.py, for the what-if sliders. The tests hold the two together.
(function (root) {
"use strict";
const DRAG = 1.2e-3, DEPTH = 1400, EFFICIENCY = 0.33, KAPPA = 0.1, BETA = 1 - EFFICIENCY - KAPPA, RATE = DRAG / (2 * DEPTH), STEP = 600, WEAKEST = 5, LAND_DRAG = 2, USUAL_DEFICIT = 0.6, MET = ["potential", "shear", "motion", "land", "layer", "cooling", "deficit"];
const between = (x, xs, ys) => {
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) if (x <= xs[i]) return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
  return ys[ys.length - 1];
};
const ocean = (wind, here, set) => 1 - 0.87 * Math.exp(-set.stirring * 0.01 * here.cooling ** -0.4 * here.layer * Math.max(here.motion, 0) * set.potential * here.potential / Math.max(wind, WEAKEST));

// path: {hours, potential, shear, motion, land, layer, cooling, deficit, settings}. Gives {hours, wind, moisture}, every 10 minutes.
function simulate(path, wind, moisture) {
  const start = path.hours[0], n = Math.round((path.hours[path.hours.length - 1] - start) * 3600 / STEP);
  let v = Math.max(wind, WEAKEST), m = Math.max(0, Math.min(1, moisture));
  const out = {hours: [start], wind: [v], moisture: [m]};
  const meet = k => { const h = start + k * STEP / 7200, at = name => between(h, path.hours, path[name]); return Object.fromEntries(MET.map(name => [name, at(name)])); }, set = path.settings;
  const slope = (v, m, here) => {
    v = Math.max(v, WEAKEST); m = Math.max(0, Math.min(1, m));
    const vp = set.potential * here.potential * (1 - here.land), a = ocean(v, here, set), cube = m ** 3, rate = RATE * set.pace;
    const dry = set.ventilation * here.shear * (Math.max(here.deficit, 0.05) / USUAL_DEFICIT) ** set.dryness;
    return [rate * (a * BETA * vp * vp * cube - (1 + (LAND_DRAG / set.pace - 1) * here.land) * (1 - (EFFICIENCY + a * KAPPA) * cube) * v * v), rate * ((1 - m) * v - dry * m)];
  };
  for (let k = 0, c = meet(0); k < n; k++) {
    const a = c, b = meet(2 * k + 1); c = meet(2 * k + 2);
    const k1 = slope(v, m, a), k2 = slope(v + STEP / 2 * k1[0], m + STEP / 2 * k1[1], b), k3 = slope(v + STEP / 2 * k2[0], m + STEP / 2 * k2[1], b), k4 = slope(v + STEP * k3[0], m + STEP * k3[1], c);
    v = Math.max(v + STEP / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), WEAKEST);
    m = Math.max(0, Math.min(1, m + STEP / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])));
    out.hours.push(start + (k + 1) * STEP / 3600); out.wind.push(v); out.moisture.push(m);
  }
  return out;
}
const api = {simulate, between};
if (typeof module !== "undefined") module.exports = api; else root.Intensity = api;
})(this);
