"""Short reminders of the basics, one per diagnostic. Not a course."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Reminder:
    shows: str
    equation: str
    look_for: str
    careful: str
    cue: str = ""  # one or two short sentences, always on screen


REMINDERS = {
    "surface": Reminder(
        "Sea-level pressure, 1000-500 mb thickness, and precipitation over the last few hours.",
        "Thickness = (Rd Tv / g) ln(1000/500), so 6 dam is about 3 °C in layer-mean virtual temperature",
        "Pressure lines crossing thickness lines mean warm or cold advection. The surface low "
        "lies near the warm side of the thickness gradient, and occludes as it moves into the "
        "cold air. The 540 line, in bold, is a rough rain-snow guide.",
        "The 540 line is a layer mean: it misses warm layers aloft and shallow cold air. "
        "Sea-level pressure is unreliable over high ground.",
        "Pressure lines crossing dashed thickness lines: there the wind brings in warmer or colder air.",
    ),
    "ascent": Reminder(
        "Where the large-scale flow makes air rise or sink to stay in balance (quasi-geostrophic "
        "forcing), between 850 and 500 mb.",
        "f₀ ∂/∂p[Vg·∇(ζg + f)] + (R/p)∇²(Vg·∇T) = −2∇·Q + f₀β ∂vg/∂p",
        "Rising: cyclonic vorticity advection that increases with height, or a local maximum of "
        "warm advection. Sinking: the reverse. The two often oppose each other, so go by the total "
        "and use the parts to see why.",
        "It is forcing, not vertical velocity. The same forcing lifts air more where stability is low, "
        "and much more in cloud. It leaves out latent heating, friction, terrain, and anything "
        "smaller than a few hundred km, such as snow bands and thunderstorms. Trust it less west of "
        "about 100°W: over the mountains it matched the GFS’s own vertical motion poorly.",
        "Green is air being made to rise, brown to sink: rising ahead of a trough, sinking behind it. "
        "Then switch the parts below the map to see whether vorticity and temperature advection agree.",
    ),
    "waves": Reminder(
        "Troughs and ridges at 500 mb, and how the geostrophic flow carries absolute vorticity through them.",
        "−Vg·∇(ζg + f)",
        "Heights fall, and the trough moves, toward cyclonic advection. The relative part carries short "
        "waves downstream; the planetary part pushes the other way and wins in very long waves, "
        "which can then stall.",
        "This is only a rough guide to rising air, which depends on how the advection changes with "
        "height and on temperature advection, so see Rising and sinking.",
        "Shortwaves: small centers of dashed vorticity lines. Purple on a trough’s downstream side moves it that way.",
    ),
    "temperature_advection": Reminder(
        "Where the 850 mb wind brings in warmer or colder air.",
        "−V·∇T",
        "Wind blowing across packed isotherms. A local maximum of warm advection favors "
        "ascent; cold advection favors descent.",
        "It is not the local temperature change: ascent cools and latent heating warms. "
        "Uniform advection forces no vertical motion.",
        "Red where the wind blows from warm to cold across packed isotherms, blue the reverse. Air is made "
        "to rise at a local maximum of warming, not where warming is even.",
    ),
    "q_vector": Reminder(
        "The same forcing for rising and sinking air, as one term instead of two that may cancel.",
        "−2∇·Q, with Q = −(R/p)(∂Vg/∂x·∇T, ∂Vg/∂y·∇T)",
        "Convergence of the arrows. Arrows pointing toward warm air mean the temperature "
        "gradient is tightening. The part across isotherms follows fronts; the part along "
        "them follows waves.",
        "It leaves out the planetary part, f₀β ∂vg/∂p, which is small in short waves but not in long "
        "ones; Rising and sinking includes it. It is forcing, not vertical velocity: the response also "
        "depends on static stability, latent heating and friction.",
        "Air rises where arrows come together (green) and sinks where they spread apart (brown).",
    ),
    "frontogenesis": Reminder(
        "Where the 850 mb wind tightens the potential temperature gradient.",
        "d|∇θ|/dt = ½|∇θ|(E cos 2β − ∇·V)",
        "Long bands of positive values. Ascent is favored on the warm side, sloping "
        "toward the cold air with height.",
        "Horizontal terms only: tilting and uneven heating are left out. Magnitude "
        "depends strongly on grid spacing and smoothing.",
        "Long, narrow bands. Air rises on their warm side, often in bands of heavier rain or snow.",
    ),
    "mixing": Reminder(
        "How strong a wind mixing could carry down from above.",
        "Strongest wind in the layer where θv is within 0.5 K of the surface. In cloud, the "
        "moist-adiabatic rise in θv is not counted",
        "A strong jet just above a shallow stable layer. That is where this differs most from the "
        "model’s own gust, and where it did better in past storms.",
        "In eight test storms its average error was 7.9 kt, against 9.2 kt for the GFS gust. Below "
        "50 kt aloft the GFS gust was better. Showers can bring down more. Correcting the surface "
        "temperature did not improve it, so treat the slider as a what-if, not a forecast.",
        "A strong jet just above a shallow stable layer, and places where most of it can mix down.",
    ),
    "severe": Reminder(
        "Where instability and wind shear overlap, the two things a long-lived severe thunderstorm needs besides lift.",
        "√(2 CAPE) × |V₆ₖₘ − V₁₀ₘ|, where CAPE = g ∫ (Tv,parcel − Tv)/Tv dz;  helicity = −∫ k·(V − C) × ∂V/∂z dz",
        "Overlap first, then lift: a front, a trough or its rising air crossing the overlap while inhibition is small. Deep shear of "
        "40 kt or more favors rotating storms, 25 to 40 kt clusters and lines. Strong turning in the lowest kilometer with little "
        "inhibition raises the tornado threat. Arrows that lie along a front favor lines, arrows across it separate storms.",
        "Ingredients are not storms: most places with both stay dry. The model's moisture near the ground decides the instability "
        "and is often wrong by enough to matter. Cool-season storms can be damaging with under 500 J/kg when shear is strong. "
        "The map has not been scored against storm reports yet, so it gives no chance.",
        "Where instability and shear overlap, and what lifts the air there. Strong inhibition can hold storms back all day.",
    ),
    "trend": Reminder(
        "How the forecast for one fixed time has changed from run to run.",
        "Steadiness = (newest − oldest) / Σ|change between runs|: ±1 is all one way, near 0 is back and forth",
        "Whether the change is timing, track or strength; whether both models moved the same "
        "way; and whether it was larger than the ensemble spread.",
        "A trend does not say where the truth lies: extending it made past forecasts worse. Large "
        "swings do hint at a larger error. The ensemble mean also sharpens as its spread "
        "falls, so its lows deepen and its winds rise even without a real trend.",
    ),
    "radar": Reminder(
        "The last hour of radar, then the same echoes carried ahead with a flow that changes on the way, and blended into "
        "the HRRR, NOAA's hourly 3 km model: half and half at 3 hours, the HRRR alone from 8.",
        "Echo motion = steering wind (850-300 mb mean) + propagation. The radar gives the sum and the model "
        "the first part; the propagation is then carried along with the echo",
        "Propagation toward the low-level inflow: new cells form there, so a system can turn or slow against the "
        "steering wind. The same direction as the steering means it runs ahead of the mean flow, as bowing lines do.",
        "Growth and decay are the main error, not motion. On past dates carried echoes beat the HRRR out to 3 hours and "
        "lost to it at 4; the blend beat both. Q-vector forcing and frontogenesis said little about which echoes would grow over "
        "3 hours; the last half hour's trend said most, then the model's own ascent. An echo aloft need not land: \"At the "
        "ground\" hatches what the air below probably evaporates. Evaporation also cools that air toward its wet bulb, so rain "
        "that begins at 36°F with a wet bulb of 30°F may not stay rain. Warm air drawn in at the surface can prevent it.",
    ),
    "intensity": Reminder(
        "How strong the storm would become along one track, by two equations: one for the wind and one for the moisture of its core.",
        "dV/dt = (Cd/2h)[αβVp²m³ − (1 − γm³)V²];  dm/dt = (Cd/2h)[(1 − m)V − 2.2 S m]",
        "Whether the storm is far below its potential intensity, and what keeps it there: shear with dry air (m well below 1), cold water "
        "stirred up under a slow storm (α well below 1), or land. A gap to the numerical models that comes from one of these can be tested with the sliders.",
        "Emanuel (2017). It sees no eyewall replacement, no trough beyond its shear, and dry air only through shear, with one constant for all "
        "storms. The ocean below the surface is the usual one for the month, not an analysis: warm and cold eddies are missed. The present moisture is inferred from the "
        "last 12 hours, so a wrong wind estimate then carries over. Its settings were fitted to storms of 2021 to 2023.",
    ),
    "vortex": Reminder(
        "The wind field of the storm from a few numbers, by three models, beside what the global models have.",
        "Holland: V² ∝ (Rm/r)^B exp(1 − (Rm/r)^B). Chavas, Lin and Emanuel, outside: dM/dr = (2Cd/w)(rV)²/(r0² − r²), with M = rV + ½fr²",
        "The outer wind. Holland's falls off too fast far from the center, which matters for surge and for when 34 kt arrives. A global model often has "
        "the outer wind about right and the core too weak and too wide: setting the vortex into it takes the better part of each.",
        "All are for open water: no slowing over land, no rainbands, and only the unevenness that comes from motion and from the reported radii. After "
        "transition to an extratropical storm none of them fits.",
    ),
}
