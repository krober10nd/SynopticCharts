"""Short reminders of the basics, one per diagnostic. Not a course."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Reminder:
    shows: str
    equation: str
    look_for: str
    careful: str


REMINDERS = {
    "surface": Reminder(
        "Sea-level pressure, 1000-500 mb thickness, and precipitation over the last few hours.",
        "Thickness = (Rd Tv / g) ln(1000/500), so 6 dam is about 3 °C in layer-mean virtual temperature",
        "Pressure lines crossing thickness lines mean warm or cold advection. The surface low "
        "lies near the warm side of the thickness gradient, and occludes as it moves into the "
        "cold air. The 540 line, in bold, is a rough rain-snow guide.",
        "The 540 line is a layer mean: it misses warm layers aloft and shallow cold air. "
        "Sea-level pressure is unreliable over high ground.",
    ),
    "vorticity_advection": Reminder(
        "Where the 500 mb flow carries in more cyclonic absolute vorticity.",
        "−V·∇(ζ + f)",
        "Positive values just downstream of a trough or shortwave. Ascent follows from "
        "advection that becomes more cyclonic with height, so one level is only a proxy.",
        "It often opposes temperature advection. Read the two together, or use Q-vectors.",
    ),
    "temperature_advection": Reminder(
        "Where the 850 mb wind brings in warmer or colder air.",
        "−V·∇T",
        "Wind blowing across packed isotherms. A local maximum of warm advection favors "
        "ascent; cold advection favors descent.",
        "It is not the local temperature change: ascent cools and latent heating warms. "
        "Uniform advection forces no vertical motion.",
    ),
    "q_vector": Reminder(
        "Where the balanced flow at 700 mb forces ascent or descent.",
        "−2∇·Q, with Q = −(R/p)(∂Vg/∂x·∇T, ∂Vg/∂y·∇T)",
        "Convergence of the arrows. Arrows pointing toward warm air mean the temperature "
        "gradient is tightening. The part across isotherms follows fronts; the part along "
        "them follows waves.",
        "It is forcing, not vertical velocity: the response also depends on static "
        "stability. It leaves out latent heating and friction, and needs smooth fields.",
    ),
    "frontogenesis": Reminder(
        "Where the 850 mb wind tightens the potential temperature gradient.",
        "d|∇θ|/dt = ½|∇θ|(E cos 2β − ∇·V)",
        "Long bands of positive values. Ascent is favored on the warm side, sloping "
        "toward the cold air with height.",
        "Horizontal terms only: tilting and uneven heating are left out. Magnitude "
        "depends strongly on grid spacing and smoothing.",
    ),
    "mixing": Reminder(
        "How strong a wind turbulence could carry down from above, as a range.",
        "Low: the layer where θv is within 0.5 K of the surface. High: up to where "
        "Ri = (g/θv₀)(θv − θv₀) z / |V|² passes 0.25. In cloud, the moist-adiabatic rise in θv is not counted",
        "A strong jet just above a shallow stable layer, where a little surface warming or a "
        "shower would bring it down. Cold water and snow cover work the other way.",
        "Potential, not a gust forecast. In three past New York windstorms, observed gusts stayed "
        "near the low estimate and never came close to the high one when the jet was 60 kt or more. "
        "Correcting the surface temperature did not improve the estimate.",
    ),
}
