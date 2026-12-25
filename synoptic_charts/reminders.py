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
        "How strong a wind mixing could carry down from above.",
        "Strongest wind in the layer where θv is within 0.5 K of the surface. In cloud, the "
        "moist-adiabatic rise in θv is not counted",
        "A strong jet just above a shallow stable layer. That is where this differs most from the "
        "model’s own gust, and where it did better in past storms.",
        "In eight test storms its average error was 7.9 kt, against 9.2 kt for the GFS gust. Below "
        "50 kt aloft the GFS gust was better. Showers can bring down more. Correcting the surface "
        "temperature did not improve it, so treat the slider as a what-if, not a forecast.",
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
        "3 hours; the last half hour's trend said most, then the model's own ascent.",
    ),
}
