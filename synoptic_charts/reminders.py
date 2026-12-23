"""Short reminders of the basics, one per diagnostic. Not a course."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Reminder:
    shows: str
    equation: str
    look_for: str
    careful: str


REMINDERS = {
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
}
