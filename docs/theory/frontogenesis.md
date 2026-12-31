<!-- Built by docs/make_theory.py from source/frontogenesis.md: change the text there. 5e9c431047dc0ab5 -->

# Frontogenesis at 850 mb

The map shows how fast the 850 mb wind is tightening (magenta) or weakening (gray) the horizontal gradient of potential temperature, following the air.

> **In one sentence:** converging and stretching flow packs the isentropes together, and the circulation that keeps the front in balance lifts air in a band along its warm side.

## What the chart is for

Broad forcing for ascent says that it will precipitate. Frontogenesis helps say *where the band will be*. Heavy, narrow bands of snow and rain, and the places where a front will sharpen or fall apart, are organized by it on scales of 50 to 200 km. The quasi-geostrophic maps smooth these away.

## Symbols

| Symbol | Meaning |
| --- | --- |
| *θ* | potential temperature |
| *F* | frontogenesis, *d*\|∇*θ*\|/*dt* following the horizontal wind |
| *D* | divergence, ∂*u*/∂*x* + ∂*v*/∂*y* |
| *E* | total deformation, always positive |
| *β* | angle between the isentropes and the axis of dilatation, the direction in which the flow stretches most (not the *β* of the planetary vorticity) |

## The derivation

Start from potential temperature along a parcel, *dθ*/*dt* = *θ̇*, where *θ̇* is heating. Take the gradient. As with Q-vectors, the derivative also acts on the wind:

![(d/dt)(∂θ/∂x) = −(∂u/∂x)(∂θ/∂x) − (∂v/∂x)(∂θ/∂y) − (∂ω/∂x)(∂θ/∂p) + (∂θ̇/∂x)  (1)](images/equations/frontogenesis-01.svg)

and likewise in *y*. For the magnitude, use

![(d|∇θ|/dt) = (1/(|∇θ|))((∂θ/∂x)(d/dt)(∂θ/∂x)+(∂θ/∂y)(d/dt)(∂θ/∂y))](images/equations/frontogenesis-02.svg)

The result has three physical parts:

![(d|∇θ|/dt) = F (horizontal wind) − (∂θ/∂p) n · ∇ω (tilting) + n · ∇θ̇ (uneven heating),  n = (∇θ/(|∇θ|))  (2)](images/equations/frontogenesis-03.svg)

**The map is *F*, the horizontal part**, first written by Petterssen (1936):

![F = −(1/(|∇θ|))((∂θ/∂x)²(∂u/∂x)+(∂θ/∂y)²(∂v/∂y)+(∂θ/∂x)(∂θ/∂y)((∂v/∂x)+(∂u/∂y)))  (3)](images/equations/frontogenesis-04.svg)

## The form to remember

Any horizontal flow is, locally, a sum of translation, rotation, divergence and stretching. Choose axes along and across the axis of dilatation. The velocity gradient becomes

![(∂u/∂x) = ((D+E)/2),  (∂v/∂y) = ((D−E)/2)](images/equations/frontogenesis-05.svg)

plus a rotation, which turns the isentropes without changing their spacing. If the isentropes lie at an angle *β* to that axis, then **n** = (−sin *β*, cos *β*). Put this into equation 3:

![F = −|∇θ|(((D+E)/2)sin²β+((D−E)/2)cos²β) = ½|∇θ|(E cos 2β−D)  (4)](images/equations/frontogenesis-06.svg)

This is the equation on the short card. It says:

- **Convergence** (*D* < 0) always tightens the gradient, whatever its direction.
- **Deformation** tightens it when the isentropes lie within **45°** of the axis of dilatation, and weakens it beyond. The flow stretches along that axis and squeezes across it.
- **Rotation** does nothing to the strength.
- **The existing gradient multiplies everything.** Without a gradient there is no frontogenesis. A stronger front sharpens faster.

The buttons *Deformation* and *Convergence* show the two terms of equation 4.

## Why fronts form quickly

Because *F* is proportional to |∇*θ*|, steady stretching along the isentropes makes the gradient grow exponentially:

![|∇θ| = |∇θ|₀ e^(Et/2),  doubling in (2 ln 2/E)](images/equations/frontogenesis-07.svg)

With *E* = 8 × 10⁻⁵ s⁻¹, a strong but ordinary value, that is 4.8 hours. As the front tightens, the ageostrophic circulation adds convergence at low levels, and the growth becomes faster than exponential, until mixing stops it. Real fronts reach their full strength in less than a day.

## A worked example

Take a gradient of 4 K per 100 km and *E* = 8 × 10⁻⁵ s⁻¹. By equation 4 with *β* = 0 and no divergence, *F* = ½ × 4 × 8 × 10⁻⁵ K per 100 km per second. Over three hours that is 1.73 K per 100 km. The app's own function on the sphere gives, in K per 100 km per 3 h:

| Angle β | Divergence | Frontogenesis |
| --- | --- | --- |
| 0° | 0 | 1.72 |
| 30° | 0 | 0.86 |
| 45° | 0 | 0.00 |
| 60° | 0 | −0.86 |
| 0° | −3 × 10⁻⁵ s⁻¹ | 2.37 |

![Left: a stretching flow squeezes a west-east front, with the largest frontogenesis along it. Right: frontogenesis falls from 1.7 at zero degrees to zero at 45 degrees and to minus 1.7 at 90 degrees](images/frontogenesis.svg)

*Left: flow that stretches west to east and squeezes north to south, with isentropes (dashed) and frontogenesis (shaded). Right: equation 4 as the front is turned.*

## Why it lifts air

Tightening the gradient breaks thermal wind balance: the temperature gradient grows, and the shear must follow. Take a straight front along *x*, with cold air to the north. The Q-vector equation of the pair in [Q-vectors](q_vector.md), leaving out *βy*, is

![σ(∂ω/∂y) − f₀²(∂v_a/∂p) = −2Q₂](images/equations/frontogenesis-08.svg)

Continuity in the plane across the front allows a streamfunction, with *v*<sub>a</sub> = −∂*ψ*/∂*p* and *ω* = ∂*ψ*/∂*y*, so that

![σ(∂²ψ/∂y²) + f₀²(∂²ψ/∂p²) = −2Q₂  (5)](images/equations/frontogenesis-09.svg)

Where the flow is frontogenetic, *Q*₂ points toward warm air, here *Q*₂ < 0. The solution is a single overturning cell centered on the front. **Warm air rises on the warm side, cold air sinks on the cold side**, with flow toward the cold air aloft and toward the warm air below. Such a circulation is thermally direct. It cools the warm side and warms the cold side, holding back the gradient, while the Coriolis force on its two branches builds the shear.

The Sawyer-Eliassen equation is the same statement with the front's own stability and rotation in place of *σ* and *f*₀². It explains what you see on real fronts:

- **The cell slopes** toward the cold air with height, along the front.
- **Where resistance is weak on the warm side**, as in nearly saturated air with little moist symmetric or upright stability, the same frontogenesis gives a narrower and much stronger updraft. That is when heavy bands form.

## What the app computes

- **Potential temperature** from the 850 mb temperature, and the model's full wind at that level, smoothed over about 50 km.
- **Equation 3**, with second-order differences on the sphere. The convergence term is −½|∇*θ*|*D*, and deformation is the rest.
- **Units:** K per 100 km per 3 h, which is K m⁻¹ s⁻¹ times 1.08 × 10⁹. The color scale ends at 3, and only peaks of 1 or more are outlined.
- **Gray** is where 850 mb is at or near the ground.

## Reading the map

1. **Look for length.** Bands several hundred kilometers long and steady over several hours matter. Spots are often convection or terrain in the model.
2. **Look on the warm side for the lift**, and expect it to shift toward the cold air with height. A snow band usually lies on the cold side of the 850 mb maximum, below frontogenesis at 700 mb.
3. **Compare *Deformation* with *Convergence*.** Deformation often leads early and over a deep layer. Strong convergence means that the ageostrophic circulation is already well developed.
4. **Compare with the forcing on [Rising and sinking](ascent.md).** A band inside broad green has moisture and lift around it. A band inside brown is often dry.

## Where it fails

- **Tilting is left out.** Near the ground vertical motion is small and that is harmless. Higher up it is not: the thermally direct cell cools the warm side by ascent and so weakens the gradient.
- **Uneven heating is left out.** Condensation on the warm side strengthens a front, and so do rain evaporating on the cold side and cloud shading it by day.
- **Resolution.** Halving the grid spacing at a sharp front can double the gradient and so the frontogenesis. Compare patterns between models, not peak values.
- **It is a rate, not a strength.** A strong, steady front can show little. A weak gradient in strong stretching can show much.
- **One level.** A front seen at 850 mb may be shallow. Bands respond to the layer from about 850 to 600 mb.

## Further reading

- Eliassen, A., 1962: On the vertical circulation in frontal zones. *Geofysiske Publikasjoner*, 24, 147-160.
- Keyser, D., M. J. Reeder, and R. J. Reed, 1988: A generalization of Petterssen's frontogenesis function and its relation to the forcing of vertical motion. *Monthly Weather Review*, 116, 762-780.
- Petterssen, S., 1936: Contribution to the theory of frontogenesis. *Geofysiske Publikasjoner*, 11, 1-27.
- Sawyer, J. S., 1956: The vertical circulation at meteorological fronts and its relation to frontogenesis. *Proceedings of the Royal Society of London A*, 234, 346-362.
