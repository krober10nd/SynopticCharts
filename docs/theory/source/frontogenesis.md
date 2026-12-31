# Frontogenesis at 850 mb

The map shows how fast the 850 mb wind is tightening (magenta) or weakening (gray) the horizontal gradient of potential temperature, following the air.

> **In one sentence:** converging and stretching flow packs the isentropes together, and the circulation that keeps the front in balance lifts air in a band along its warm side.

## What the chart is for

Broad forcing for ascent says that it will precipitate. Frontogenesis helps say *where the band will be*. Heavy, narrow bands of snow and rain, and the places where a front will sharpen or fall apart, are organized by it on scales of 50 to 200 km. The quasi-geostrophic maps smooth these away.

## Symbols

| Symbol | Meaning |
| --- | --- |
| $\theta$ | potential temperature |
| $F$ | frontogenesis, $d\lvert\nabla\theta\rvert/dt$ following the horizontal wind |
| $D$ | divergence, $\partial u/\partial x+\partial v/\partial y$ |
| $E$ | total deformation, always positive |
| $\beta$ | angle between the isentropes and the axis of dilatation, the direction in which the flow stretches most (not the $\beta$ of the planetary vorticity) |

## The derivation

Start from potential temperature along a parcel, $d\theta/dt = \dot\theta$, where $\dot\theta$ is heating. Take the gradient. As with Q-vectors, the derivative also acts on the wind:

```math
\frac{d}{dt}\left(\frac{\partial\theta}{\partial x}\right) = -\frac{\partial u}{\partial x}\frac{\partial\theta}{\partial x} - \frac{\partial v}{\partial x}\frac{\partial\theta}{\partial y} - \frac{\partial\omega}{\partial x}\frac{\partial\theta}{\partial p} + \frac{\partial\dot\theta}{\partial x} \qquad (1)
```

and likewise in $y$. For the magnitude, use

```math
\frac{d\left|\nabla\theta\right|}{dt} = \frac{1}{\left|\nabla\theta\right|}\left(\frac{\partial\theta}{\partial x}\frac{d}{dt}\frac{\partial\theta}{\partial x} + \frac{\partial\theta}{\partial y}\frac{d}{dt}\frac{\partial\theta}{\partial y}\right)
```

The result has three physical parts:

```math
\frac{d\left|\nabla\theta\right|}{dt} = \underbrace{F}_{\text{horizontal wind}}\;\underbrace{-\,\frac{\partial\theta}{\partial p}\,\mathbf{n}\cdot\nabla\omega}_{\text{tilting}} + \underbrace{\mathbf{n}\cdot\nabla\dot\theta}_{\text{uneven heating}}, \qquad \allowbreak \mathbf{n} = \frac{\nabla\theta}{\left|\nabla\theta\right|} \qquad (2)
```

**The map is $F$, the horizontal part**, first written by Petterssen (1936):

```math
F = -\frac{1}{\left|\nabla\theta\right|}\biggl[\left(\frac{\partial\theta}{\partial x}\right)^2\frac{\partial u}{\partial x} + \left(\frac{\partial\theta}{\partial y}\right)^2\frac{\partial v}{\partial y} \allowbreak + \frac{\partial\theta}{\partial x}\frac{\partial\theta}{\partial y}\left(\frac{\partial v}{\partial x}+\frac{\partial u}{\partial y}\right)\biggr] \qquad (3)
```

## The form to remember

Any horizontal flow is, locally, a sum of translation, rotation, divergence and stretching. Choose axes along and across the axis of dilatation. The velocity gradient becomes

```math
\frac{\partial u}{\partial x} = \frac{D+E}{2}, \qquad \frac{\partial v}{\partial y} = \frac{D-E}{2}
```

plus a rotation, which turns the isentropes without changing their spacing. If the isentropes lie at an angle $\beta$ to that axis, then $\mathbf{n} = (-\sin\beta,\,\cos\beta)$. Put this into equation 3:

```math
F = -\left|\nabla\theta\right|\left(\frac{D+E}{2}\sin^2\beta + \frac{D-E}{2}\cos^2\beta\right) \allowbreak = \tfrac{1}{2}\left|\nabla\theta\right|\left(E\cos2\beta - D\right) \qquad (4)
```

This is the equation on the short card. It says:

- **Convergence** ($D<0$) always tightens the gradient, whatever its direction.
- **Deformation** tightens it when the isentropes lie within **45°** of the axis of dilatation, and weakens it beyond. The flow stretches along that axis and squeezes across it.
- **Rotation** does nothing to the strength.
- **The existing gradient multiplies everything.** Without a gradient there is no frontogenesis. A stronger front sharpens faster.

The buttons *Deformation* and *Convergence* show the two terms of equation 4.

## Why fronts form quickly

Because $F$ is proportional to $\left|\nabla\theta\right|$, steady stretching along the isentropes makes the gradient grow exponentially:

```math
\left|\nabla\theta\right| = \left|\nabla\theta\right|_0\,e^{Et/2}, \qquad \text{doubling in } \frac{2\ln2}{E}
```

With $E = 8\times10^{-5}$ s⁻¹, a strong but ordinary value, that is 4.8 hours. As the front tightens, the ageostrophic circulation adds convergence at low levels, and the growth becomes faster than exponential, until mixing stops it. Real fronts reach their full strength in less than a day.

## A worked example

Take a gradient of 4 K per 100 km and $E = 8\times10^{-5}$ s⁻¹. By equation 4 with $\beta=0$ and no divergence, $F = \tfrac{1}{2}\times4\times8\times10^{-5}$ K per 100 km per second. Over three hours that is 1.73 K per 100 km. The app's own function on the sphere gives, in K per 100 km per 3 h:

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

Tightening the gradient breaks thermal wind balance: the temperature gradient grows, and the shear must follow. Take a straight front along $x$, with cold air to the north. The Q-vector equation of the pair in [Q-vectors](q_vector.md), leaving out $\beta y$, is

```math
\sigma\frac{\partial\omega}{\partial y} - f_0^2\frac{\partial v_a}{\partial p} = -2Q_2
```

Continuity in the plane across the front allows a streamfunction, with $v_a = -\partial\psi/\partial p$ and $\omega = \partial\psi/\partial y$, so that

```math
\sigma\frac{\partial^2\psi}{\partial y^2} + f_0^2\frac{\partial^2\psi}{\partial p^2} = -2Q_2 \qquad (5)
```

Where the flow is frontogenetic, $Q_2$ points toward warm air, here $Q_2<0$. The solution is a single overturning cell centered on the front. **Warm air rises on the warm side, cold air sinks on the cold side**, with flow toward the cold air aloft and toward the warm air below. Such a circulation is thermally direct. It cools the warm side and warms the cold side, holding back the gradient, while the Coriolis force on its two branches builds the shear.

The Sawyer-Eliassen equation is the same statement with the front's own stability and rotation in place of $\sigma$ and $f_0^2$. It explains what you see on real fronts:

- **The cell slopes** toward the cold air with height, along the front.
- **Where resistance is weak on the warm side**, as in nearly saturated air with little moist symmetric or upright stability, the same frontogenesis gives a narrower and much stronger updraft. That is when heavy bands form.

## What the app computes

- **Potential temperature** from the 850 mb temperature, and the model's full wind at that level, smoothed over about 50 km.
- **Equation 3**, with second-order differences on the sphere. The convergence term is $-\tfrac{1}{2}\left|\nabla\theta\right|D$, and deformation is the rest.
- **Units:** K per 100 km per 3 h, which is K m⁻¹ s⁻¹ times $1.08\times10^9$. The color scale ends at 3, and only peaks of 1 or more are outlined.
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
