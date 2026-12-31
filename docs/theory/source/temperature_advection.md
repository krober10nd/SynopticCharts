# Temperature advection at 850 mb

The map shows where the 850 mb wind brings in warmer air (red) or colder air (blue), as a rate over six hours.

> **In one sentence:** it is the wind component along the temperature gradient times the strength of that gradient, and it tells you how the thickness is being changed, where fronts are active, and, at its local maxima, where air is made to rise.

## What the chart is for

Three questions meet in this field: how the temperature will change, how the pattern aloft will respond, and where air rises. It is also the most direct way to see an active front. At 850 mb the diurnal cycle and friction are weak away from high ground, and temperature gradients are still strong.

## Symbols

| Symbol | Meaning |
| --- | --- |
| $\mathbf{V}$ | horizontal wind, the model's own |
| $T$ | temperature at 850 mb |
| $\alpha$ | angle between the wind and the isotherms |
| $\omega$ | vertical motion in pressure; negative is rising |
| $S_p$ | static stability as a temperature rate, about $3\times10^{-4}$ K Pa⁻¹ here |
| $J$ | heating per unit mass |
| $\mathbf{V}_T$ | thermal wind, the vector change of wind through a layer |

## Where the term comes from

The first law of thermodynamics for a moving parcel, with pressure as the vertical coordinate, is

```math
c_p\frac{dT}{dt} - \frac{RT}{p}\,\omega = J
```

Expand the derivative into change at a place, horizontal transport and vertical transport. Collect the two terms in $\omega$ into the stability:

```math
\frac{\partial T}{\partial t} = \underbrace{-\mathbf{V}\cdot\nabla T}_{\text{this map}} + S_p\,\omega + \frac{J}{c_p}, \qquad \allowbreak S_p = \frac{RT}{c_pp} - \frac{\partial T}{\partial p} = \frac{\Gamma_d-\Gamma}{\rho g} \qquad (1)
```

Here $\Gamma_d$ is the dry adiabatic lapse rate and $\Gamma$ the actual one. The sign is chosen so that **positive is warming**.

In terms of the angle between wind and isotherms:

```math
-\mathbf{V}\cdot\nabla T = \pm\left|\mathbf{V}\right|\left|\nabla T\right|\sin\alpha \qquad (2)
```

Three things make it large: strong wind, packed isotherms, and a wide angle between them. A jet running along a front advects nothing.

**By eye.** A 20 m s⁻¹ wind crosses isotherms at 30°, with 3 °C of change every 150 km. That gives $20 \times \sin30° \times 3/150\,000 = 2\times10^{-4}$ K s⁻¹, or 4.3 K per 6 h.

## Warm advection without a temperature map

Thermal wind balance lets a single sounding show advection. Through a layer from pressure $p_1$ up to $p_2$, with mean temperature $\bar{T}$:

```math
\mathbf{V}_T = \mathbf{V}_2-\mathbf{V}_1 = \frac{R}{f}\ln\left(\frac{p_1}{p_2}\right)\mathbf{k}\times\nabla\bar{T} \qquad (3)
```

The thermal wind blows along the mean isotherms with cold air on its left. Solve for $\nabla\bar{T}$ and take the advection by the mean wind of the layer. The cross products reduce to

```math
-\bar{\mathbf{V}}\cdot\nabla\bar{T} = \frac{f}{R\ln(p_1/p_2)}\,\left|\mathbf{V}_1\right|\left|\mathbf{V}_2\right|\sin\delta \qquad (4)
```

where $\delta$ is the angle by which the wind turns clockwise with height. This is **twice the area of the triangle** that the two winds make on a hodograph, times a constant. So:

- **Veering** (clockwise with height) means warm advection.
- **Backing** (counterclockwise) means cold advection.

**Example.** At 42°N the wind is 15 m s⁻¹ from 170° at 925 mb and 25 m s⁻¹ from 220° at 700 mb. It veers by 50°, and equation 4 gives 7.6 K per 6 h, a strong warm front. The formula holds for geostrophic winds, so avoid levels within the friction layer, where the wind veers with height without any advection.

## What it does to the pattern aloft

The thickness of a layer follows its mean virtual temperature, $\Delta Z = (R\bar{T}_v/g)\ln(p_1/p_2)$. Warming the 1000 to 500 mb layer by 3 K therefore lifts the 500 mb surface by 61 m if the bottom stays put. This is how **warm advection builds the ridge ahead of a storm and cold advection digs the trough behind it**. It is the second term of the height tendency equation in [Waves at 500 mb](waves.md).

## Why a local maximum makes air rise

In the omega equation, derived in [Rising and sinking](ascent.md), temperature advection enters as

```math
\text{forcing for rising air} = -\frac{R}{p}\,\nabla^2\left(-\mathbf{V}\cdot\nabla T\right) \qquad (5)
```

It is the Laplacian that counts, and not the advection itself. For a round area of warm advection with a peak $W$, shaped as $W\exp(-r^2/2a^2)$:

```math
\text{forcing} = \frac{RW}{p\,a^2}\left(2-\frac{r^2}{a^2}\right)e^{-r^2/2a^2}
```

It is positive in the middle, zero at $r = \sqrt{2}\,a$, and weakly negative around the edge. With $W$ of 8 K per 6 h and $a$ of 500 km, at 675 mb, the peak is 12.6 × 10⁻¹⁸ m kg⁻¹ s⁻¹, about the same as the example wave in *Rising and sinking*. **Halve the size and the forcing is four times larger. Spread the same warming evenly over a continent and there is none.**

![Left: the winds at 925 and 700 mb and the thermal wind make a triangle whose area measures the advection. Right: a round area of warm advection forces rising air in its middle and weak sinking around it](images/temperature_advection.svg)

*Left: the sounding of the example. Right: equation 5 for a round area of warm advection.*

**The isentropic view** says the same thing in another way. In dry flow air stays on its isentropic surface, which slopes up toward the cold air. Wind blowing from warm to cold therefore climbs. If the pattern is steady while moving at a velocity $\mathbf{C}$, equation 1 with no heating gives

```math
\omega = \frac{(\mathbf{V}-\mathbf{C})\cdot\nabla T}{S_p} \qquad (6)
```

For the 4.3 K per 6 h above, with $\mathbf{C}$ small and a lapse rate of 6.5 K per km, that is −0.65 Pa s⁻¹, or about 6 cm s⁻¹ upward.

## Why it is not the forecast temperature change

Equation 6 describes the limit in which **adiabatic cooling cancels the advection entirely** and the temperature at a place does not change at all. Real warm fronts lie in between: a large share of the warm advection is often spent on ascent. Three further differences:

- **Latent heating** offsets the cooling where it rains, so wet warm advection warms more than dry.
- **It is a rate at one moment.** The unit "per 6 h" is a convenience. A narrow band moving at 20 m s⁻¹ passes a place in two or three hours.
- **At the ground** radiation, mixing, snow cover and water temperature may matter more. A shallow cold layer can hold while 850 mb warms by 10 °C, which is the setting for freezing rain.

## What the app computes

- **The model's wind and temperature at 850 mb**, smoothed over about 75 km. This is the full wind and not the geostrophic one, so it includes the flow into the front. That differs from the *Temperature advection* part in *Rising and sinking*, which uses the geostrophic wind and the mean temperature of the 850 to 500 mb layer, and shows equation 5 and not the advection itself.
- **Derivatives** are second-order differences on the sphere.
- **Units:** the rate in K s⁻¹ times 21 600. The color scale ends at 12, and only peaks of 2 or more are outlined.
- **Gray** is where 850 mb is at or near the ground.

## Reading the map

1. **Find the red maximum ahead of the surface low.** It is where warm-frontal ascent is strongest and often where precipitation breaks out first.
2. **Look at the shape.** A compact maximum or a narrow band makes air rise. A broad, even area mostly raises temperatures and heights.
3. **Compare red and blue around a low.** Strong advection of both signs close to the low tends to come before deepening. A low with little of either is usually mature or filling.
4. **Check the depth.** Winds that veer from 925 to 500 mb show a deep layer of warm advection, and so a robust signal.

## Where it fails

- **Over high ground** the 850 mb surface is near or below the terrain.
- **Shallow fronts** below 850 mb, such as cold air dammed against mountains, do not show.
- **Nocturnal low-level jets** give strong warm advection night after night that peaks near or below this level and is only partly in balance.
- **Uniform advection forces no vertical motion**, however red the map.

## Further reading

- Holton, J. R., and G. J. Hakim, 2013: *An Introduction to Dynamic Meteorology*, 5th ed., the sections on the thermal wind and the thermodynamic energy equation.
- Petterssen, S., 1956: *Weather Analysis and Forecasting*, 2nd ed., vol. 1. McGraw-Hill.
