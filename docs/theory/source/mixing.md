# Wind mixing: how much of the wind aloft can come down

The map shows the strongest wind within the layer that turbulence can connect to the ground, as an estimate of peak gusts. Its other views show the strongest wind in the lowest 1500 m, and the model's own gust.

> **In one sentence:** air can be exchanged easily through a layer whose virtual potential temperature is nearly uniform, and the strongest wind inside that layer is about the most that a gust can bring down.

## What the chart is for

Gusts do the damage, and they depend on two things that a model often gets separately right: a strong wind a few hundred meters up, and the stability of the air beneath it. A 70 kt jet over a cold, stable layer may give 25 kt at the ground. The same jet over a mixed layer may give 60. This map keeps the two apart, so you can see which one the forecast hangs on.

## Symbols

| Symbol | Meaning |
| --- | --- |
| $\theta_v$ | virtual potential temperature |
| $q$ | specific humidity |
| $\theta_*$ | $\theta_v$ less the rise that condensation makes free |
| $h$ | depth of the mixed layer, m above ground |
| $\Gamma_d,\ \Gamma_m$ | dry and moist adiabatic lapse rates |
| $C$ | cloudy share of the air, 0 to 1 |
| $L_v$ | latent heat of vaporization |

## Which temperature to use

A parcel moved vertically without mixing keeps its potential temperature. Its acceleration depends on its density relative to its surroundings. Water vapor is lighter than dry air, so the comparison uses virtual potential temperature:

```math
\theta_v = T\,(1+0.61q)\left(\frac{1000}{p}\right)^{R/c_p}, \qquad \allowbreak b = g\,\frac{\theta_v^{\text{parcel}}-\theta_v^{\text{air}}}{\theta_v^{\text{air}}} \qquad (1)
```

If $\theta_v$ increases with height, a parcel that rises becomes heavier than its surroundings and is pushed back, and one that sinks becomes lighter and is pushed up. The restoring frequency is

```math
N^2 = \frac{g}{\theta_v}\frac{\partial\theta_v}{\partial z} \qquad (2)
```

**Where $\theta_v$ is uniform nothing resists vertical exchange.** Eddies then carry momentum down as readily as they carry heat up.

## The depth of the layer

Lift air from the surface. It keeps its $\theta_*$, and its surroundings are at first no warmer. The layer ends at the height $h$ where they are half a kelvin warmer:

```math
\theta_*(h) = \theta_*(0) + 0.5\ \text{K} \qquad (3)
```

**Why half a kelvin and not zero.** Eddies have kinetic energy to spend against weak stability. An eddy crosses a stable layer if

```math
\tfrac{1}{2}w^2 > \int_0^h g\,\frac{\Delta\theta}{\theta}\,dz \qquad (4)
```

If the deficit grows steadily to 0.5 K over 500 m, that takes $w$ of about 2.9 m s⁻¹, which is within what turbulence in a strong wind provides. The half kelvin is still a **choice**. It also covers small errors in the model's temperatures. It was fixed before the method was scored on the test storms.

## What cloud changes

Saturated air cools more slowly as it rises, because it condenses water. Its $\theta_v$ *increases* along the way. So a rise in the $\theta_v$ of cloudy surroundings that follows a moist adiabat offers no resistance. The app works out that free rise and subtracts it.

Along a moist adiabat, potential temperature rises by the difference of the two lapse rates, and conservation of moist static energy, $c_pT+gz+L_vq$, gives the vapor lost:

```math
\frac{d\theta}{dz} = \frac{\theta}{T}(\Gamma_d-\Gamma_m), \qquad \frac{dq}{dz} = -\frac{c_p}{L_v}(\Gamma_d-\Gamma_m)
```

Put both into $\theta_v = \theta(1+0.61q)$:

```math
\left.\frac{d\theta_v}{dz}\right|_m = \theta\,(\Gamma_d-\Gamma_m)\left[\frac{1+0.61q}{T} - \frac{0.61\,c_p}{L_v}\right] \qquad (5)
```

At 275 K and 950 mb this is 3.4 K per km, so in cloud a layer that looks clearly stable in $\theta_v$ may not resist at all.

A model grid cell is only partly cloudy. The free rise is counted in proportion to the cloudy share, from relative humidity $H$ (Sundqvist and others 1989), beginning at 90%:

```math
C = 1-\sqrt{\frac{100-H}{100-90}}, \qquad \allowbreak \theta_*(z) = \theta_v(z) - \int_0^z C\left.\frac{d\theta_v}{dz}\right|_m dz' \qquad (6)
```

In dry air $C=0$ and $\theta_*$ is simply $\theta_v$.

## From depth to wind

While an eddy moves, the horizontal pressure gradient has little time to change its momentum. Air brought down from a height $z$ arrives with most of $\left|\mathbf{V}(z)\right|$, less what it loses by mixing with slower air on the way. **The most that can arrive is the strongest wind in the layer:**

```math
V_{\text{mixed}} = \max_{0\le z\le h}\left|\mathbf{V}(z)\right| \qquad (7)
```

It is a maximum and not a mean because a gust is the rare parcel that comes down nearly intact. The sustained wind is set by friction and is much lower.

## What it would take to reach the jet

Turn equation 3 around. To mix up to a jet at a height $z_j$, the surface has to warm by

```math
\Delta T = \max_{0\le z\le z_j}\left[\theta_*(z)-\theta_*(0)\right] - 0.5\ \text{K} \qquad (8)
```

This is what the slider under the profile lets you try. Small values of $\Delta T$ mean that the forecast of gusts hangs on a small error in surface temperature. That is common near coasts, over snow and beneath rain.

## A worked example

| Height, m | $\theta_*$, K | Wind, kt |
| --- | --- | --- |
| 10 | 285.0 | 22 |
| 150 | 285.2 | 40 |
| 370 | 285.4 | 52 |
| 590 | 286.6 | 62 |
| 820 | 288.0 | 66 |
| 1290 | 290.5 | 60 |

*Depth.* The limit is 285.5 K. It is crossed between 370 and 590 m, one twelfth of the way up: $370 + 220\times0.1/1.2 =$ 388 m.

*Wind.* At that height the wind is $52 + 10/12$, so about 53 kt can mix down.

*The jet.* The strongest wind below 1500 m is 66 kt at 820 m. Reaching it takes $288.0-285.0-0.5 =$ 2.5 K of warming at the surface.

*Sensitivity.* With that warming the estimate goes to 66 kt.

![Left: virtual potential temperature by height, with the mixed layer ending at 388 m, or at 820 m if the surface is 2.5 K warmer. Right: wind by height, with 53 kt at the top of the mixed layer and 66 kt at the jet](images/mixing.svg)

*The example through the app's own calculation. Shaded: the mixed layer. Dashed: its top if the surface were 2.5 K warmer.*

## What the app computes

- **Heights above ground** come from the hypsometric equation, layer by layer from the model's surface pressure. No terrain file is needed, and the heights stay consistent with the model.
- **The lowest level** is the 2 m air and the 10 m wind. Between levels everything is linear. Nothing above 3000 m is considered.
- **Outlines** mark at least 35 kt, at 85% of the peak, since wind varies less than the other fields.
- **The profile you tap** uses the same calculation in the page, and the tests hold the two together.

## How good it is

In eight New York and New England windstorms that played no part in choosing the method, the average error was 7.9 kt, against 9.2 kt for the gust of the American global model. Eight in ten observed peaks fell between 11 kt below and 12 kt above the estimate. The gain comes with strong jets. With less than 50 kt aloft the model's own gust was better. Taking a fixed 56% of the jet does nearly as well, which is a fair warning about how much skill the stability calculation adds.

**What was tried and dropped.** Shear can also deepen the layer. The usual test is a bulk Richardson number below 0.25:

```math
\mathrm{Ri} = \frac{g}{\theta_v}\,\frac{\Delta\theta_v\;z}{\left|\Delta\mathbf{V}\right|^2} < 0.25
```

With 30 m s⁻¹ of shear over 500 m it is met unless the layer is about 13 K more stable at the top than at the bottom. In strong wind it nearly always is met, and it gave estimates about 40 kt too high with 60 kt or more aloft.

## Reading the map

1. **Compare *Mixed down* with *Strongest aloft*.** Where they are close, the ground feels the jet. Where they are far apart, stability is holding it off, and the forecast depends on that layer.
2. **Tap the place you care about** and look at the shape of the profile. A shallow stable layer near the ground is fragile. A deep one is not.
3. **Move the slider.** If 1 or 2 K changes the answer by 15 kt, say so in the forecast.
4. **Time matters.** Look at the hours after a cold front passes, when cold air over warmer ground or water mixes most deeply.

## Where it fails

- **Showers and thunderstorms.** Downdrafts cooled by evaporation and loaded with rain fall through stable air. Equation 3 does not see them, and gusts can be far stronger.
- **Mountain waves, gap winds and sting jets** bring strong wind down by other means.
- **Few levels.** The European model's open data have only a few levels below 700 mb, so a shallow inversion can fall between them.
- **Exposure.** Trees, buildings and hills change the gust at a place. The estimate is for open ground.
- **The slider is a what-if.** Correcting the surface temperature did not improve the estimates in the test storms.

## Further reading

- Brasseur, O., 2001: Development and application of a physical approach to estimating wind gusts. *Monthly Weather Review*, 129, 5-25.
- Bolton, D., 1980: The computation of equivalent potential temperature. *Monthly Weather Review*, 108, 1046-1053.
- Sundqvist, H., E. Berge, and J. E. Kristjánsson, 1989: Condensation and cloud parameterization studies with a mesoscale numerical weather prediction model. *Monthly Weather Review*, 117, 1641-1657.
