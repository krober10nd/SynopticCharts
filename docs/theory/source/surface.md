# The surface map: pressure, thickness and precipitation

The map combines sea-level pressure (solid), the thickness of the 1000 to 500 mb layer (dashed) and recent precipitation (color). Together the two sets of lines show the wind near the ground, the mean temperature above it, and how the first is changing the second.

> **In one sentence:** pressure gives the low-level wind, thickness gives the mean temperature of the lower troposphere, and wherever the two sets of lines cross, the wind is moving the thermal pattern that will steer and develop the low.

## What the chart is for

It is the summary of the forecast, and the place where the other maps show their results. A low deepens or fills because of what happens aloft. The crossing of pressure and thickness lines is where you can see that process from the ground.

## Symbols

| Symbol | Meaning |
| --- | --- |
| $p_0$ | sea-level pressure |
| $Z_T$ | thickness, $Z_{500}-Z_{1000}$ |
| $\bar{T}_v$ | mean virtual temperature of the layer |
| $R$ | gas constant for dry air, 287 J kg⁻¹ K⁻¹ |
| $\rho$ | air density, about 1.2 kg m⁻³ near the ground |
| $\mathbf{V}_0,\ \zeta_0$ | geostrophic wind and vorticity at 1000 mb |

## Thickness is temperature

Hydrostatic balance and the gas law give $\partial Z/\partial\ln p = -RT_v/g$. Integrate from 1000 to 500 mb:

```math
Z_T = \frac{R\bar{T}_v}{g}\ln2 \qquad (1)
```

- The constant is 20.3 m per kelvin. **Lines 6 dam apart are 3.0 °C apart** in the mean temperature of the layer.
- The **540 line** is where the mean virtual temperature of the layer is −7.0 °C.

Its use for rain or snow rests on experience, not on equation 1. Over low ground in the eastern United States, rain and snow have been about equally likely near this value. With a lapse rate of 6.5 K per km, a layer mean of −7 °C would put the ground near +10 °C, so the rule works only because air near freezing with precipitation falling through it is usually much more stable than that. The line says nothing about how temperature is distributed within the layer. A warm nose at 800 mb over cold air at the ground can have the same 540 thickness as a snow sounding.

## Pressure is wind

Above the friction layer the wind is close to geostrophic:

```math
\mathbf{V}_0 = \frac{1}{\rho f}\,\mathbf{k}\times\nabla p_0 \qquad (2)
```

Two corrections matter at the ground.

**Curvature.** Around a low the pressure gradient must also supply the centripetal acceleration, so the wind is slower than geostrophic for the same spacing of isobars. Around a high it is faster.

**Friction.** With drag $-\kappa\mathbf{V}$, balance the forces along and across the wind. The angle $\gamma$ at which the wind crosses the isobars toward low pressure, and its speed, are

```math
\tan\gamma = \frac{\kappa}{f}, \qquad \left|\mathbf{V}\right| = \left|\mathbf{V}_0\right|\cos\gamma \qquad (3)
```

That is typically 10° to 20° over water and 25° to 35° over rough land. Because the flow crosses toward low pressure, air converges into a low and is lifted, and this slowly fills it. Something aloft has to remove more mass than friction brings in, or the low weakens.

## Where the lines cross

The geostrophic wind at 1000 mb carries the thickness pattern with it:

```math
-\mathbf{V}_0\cdot\nabla Z_T = -\frac{1}{\rho f}\,\mathbf{k}\cdot\left(\nabla p_0\times\nabla Z_T\right) \qquad (4)
```

The cross product is the area rule. Neighboring isobars and thickness lines enclose small four-sided boxes, called solenoids. If the contour intervals are $\delta p$ and $\delta T$ (as a temperature, from equation 1), and one box has the area $\mathcal{A}$:

```math
\left|\text{advection}\right| = \frac{\delta p\;\delta T}{\rho f\,\mathcal{A}} \qquad (5)
```

**Small boxes mean strong advection. Parallel lines mean none.** Follow the wind along the isobars: from high to low thickness is warm advection, the reverse cold.

![Idealized low: isobars crossing thickness lines to its east give warm advection, and to its west cold advection](images/surface.svg)

*An idealized low. Shading: change of the layer's mean temperature by the 1000 mb geostrophic wind (red warms, blue cools). It is strongest where the boxes are smallest.*

One simplification helps. The advection of thickness by the wind at any level in the layer is the same, because the winds differ only by the thermal wind, which blows along the thickness lines. Equation 4 is therefore the geostrophic advection for the whole layer.

## A worked example

At 45°N the isobars, 4 hPa apart, are 200 km apart, and thickness lines, 6 dam apart, cross them at right angles, also 200 km apart.

1. **Wind** (equation 2): $400/(1.2\times1.03\times10^{-4}\times2\times10^5)$, or 16.2 m s⁻¹. Over rough land, with $\gamma=30°$, about 14 m s⁻¹ is left near the ground, blowing 30° across the isobars.
2. **Advection** (equation 5): each box is worth 3.0 °C, which gives 5.2 K per 6 h.
3. **Thickness**: if nothing opposed it for 12 hours, the layer would warm by 10.3 K and its thickness would grow by 21 dam, more than three contour intervals.
4. **What is left**: rising air cools the layer in return. If that takes back half, expect about 10 dam. The other half is a measure of the ascent, and so of the cloud and rain.

## Why lows deepen

The 1000 mb height is the 500 mb height less the thickness, $Z_{1000} = Z_{500}-Z_T$, and so with vorticities:

```math
\zeta_0 = \zeta_5 - \zeta_T, \qquad \zeta_T = \frac{g}{f}\nabla^2Z_T
```

Take the change with time. At 500 mb use the vorticity equation, where divergence is small. For the thickness, use the layer mean of the temperature equation (marked by angle brackets). The result is the **Petterssen-Sutcliffe development equation**:

```math
\frac{\partial\zeta_0}{\partial t} = \underbrace{-\mathbf{V}_5\cdot\nabla(\zeta_5+f)}_{\text{vorticity advection aloft}} \allowbreak - \frac{R\ln2}{f}\,\nabla^2\Big[\underbrace{\langle-\mathbf{V}\cdot\nabla T\rangle}_{\text{temperature advection}} \allowbreak + \underbrace{\langle S_p\,\omega\rangle}_{\text{stability}} + \underbrace{\langle J/c_p\rangle}_{\text{heating}}\Big] \qquad (6)
```

$S_p$ is the static stability as a temperature rate. A low spins up beneath:

1. **cyclonic vorticity advection at 500 mb**, ahead of an upper trough;
2. **a local maximum of warm advection**, near the warm front;
3. **a local maximum of latent heating**, in heavy precipitation.

**Stability works against all three.** Rising air cools, which takes back part of the gain. The gain is kept where stability is low, as over the warm side of the Gulf Stream in winter.

This is why the position of the low relative to the thickness lines tells its stage. A young low sits on the warm side of a tight thickness gradient, with strong advection on both sides. As the wave amplifies, the low moves toward the cold air, thickness and pressure lines become parallel around it, and advection ends. It is then occluded, and it lies beneath the upper low. The first two terms are then small, and friction wins.

## Precipitation

Water that condenses in rising, saturated air has to fall out. If all of it does, the rate is

```math
P = -\frac{1}{g}\int\omega\,\frac{dq_s}{dp}\,dp \qquad (7)
```

where $dq_s/dp$ follows a moist adiabat. As a rough scale, take the −0.43 Pa s⁻¹ of the example in [Rising and sinking](ascent.md), through a layer in which saturated air loses 5 g kg⁻¹ of vapor. That gives 0.8 mm per hour. Steady light to moderate rain is thus what synoptic ascent alone supports. Rates of 5 or 10 mm per hour need weak stability, a front, or convection.

The map shows the model's own precipitation, summed over the hours before the time shown, so it trails the lines of a fast-moving low.

## What the app computes

- **Pressure and heights** come from the model and are smoothed over about 50 km.
- **Thickness** is the difference of the 500 and 1000 mb heights. Where 1000 mb is below ground the model extrapolates it.
- **L and H** are marked where a closed contour at least 2 hPa from the center surrounds it, at most three of each. Weaker centers within 400 km of a stronger one are left out.
- **Precipitation** is not smoothed.

## Reading the map

1. **Place the low relative to the thickness lines**: on the warm side of the gradient, or in the cold air. That is its stage.
2. **Find the smallest boxes.** East of the low they mark the warm front, west or south the cold front.
3. **Compare the fronts with the precipitation.** Rain or snow far from any crossing or trough aloft deserves a second look, whether terrain, a lake or convection.
4. **Use 540 as a first question, not an answer.** Then look at 850 mb temperature and at the profile of the place.
5. **Look at the pressure gradient over your place**, and then at *Wind mixing* for how much of the wind above it can come down.

## Where it fails

- **Sea-level pressure over high ground.** It is calculated by filling the mountain with air of an assumed temperature: $p_0 = p_s\exp(gz/R\bar{T}_v)$. At 1500 m an error of 5 K in that temperature is worth about 4 hPa. Lows and highs over the Rockies can be artifacts, and the geostrophic wind there means little.
- **The 540 line** misses warm layers aloft and shallow cold air, and the best value varies with place: higher over high ground, often lower along a coast.
- **Equation 6** is a diagnosis for a layer. It leaves out friction and terrain, and assumes that 500 mb is nearly free of divergence.
- **Geostrophic advection** misses the flow into fronts. [Temperature advection](temperature_advection.md) uses the full wind.

## Further reading

- Petterssen, S., 1956: *Weather Analysis and Forecasting*, 2nd ed., vol. 1. McGraw-Hill.
- Sutcliffe, R. C., 1947: A contribution to the problem of development. *Quarterly Journal of the Royal Meteorological Society*, 73, 370-383.
