# Q-vectors: the same forcing as one term

The arrows show how the geostrophic flow, by itself, is changing the temperature gradient. Where they come together (green) air is made to rise, and where they spread apart (brown) it is made to sink.

> **In one sentence:** Q is the rate at which geostrophic motion changes the temperature gradient of a moving parcel, and air rises where Q converges.

## What the chart is for

[Rising and sinking](ascent.md) splits the forcing into vorticity and temperature advection. Those parts partly cancel, and their shares depend on the mean wind. Q-vectors remove both problems. There is one term, it is the same for every observer, and it can be judged at a single level. They also say *what kind* of forcing it is: a front tightening, or a wave moving through.

## Symbols

| Symbol | Meaning |
| --- | --- |
| $\mathbf{V}_g = (u_g, v_g)$ | geostrophic wind |
| $\mathbf{V}_a = (u_a, v_a)$ | ageostrophic wind, the part left over |
| $D_g/Dt$ | rate of change following the geostrophic wind |
| $\sigma$ | static stability, about $2\times10^{-6}$ m² s⁻² Pa⁻² |
| $\omega$ | vertical motion in pressure; negative is rising |
| $\mathbf{Q}$ | the Q-vector, in m² kg⁻¹ s⁻¹ |

## The idea

Thermal wind balance ties shear to temperature gradient:

```math
f_0\frac{\partial v_g}{\partial p} = -\frac{R}{p}\frac{\partial T}{\partial x}, \qquad f_0\frac{\partial u_g}{\partial p} = \frac{R}{p}\frac{\partial T}{\partial y} \qquad (1)
```

Follow a parcel moving with the geostrophic wind and ask how each side of the first relation changes. **The geostrophic flow changes the two sides by equal and opposite amounts.** It destroys the very balance that defines it. The ageostrophic circulation, vertical motion included, exists to repair that, and Q measures how much there is to repair.

## Step 1: the temperature side

Without heating, the temperature equation is

```math
\frac{D_gT}{Dt} = \frac{\sigma p}{R}\,\omega
```

Differentiate it in $x$. The derivative also acts on the wind that does the carrying, which leaves an extra term:

```math
\frac{D_g}{Dt}\left(\frac{R}{p}\frac{\partial T}{\partial x}\right) = \underbrace{-\frac{R}{p}\frac{\partial\mathbf{V}_g}{\partial x}\cdot\nabla T}_{Q_1} + \sigma\frac{\partial\omega}{\partial x} \qquad (2)
```

That extra term is $Q_1$. Doing the same in $y$ gives $Q_2$:

```math
\mathbf{Q} = -\frac{R}{p}\left(\frac{\partial\mathbf{V}_g}{\partial x}\cdot\nabla T,\;\; \frac{\partial\mathbf{V}_g}{\partial y}\cdot\nabla T\right) \qquad (3)
```

So **Q is the rate of change of $(R/p)\nabla T$ following the geostrophic wind, when nothing else acts.**

## Step 2: the wind side

The momentum equation for $v_g$ is

```math
\frac{D_gv_g}{Dt} = -f_0u_a - \beta y\,u_g
```

Multiply by $f_0$ and differentiate in pressure. The derivative again acts on the carrying wind, and gives $f_0\,(\partial\mathbf{V}_g/\partial p)\cdot\nabla v_g$. Replace the shear by the temperature gradient using equation 1, and use $\partial v_g/\partial y = -\partial u_g/\partial x$:

```math
f_0\frac{\partial\mathbf{V}_g}{\partial p}\cdot\nabla v_g = \frac{R}{p}\left(\frac{\partial T}{\partial y}\frac{\partial v_g}{\partial x} + \frac{\partial T}{\partial x}\frac{\partial u_g}{\partial x}\right) = -Q_1
```

The same quantity appears. Moved to the right-hand side:

```math
\frac{D_g}{Dt}\left(f_0\frac{\partial v_g}{\partial p}\right) = Q_1 - f_0^2\frac{\partial u_a}{\partial p} - f_0\beta y\frac{\partial u_g}{\partial p} \qquad (4)
```

Equation 1 says $f_0\,\partial v_g/\partial p$ must stay equal to *minus* $(R/p)\,\partial T/\partial x$. But Q raises both of them. That is the equal and opposite effect, and why a factor of two is about to appear.

## Step 3: insist on balance

Setting equation 4 equal to minus equation 2:

```math
\sigma\frac{\partial\omega}{\partial x} - f_0^2\frac{\partial u_a}{\partial p} - f_0\beta y\frac{\partial u_g}{\partial p} = -2Q_1 \qquad (5)
```

and likewise in $y$ with $\omega$, $v_a$, $v_g$ and $Q_2$. Take the divergence of the pair. Continuity, $\nabla\cdot\mathbf{V}_a = -\partial\omega/\partial p$, removes the ageostrophic wind:

```math
\left(\sigma\nabla^2 + f_0^2\frac{\partial^2}{\partial p^2}\right)\omega = -2\nabla\cdot\mathbf{Q} + f_0\beta\frac{\partial v_g}{\partial p} \qquad (6)
```

This is the omega equation again, with the same left side as in [Rising and sinking](ascent.md). **The map's color is $-2\nabla\cdot\mathbf{Q}$.** The operator on the left reverses sign, so convergence of Q means rising air.

The last term is the planetary part, which Q does not contain. It is small in short waves. *Rising and sinking* includes it, and that is the only difference between the two maps.

## What an arrow means

**By eye** (Sanders and Hoskins 1990). Point the $x'$ axis along the isotherms with cold air on the left. Then $\partial T/\partial x' = 0$ and equation 3 becomes

```math
\mathbf{Q} = -\frac{R}{p}\left|\nabla T\right|\,\mathbf{k}\times\frac{\partial\mathbf{V}_g}{\partial x'} \qquad (7)
```

Walk along an isotherm with cold air on your left. Note how the geostrophic wind *changes*, then turn that change 90° to the right. That is the direction of Q.

- **Through a trough**, the wind turns from northwesterly to southwesterly. The change points north, so Q points east, downstream. Through a ridge Q points west. They meet between the trough and the ridge downstream, and air rises there.
- **At a jet entrance**, the wind strengthens downstream. The change points along the flow, so Q points to the right, toward the warm air. Air rises on the warm side and sinks on the cold side. At the exit it is the reverse.

**Relative to the isotherms.** Split Q into a part across them and a part along them:

```math
\mathbf{Q} = \mathbf{Q}_n + \mathbf{Q}_s, \qquad \mathbf{Q}_n = \left(\frac{\mathbf{Q}\cdot\nabla T}{\left|\nabla T\right|^2}\right)\nabla T
```

- **Across, $\mathbf{Q}_n$**, changes the *strength* of the gradient: $\mathbf{Q}\cdot\nabla T>0$ is geostrophic frontogenesis. Its divergence gives long pairs of rising and sinking air lying along fronts.
- **Along, $\mathbf{Q}_s$**, changes the *direction* of the gradient, turning the isotherms. Its divergence gives broader cells, at the scale of the wave itself.

The map's buttons *Across-isotherm* and *Along-isotherm* are the forcing from each (Keyser and others 1992).

## A worked example

Use the wave of [Rising and sinking](ascent.md): 2500 km long at 45°N, with 30 m s⁻¹ and a 90 m amplitude at 500 mb, and 10 m s⁻¹ and 50 m at 850 mb, one eighth of a wavelength farther east. The flow varies only in $x$, apart from the uniform westerlies, so $Q_2=0$ and

```math
Q_1 = \frac{f_0S}{\Delta p}\,\frac{\partial\bar{v}_g}{\partial x}, \qquad -2\frac{\partial Q_1}{\partial x} = \frac{gk^3S}{\Delta p}\,(a_5+a_8)
```

Here $S$ is the 20 m s⁻¹ of shear, $\bar{v}_g$ the mean northward wind of the layer, and $a_5$ and $a_8$ the height amplitudes times the sine of the phase east of each trough. Q follows the vorticity of the wave, so it points east at the trough and west at the ridge.

The forcing grows with the **shear**, with the **amplitude**, and with the **cube of the wavenumber**. Halving the wavelength at the same amplitude gives eight times the forcing, which is why small shortwaves in strong flow deserve attention.

Where the total peaks, 754 km east of the 500 mb trough, in 10⁻¹⁸ m kg⁻¹ s⁻¹: 11.6 from the Q-vectors and −0.5 from the planetary part, so 11.1 in all. That is the same total as from vorticity and temperature advection.

![Map of the example wave: arrows point east through the trough and west through the ridge, and meet over green rising air between them](images/q_vector.svg)

*The example wave through the app's own function. Solid: mean height of the layer. Dashed: its temperature. Arrows meet over rising air, and part over sinking air behind the trough.*

## What the app computes

- **Inputs** are heights at 850 and 500 mb. The wind is the mean geostrophic wind of the layer, and $RT/p$ comes from the thickness, so equation 1 holds exactly. Where the ground is high the layer is 700 to 500 mb, blended in between surface pressures of 890 and 850 hPa.
- **Smoothing** of about 150 km comes before any derivative.
- **On the sphere**, the velocity gradients include the turning of north and east.
- **Arrows** are scaled to about the longest on the map, so compare their lengths within one map and not between maps.
- **Outlines** mark peaks of 4 × 10⁻¹⁸ or more; the color scale ends at 25.

The tests hold this map and *Rising and sinking* to each other. Because equation 6 is an identity, they must agree up to the planetary part and the change of $f$ with latitude.

## Reading the map

1. **Look at convergence, not length.** Long parallel arrows force nothing. Short arrows that meet do.
2. **Arrows pointing toward warm air** mean that the gradient is tightening. Expect a circulation with rising air on the warm side, and check [frontogenesis](frontogenesis.md) for a band.
3. **Switch to the two parts.** A long green stripe along the isotherms in *Across-isotherm* is a front at work. A broad green area ahead of the trough in *Along-isotherm* is the wave.
4. **It is not a second opinion.** It agrees with *Rising and sinking* by construction.

## Where it fails

- **It is forcing.** The response depends on stability, and spreads beyond the area of convergence.
- **Latent heating, friction and terrain** are left out.
- **Geostrophic frontogenesis is too slow** at a real front. The ageostrophic wind converges at the surface front and tightens it further. The 850 mb frontogenesis map uses the whole wind for that reason.
- **Three derivatives of height** make it sensitive to smoothing. Compare patterns between models rather than peak values.

## Further reading

- Hoskins, B. J., I. Draghici, and H. C. Davies, 1978: A new look at the ω-equation. *Quarterly Journal of the Royal Meteorological Society*, 104, 31-38.
- Keyser, D., B. D. Schmidt, and D. G. Duffy, 1992: Quasigeostrophic vertical motions diagnosed from along- and cross-isentrope components of the Q vector. *Monthly Weather Review*, 120, 731-741.
- Sanders, F., and B. J. Hoskins, 1990: An easy method for estimation of Q-vectors from weather maps. *Weather and Forecasting*, 5, 346-353.
