# Waves at 500 mb: how troughs move

The map shows heights and absolute vorticity at 500 mb, and how the geostrophic wind carries that vorticity. Purple is cyclonic advection, toward which troughs move. Orange is anticyclonic advection.

> **In one sentence:** a trough moves toward cyclonic vorticity advection, which the wind supplies downstream and the change of $f$ with latitude supplies upstream, and the wavelength decides which wins.

## What the chart is for

Most of the uncertainty in a surface low a few days out traces back to a trough aloft: its timing, its strength, and whether it joins another. This chart is for following those features. It shows where each one is, which way it is being carried, and whether it is short enough to run with the flow or long enough to stall.

## Symbols

| Symbol | Meaning |
| --- | --- |
| $Z$ | height of the 500 mb surface |
| $\zeta_g$ | relative vorticity of the geostrophic wind |
| $f$ | planetary vorticity, $2\Omega\sin\phi$ |
| $\zeta_g + f$ | absolute vorticity, the dashed lines |
| $\beta = df/dy$ | about $1.6\times10^{-11}$ m⁻¹ s⁻¹ at 45°N |
| $U$ | mean westerly wind |
| $k,\ l$ | wavenumbers eastward and northward, $2\pi$ over the wavelength |

## Vorticity is heights, seen sharply

With $\mathbf{V}_g = (g/f)\,\mathbf{k}\times\nabla Z$,

```math
\zeta_g = \frac{g}{f}\nabla^2Z + \frac{\beta}{f}u_g \qquad (1)
```

The second term is small and is often dropped. The Laplacian multiplies each wave by the square of its wavenumber. A shortwave of 20 m that you would miss in the height lines can therefore carry as much vorticity as a long wave of 200 m. That is what the dashed lines are for.

In natural coordinates, vorticity has two sources:

```math
\zeta = \frac{V}{r} - \frac{\partial V}{\partial n}
```

Here $r$ is the radius of curvature (positive when cyclonic) and $n$ points to the left of the flow. **Curvature** gives the maximum in the base of a trough. **Shear** gives the long strips on the poleward side of a jet. Only the first is a trough, although both draw closed centers.

## The equation

Taking the curl of the momentum equation removes the pressure gradient. At this order what remains is

```math
\frac{\partial\zeta_g}{\partial t} = \underbrace{-\mathbf{V}_g\cdot\nabla\zeta_g}_{\text{Relative}}\;\underbrace{-\,\beta v_g}_{\text{Planetary}}\;\underbrace{-\,f_0\nabla\cdot\mathbf{V}_a}_{\text{stretching}} \qquad (2)
```

**The map is the first two terms, and its buttons show each.** The third is left out. Near 500 mb, in the middle troposphere, divergence is usually small, between low-level convergence and high-level divergence of opposite sign. Vorticity is then nearly carried along by the wind, and that is why this level is used.

## From vorticity to height falls

Because $\zeta_g$ is nearly $(g/f)\nabla^2Z$, a tendency in vorticity is a tendency in height. For wave-like patterns the Laplacian reverses sign, so

```math
\frac{\partial Z}{\partial t} \approx -\frac{f}{g\,(k^2+l^2)}\,\frac{\partial\zeta_g}{\partial t}
```

**Heights fall where vorticity advection is cyclonic.** The full statement adds the temperature equation, in the same way as in [Rising and sinking](ascent.md) but eliminating $\omega$ in place of the tendency. It is the **height tendency equation**, with $\chi = g\,\partial Z/\partial t$:

```math
\left[\nabla^2 + \frac{\partial}{\partial p}\left(\frac{f_0^2}{\sigma}\frac{\partial}{\partial p}\right)\right]\chi \allowbreak = \underbrace{-f_0\mathbf{V}_g\cdot\nabla(\zeta_g+f)}_{\text{moves the wave}} \allowbreak + \underbrace{\frac{\partial}{\partial p}\left[\frac{f_0^2R}{\sigma p}\,\mathbf{V}_g\cdot\nabla T\right]}_{\text{deepens or fills it}} \qquad (3)
```

The first term is zero at the center of a trough or ridge, where the flow is along the vorticity contours. So **vorticity advection moves a trough but does not deepen it.** Deepening comes from the second term: cold advection below the trough that weakens with height, or warm advection above it.

## How fast a trough moves

Put a wave in a uniform westerly $U$, and leave out divergence:

```math
Z' = -A\cos k(x-ct), \qquad \allowbreak v_g = \frac{gkA}{f_0}\sin kx, \qquad \allowbreak \zeta_g = \frac{gk^2A}{f_0}\cos kx \quad (t=0)
```

The two parts of the advection are then

```math
\text{Relative} = \frac{gkA}{f_0}\,Uk^2\sin kx, \qquad \allowbreak \text{Planetary} = -\frac{gkA}{f_0}\,\beta\sin kx \qquad (4)
```

They have the same shape and **opposite signs**. East of the trough the wind carries in cyclonic vorticity from the trough. The same southerly flow also brings air of lower $f$ from the south, and so lower absolute vorticity. Equating the sum to $\partial\zeta_g/\partial t$ gives Rossby's formula:

```math
c = U - \frac{\beta}{k^2+l^2} \qquad (5)
```

The first term is the wind carrying the wave. The second is the wave moving west against it, faster the longer it is. They balance at the **stationary wavelength**

```math
L_s = 2\pi\sqrt{\frac{U}{\beta}} \qquad (6)
```

Longer waves retrogress, and stronger westerlies are needed to hold a longer wave in place.

## A worked example

Take a wave 2500 km long at 45°N, with an amplitude of 90 m in a westerly wind of 30 m s⁻¹.

| Quantity | Formula | Value |
| --- | --- | --- |
| Largest southerly wind | $gkA/f_0$ | 21.5 m s⁻¹ |
| Vorticity in the trough | $gk^2A/f_0$ | 5.4 × 10⁻⁵ s⁻¹ |
| Relative advection, at most | $(gkA/f_0)\,Uk^2$ | 4.1 × 10⁻⁹ s⁻² |
| Planetary advection there | $-(gkA/f_0)\,\beta$ | −0.35 × 10⁻⁹ s⁻² |
| Westward drift | $\beta/k^2$ | 2.6 m s⁻¹ |
| Speed of the trough | $U-\beta/k^2$ | 27.4 m s⁻¹ |
| Stationary wavelength for this wind | $2\pi\sqrt{U/\beta}$ | 8554 km |

For this shortwave the planetary part takes away less than a tenth. At 8554 km it would take away all of it.

![Left: relative and planetary advection along the wave have opposite signs. Right: the speed of a trough falls with wavelength and passes zero near 6050 km in a 15 m/s wind and 8550 km in a 30 m/s wind](images/waves.svg)

*Left: equation 4, with the app's own calculation as dots. Right: equation 5 for two winds. Dots mark the stationary wavelength.*

Real shortwaves usually move more slowly than this. They extend through the troposphere, so a weaker wind from a lower level steers them. They are also of limited width, and $l>0$ makes the westward drift smaller still.

## What the app computes

- **Wind and vorticity are geostrophic**, from the 500 mb height with $f$ at its local value, after smoothing over about 100 km. Vorticity from model winds would show more detail, much of it from convection and mountains.
- **Derivatives** are second-order differences on the sphere, with the turning of north and east included. They are tested against exact solutions.
- **Units** are 10⁻⁹ s⁻². The color scale ends at 20, and only peaks of 1.5 or more are outlined.
- **As a rate:** 5 × 10⁻⁹ s⁻² for 6 hours is a change in vorticity of about 10 × 10⁻⁵ s⁻¹, as large as $f$ itself. Such an area is moving fast, not strengthening in place.

## Reading the map

1. **Find the closed centers of dashed lines.** Decide whether each comes from curvature or from shear.
2. **Look at purple on the downstream side and orange upstream.** A symmetrical pair means that the trough is simply moving. The stronger the pair for the same vorticity, the faster it goes.
3. **Watch spacing between troughs.** A short wave moves faster than a long one and can catch it. When they come into phase, the surface low deepens; when they miss, it does not. That is often where two models part.
4. **Compare *Relative* with *Planetary*.** Where they are of similar size, expect the wave to stall.
5. **Tilt.** A trough leaning toward the southeast ("negative tilt") puts diverging, spreading flow downstream and usually accompanies fast surface development.

## Where it fails

- **It is only a rough guide to rising air.** Ascent depends on how vorticity advection *changes with height*, and on temperature advection. Use [Rising and sinking](ascent.md).
- **Divergence is not zero** at 500 mb in a strong, deepening system.
- **Curved flow.** In a sharp trough the real wind is slower than geostrophic, and in a sharp ridge faster, so geostrophic vorticity is too strong in troughs.
- **Latent heating** builds the downstream ridge and slows or sharpens the trough. Equation 2 leaves it out.
- **The straight-wave formula** describes small waves in a uniform wind. Cut-off lows and blocks do not follow it.

## Further reading

- Holton, J. R., and G. J. Hakim, 2013: *An Introduction to Dynamic Meteorology*, 5th ed., the chapters on vorticity, Rossby waves and quasi-geostrophic analysis.
- Rossby, C.-G., and collaborators, 1939: Relation between variations in the intensity of the zonal circulation of the atmosphere and the displacements of the semi-permanent centers of action. *Journal of Marine Research*, 2, 38-55.
