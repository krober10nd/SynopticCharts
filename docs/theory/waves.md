<!-- Built by docs/make_theory.py from source/waves.md: change the text there. 3721e28346e382db -->

# Waves at 500 mb: how troughs move

The map shows heights and absolute vorticity at 500 mb, and how the geostrophic wind carries that vorticity. Purple is cyclonic advection, toward which troughs move. Orange is anticyclonic advection.

> **In one sentence:** a trough moves toward cyclonic vorticity advection, which the wind supplies downstream and the change of *f* with latitude supplies upstream, and the wavelength decides which wins.

## What the chart is for

Most of the uncertainty in a surface low a few days out traces back to a trough aloft: its timing, its strength, and whether it joins another. This chart is for following those features. It shows where each one is, which way it is being carried, and whether it is short enough to run with the flow or long enough to stall.

## Symbols

| Symbol | Meaning |
| --- | --- |
| *Z* | height of the 500 mb surface |
| *ζ*<sub>g</sub> | relative vorticity of the geostrophic wind |
| *f* | planetary vorticity, 2Ω sin *ϕ* |
| *ζ*<sub>g</sub> + *f* | absolute vorticity, the dashed lines |
| *β* = *df*/*dy* | about 1.6 × 10⁻¹¹ m⁻¹ s⁻¹ at 45°N |
| *U* | mean westerly wind |
| *k*, *l* | wavenumbers eastward and northward, 2*π* over the wavelength |

## Vorticity is heights, seen sharply

With **V**<sub>g</sub> = (*g*/*f*) **k** × ∇*Z*,

![ζ_g = (g/f)∇²Z + (β/f)u_g  (1)](images/equations/waves-01.svg)

The second term is small and is often dropped. The Laplacian multiplies each wave by the square of its wavenumber. A shortwave of 20 m that you would miss in the height lines can therefore carry as much vorticity as a long wave of 200 m. That is what the dashed lines are for.

In natural coordinates, vorticity has two sources:

![ζ = (V/r) − (∂V/∂n)](images/equations/waves-02.svg)

Here *r* is the radius of curvature (positive when cyclonic) and *n* points to the left of the flow. **Curvature** gives the maximum in the base of a trough. **Shear** gives the long strips on the poleward side of a jet. Only the first is a trough, although both draw closed centers.

## The equation

Taking the curl of the momentum equation removes the pressure gradient. At this order what remains is

![(∂ζ_g/∂t) = −V_g · ∇ζ_g (Relative) − βv_g (Planetary) − f₀∇ · V_a (stretching)  (2)](images/equations/waves-03.svg)

**The map is the first two terms, and its buttons show each.** The third is left out. Near 500 mb, in the middle troposphere, divergence is usually small, between low-level convergence and high-level divergence of opposite sign. Vorticity is then nearly carried along by the wind, and that is why this level is used.

## From vorticity to height falls

Because *ζ*<sub>g</sub> is nearly (*g*/*f*)∇²*Z*, a tendency in vorticity is a tendency in height. For wave-like patterns the Laplacian reverses sign, so

![(∂Z/∂t) ≈ −(f/(g (k²+l²))) (∂ζ_g/∂t)](images/equations/waves-04.svg)

**Heights fall where vorticity advection is cyclonic.** The full statement adds the temperature equation, in the same way as in [Rising and sinking](ascent.md) but eliminating *ω* in place of the tendency. It is the **height tendency equation**, with *χ* = *g* ∂*Z*/∂*t*:

![(∇²+(∂/∂p)((f₀²/σ)(∂/∂p)))χ = −f₀V_g · ∇(ζ_g+f) (moves the wave) + (∂/∂p)((f₀²R/(σp)) V_g · ∇T) (deepens or fills it)  (3)](images/equations/waves-05.svg)

The first term is zero at the center of a trough or ridge, where the flow is along the vorticity contours. So **vorticity advection moves a trough but does not deepen it.** Deepening comes from the second term: cold advection below the trough that weakens with height, or warm advection above it.

## How fast a trough moves

Put a wave in a uniform westerly *U*, and leave out divergence:

![Z′ = −A cos k(x−ct),  v_g = (gkA/f₀) sin kx,  ζ_g = (gk²A/f₀) cos kx  (t=0)](images/equations/waves-06.svg)

The two parts of the advection are then

![Relative = (gkA/f₀) Uk² sin kx,  Planetary = −(gkA/f₀) β sin kx  (4)](images/equations/waves-07.svg)

They have the same shape and **opposite signs**. East of the trough the wind carries in cyclonic vorticity from the trough. The same southerly flow also brings air of lower *f* from the south, and so lower absolute vorticity. Equating the sum to ∂*ζ*<sub>g</sub>/∂*t* gives Rossby's formula:

![c = U − (β/(k²+l²))  (5)](images/equations/waves-08.svg)

The first term is the wind carrying the wave. The second is the wave moving west against it, faster the longer it is. They balance at the **stationary wavelength**

![L_s = 2π√(U/β)  (6)](images/equations/waves-09.svg)

Longer waves retrogress, and stronger westerlies are needed to hold a longer wave in place.

## A worked example

Take a wave 2500 km long at 45°N, with an amplitude of 90 m in a westerly wind of 30 m s⁻¹.

| Quantity | Formula | Value |
| --- | --- | --- |
| Largest southerly wind | *gkA*/*f*₀ | 21.5 m s⁻¹ |
| Vorticity in the trough | *gk*²*A*/*f*₀ | 5.4 × 10⁻⁵ s⁻¹ |
| Relative advection, at most | (*gkA*/*f*₀) *Uk*² | 4.1 × 10⁻⁹ s⁻² |
| Planetary advection there | −(*gkA*/*f*₀) *β* | −0.35 × 10⁻⁹ s⁻² |
| Westward drift | *β*/*k*² | 2.6 m s⁻¹ |
| Speed of the trough | *U* − *β*/*k*² | 27.4 m s⁻¹ |
| Stationary wavelength for this wind | 2*π*√(*U*/*β*) | 8554 km |

For this shortwave the planetary part takes away less than a tenth. At 8554 km it would take away all of it.

![Left: relative and planetary advection along the wave have opposite signs. Right: the speed of a trough falls with wavelength and passes zero near 6050 km in a 15 m/s wind and 8550 km in a 30 m/s wind](images/waves.svg)

*Left: equation 4, with the app's own calculation as dots. Right: equation 5 for two winds. Dots mark the stationary wavelength.*

Real shortwaves usually move more slowly than this. They extend through the troposphere, so a weaker wind from a lower level steers them. They are also of limited width, and *l* > 0 makes the westward drift smaller still.

## What the app computes

- **Wind and vorticity are geostrophic**, from the 500 mb height with *f* at its local value, after smoothing over about 100 km. Vorticity from model winds would show more detail, much of it from convection and mountains.
- **Derivatives** are second-order differences on the sphere, with the turning of north and east included. They are tested against exact solutions.
- **Units** are 10⁻⁹ s⁻². The color scale ends at 20, and only peaks of 1.5 or more are outlined.
- **As a rate:** 5 × 10⁻⁹ s⁻² for 6 hours is a change in vorticity of about 10 × 10⁻⁵ s⁻¹, as large as *f* itself. Such an area is moving fast, not strengthening in place.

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
