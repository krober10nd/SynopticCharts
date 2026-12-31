<!-- Built by docs/make_theory.py from source/ascent.md: change the text there. 29462cd930364133 -->

# Rising and sinking air: the quasi-geostrophic forcing

The map shows where the large-scale flow makes air rise or sink so that wind and temperature stay in balance with each other. Green is forcing for rising air, brown for sinking air, in the layer from 850 to 500 mb.

> **In one sentence:** the geostrophic wind carries vorticity and temperature around in ways that would break thermal wind balance, and the vertical motion on this map is what restores it.

## What the chart is for

Vertical motion makes the weather, but it is a few centimeters per second and cannot be measured directly on this scale. The chart answers a narrower question that the height field alone can answer: *which way is the large-scale flow pushing the air, and why there?* That ties cloud and precipitation to features you can follow, such as a trough, a jet or a thermal ridge.

## Symbols

| Symbol | Meaning | Usual size |
| --- | --- | --- |
| Φ = *gZ* | geopotential | |
| *f* = *f*₀ + *βy* | Coriolis parameter and its change northward | *f*₀ ≈ 10⁻⁴ s⁻¹, *β* ≈ 1.6 × 10⁻¹¹ m⁻¹ s⁻¹ |
| **V**<sub>g</sub> | geostrophic wind | 10 to 50 m s⁻¹ |
| *ζ*<sub>g</sub> | relative vorticity of that wind | 10⁻⁵ to 10⁻⁴ s⁻¹ |
| *ω* = *dp*/*dt* | vertical motion in pressure; negative is rising | 0.1 to 1 Pa s⁻¹ |
| *σ* | static stability, below | about 2 × 10⁻⁶ m² s⁻² Pa⁻² |
| *J* | heating per unit mass | |

## The starting point

Three relations hold for flow larger than about 1000 km, where the Rossby number *U*/(*f*₀*L*) is near 0.1.

**Geostrophic balance** gives wind and vorticity from the height field alone:

![V_g = (1/f₀) k × ∇Φ,  ζ_g = (1/f₀)∇²Φ  (1)](images/equations/ascent-01.svg)

**Hydrostatic balance** gives temperature from the same field:

![(∂Φ/∂p) = −(RT/p)  (2)](images/equations/ascent-02.svg)

Together they give **thermal wind balance**. Vertical shear and horizontal temperature gradient are the same thing seen twice:

![f₀(∂V_g/∂p) = −(R/p) k × ∇T  (3)](images/equations/ascent-03.svg)

So one field, Φ, fixes wind, vorticity and temperature. That is why there is no freedom for them to evolve independently, and it is the reason vertical motion must exist.

## Two predictions for one field

**Vorticity.** Take the curl of the momentum equation. At this order, vorticity changes because the geostrophic wind carries it, and because columns stretch:

![(∂ζ_g/∂t) = −V_g · ∇(ζ_g+f) + f₀(∂ω/∂p)  (4)](images/equations/ascent-04.svg)

The last term uses continuity, ∇ · **V**<sub>a</sub> = −∂*ω*/∂*p*, where **V**<sub>a</sub> is the ageostrophic wind. Rising that strengthens with height stretches the column and spins it up.

**Temperature.** The thermodynamic equation, with vertical motion acting on the mean stratification only:

![(∂T/∂t) = −V_g · ∇T + (σp/R) ω + (J/c_p),  σ = −(RT/p) (∂ln θ/∂p)  (5)](images/equations/ascent-05.svg)

Rising air (*ω* < 0) cools the column, more strongly where it is more stable.

Equations 4 and 5 each predict the change of Φ: the first through ∇²Φ, the second through ∂Φ/∂*p*. **They have to agree.** The advection terms generally do not, and *ω* is the only quantity left to reconcile them.

## Eliminating the tendency

Write *χ* = ∂Φ/∂*t* and make both equations predict the same quantity, ∇² ∂*χ*/∂*p*.

*Step 1.* Multiply equation 4 by *f*₀ and differentiate in pressure:

![∇²(∂χ/∂p) = −f₀(∂/∂p)(V_g · ∇(ζ_g+f)) + f₀²(∂²ω/∂p²)](images/equations/ascent-06.svg)

*Step 2.* Multiply equation 5 by *R*/*p*, use equation 2, and take the Laplacian (with *σ* depending on pressure only):

![−∇²(∂χ/∂p) = −(R/p)∇²(V_g · ∇T) + σ∇²ω + (R/(c_p p))∇²J](images/equations/ascent-07.svg)

*Step 3.* Add them. The tendency disappears, leaving an equation for vertical motion at a single instant, the **omega equation**:

![(σ∇²+f₀²(∂²/∂p²))ω = f₀(∂/∂p)(V_g · ∇(ζ_g+f)) (A) + (R/p)∇²(V_g · ∇T) (B) − (R/(c_p p))∇²J  (6)](images/equations/ascent-08.svg)

**The map is *A* + *B*.** Its two buttons, *Vorticity advection* and *Temperature advection*, are *A* and *B*.

## Why positive means rising

The operator on the left behaves like a Laplacian in three dimensions. For a wave with horizontal wavenumber *K* and depth *D* (half a wave between the ground and the tropopause):

![(σ∇²+f₀²(∂²/∂p²))ω ≈ −(σK²+(f₀²π²/D²))ω](images/equations/ascent-09.svg)

It returns *ω* with the sign reversed, so *A* + *B* > 0 goes with *ω* < 0, which is rising air. The bracket is the **resistance** to vertical motion. It has two parts: stability, which matters more for short waves, and rotation, which matters more for shallow ones.

## What each part means

**Vorticity part, *A*.** Advection of cyclonic vorticity is −**V**<sub>g</sub> · ∇(*ζ*<sub>g</sub>+*f*). Since pressure falls with height, *A* > 0 means that **cyclonic advection increases with height**. Picture the column ahead of an upper trough. Vorticity is rising aloft and little is changing below, so heights must fall more aloft and the thickness must shrink: the column has to cool. If advection does not cool it, ascent does.

**Temperature part, *B*.** Warm advection is −**V**<sub>g</sub> · ∇*T*. At a local maximum its Laplacian is negative, so *B* > 0 there: **a local maximum of warm advection** makes air rise. Warming a patch of the column raises heights aloft there, which would need anticyclonic vorticity aloft and cyclonic vorticity below. The circulation that supplies them has rising air in the middle. Warming that is even everywhere has no Laplacian and forces nothing.

## Why the two parts cancel

Expanding *A* and *B* with the product rule shows that the same term appears in both with opposite signs:

![f₀ V_g · ∇(∂ζ_g/∂p) (in A)  and  (R/p) V_g · ∇(∇²T) (in B)  sum to zero, because  f₀(∂ζ_g/∂p) = −(R/p)∇²T](images/equations/ascent-10.svg)

This is the pattern simply being blown along. It forces no vertical motion, yet it shows up in each part. What survives is exact:

![A + B = 2f₀(∂V_g/∂p) · ∇ζ_g + f₀β(∂v_g/∂p) + (2R/p)∑_j(∂V_g/∂x_j) · ∇(∂T/∂x_j)  (7)](images/equations/ascent-11.svg)

- The first term is the useful one by eye: **vorticity carried by the thermal wind** (Sutcliffe 1947, Trenberth 1978). Look for vorticity contours crossing thickness lines. Air rises downshear of a vorticity maximum and sinks upshear.
- The second is the planetary part, small except in very long waves.
- The third involves only the stretching and shearing deformation of the flow, not its rotation. It matters near fronts and jet entrances.

[Q-vectors](q_vector.md) write the first and third as a single divergence.

## A worked example

Take a wave in uniform westerlies at 45°N, with a wavelength *L* of 2500 km:

| Level | Westerly wind | Height amplitude | Trough |
| --- | --- | --- | --- |
| 500 mb | 30 m s⁻¹ | 90 m | at *x* = 0 |
| 850 mb | 10 m s⁻¹ | 50 m | one eighth of a wavelength farther east |

Let *k* = 2*π*/*L*, *S* = *U*₅ − *U*₈ = 20 m s⁻¹, Δ*p* = 350 hPa, and write *a*₅ and *a*₈ for the height amplitudes times the sine of the phase east of each trough. Putting the wave into equation 6 gives

![A = (gk/Δp)((U₅k²−β) a₅−(U₈k²−β) a₈),  B = −(gk³/Δp)(U₈ a₅−U₅ a₈)](images/equations/ascent-12.svg)

![A + B = (gk/Δp)(k²S (a₅+a₈)−β (a₅−a₈))  (8)](images/equations/ascent-13.svg)

The parts depend on the wind itself. **The sum depends only on the shear.** The largest forcing for rising air is 754 km east of the 500 mb trough. In units of 10⁻¹⁸ m kg⁻¹ s⁻¹, at that place:

| Case | Vorticity part | Temperature part | Total |
| --- | --- | --- | --- |
| As above | 8.9 | 2.2 | 11.1 |
| 15 m s⁻¹ added at both levels | 11.6 | −0.5 | 11.1 |

The second row is the same weather seen by an observer moving west at 15 m s⁻¹. The temperature part even changes sign. So **which part "supplies" the forcing depends on the mean wind, and the total does not**. The app's own function, on a sphere, gives 11.2 for the largest total.

![Forcing along the example wave: the vorticity and temperature parts differ between the two cases, and the total is the same](images/ascent.svg)

*Lines are equation 8 and its parts; dots are the app's own calculation from the heights, on a sphere. Left: the wave of the table. Right: with 15 m/s added at both levels the parts change, and the total does not.*

**From forcing to vertical motion.** With *σ* = 2 × 10⁻⁶ and *D* = 900 hPa, the resistance is *σk*² + *f*₀²*π*²/*D*² = 2.56 × 10⁻¹⁷. Then *ω* ≈ −11.1 × 10⁻¹⁸/2.56 × 10⁻¹⁷ = −0.43 Pa s⁻¹, or about 5 cm s⁻¹ upward near 700 mb. That is an ordinary synoptic value for dry air. In saturated air the effective *σ* is much smaller, and the same forcing lifts air faster.

## What the app computes

- **Everything comes from heights at two levels.** The wind is geostrophic at 850 and 500 mb, and the layer's temperature comes from its thickness. The two are therefore in thermal wind balance exactly, which equation 7 needs. The derivative in pressure is the difference between the levels.
- **On the sphere.** Derivatives are second-order differences that include the turning of north and east, and *f* takes its local value in the wind and in *f*₀.
- **Smoothing** of about 150 km comes first. The forcing takes three horizontal derivatives of height, and grid-scale noise would swamp it.
- **High ground.** Where surface pressure is below about 850 hPa the layer is 700 to 500 mb, blended in smoothly up to 890 hPa. Gray is where even 700 mb is close to the ground.
- **Outlines** mark areas above half of their own peak, and only peaks of 4 × 10⁻¹⁸ or more. The color scale ends at 25.

## Reading the map

1. **Go by the total.** Green ahead of a trough and brown behind it is the normal pattern. The strongest green usually lies between the trough and the downstream ridge.
2. **Use the parts to name the feature, not to weigh them.** Given the example above, "80% from vorticity advection" describes this frame of reference and not a physical share.
3. **Compare with moisture and stability.** Forcing of 10 in a dry, stable air mass can leave clear skies. The same in a saturated layer of weak stability can give heavy precipitation.
4. **Compare with [frontogenesis](frontogenesis.md).** Banded precipitation needs both: broad forcing here, and a narrow band there.

## Where it fails

- **It is forcing, not vertical motion.** The elliptic operator spreads the response beyond the colors and smooths it. The app does not solve for *ω*.
- **Latent heating is left out**, term *J*. In heavy precipitation it can rival or exceed the rest, and it adds to ascent where ascent already is.
- **Friction and terrain** drive their own vertical motion through the lower boundary, which equation 6 alone does not see.
- **Small scales.** Where the Rossby number nears 1, as at sharp fronts, in jet streaks and in the core of a deep low, the ageostrophic wind also carries momentum and heat, and the theory underestimates or misplaces the ascent.
- **One layer.** Forcing that is confined below 850 mb or near the tropopause is missed or diluted.

## Further reading

- Holton, J. R., and G. J. Hakim, 2013: *An Introduction to Dynamic Meteorology*, 5th ed., the chapters on quasi-geostrophic analysis.
- Hoskins, B. J., I. Draghici, and H. C. Davies, 1978: A new look at the ω-equation. *Quarterly Journal of the Royal Meteorological Society*, 104, 31-38.
- Sutcliffe, R. C., 1947: A contribution to the problem of development. *Quarterly Journal of the Royal Meteorological Society*, 73, 370-383.
- Trenberth, K. E., 1978: On the interpretation of the diagnostic quasi-geostrophic omega equation. *Monthly Weather Review*, 106, 131-137.
