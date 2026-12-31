<!-- Built by docs/make_theory.py from source/q_vector.md: change the text there. 89143ed1dec20532 -->

# Q-vectors: the same forcing as one term

The arrows show how the geostrophic flow, by itself, is changing the temperature gradient. Where they come together (green) air is made to rise, and where they spread apart (brown) it is made to sink.

> **In one sentence:** Q is the rate at which geostrophic motion changes the temperature gradient of a moving parcel, and air rises where Q converges.

## What the chart is for

[Rising and sinking](ascent.md) splits the forcing into vorticity and temperature advection. Those parts partly cancel, and their shares depend on the mean wind. Q-vectors remove both problems. There is one term, it is the same for every observer, and it can be judged at a single level. They also say *what kind* of forcing it is: a front tightening, or a wave moving through.

## Symbols

| Symbol | Meaning |
| --- | --- |
| **V**<sub>g</sub> = (*u*<sub>g</sub>,*v*<sub>g</sub>) | geostrophic wind |
| **V**<sub>a</sub> = (*u*<sub>a</sub>,*v*<sub>a</sub>) | ageostrophic wind, the part left over |
| *D*<sub>g</sub>/*Dt* | rate of change following the geostrophic wind |
| *σ* | static stability, about 2 × 10⁻⁶ m² s⁻² Pa⁻² |
| *ω* | vertical motion in pressure; negative is rising |
| **Q** | the Q-vector, in m² kg⁻¹ s⁻¹ |

## The idea

Thermal wind balance ties shear to temperature gradient:

![f₀(∂v_g/∂p) = −(R/p)(∂T/∂x),  f₀(∂u_g/∂p) = (R/p)(∂T/∂y)  (1)](images/equations/q_vector-01.svg)

Follow a parcel moving with the geostrophic wind and ask how each side of the first relation changes. **The geostrophic flow changes the two sides by equal and opposite amounts.** It destroys the very balance that defines it. The ageostrophic circulation, vertical motion included, exists to repair that, and Q measures how much there is to repair.

## Step 1: the temperature side

Without heating, the temperature equation is

![(D_gT/Dt) = (σp/R) ω](images/equations/q_vector-02.svg)

Differentiate it in *x*. The derivative also acts on the wind that does the carrying, which leaves an extra term:

![(D_g/Dt)((R/p)(∂T/∂x)) = −(R/p)(∂V_g/∂x) · ∇T (Q_1) + σ(∂ω/∂x)  (2)](images/equations/q_vector-03.svg)

That extra term is *Q*₁. Doing the same in *y* gives *Q*₂:

![Q = −(R/p)((∂V_g/∂x) · ∇T, (∂V_g/∂y) · ∇T)  (3)](images/equations/q_vector-04.svg)

So **Q is the rate of change of (*R*/*p*)∇*T* following the geostrophic wind, when nothing else acts.**

## Step 2: the wind side

The momentum equation for *v*<sub>g</sub> is

![(D_gv_g/Dt) = −f₀u_a − βy u_g](images/equations/q_vector-05.svg)

Multiply by *f*₀ and differentiate in pressure. The derivative again acts on the carrying wind, and gives *f*₀ (∂**V**<sub>g</sub>/∂*p*) · ∇*v*<sub>g</sub>. Replace the shear by the temperature gradient using equation 1, and use ∂*v*<sub>g</sub>/∂*y* = −∂*u*<sub>g</sub>/∂*x*:

![f₀(∂V_g/∂p) · ∇v_g = (R/p)((∂T/∂y)(∂v_g/∂x)+(∂T/∂x)(∂u_g/∂x)) = −Q₁](images/equations/q_vector-06.svg)

The same quantity appears. Moved to the right-hand side:

![(D_g/Dt)(f₀(∂v_g/∂p)) = Q₁ − f₀²(∂u_a/∂p) − f₀βy(∂u_g/∂p)  (4)](images/equations/q_vector-07.svg)

Equation 1 says *f*₀ ∂*v*<sub>g</sub>/∂*p* must stay equal to *minus* (*R*/*p*) ∂*T*/∂*x*. But Q raises both of them. That is the equal and opposite effect, and why a factor of two is about to appear.

## Step 3: insist on balance

Setting equation 4 equal to minus equation 2:

![σ(∂ω/∂x) − f₀²(∂u_a/∂p) − f₀βy(∂u_g/∂p) = −2Q₁  (5)](images/equations/q_vector-08.svg)

and likewise in *y* with *ω*, *v*<sub>a</sub>, *v*<sub>g</sub> and *Q*₂. Take the divergence of the pair. Continuity, ∇ · **V**<sub>a</sub> = −∂*ω*/∂*p*, removes the ageostrophic wind:

![(σ∇²+f₀²(∂²/∂p²))ω = −2∇ · Q + f₀β(∂v_g/∂p)  (6)](images/equations/q_vector-09.svg)

This is the omega equation again, with the same left side as in [Rising and sinking](ascent.md). **The map's color is −2∇ · **Q**.** The operator on the left reverses sign, so convergence of Q means rising air.

The last term is the planetary part, which Q does not contain. It is small in short waves. *Rising and sinking* includes it, and that is the only difference between the two maps.

## What an arrow means

**By eye** (Sanders and Hoskins 1990). Point the *x*′ axis along the isotherms with cold air on the left. Then ∂*T*/∂*x*′ = 0 and equation 3 becomes

![Q = −(R/p)|∇T| k × (∂V_g/∂x′)  (7)](images/equations/q_vector-10.svg)

Walk along an isotherm with cold air on your left. Note how the geostrophic wind *changes*, then turn that change 90° to the right. That is the direction of Q.

- **Through a trough**, the wind turns from northwesterly to southwesterly. The change points north, so Q points east, downstream. Through a ridge Q points west. They meet between the trough and the ridge downstream, and air rises there.
- **At a jet entrance**, the wind strengthens downstream. The change points along the flow, so Q points to the right, toward the warm air. Air rises on the warm side and sinks on the cold side. At the exit it is the reverse.

**Relative to the isotherms.** Split Q into a part across them and a part along them:

![Q = Q_n + Q_s,  Q_n = ((Q · ∇T/(|∇T|²)))∇T](images/equations/q_vector-11.svg)

- **Across, **Q**<sub>n</sub>**, changes the *strength* of the gradient: **Q** · ∇*T* > 0 is geostrophic frontogenesis. Its divergence gives long pairs of rising and sinking air lying along fronts.
- **Along, **Q**<sub>s</sub>**, changes the *direction* of the gradient, turning the isotherms. Its divergence gives broader cells, at the scale of the wave itself.

The map's buttons *Across-isotherm* and *Along-isotherm* are the forcing from each (Keyser and others 1992).

## A worked example

Use the wave of [Rising and sinking](ascent.md): 2500 km long at 45°N, with 30 m s⁻¹ and a 90 m amplitude at 500 mb, and 10 m s⁻¹ and 50 m at 850 mb, one eighth of a wavelength farther east. The flow varies only in *x*, apart from the uniform westerlies, so *Q*₂ = 0 and

![Q₁ = (f₀S/Δp) (∂v̄_g/∂x),  − 2(∂Q₁/∂x) = (gk³S/Δp) (a₅+a₈)](images/equations/q_vector-12.svg)

Here *S* is the 20 m s⁻¹ of shear, *v̄*<sub>g</sub> the mean northward wind of the layer, and *a*₅ and *a*₈ the height amplitudes times the sine of the phase east of each trough. Q follows the vorticity of the wave, so it points east at the trough and west at the ridge.

The forcing grows with the **shear**, with the **amplitude**, and with the **cube of the wavenumber**. Halving the wavelength at the same amplitude gives eight times the forcing, which is why small shortwaves in strong flow deserve attention.

Where the total peaks, 754 km east of the 500 mb trough, in 10⁻¹⁸ m kg⁻¹ s⁻¹: 11.6 from the Q-vectors and −0.5 from the planetary part, so 11.1 in all. That is the same total as from vorticity and temperature advection.

![Map of the example wave: arrows point east through the trough and west through the ridge, and meet over green rising air between them](images/q_vector.svg)

*The example wave through the app's own function. Solid: mean height of the layer. Dashed: its temperature. Arrows meet over rising air, and part over sinking air behind the trough.*

## What the app computes

- **Inputs** are heights at 850 and 500 mb. The wind is the mean geostrophic wind of the layer, and *RT*/*p* comes from the thickness, so equation 1 holds exactly. Where the ground is high the layer is 700 to 500 mb, blended in between surface pressures of 890 and 850 hPa.
- **Smoothing** of about 150 km comes before any derivative.
- **On the sphere**, the velocity gradients include the turning of north and east.
- **Arrows** are scaled to about the longest on the map, so compare their lengths within one map and not between maps.
- **Outlines** mark peaks of 4 × 10⁻¹⁸ or more; the color scale ends at 25.

The tests hold this map and *Rising and sinking* to each other. Because equation 6 is an identity, they must agree up to the planetary part and the change of *f* with latitude.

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
