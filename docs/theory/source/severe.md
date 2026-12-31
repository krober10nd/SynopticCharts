# Severe thunderstorms

The map shows where unstable air and strong wind shear overlap. The first view multiplies the two. The others show each ingredient alone: instability, shear, the turning of the low-level wind, and inhibition.

> **In one sentence:** instability gives the updraft its strength, shear keeps the updraft apart from its own rain and gives it something to rotate, and neither starts a storm.

## What the chart is for

A thunderstorm needs moisture, instability and lift. To last for hours and turn severe it also needs shear. The large-scale maps tell you about lift. This one tells you what a storm would become if lift arrives. Read it together with the maps of rising air and frontogenesis, never alone.

## Symbols

| Symbol | Meaning |
| --- | --- |
| $B$ | buoyancy of the rising parcel |
| $T_v$ | virtual temperature |
| $z_f$, $z_e$ | levels where the parcel becomes, and stops being, warmer than its surroundings |
| $w$ | vertical velocity |
| $\mathbf{V}$, $\mathbf{C}$ | wind, and motion of the storm |
| $\boldsymbol{\omega}_h$ | horizontal vorticity of the environment |
| $\zeta$ | vertical vorticity |
| $H$ | storm-relative helicity |

## How strong the updraft could be

Leave out drag, mixing and the pressure field of the storm. The vertical momentum equation of a parcel is then

```math
\frac{dw}{dt} = w\frac{dw}{dz} = \frac{d}{dz}\left(\frac{w^2}{2}\right) = B, \qquad B = g\,\frac{T_{v,\text{parcel}}-T_v}{T_v} \qquad (1)
```

Integrate from the level where the parcel becomes buoyant to the level where it stops. The integral of buoyancy is the convective available potential energy, CAPE:

```math
\mathrm{CAPE} = \int_{z_f}^{z_e} B\,dz, \qquad w_\text{max} = \sqrt{2\,\mathrm{CAPE}} \qquad (2)
```

Real updrafts reach perhaps half of that. Below $z_f$ the same integral is negative. Its size is the inhibition, and lift or heating has to overcome it before anything happens.

## Why shear matters

**It separates updraft and rain.** Without shear, rain falls back through the updraft and kills it within an hour. With shear, the rain falls downstream, and the updraft goes on.

**It brings rotation.** A wind that changes with height has horizontal vorticity,

```math
\boldsymbol{\omega}_h = \mathbf{k}\times\frac{\partial\mathbf{V}}{\partial z} = \left(-\frac{\partial v}{\partial z},\ \frac{\partial u}{\partial z}\right) \qquad (3)
```

and an updraft tilts it into the vertical. To first order

```math
\frac{\partial\zeta}{\partial t} \approx \boldsymbol{\omega}_h\cdot\nabla_h w \qquad (4)
```

Look at a single updraft in westerly shear. The vorticity $\boldsymbol{\omega}_h$ points north, so $\zeta$ grows on the south side, where $w$ increases northward, and becomes negative on the north side. The result is a pair of vortices on the flanks, with the updraft between them. Each vortex lowers the pressure at mid-level and lifts new air beneath it. That is how a storm splits, and why the halves move off to the right and left of the shear.

For the *updraft itself* to rotate, the inflow has to carry vorticity along its own direction, so that vorticity and updraft are fed in together.

## Helicity

That streamwise part, summed over the inflow layer, is the storm-relative helicity:

```math
H = \int_0^{h} \left(\mathbf{V}-\mathbf{C}\right)\cdot\boldsymbol{\omega}_h\,dz \allowbreak = -\int_0^{h}\mathbf{k}\cdot\left[\left(\mathbf{V}-\mathbf{C}\right)\times\frac{\partial\mathbf{V}}{\partial z}\right]dz \qquad (5)
```

**It is an area.** Draw the wind vectors at each height from one origin and join their tips: that is the hodograph. In equation 5, the cross product of the relative wind with a small step along the hodograph is twice the triangle between them. So $H$ is twice the area swept out around the storm motion, positive when the wind turns clockwise with height.

Two consequences are worth remembering:

- It depends on $\mathbf{C}$. The same wind profile gives a storm that moves to the right more helicity than one that moves with the mean wind.
- A straight hodograph has none for a storm that moves on the line, but has some for one that leaves it. Moving off the hodograph is what turns crosswise vorticity into streamwise.

## The storm motion

The storm is not there yet, so its motion has to be assumed. Bunkers and others (2000) found that rotating storms move with the mean wind of the lowest 6 km, plus 7.5 m s⁻¹ to the right of the shear:

```math
\mathbf{C} = \bar{\mathbf{V}}_{0-6} + 7.5\ \text{m s}^{-1}\;\frac{\Delta\mathbf{V}\times\mathbf{k}}{\left|\Delta\mathbf{V}\right|} \qquad (6)
```

Here $\Delta\mathbf{V}$ is the mean wind from 5.5 to 6 km less that of the lowest 500 m.

## A worked example

**Example.** A spring afternoon has 2000 J/kg of instability. The wind is from 160° at 12 kt near the ground, 200° at 34 kt at 1 km, 235° at 42 kt at 3 km and 250° at 60 kt at 6 km.

*Updraft.* Equation 2 gives $\sqrt{2\times2000}$, or 63 m s⁻¹.

*Shear.* The vector change of wind from the ground to 6 km is 61 kt, or 31.5 m s⁻¹. That is a horizontal vorticity of about 5.2 × 10⁻³ s⁻¹, some fifty times the Coriolis parameter. Over the lowest kilometer it is 26 kt.

*Storm motion.* Equation 6 gives a storm from 252° at 33 kt.

*Helicity.* 347 m² s⁻² below 3 km, of which 246 m² s⁻² lies below 1 km. So most of the turning is near the ground, which is the pattern of concern for tornadoes.

*The product.* $\sqrt{2\,\mathrm{CAPE}}\times\text{shear} = 1991$ m² s⁻².

*Sensitivity.* Drier air near the ground that leaves 500 J/kg would halve it, to 995 m² s⁻². The shear of a strong system is usually forecast well. The instability is not.

![Left: hodograph of the example, with the area swept out below 3 km around the storm motion shaded. Right: the product of instability and shear, with the example at 2000 J/kg and 61 kt](images/severe.svg)

*Left: twice the shaded area is the helicity below 3 km. Right: the same product comes from much instability with little shear, or the reverse, so look at both.*

## What the app computes

- **Instability and inhibition** are the model's own, for the most unstable air in the lowest 180 mb. That includes storms fed from above a cool surface layer. The European open data have no inhibition.
- **The wind** is put on steps of 250 m above ground, straight between the model's levels. Shear, storm motion and helicity are worked out here from that. The levels at 450, 400 and 350 mb are used so that 6 km is reached over high ground. Where the profile ends too low, nothing is drawn.
- **Outlines** mark where the product is at least 300 m² s⁻² and half of its peak, with at least 250 J/kg.
- **The day at a place** takes the strongest overlap within 40 km, since storms do not form at a point.

## Reading the map

1. **Start with the overlap**, then switch to *Instability* and *Shear to 6 km* to see which one limits it.
2. **Look for lift** arriving there: a front, a trough with rising air ahead of it, an old outflow boundary.
3. **Check the inhibition.** None by morning often means early, messy storms. Strong inhibition with strong lift late in the day means few storms, but bad ones.
4. **Compare the arrows with the front.** Shear along the front favors lines. Shear across it lets storms stay apart and rotate.
5. **For tornadoes**, look at shear and helicity below 1 km, and at how moist the air near the ground is.

As rough guides from collections of observed storms, 25 to 40 kt over 6 km supports organized clusters and lines, and 40 kt or more favors rotating storms. Helicity below 3 km above about 150 m² s⁻² is common with those that rotate. None is a threshold in the atmosphere.

## Where it fails

- **It is not a chance of storms.** Most places with both ingredients stay dry. The map has not been scored against storm reports yet. Until it is, the app gives no probability.
- **Moisture near the ground.** One degree in the surface dew point can change the instability by several hundred J/kg.
- **Cool-season storms.** With strong shear, damaging wind and tornadoes happen with under 500 J/kg, often in thin lines that a global model does not resolve.
- **Convection in the model.** Where the model has already made storms, it has used up the instability and disturbed the wind. Look at the hours before.
- **The assumed storm.** Lines, storms on boundaries and storms over mountains do not move as equation 6 says, so their helicity is different.

## Further reading

- Weisman, M. L., and J. B. Klemp, 1982: The dependence of numerically simulated convective storms on vertical wind shear and buoyancy. *Monthly Weather Review*, 110, 504-520.
- Davies-Jones, R., 1984: Streamwise vorticity: the origin of updraft rotation in supercell storms. *Journal of the Atmospheric Sciences*, 41, 2991-3006.
- Bunkers, M. J., and others, 2000: Predicting supercell motion using a new hodograph technique. *Weather and Forecasting*, 15, 61-79.
- Thompson, R. L., and others, 2003: Close proximity soundings within supercell environments obtained from the Rapid Update Cycle. *Weather and Forecasting*, 18, 1243-1261.
