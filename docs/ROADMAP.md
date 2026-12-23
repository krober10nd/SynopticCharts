> # ⚠️ DRAFT ⚠️

# SynopticCharts roadmap

**Keith Roberts, K Coastal LLC. Created December 22, 2026.**

## Purpose

Explain a forecast, show what drives its uncertainty, and teach the dynamics
behind both. Viewing charts is the means, not the product.

## Principles

1. **Our own numerics.** Diagnostics are written here in NumPy and SciPy, without
   MetPy. Each is verified against analytic fields on the sphere, with the order
   of accuracy checked by grid refinement.
2. **Terms, not just totals.** A diagnostic returns each term of its equation, so
   the map can show which one is doing the work.
3. **Named features.** Uncertainty is traced to a feature such as "the shortwave
   over Alberta", not to an abstract statistical mode.
4. **Every statement is traceable.** Text links to the field, level, time and place
   that support it. "Not testable with this data" is a valid answer.

## Teaching

The same page serves three depths. The expert view stays uncluttered.

| Depth | What the reader sees |
| --- | --- |
| Read | The annotated map and a one-line reason for each feature |
| Why | The equation, a map of each term, the assumptions, and when they fail |
| Try | An idealized case with controls, such as the tilt between a surface low and its upper trough, using the same code as the real map |

Two practice modes use real cases:

- **Predict, then reveal.** Mark where you expect ascent or deepening before the
  diagnostic is shown.
- **Look back.** Compare what the ensemble said would matter with what happened.

A diagnostic is not finished until it has its lesson: equation, terms, how to read
it, common misreadings, and an idealized case.

## Pull requests

1. **Foundation.** Packaging, pressure centers, accumulated precipitation,
   removal of MetPy, tests.
2. **Dynamics core and first lessons.** Spherical derivatives, vorticity and its
   advection, Q-vectors, frontogenesis. Lessons ship with them.
3. **Features.** Jets, troughs, fronts and moisture plumes, with outlines,
   strength and tracks.
4. **Uncertainty drivers.** Ensemble spread and sensitivity to a physical target
   the user picks. Includes significance testing, and flags cases where a linear
   estimate is unsafe. Local drivers, such as how far a low-level jet mixes down,
   are assessed separately from upstream ones.
5. **Forecast discussion reader.** Splits a National Weather Service discussion
   into claims, each marked supported, contradicted or not testable.
6. **Briefing page.** The interactive page that joins all of this.

---

*DRAFT. Keith Roberts, K Coastal LLC. Created December 22, 2026.*
