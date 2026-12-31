# SynopticCharts roadmap

## Purpose

Explain a forecast and show what drives its uncertainty, for experienced
meteorologists. Viewing charts is the means, not the product.

The weather that matters most is the weather that affects people: high wind, extreme
heat and cold, heavy precipitation in all forms (rain, snow, sleet and freezing rain),
and severe thunderstorms. Work on the pattern aloft is there to explain these.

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

## Reminders

Each diagnostic carries a short reminder of the basics, closed by default and
opened from the map. It is a memory aid for people who know the subject, not a
course. It fits on one small card:

- **Shows:** what the field means, in a sentence.
- **Equation:** the form used here, with sign convention and units.
- **Look for:** the pattern that matters on this map.
- **Careful:** when the assumptions fail.

Next to the card, the viewer marks the clearest example of the concept on the
chart being read, with an outline and its measured values. If nothing on the
chart is strong enough, it says so.

Behind the card of every map in the Maps view is a full document, for when the short form is not
enough: the derivation, what each term means, a worked example, what the app computes, how to read
the map and where it fails. The text is in [docs/theory](theory), readable in any viewer. The numbers in it are checked
against the app's own functions by the tests. Later: the same for Trend, Radar and Tropics.

## Steps

What each past pull request did is in the [changelog](../CHANGELOG.md).

1. **Foundation** (done). Packaging, pressure centers, accumulated precipitation,
   removal of MetPy, tests.
2. **Dynamics core** (done). Spherical derivatives, and quasi-geostrophic forcing for rising
   and sinking air in both its traditional and Q-vector forms, which the tests hold to each
   other; absolute vorticity at 500 mb; frontogenesis; each with its reminder card. Later:
   solve for the vertical motion itself, with the model's stability.
3. **Features.** Jets, troughs, fronts and moisture plumes, with outlines,
   strength and tracks.
4. **Ask what drives the uncertainty** (done). A question box on the map. Name a
   variable, place and time; the page finds the earlier features that go with the
   ensemble spread, outlines them, and says how much they explain when tested on
   members left out. The hazards themselves can be asked about: gusts, snow, ice, temperature at the ground and severe
   thunderstorm potential. The box only reads the question. Every statement about the
   weather is computed. Later: the European ensemble.
5. **Wind mixing** (done). How much of a low-level jet could reach the surface. Tap a place for
   its profile. Scored on past storms with `evaluation/storms.py`: ahead of the GFS gust
   with a strong jet, behind it with a modest one, and barely ahead of a fixed 56% of the
   jet. Later: a method that clearly beats both, scored on fresh storms.
6. **Trend: d(prog)/dt.** Successive runs at one valid time, split into timing, track and
   strength, set against the ensemble spread and the other model, and followed back toward
   the analysis. Scored on past forecasts with `evaluation/trends.py`: extending a
   trend makes the forecast worse, but jumpiness hints at error. Later: scores for wind, temperature and precipitation at the ground.
7. **Impacts.** Where and when a forecast reaches levels that affect people, for each hazard above,
   how many ensemble members agree, and which feature is behind it. Now: each day
   at a place, with an icon, a blurb, the chart behind it, official warnings and how many ensemble
   members agree; and wind, temperature and
   precipitation at the ground in Trend. Each day is set against similar
   past forecasts since 2021, with the number of storms (`evaluation/past.py`, `evaluation/similar.py`), and that
   record grows every week. Missing: the European
   model and places outside the Northeast in that record, and rare storms before 2021.
   **Severe thunderstorms**: a map of instability, shear, helicity and inhibition, and words for the day at a place. Next: run
   `evaluation/severe.py`, whose rules are fixed, and give a chance only if it beats the usual rate and instability alone.
   Later: the HRRR's own storms for the first day.
8. **Forecast discussion reader** (done). Every office's latest discussion, split into sections and sentences, each tied by
   rule to a chart, its hours, a place and a marked feature, with the change over the last runs and the spread of the members. Numbers in
   the text are set beside the models'. Later: true office boundaries; a chart of the upper jet and one of moisture, which discussions often speak of;
   how the discussion itself changed since the one before; and a score of how often sentences are read rightly,
   judged by hand. Begun as an experiment in evaluation/reading.py, which also compares the rules
   with small language models: on the first 40 sentences the subject was right in 34 and the time in 9 of 21, and the rules for time have since been mended.
   evaluation/discussions.py saves every discussion twice a week, as text to train a small model with.
9. **Radar.** The latest echoes, carried ahead by their measured motion and the changing steering wind, and handed over to
   the HRRR out to 12 hours. Doubtful echoes fade. Scored on past dates with `evaluation/radar.py`: the blend beats both
   of its parts to 6 hours. Growth and decay are the main error left. What lands, and as what, comes from the air below the echoes
   and the lowest beam, scored against airport reports with `evaluation/ground.py`. Airport readings correct the
   air near the ground. Later: echo tops and lightning for growth.
10. **Tropics.** Every tropical cyclone, with winds from vortex and numerical models and Emanuel's intensity model, compared and explained. Its settings were chosen on 220 storms
   and scored on 267 later ones. Wind radii were scored too: good now, but no better than unchanged radii days ahead.
   Next: take the change in size from the GFS, which was closer from two days on; the present ocean in place of the usual one;
   and chances of 34, 50 and 64 kt at a place from the ensemble tracks. Later: slowing of the wind over land, and storm surge.
11. **The app.** One window for all of this, opened with `synoptic-charts`. In place:
   maps, radar, tropical cyclones, marked examples, reminders, trends, questions, a time bar over runs prepared ahead,
   zoom over a base map, maps centered on a place, and forecast discussions. To come:
   feature tracks inside it.
