<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
  <img src="docs/images/logo.svg" alt="SynopticCharts" width="460">
</picture>

SynopticCharts explains a forecast instead of only plotting it. It marks the features
that matter on each map, shows what drives the uncertainty, and reminds you of the
dynamics when you ask. It is written for experienced meteorologists.

![The app showing where air is made to rise and sink over the Northeast. The strongest area of rising air is outlined, and its values and a reminder card are beside the map.](docs/images/maps.png)

*The Christmas Eve 2026 storm in the 00 UTC GFS run of 22 December, 60 hours ahead. The time bar,
wind mixing and question below are from the same run.*

## Start

Needs Python 3.10 or later.

```bash
git clone https://github.com/krober10nd/SynopticCharts.git
cd SynopticCharts
pip install -e .
synoptic-charts
```

The app opens in your browser and runs only on your computer. Stop it with Control-C.

It prepares the latest run of each model first, then the three runs before, and shows how
far it has got. You can use any time as soon as its part of the time bar turns blue. What
you are looking at always goes first.

**It downloads a lot:** about 2.5 GB for the latest runs, 3.8 GB for the three before, and
2.5 GB more each time new runs come out while it is open. *Pause* stops it from preparing
more. Choosing a place adds about 300 MB for each ensemble run, to count its members; that is paced to
respect the server's limit and takes about ten minutes, nearest day first. Finished times are kept on disk, about 1.5 GB for all eight runs, and runs too old to
be offered are deleted.

## What the app does

![Moving through the storm with the time bar: rain and pressure over the Northeast from 24 to 84 hours](docs/images/time.gif)

**Time.** Drag along the bar, press play, or use the arrow keys.

**Place.** Pick a region, or type a town and choose a radius (400 km unless you change it). The
map centers there, and only features within that distance are picked out. Scroll or pinch to
zoom. Coast, lakes, borders and latitude and longitude are drawn at every scale; counties, rivers,
highways and then towns appear as you get closer.

**Days.** With a place chosen, a row of days shows the weather there: high and low, precipitation,
gusts, and an icon for whatever affects people most. Click a day and the map jumps to the hour
that matters, on the chart that explains it, with a few sentences on what is happening and why.
From there you can see how it changed from run to run, or ask what drives the uncertainty. The
words are assembled from the same numbers the charts draw; no language model is involved.

- **Official warnings** from the National Weather Service stand above the days, as issued. Click one to
  read it. If the service cannot be reached, it says so. Your chosen place is sent to weather.gov.
- **Agreement:** how many of the 31 ensemble members reach each hazard that day, and any hazard that
  a third of them have but the main run does not.
- **What followed similar forecasts:** for each hazard, how often it came true within 25 miles and
  6 hours after past forecasts like this
  one, the likely range, and how many separate storms that rests on. The closest dates are named. With fewer than
  10 storms it gives no rate and says so. GFS only, within 150 km of 20 Northeast airports.

**Maps.**

| Map | Shows |
| --- | --- |
| Surface | Sea-level pressure, highs and lows, 1000-500 mb thickness, recent precipitation; also the part that falls as snow or as freezing rain and sleet, and the temperature at 2 m |
| Wind mixing | How much of the wind aloft could reach the surface |
| Rising and sinking | Quasi-geostrophic forcing between 850 and 500 mb: green where the large-scale flow makes air rise, brown where it makes it sink. Split into vorticity advection that changes with height, and temperature advection |
| Q-vectors | The same forcing as one term, with its arrows, split across and along the isotherms |
| Waves at 500 mb | Absolute vorticity and its advection by the geostrophic wind, split into relative and planetary parts, for following troughs and shortwaves |
| Temperature advection | 850 mb |
| Frontogenesis | 850 mb, split into deformation and convergence |
| Severe thunderstorms | Where instability and wind shear overlap; also each alone, the turning of the low-level wind around a rotating storm (helicity), and inhibition. Ingredients only: no chance is given, since none has been scored yet |

- A line above each map says what to look for on it.
- The strongest examples on each map are outlined, with their values and what the other maps
  show there.
- "Remind me" opens a short card: what it shows, the equation, what to look for, and when it fails.
- Under that card, "Derivation, meaning and limits" opens a full document: the physics and math step by step, a worked
  example, what the app computes, and where it fails. They can be read here too:
  [surface](docs/theory/surface.md), [rising and sinking](docs/theory/ascent.md), [Q-vectors](docs/theory/q_vector.md),
  [waves at 500 mb](docs/theory/waves.md), [temperature advection](docs/theory/temperature_advection.md),
  [frontogenesis](docs/theory/frontogenesis.md), [wind mixing](docs/theory/mixing.md),
  [severe thunderstorms](docs/theory/severe.md).
- Tap anywhere for the low-level wind and stability profile.

![Wind mixing centered on Montauk, with the low-level temperature and wind profile there](docs/images/place.png)

**Discussion.** The latest forecast discussion of any of the 122 National Weather Service offices, read beside the charts. Choose an office on
the map or from the list. As you scroll, the sentence you are at is lit, and next to it comes the chart that shows what it speaks of, at the hours it
speaks of, with the feature marked: the shortwave, the low, the strongest gusts, the snow.

- **Run to run:** how that number or feature moved over the last four runs of the American and European models.
- **Ensemble members:** how far the 31 members differ on it, and how many are within what the text says. For a low or a trough, each member's own is a dot on the map.
- **Numbers in the text**, such as gusts of 45 to 50 mph, are set beside what the models have now. A difference is shown as one, not as a mistake.
- A sentence can touch several things. Buttons above the chart switch between them, and others open the same moment in Maps, Trend or Ask.
- Arrow keys go from sentence to sentence. Sections on aviation, seas, rivers and fire are shown, but most have no chart here, and it says so.
- Alaska, Hawaii, Guam and Puerto Rico are outside the charts, so only their text is shown.

The text is read by rule, with no language model, so a sentence can be misread. What it was taken to mean, and which hours, always stands above the chart.

**Radar.** The last hour of radar over the lower 48, then a forecast for 12 hours: the same echoes carried ahead, handed over
gradually to the High-Resolution Rapid Refresh (HRRR), NOAA's hourly 3 km model. It is half and half at 3 hours, and the HRRR alone from 8.

- Echo motion is measured from the radar and split in two: the model's steering wind, and
  propagation. The steering changes along the way; the propagation goes with the echo.
- Each main echo area says what moves it, how that will change, and whether past areas like it grew or faded.
- Echoes fade where they are unlikely to be there, so the picture grows paler with time. One soft cone shows how far off the
  chosen echo area may be. "Fade what is doubtful" turns the fading off.
- With a place chosen, it says when echoes would arrive or clear, with the chances over the 12 hours.
- Draw the echo motion, steering wind or propagation as arrows, and rising air, Q-vector forcing or
  frontogenesis as lines.
- **At the ground** shows what is left of the echoes after the fall, as rain, freezing rain, sleet or snow, now and ahead. Stripes mark
  echoes that dry air below probably evaporates first. Inside a dashed line, rain that begins has a 30% chance
  or more of turning to snow, sleet or freezing rain within 3 hours, as evaporation cools the air. "Weakest echo that lands" draws, in dBZ, how strong an echo must be to survive the fall.
- With a place chosen, it says when precipitation would reach the ground rather than only pass overhead, as what, and the chance of ice or snow, with how
  often such chances came true.
- Temperatures near the ground are the model's, corrected by the latest readings of some 2,000 airports.
- "An hour ago" shows how well the method did here in the last hour, against leaving the echoes in place.

![The ice storm of 6 February 2025 at the ground: snow over New York, sleet and freezing rain over Pennsylvania, rain to the south, and stripes where echoes probably evaporate first.](docs/images/ground.jpg)

It updates every 10 minutes while you look at it, and downloads nothing otherwise: about 85 MB at first, then
a few MB each time, and about 35 MB each hour when new model runs are out.

![Radar over the Northeast on Christmas Eve 2026, with numbered echo areas, their paths over 3 hours, and the chances at Glen Cove, 3 hours ahead.](docs/images/radar.jpg)

**Tropics.** Every tropical cyclone in the world now, with its wind in space and time by several models, and an intensity
model set against the numerical ones.

- **Wind** from three vortex models: Holland (1980), the same fitted to the reported radii in each quadrant, and Chavas, Lin and
  Emanuel (2015), built from the physics of the outer wind but too wide near the core. The last can also be set into the GFS. Beside them, the GFS and European
  models as they are. See the wind at any time, the strongest of the forecast, or when 34 kt first comes. Tap a place for its wind over time.
- **Strength** by Emanuel's two-equation model (2017): one for the wind, one for the moisture of the core. It follows the official track through the
  potential intensity, shear, cold water and land it meets, and runs again on each ensemble track. The official forecast, his full model (the Coupled
  Hurricane Intensity Prediction System, CHIPS), the GFS, the European model and the hurricane models are on the same chart.
- **Official forecasts** are public in these files only for the Atlantic and the eastern and central Pacific. Elsewhere the map follows the GFS track, with the strength from the intensity model.
- **Why they differ:** what heats and what holds back the storm hour by hour, which input matters most, and sliders to change shear,
  potential intensity, the ocean or the storm's present state.
- Maps of potential intensity and shear.

It looks again when a new run is out, while you have it open. With no storm anywhere it downloads next to nothing; with any, roughly 150 MB for each run.

![Hurricane Erin on 16 August 2025, two days ahead: its wind on the map, the official, American and European tracks with the ensemble's, and the intensity model against the other forecasts.](docs/images/tropics.jpg)

**Trend.** d(prog)/dt: the last nine runs of the American and European models and the American
ensemble mean, all valid at one time. The maps show the change since the previous or first run,
whether it was steady or back and forth, how it compares with the ensemble spread, and where the
two models differ. Start with wind, temperature and precipitation at the ground, drawn over the
pressure pattern, then look at the pattern aloft. Lows and troughs are followed from run to run, with their shift split into
timing, track and strength. "Where it began" follows the latest change back toward the analysis.
These are not prepared ahead: each forecast time takes a minute or two when you first open it,
and the time bar shows which are ready.

**Ask.** Type "What's driving the uncertainty in 925 mb wind near Montauk at 48 hours?" The
map outlines the earlier features that go with the ensemble spread, and says how much of it
they explain. Follow up with "what about rain?" or tap another place. Answers are computed
from the ensemble members; no language model is involved. When nothing stands out from chance,
it says so.

You can ask about the weather at the ground, as well as the pattern behind it: gusts, snow, freezing rain and sleet, temperature, instability and
severe thunderstorm potential, besides precipitation, 925 mb wind, 850 mb temperature, 500 mb height, sea-level pressure and precipitable water.
For gusts and thunderstorms it also counts the members that reach a level that matters.

![A question about 925 mb wind near Montauk. Sea-level pressure off New Jersey 12 hours earlier is outlined, and accounts for 33% of the spread.](docs/images/ask.png)

## Data

| Model | Used for | Reaches |
| --- | --- | --- |
| Global Forecast System (GFS) | Maps, Trend, charts, videos | 384 hours (120 in the app) |
| European Centre (ECMWF), open data | Maps, Trend, charts, videos | 240 hours (120 in the app) |
| Global Ensemble Forecast System (GEFS), 31 members | Ask, Trend | 120 hours |
| Multi-Radar Multi-Sensor mosaics (MRMS) | Radar | The last 2 hours |
| High-Resolution Rapid Refresh (HRRR) | Radar | 12 hours |
| Rapid Refresh (RAP) | Radar: the air below the echoes | 12 hours |
| Airport readings, from the Aviation Weather Center | Radar: temperature near the ground | Latest |
| Forecast discussions, from the National Weather Service | Discussion | Latest |
| Tropical cyclone forecast files, all basins | Tropics | 120 hours |

Regions: `CONUS` (the lower 48), `NORTHEAST`, `SOUTHEAST`, `MIDWEST`, `SOUTH_CENTRAL`, `WEST`.

## Commands

Everything in the app can also be scripted. Runs are given as `YYYYMMDDHH` in UTC.

```bash
# Explained maps, as one web page
synoptic-charts explain --model GFS --cycle 2026122200 --lead-time 48 --region NORTHEAST --output maps.html

# The question page
synoptic-charts ask --cycle 2026122200 --max-lead 84 --output ask.html

# Successive runs compared at one time
synoptic-charts trend --cycle 2026122200 --lead-time 60 --output trend.html

# The last hour of radar and the next twelve hours; add --time 202307260003 for a past case
synoptic-charts radar --place "Glen Cove, NY" --radius 400 --output radar.html

# Every tropical cyclone there is now, or a past one
synoptic-charts tropics --output tropics.html
synoptic-charts tropics --storm AL142024 --time 2024100712 --output milton.html

# Wind mixing against observed gusts, after a storm
synoptic-charts check --cycle 2026122200 --stations KISP KJFK KBDR --start 2026122400 --end 2026122512 --output check.html

# One chart as an image, with precipitation type for GFS
synoptic-charts chart --model GFS --cycle 2026122200 --lead-time 24 --region NORTHEAST --output chart.png

# Forecast videos: one model, or both side by side
synoptic-charts forecast-video --model GFS --cycle 2026122200 --region NORTHEAST --interval 6 --max-lead 72
synoptic-charts forecast-video --model compare --cycle 2026122200 --region NORTHEAST --interval 6 --max-lead 72
```

Videos also need `pip install -e ".[video]"` and the [ffmpeg](https://ffmpeg.org/download.html)
program. Add `--help` to any command for its options.

From Python:

```python
from datetime import datetime
from synoptic_charts import Config, create_chart

create_chart("GFS", datetime(2026, 12, 22), 24, region="NORTHEAST", output_path="chart.png",
             config=Config(default_dpi=300, mslp_contour_interval=2))
```

See the [configuration guide](docs/configuration.md) for settings and custom regions, and
[examples](examples/) for scripts.

## How far to trust it

The first three charts are redrawn every Monday, as new forecasts and airport reports join the record.
The others rest on past dates fixed in advance.

### Each day

**A day ahead, most of what is forecast happens nearby, and most of what happens was forecast.
Gusts of 50 kt are the exception: most of those forecasts are false alarms. About half of dangerous heat is missed.**

A forecast cannot be expected to match at one airport to the hour, so it is judged by its neighborhood:

- **Right:** some airport within 40 km (25 miles) reached the limit that day, or within 6 hours of it.
- **Caught:** the GFS reached the limit over land within the same distance and time of where it happened.
- **Limits:** gusts of 40 or 50 kt; 1 in of rain or snow in 24 hours; 0.01 in of ice; any thunder; a wind chill of −15°F or a heat index of 100°F.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/krober10nd/SynopticCharts/record/days-dark.svg">
  <img src="https://raw.githubusercontent.com/krober10nd/SynopticCharts/record/days-light.svg" alt="For eight hazards, how often each happened when the GFS day said so, and how often it was said when it happened, 1 and 4 days ahead, with the number of storms. Snow and cold are caught most often. Heat is right most often when said, but about half of it is missed. Gusts of 50 kt are right least often. Marks show the lower scores for an exact match." width="760">
</picture>

**A wider net raises every score, but luck does too. At 80 km and 12 hours, about half of thunderstorm forecasts would be right by luck.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/krober10nd/SynopticCharts/record/wider-dark.svg">
  <img src="https://raw.githubusercontent.com/krober10nd/SynopticCharts/record/wider-light.svg" alt="For eight hazards, both scores for an exact match, within 40 km and 6 hours, and within 80 km and 12 hours, with what luck alone would give. All rise as the net widens. The forecast stays well above luck, least so for thunderstorms." width="760">
</picture>

### Similar past forecasts

**The rates the app gives mostly hold up. Gusts of 40 kt have come more often than said.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/krober10nd/SynopticCharts/record/similar-dark.svg">
  <img src="https://raw.githubusercontent.com/krober10nd/SynopticCharts/record/similar-light.svg" alt="For seven hazards, the rate the app would give against how often the hazard then happened. Most points lie near the diagonal. Those for 40 kt gusts lie above it." width="760">
</picture>

The record gains every new day, so the app's sample grows by itself: it looks for new days once a day while it is open.
Each claim in the app gives its number of storms and the date its record runs to.

### Radar

**The blend is best out to 6 hours, then no better than the HRRR. High chances are too high later on, and sooner for heavy echoes.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/trust-radar-dark.svg">
  <img src="docs/images/trust-radar-light.svg" alt="Left: overlap with observed echoes from 1 to 12 hours for the blend, carried echoes and the HRRR; the blend is highest until it meets the HRRR at 8 hours. Right: chances said against how often they came true for 20 and 35 dBZ." width="760">
</picture>

**The air below tells which echoes land much better than their strength does. Freezing rain itself was too rare to judge.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/trust-ground-dark.svg">
  <img src="docs/images/trust-ground-light.svg" alt="Left: share of right calls on whether an echo reaches the ground, now to 6 hours ahead. At the airport itself the app goes from 83 to 70 percent and echo strength alone from 72 to 62; within 40 km and an hour, 97 to 91 against 91 to 84. Right: chances said against how often they came true, close to the diagonal." width="760">
</picture>

**When rain could turn to ice or snow, a chance of 30% or more finds about half of the cases, and about half of these calls come true.
The first version found a fifth. Airport readings add a little; they mostly cut false calls of freezing rain, which stay too common.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/trust-ice-dark.svg">
  <img src="docs/images/trust-ice-light.svg" alt="Left: chances of ice or snow said against how often they came true, close to the diagonal. Right: calls of 30 percent or more came true 49 percent of the time and found 54 percent of cases, against 43 and 21 percent for the first version's yes or no." width="760">
</picture>

### Trends

**Do not extend a trend: that made both models worse at every range tested. From three days out, part of the last change is usually undone.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/trust-trends-dark.svg">
  <img src="docs/images/trust-trends-light.svg" alt="For three fields and both models: extending the last change raises the error by 10 to 34 percent at every range, and the share of the last change that carries on is below zero from 72 hours." width="760">
</picture>

### Tropical cyclones

**The intensity model beats Emanuel's full model in most oceans, but not the official forecast. Go by the official one where it exists.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/trust-tropics-dark.svg">
  <img src="docs/images/trust-tropics-light.svg" alt="Average error in strongest wind from 12 to 120 hours. In all oceans the intensity model rises from 8 to 22 kt, below CHIPS, 10 to 26 kt, and no change, 9 to 37 kt. In American waters the official forecast is best, 5 to 16 kt, then HAFS-A, then the intensity model." width="760">
</picture>

CHIPS is Emanuel's Coupled Hurricane Intensity Prediction System. HAFS-A is the American Hurricane Analysis and Forecast System.

**The wind now is drawn well by Holland's vortex fitted to the reported radii. Days ahead, how far the wind reaches is no better than today's radii left unchanged, and the GFS is closer from two days on.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/trust-radii-dark.svg">
  <img src="docs/images/trust-radii-light.svg" alt="Average error in the reach of 34 kt wind from 24 to 120 hours. In all oceans this app rises from 52 to 93 km, and no change from 47 to 92 km. In American waters this app rises from 41 to 86 km, no change from 40 to 88 km, the GFS from 42 to 48 km, and the official forecast from 27 to 38 km." width="760">
</picture>

| Radii now, average error | 50 kt | 64 kt | Width at 64 kt |
|---|---|---|---|
| Holland, fitted to the 34 kt radii | 21 km | 16 km | 9% too wide |
| Holland (1980) | 24 km | 20 km | 30% too wide |
| Chavas, Lin and Emanuel (2015) | 30 km | 34 km | 74% too wide |

58 storms at 50 kt and 42 at 64 kt, all in American waters.

### Wind mixing

**Better than the GFS gust with 50 kt or more aloft, worse with less. A fixed share of the wind aloft does nearly as well.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/trust-wind-dark.svg">
  <img src="docs/images/trust-wind-light.svg" alt="Average gust error of wind mixing, the GFS gust and a fixed 56 percent of the wind aloft, over eight storms together, by strength of the wind aloft, and storm by storm." width="760">
</picture>

<details>
<summary><b>What the charts do not show</b></summary>

- **Days.** Airports in one storm are not separate cases, so storms are counted, as separate runs of dates.
  The 40 km around an
  airport holds from none to many others, so the net is tighter around Portland and Binghamton than New York. Only airports within
  300 m of its height count, and only those that report peak winds.
  Precipitation type comes from the wet-bulb profile (Bourgouin 2000). Snow depth assumes 10 to 1. Levels for wind,
  cold and heat are general ones, not the local National Weather Service criteria. A day ahead, typical errors are
  3.6°F for highs, which run 2.7°F too cold, 3°F for lows, and 7 kt for gusts of 25 kt or more.
  Of 40 kt gusts that come with thunder, about 1 in 5 are caught a day ahead; without thunder, nearly 2 in 3. The European model's days are not scored.
- **Similar past forecasts.** Northeast only, all 20 airports together, and version 16 of the GFS only. Version 17, planned for
  late 2027, will need a record of its own; the weekly update stops if the files change. For 50 kt gusts matching did no
  better than the plain rate, so the app gives none. Gusts have run about 1.5 kt higher against the GFS since early 2024,
  cause unknown; ranges were widened for that after the test, and the neighborhood came later still,
  so only storms since 22 December 2026 check them fairly.
- **Members.** Counts are not calibrated chances: members of one model agree with each other more than with the weather.
  Their gusts are seen only every 6 hours.
- **Trends.** Forecasts that jumped more from run to run did tend to have larger errors.
- **Radar.** Composite reflectivity aloft does not always reach the ground.
- **Tropics.** 780 forecasts of 220 storms from 2021 to 2023 chose four settings; 983 forecasts of 267 later storms scored them, once. Truth is the wind analyzed at the time, not
  the later best track. The intensity model still runs a few kt too weak, by about 5 kt in storms that start at 96 kt or more; as published it was 24 kt too weak in those after two days.
  The comparison flatters it a little: it uses the newest GFS run and official track, which CHIPS does not have in time. In the North Indian Ocean there were only 11 storms, too few to judge.
  The ocean below the surface is the usual one for the month (World Ocean Atlas 2023), so warm and cold eddies are missed. Drag over land is doubled so that storms weaken inland as observed.
  The potential intensity matches the tcpyPI package.
- **Wind radii.** Tested on the same storms, with the same split. Reported radii are estimates, good to about 20 to 40% where no aircraft flies. Outside American waters
  the files held no complete 50 or 64 kt radii for the later storms, so there only the reach of 34 kt could be scored. Missing ones are drawn at their usual share of the 34 kt radius, 45% and 22%.
  Size ahead is scored only where 34 kt radii were still being reported. Vortex winds are for open water.
- **Discussion.** An office's own area is taken as 200 km around its town, not its true boundary. Areas named in the text are circles. "Stronger parts of the
  area" is the 90th percentile. The ensemble has a time every 12 hours, so its numbers are for the nearest one.
- **Severe thunderstorms.** Not scored yet. The rules are fixed in [evaluation/severe.py](evaluation/severe.py): against storm reports within 40 km,
  fitted on 2021 to 2024 and scored on 2025 and 2026. Instability and inhibition are the model's own; shear, storm motion and helicity are worked out here.
- **Uncertainty drivers.** Association between ensemble members, not proof of cause, and a straight-line
  estimate. The share explained is tested on members left out of the search.
- **Dynamics.** Written here in NumPy and SciPy, and tested for second-order accuracy against exact solutions on the sphere.

</details>

The numbers behind the charts: [days and similar forecasts](https://github.com/krober10nd/SynopticCharts/blob/record/scores.txt),
[radar](evaluation/scores/radar.txt), [trends](evaluation/scores/trends.txt), [tropical cyclones](evaluation/scores/cyclones.txt), [wind mixing](evaluation/scores/storms.txt).
How each was scored is in [evaluation](evaluation/).

## If something fails

- **Data not found:** the newest run may not be published yet. Try the one before.
- **Odd or broken data, or too little disk space:** delete the cache, `~/.synoptic_charts/cache`.

## Development

```bash
pip install -e ".[dev]"
pytest              # offline
pytest -m network   # also downloads real forecasts
```

Plans are in the [roadmap](docs/ROADMAP.md), and past work, branch by branch, in the
[changelog](CHANGELOG.md). The documents in `docs/theory` are built: change the
text in `docs/theory/source`, where equations are in LaTeX, and run `docs/make_theory.py`
(needs [pandoc](https://pandoc.org) 3 and LaTeX) to rebuild them. `docs/make_images.py` remakes the pictures of the app (or start the "pictures" workflow on GitHub), and
`docs/make_charts.py` the charts.

Data access is by [Herbie](https://github.com/blaylockbk/Herbie) and NOAA's grib filter.
Tropical cyclone forecasts come from NCAR's [Tropical Cyclone Guidance Project](https://hurricanes.ral.ucar.edu/) and the National Hurricane Center.
Airport reports come from the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/),
and places from [Natural Earth](https://www.naturalearthdata.com/) and the U.S. Census Bureau.
MIT License.
