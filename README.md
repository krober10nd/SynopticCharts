<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
  <img src="docs/images/logo.svg" alt="SynopticCharts" width="460">
</picture>

SynopticCharts explains a forecast instead of only plotting it. It marks the features
that matter on each map, shows what drives the uncertainty, and reminds you of the
dynamics when you ask. It is written for experienced meteorologists.

![The app showing Q-vector forcing over the Northeast. The strongest area of forced ascent is outlined, and its values and a reminder card are beside the map.](docs/images/maps.png)

*The Christmas Eve 2026 storm in the 00 UTC GFS run of 22 December, 60 hours ahead. All
pictures here are from that run.*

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

**It downloads a lot:** about 1.6 GB for the latest runs, 3.2 GB for the three before, and
1.6 GB more each time new runs come out while it is open. *Pause* stops it from preparing
more. Choosing a place adds about 300 MB for each ensemble run, to count its members; that is paced to
respect the server's limit and takes about ten minutes, nearest day first. Finished times are kept on disk, about 1.5 GB for all eight runs, and runs too old to
be offered are deleted.

## What the app does

![Moving through the storm with the time bar](docs/images/time.gif)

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

**Maps.**

| Map | Shows |
| --- | --- |
| Surface | Sea-level pressure, highs and lows, 1000-500 mb thickness, recent precipitation |
| Wind mixing | How much of the wind aloft could reach the surface |
| Rising and sinking | Quasi-geostrophic forcing between 850 and 500 mb: green where the large-scale flow makes air rise, brown where it makes it sink. Split into vorticity advection that changes with height, and temperature advection |
| Q-vectors | The same forcing as one term, with its arrows, split across and along the isotherms |
| Waves at 500 mb | Absolute vorticity and its advection by the geostrophic wind, split into relative and planetary parts, for following troughs and shortwaves |
| Temperature advection | 850 mb |
| Frontogenesis | 850 mb, split into deformation and convergence |

- A line above each map says what to look for on it.
- The strongest examples on each map are outlined, with their values and what the other maps
  show there.
- "Remind me" opens a short card: what it shows, the equation, what to look for, and when it fails.
- Tap anywhere for the low-level wind and stability profile.

![Wind mixing centered on Montauk, with the low-level temperature and wind profile there](docs/images/place.png)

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
  echoes that dry air below probably evaporates first. A dashed line marks where the air is above freezing but evaporation could cool it to
  freezing, so that rain could turn to ice or snow. "Weakest echo that lands" draws, in dBZ, how strong an echo must be to survive the fall.
  On 95 dates kept for testing, "lands" or "evaporates" was right for 83% of airports under an echo now and 74% 3 hours ahead, against 72% and
  66% from echo strength alone; within 40 km and an hour, 95% at both. Of 1,233 cases it marked for ice, 45% had snow, sleet or
  freezing rain within 3 hours, against 22% of 3,960 where it expected rain ([scores](evaluation/scores/ground.txt)). Freezing rain itself was too rare to judge.
- With a place chosen, it says when precipitation would reach the ground rather than only pass overhead, as what, and whether to watch for ice.
- "An hour ago" shows how well the method did here in the last hour, against leaving the echoes in place.

![The ice storm of 6 February 2025 at the ground: snow over New York, sleet and freezing rain over Pennsylvania, rain to the south, and stripes where echoes probably evaporate first.](docs/images/ground.jpg)

It updates every 10 minutes while you look at it, and downloads nothing otherwise: about 85 MB at first, then
a few MB each time, and about 35 MB each hour when new model runs are out.

![Radar over the Northeast on Christmas Eve 2026, with numbered echo areas, their paths over 3 hours, and the chances at Glen Cove, 3 hours ahead.](docs/images/radar.jpg)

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

- **Radar.** On 96 past dates kept for testing, the blend beat both carried echoes and the HRRR out to 6 hours. Its overlap
  with what radar then showed was 0.46, 0.35, 0.29 and 0.25 at 1 to 4 hours, against 0.45, 0.33, 0.25 and 0.21 for
  carried echoes and 0.25, 0.23, 0.22 and 0.22 for the HRRR. Letting the flow change on the way helped only
  slightly. Chances of 20 dBZ came true about as often as said to 4 hours; after that, those above one half were 5 to
  15 points too high. Chances of 35 dBZ above one half are too high from 2 hours on. Composite reflectivity aloft does not always reach the
  ground. Scores are in [evaluation/radar.py](evaluation/radar.py).
- **Dynamics.** Written here in NumPy and SciPy, and tested for second-order accuracy against
  exact solutions on the sphere.
- **Uncertainty drivers.** Association between ensemble members, not proof of cause, and a
  straight-line estimate. The share explained is tested on members left out of the search.
- **Trends.** Not a correction to the newest run. On 136 past dates, extending the last 6-hour
  change made both models worse at every range scored: by 10 to 29% for the American model (to 120
  hours) and 19 to 34% for the European (to 72). From three days out, up to about a third of the
  last change was undone by the outcome, even after a steady trend. Forecasts that jumped more did
  tend to have larger errors. Scores are in [evaluation/trends.py](evaluation/trends.py).
- **Days.** Precipitation type comes from the wet-bulb profile (Bourgouin 2000), which has few levels
  in the European model. Snow depth assumes 10 to 1. Levels
  for wind, cold and heat are general ones, not the local National Weather Service criteria.
  "Thunderstorms possible" means instability while it rains; it does not judge how severe they could be.
  The GFS days are scored below; the European model's are not. Member counts are not calibrated chances: members of one
  model agree with each other more than with the weather. Their gusts are seen only every 6 hours, so
  brief peaks are missed.
- **Wind mixing.** In eight past Northeast windstorms the average error was 7.9 kt, against
  9.2 kt for the GFS gust. It did better with a strong jet and worse with less than 50 kt aloft.
  A fixed 56% of the strongest wind aloft did nearly as well. Scores are in
  [evaluation/storms.py](evaluation/storms.py).

### Days against what airports saw

22 Northeast storms from 2021 to 2026, picked for their impacts, at 20 airports. "Right" is how often
it happened when the day view said so. "Caught" is how often the day view said so when it happened.

| | Right, 1 day ahead | Caught, 1 day ahead | Right, 4 days ahead | Caught, 4 days ahead |
| --- | --- | --- | --- | --- |
| Snow, 1 in or more | 77% | 94% | 69% | 85% |
| Freezing rain or sleet | 95% | 71% | 81% | 43% |
| Gusts of 40 kt | 72% | 66% | 71% | 43% |
| Gusts of 50 kt | 48% | 74% | 32% | 32% |
| Heavy rain, 1 in | 62% | 50% | 81% | 45% |
| Thunderstorms | 59% | 34% | 59% | 34% |
| Dangerous cold | 84% | 76% | 59% | 48% |

- **Few storms.** Each line rests on 4 to 15 dates, so most could be off by 10 to 20 points or more.
- **Thunderstorm gusts are missed.** With thunder, 1 of 14 days with 40 kt gusts was caught a day
  ahead; without it, 54 of 74.
- **Typical errors a day ahead:** 3°F for highs and lows, 7 kt for gusts, 0.5 in for rain or melted
  snow, 4 in for snowfall.
- **Highs run cold.** On 24 ordinary days, taken from the calendar, they averaged 3.6°F too low.
  Looking only every 3 hours explains about 1.3°F; the rest is in the GFS. Dangerous heat was never
  a false alarm on any date a day ahead, but about half of it was missed.
- **Ordinary days.** When it said rain or snow a day ahead, it was right 72% of the time. No 40 kt
  gust was forecast on them, and 5 happened, 4 of them with thunder.

Scores are in [evaluation/days.py](evaluation/days.py).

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
[changelog](CHANGELOG.md). `docs/make_images.py` remakes the pictures.

Data access is by [Herbie](https://github.com/blaylockbk/Herbie) and NOAA's grib filter.
Airport reports come from the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/),
and places from [Natural Earth](https://www.naturalearthdata.com/) and the U.S. Census Bureau.
MIT License.
