<img src="docs/images/logo.svg" alt="SynopticCharts" width="420" />

SynopticCharts explains a forecast instead of only plotting it. It marks the features
that matter on each map, shows what drives the uncertainty, and reminds you of the
dynamics when you ask. It is written for experienced meteorologists.

## Start

Needs Python 3.10 or later.

```bash
git clone https://github.com/krober10nd/SynopticCharts.git
cd SynopticCharts
pip install -e .
synoptic-charts
```

The app opens in your browser and runs only on your computer. Stop it with Control-C.
The first look at a forecast downloads data; after that it opens from the cache.

## What the app does

**Maps.** Choose a model, run, region and time.

| Map | Shows |
| --- | --- |
| Surface | Sea-level pressure, highs and lows, 1000-500 mb thickness, recent precipitation |
| Wind mixing | How much of the wind aloft could reach the surface |
| Vorticity advection | 500 mb, split into relative and planetary parts |
| Temperature advection | 850 mb |
| Q-vector forcing | 700 mb forcing for ascent, across and along the isotherms |
| Frontogenesis | 850 mb, split into deformation and convergence |

- The strongest examples on each map are outlined, with their values and what the other maps
  show there.
- "Remind me" opens a short card: what it shows, the equation, what to look for, and when it fails.
- Tap anywhere for the low-level wind and stability profile.

**Trend.** d(prog)/dt: the last nine runs of the American and European models and the American
ensemble mean, all valid at one time. The maps show the change since the previous or first run,
whether it was steady or back and forth, how it compares with the ensemble spread, and where the
two models differ. Lows and troughs are followed from run to run, with their shift split into
timing, track and strength. "Where it began" follows the latest change back toward the analysis.

**Ask.** Type "What's driving the uncertainty in 925 mb wind near Montauk at 48 hours?" The
map outlines the earlier features that go with the ensemble spread, and says how much of it
they explain. Follow up with "what about rain?" or tap another place. Answers are computed
from the ensemble members; no language model is involved.

## Data

| Model | Used for | Reaches |
| --- | --- | --- |
| Global Forecast System (GFS) | Maps, Trend, charts, videos | 384 hours (120 in the app) |
| European Centre (ECMWF), open data | Maps, Trend, charts, videos | 240 hours (120 in the app) |
| Global Ensemble Forecast System (GEFS), 31 members | Ask, Trend | 120 hours |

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

- **Dynamics.** Written here in NumPy and SciPy, and tested for second-order accuracy against
  exact solutions on the sphere.
- **Uncertainty drivers.** Association between ensemble members, not proof of cause, and a
  straight-line estimate. The share explained is tested on members left out of the search.
- **Trends.** Not a correction to the newest run. On 141 past dates, extending the last change made
  the GFS worse at every range, by 10 to 28%. From three days out, a sixth to a third of the last
  change was undone by the outcome, even after a steady trend. Forecasts that jumped more did tend
  to have larger errors. Scores are in [evaluation/trends.py](evaluation/trends.py).
- **Wind mixing.** In eight past Northeast windstorms the average error was 7.9 kt, against
  9.2 kt for the GFS gust. It did better with a strong jet and worse with less than 50 kt aloft.
  A fixed 56% of the strongest wind aloft did nearly as well. Scores are in
  [evaluation/storms.py](evaluation/storms.py).

## If something fails

- **Data not found:** the newest run may not be published yet. Try the one before.
- **Odd or broken data:** delete the cache, `~/.synoptic_charts/cache`.

## Development

```bash
pip install -e ".[dev]"
pytest              # offline
pytest -m network   # also downloads real forecasts
```

Plans are in the [roadmap](docs/ROADMAP.md). Data access is by
[Herbie](https://github.com/blaylockbk/Herbie), and airport reports come from the
[Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/). MIT License.
