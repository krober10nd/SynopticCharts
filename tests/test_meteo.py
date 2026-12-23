import importlib.metadata

import numpy as np
import pytest
import xarray as xr

from synoptic_charts import Config, create_chart_from_data
from synoptic_charts.calculations import calculate_thickness, detect_surface_features


def height(value, units):
    coords = {"lat": [40.0, 41.0], "lon": [-75.0, -74.0]}
    return xr.DataArray(np.full((2, 2), value), coords=coords, dims=("lat", "lon"),
                        attrs={"units": units})


@pytest.mark.parametrize("z500, z1000", [
    (height(5520.0, "gpm"), height(120.0, "gpm")),
    (height(552.0, "dam"), height(120.0, "m")),
])
def test_thickness_in_decameters(z500, z1000):
    thickness = calculate_thickness(z500, z1000)
    np.testing.assert_allclose(thickness.values, 540.0)
    assert thickness.attrs["units"] == "decameters"


def test_unknown_height_units_are_refused():
    with pytest.raises(ValueError, match="units"):
        calculate_thickness(height(1.0, "furlong"), height(1.0, "m"))


def test_metpy_is_not_installed_by_the_package():
    requires = importlib.metadata.requires("synoptic-charts")
    assert not any(r.lower().startswith("metpy") for r in requires)


def test_chart_renders_from_synthetic_data(tmp_path):
    from datetime import datetime

    lat, lon = np.arange(60, 20, -0.5), np.arange(-100, -50, 0.5)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    bump = np.exp(-(((LAT - 41) / 6) ** 2 + ((LON + 74) / 8) ** 2))

    def field(values, units):
        return xr.DataArray(values, coords={"lat": lat, "lon": lon},
                            dims=("lat", "lon"), attrs={"units": units})

    mslp = field(1016 - 30 * bump, "hPa")
    assert len(detect_surface_features(mslp)["lows"]) == 1
    data = {
        "mslp": xr.Dataset({"prmsl": mslp}),
        "precip_rate": xr.Dataset({"prate": field(bump * 2e-3, "kg m**-2 s**-1")}),
        "precip_categorical": {"rain": field((LAT < 42) * 1, ""), "snow": field((LAT >= 42) * 1, "")},
        "geopotential_heights": {
            "500mb": field(5520 - 12 * (LAT - 41), "gpm"),
            "1000mb": field(120 - 240 * bump, "gpm"),
        },
    }
    out = tmp_path / "chart.png"
    create_chart_from_data(data, "TEST", datetime(2026, 1, 1), datetime(2026, 1, 2), 24,
                           region="NORTHEAST", output_path=out,
                           config=Config(cache_dir=tmp_path, output_dir=tmp_path))
    assert out.stat().st_size > 10_000
