"""
Model data downloader using Herbie for GRIB2 data retrieval.

This module provides the ModelDownloader class for fetching meteorological
variables from numerical weather prediction models.
"""

import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import xarray as xr
from herbie import Herbie

from ..config import Config
from ..constants import MODELS
from .accumulation import (
    parse_accumulation_window,
    plan_windows,
    window_search_string,
)

# Configure logging
logger = logging.getLogger("synoptic_charts.data")


class ModelDownloader:
    """
    Downloads and manages model forecast data using Herbie.
    
    This class provides methods to fetch various meteorological variables
    including MSLP, precipitation types, and geopotential heights from
    GFS and ECMWF models.
    
    Attributes:
        model_name: Name of the model (GFS or ECMWF)
        forecast_cycle: Datetime of model initialization
        lead_time: Forecast hour
        config: Configuration object
        
    Example:
        >>> from datetime import datetime
        >>> from synoptic_charts import Config
        >>> from synoptic_charts.data import ModelDownloader
        >>> 
        >>> config = Config()
        >>> downloader = ModelDownloader(
        ...     model="GFS",
        ...     forecast_cycle=datetime(2024, 1, 15, 0),
        ...     config=config,
        ...     lead_time=24
        ... )
        >>> 
        >>> # Fetch all data at once
        >>> data = downloader.fetch_all_data()
        >>> 
        >>> # Or fetch individual variables
        >>> mslp = downloader.fetch_mslp()
        >>> precip = downloader.fetch_precipitation_rate()
    """
    
    def __init__(
        self,
        model_name: str,
        forecast_cycle: Optional[datetime] = None,
        config: Optional[Config] = None,
        lead_time: Optional[int] = None,
        *,
        init_time: Optional[datetime] = None,
        forecast_hour: Optional[int] = None
    ):
        """
        Initialize ModelDownloader.
        
        Args:
            model_name: Model name (must be in MODELS dict: "GFS" or "ECMWF")
            forecast_cycle: Datetime of model initialization
            config: Configuration object with cache settings
            lead_time: Forecast hour (must be valid for the model)
            init_time: Alias for forecast_cycle (used by synoptic_charts.api)
            forecast_hour: Alias for lead_time (used by synoptic_charts.api)
            
        Raises:
            ValueError: If model is not recognized or lead_time is invalid
        """
        if forecast_cycle is None:
            forecast_cycle = init_time
        if lead_time is None:
            lead_time = forecast_hour
        if forecast_cycle is None or lead_time is None or config is None:
            raise TypeError(
                "ModelDownloader requires 'forecast_cycle'/'init_time', "
                "'lead_time'/'forecast_hour', and 'config'."
            )

        # Validate model
        if model_name not in MODELS:
            raise ValueError(
                f"Model '{model_name}' not recognized. "
                f"Available models: {list(MODELS.keys())}"
            )
        
        self.model_name = model_name
        self._model_config = MODELS[model_name]
        self._herbie_name = self._model_config["herbie_name"]
        
        # Validate lead time
        valid_lead_times = self._model_config["forecast_hours"]
        if lead_time not in valid_lead_times:
            raise ValueError(
                f"Lead time {lead_time}h not valid for {model_name}. "
                f"Valid range: {min(valid_lead_times)}-{max(valid_lead_times)}h"
            )
        
        self.forecast_cycle = forecast_cycle
        self.lead_time = lead_time
        self.config = config
        
        # Ensure cache directory exists
        self.config.ensure_directories()
        
        # Initialize Herbie
        options = {}
        if self._is_ecmwf() and forecast_cycle >= datetime(2024, 2, 1):
            # Since October 2026 there is also a 0.1 degree set, split into
            # surface and pressure-level files. The 0.25 degree file holds both
            # and is close to the GFS grid. Earlier runs only exist at 0.4.
            options["resolution"] = "0p25"
        self._herbie = Herbie(
            forecast_cycle,
            model=self._herbie_name,
            fxx=lead_time,
            save_dir=str(config.cache_dir),
            **options,
        )

        # Statistics tracking
        self._download_stats = {
            "bytes_downloaded": 0,
            "cache_hits": 0,
            "download_time": 0.0,
            "variables_fetched": []
        }
        
        logger.info(
            f"Initialized ModelDownloader: {model_name} "
            f"cycle={forecast_cycle.strftime('%Y-%m-%d %H:%M')} "
            f"fxx={lead_time}h"
        )
    
    @property
    def available_lead_times(self) -> List[int]:
        """Get list of valid forecast hours for this model."""
        return self._model_config["forecast_hours"]
    
    @property
    def model_info(self) -> Dict[str, Any]:
        """Get model metadata."""
        return self._model_config.copy()
    
    @property
    def is_data_available(self) -> bool:
        """
        Check if data is likely available without downloading.
        
        Returns:
            True if data might be available (basic check only)
        """
        # Basic checks: data should exist if cycle is not too far in future
        # and not too far in past (typically kept for ~10 days)
        now = datetime.utcnow()
        age = now - self.forecast_cycle
        
        # Don't try to fetch data from future or older than 10 days
        if not (timedelta(0) <= age <= timedelta(days=10)):
            return False

        # Herbie can often tell us whether the underlying GRIB file exists.
        try:
            exists = getattr(self._herbie, "exists", None)
            if isinstance(exists, bool) and not exists:
                return False
        except Exception:
            # If existence checks fail, fall back to the age-based heuristic.
            pass

        # Attempt a lightweight inventory query for a core variable (MSLP).
        # This provides a stronger signal than age-based heuristics.
        try:
            return self._inventory_has_matches(self._get_search_string("mslp"))
        except Exception:
            return True

    def _inventory_has_matches(self, search_string: str) -> bool:
        """Best-effort check whether the remote file inventory contains a match."""
        if not hasattr(self._herbie, "inventory"):
            return True

        inv = None
        try:
            inv = self._herbie.inventory(search_string)
        except TypeError:
            inv = self._herbie.inventory()
        except Exception:
            return True

        if inv is None:
            return False
        if hasattr(inv, "empty"):
            return not bool(inv.empty)
        try:
            return len(inv) > 0
        except Exception:
            return True
    
    def fetch_mslp(self, use_cache: bool = True) -> Optional[xr.Dataset]:
        """
        Fetch mean sea level pressure data.
        
        Args:
            use_cache: Whether to use cached data if available
            
        Returns:
            xarray Dataset with MSLP in Pascals, or None if unavailable
        """
        logger.info(f"Fetching MSLP for {self.model_name} fxx={self.lead_time}h")
        
        search_string = self._get_search_string("mslp")
        dataset = self._fetch_with_retry(search_string, use_cache)
        
        if dataset is None:
            logger.warning("MSLP data unavailable")
            return None
        
        # Validate and standardize
        if not self._validate_dataset(dataset):
            logger.error("MSLP dataset validation failed")
            return None
        
        dataset = self._standardize_coordinates(dataset)
        
        # Convert to hPa if in Pascals
        if "PRMSL" in dataset or "msl" in dataset or "prmsl" in dataset:
            # Find the pressure variable
            var_name = None
            for name in ["PRMSL", "msl", "prmsl", "pressure"]:
                if name in dataset:
                    var_name = name
                    break
            
            if var_name and dataset[var_name].max() > 10000:
                # Likely in Pascals, convert to hPa
                dataset[var_name] = dataset[var_name] / 100.0
                dataset[var_name].attrs["units"] = "hPa"
                logger.debug("Converted MSLP from Pa to hPa")
        
        self._download_stats["variables_fetched"].append("mslp")
        logger.info("Successfully fetched MSLP data")
        return dataset
    
    def fetch_precipitation_rate(
        self,
        use_cache: bool = True,
        convert_units: bool = False,
        apply_trace_mask: bool = False
    ) -> Optional[xr.Dataset]:
        """
        Fetch precipitation rate data.
        
        Args:
            use_cache: Whether to use cached data if available
            convert_units: If True, convert from kg/m²/s to inches/hour (default: False)
            apply_trace_mask: If True, apply trace threshold masking (default: False)
            
        Returns:
            xarray Dataset with precipitation rate in native units (kg/m²/s)
            or converted units if convert_units=True, or None if unavailable
        
        Note:
            Raw data is returned by default. Unit conversion and trace masking
            should be performed in the calculations module to avoid double-processing.
        """
        logger.info(f"Fetching precipitation rate for {self.model_name} fxx={self.lead_time}h")
        
        if self._is_ecmwf():
            # "tp" is a run total, so the rate is its mean over the last step.
            step = self.fetch_precipitation_accumulation_increment(use_cache)
            if step is None:
                logger.warning("Precipitation rate data unavailable")
                return None
            hours = self.lead_time - max(
                lt for lt in self.available_lead_times if lt < self.lead_time
            )
            rate = step["precip_step"] / hours / 25.4
            rate.attrs.update(
                units="inches/hour",
                long_name="Precipitation Rate",
                description=f"Mean rate over the previous {hours} h",
            )
            self._download_stats["variables_fetched"].append("precip_rate")
            return xr.Dataset({"tp": rate})

        search_string = self._get_search_string("precip_rate")
        dataset = self._fetch_with_retry(search_string, use_cache)
        
        if dataset is None:
            logger.warning("Precipitation rate data unavailable")
            return None
        
        # Validate and standardize
        if not self._validate_dataset(dataset):
            logger.error("Precipitation rate dataset validation failed")
            return None
        
        dataset = self._standardize_coordinates(dataset)

        # Optional: Convert from kg/m²/s to inches/hour
        # kg/m²/s = mm/s (since 1 kg/m² = 1 mm water)
        # mm/s * 3600 = mm/hr
        # mm/hr * 0.0393701 = inches/hr
        if convert_units and ("PRATE" in dataset or "prate" in dataset or "tp" in dataset):
            var_name = None
            for name in ["PRATE", "prate", "tp"]:
                if name in dataset:
                    var_name = name
                    break
            
            if var_name:
                dataset[var_name] = dataset[var_name] * 3600 * 0.0393701
                dataset[var_name].attrs["units"] = "inches/hour"
                logger.debug("Converted precipitation rate to inches/hour")
                
                # Optional: Apply trace threshold
                if apply_trace_mask:
                    dataset[var_name] = dataset[var_name].where(
                        dataset[var_name] >= self.config.trace_threshold,
                        0.0
                    )
                    logger.debug(f"Applied trace threshold: {self.config.trace_threshold} in/hr")
        
        self._download_stats["variables_fetched"].append("precip_rate")
        logger.info("Successfully fetched precipitation rate data")
        return dataset

    def fetch_field(
        self, name: str, level: Optional[int] = None, use_cache: bool = True
    ) -> Optional[xr.DataArray]:
        """Fetch one field on a pressure level (hPa), or at the surface.

        Args:
            name: "height" (m), "temperature" (K), "u" or "v" (m/s), or
                "pressure" (Pa, surface only).
            level: Pressure level in hPa; None for the surface.

        Returns:
            Field shaped (lat, lon), or None if unavailable.
        """
        codes = {
            "height": ("HGT", "gh"),
            "temperature": ("TMP", "t"),
            "u": ("UGRD", "u"),
            "v": ("VGRD", "v"),
            "pressure": ("PRES", "sp"),
        }
        if name not in codes:
            raise ValueError(f"Unknown field '{name}'. Available: {', '.join(codes)}")
        if (level is None) != (name == "pressure"):
            raise ValueError("'pressure' is a surface field; the others need a level")
        gfs, ecmwf = codes[name]
        if self._is_ecmwf():
            search = f":{ecmwf}:sfc:" if level is None else f":{ecmwf}:{level}:pl:"
        else:
            instant = r"(?:anl|\d+ (?:hour|day) fcst)"
            place = "surface" if level is None else f"{level} mb"
            search = f":{gfs}:{place}:{instant}"
        dataset = self._fetch_with_retry(search, use_cache)
        if dataset is None or not self._validate_dataset(dataset):
            return None
        dataset = self._standardize_coordinates(dataset)
        field = dataset[list(dataset.data_vars)[0]].reset_coords(drop=True)
        self._download_stats["variables_fetched"].append(f"{name}_{level or 'surface'}")
        return field.transpose("lat", "lon")

    def fetch_levels(self, name: str, levels: List[int]) -> Optional[xr.DataArray]:
        """Fetch one field on several pressure levels in a single request.

        Args:
            name: "height" (m), "temperature" (K), "q" (kg/kg), "u" or "v" (m/s).
            levels: Pressure levels in hPa.

        Returns:
            Field shaped (level, lat, lon) in the order asked, or None.
        """
        codes = {"height": ("HGT", "gh"), "temperature": ("TMP", "t"), "q": ("SPFH", "q"),
                 "u": ("UGRD", "u"), "v": ("VGRD", "v")}
        gfs, ecmwf = codes[name]
        choice = "|".join(str(level) for level in levels)
        if self._is_ecmwf():
            search = f":{ecmwf}:(?:{choice}):pl:"
        else:
            search = rf":{gfs}:(?:{choice}) mb:(?:anl|\d+ (?:hour|day) fcst)"
        dataset = self._fetch_with_retry(search)
        if dataset is None or not self._validate_dataset(dataset):
            return None
        dataset = self._standardize_coordinates(dataset)
        field = dataset[list(dataset.data_vars)[0]]
        found = {int(p) for p in np.atleast_1d(field["isobaricInhPa"].values)}
        if not found.issuperset(levels):
            logger.warning(f"{name}: levels {sorted(set(levels) - found)} are missing")
            return None
        return field.sel(isobaricInhPa=levels).transpose("isobaricInhPa", "lat", "lon")

    def fetch_near_surface(self, name: str) -> Optional[xr.DataArray]:
        """Fetch a field at or just above the ground.

        Args:
            name: "temperature" (2 m, K), "q" (2 m, kg/kg), "u" or "v"
                (10 m, m/s), "gust" (m/s) or "cape" (J/kg).
        """
        codes = {"temperature": ("TMP:2 m above ground", "2t"), "q": ("SPFH:2 m above ground", "2d"),
                 "u": ("UGRD:10 m above ground", "10u"), "v": ("VGRD:10 m above ground", "10v"),
                 "gust": ("GUST:surface", "10fg"), "cape": ("CAPE:surface", "mucape")}
        gfs, ecmwf = codes[name]
        search = f":{ecmwf}:sfc:" if self._is_ecmwf() else rf":{gfs}:(?:anl|\d+ (?:hour|day) fcst)"
        dataset = self._fetch_with_retry(search)
        if dataset is None or not self._validate_dataset(dataset):
            return None
        dataset = self._standardize_coordinates(dataset)
        field = dataset[list(dataset.data_vars)[0]].reset_coords(drop=True)
        return field.transpose("lat", "lon")

    def _is_ecmwf(self) -> bool:
        return self.model_name == "ECMWF"

    def _at_lead(self, lead_time: int) -> "ModelDownloader":
        """Downloader for the same run at another lead time."""
        if int(lead_time) == int(self.lead_time):
            return self
        return ModelDownloader(
            model_name=self.model_name,
            forecast_cycle=self.forecast_cycle,
            config=self.config,
            lead_time=int(lead_time),
        )

    def _accumulation_windows(self) -> List[Tuple[int, int]]:
        """Accumulation windows (start, end) listed in this file's inventory."""
        inventory = self._herbie.inventory(":APCP:surface:")
        found = (parse_accumulation_window(r) for r in inventory["search_this"])
        return sorted({w for w in found if w is not None})

    def _fetch_accumulation_field(
        self, search_string: str, use_cache: bool
    ) -> Optional[xr.DataArray]:
        """Fetch one accumulation record in mm, without scalar time coords."""
        dataset = self._fetch_with_retry(search_string, use_cache)
        if dataset is None or not self._validate_dataset(dataset):
            return None
        dataset = self._standardize_coordinates(dataset)
        names = [n for n in ("tp", "APCP", "apcp") if n in dataset.data_vars]
        field = dataset[names[0] if names else list(dataset.data_vars)[0]]
        return self._to_mm(field).reset_coords(drop=True)

    def fetch_precipitation_accumulation(
        self,
        use_cache: bool = True,
    ) -> Optional[xr.Dataset]:
        """Fetch precipitation accumulated from initialization to lead time.

        Returns a dataset with one variable, "precip_accum", in mm. Returns
        None at initialization, and also when the records available do not
        cover the whole period: a partial total is never returned.

        ECMWF "tp" is already a run total. GFS records are chosen by their
        time window (see :mod:`synoptic_charts.data.accumulation`).
        """
        lead = int(self.lead_time or 0)
        if lead <= 0:
            return None

        logger.info(f"Fetching precipitation accumulation for {self.model_name} fxx={lead}h")

        if self._is_ecmwf():
            total = self._fetch_accumulation_field(
                self._get_search_string("precip_accum"), use_cache
            )
        else:
            plan = plan_windows(lead, lambda t: self._at_lead(t)._accumulation_windows())
            if plan is None:
                logger.error(f"Accumulation records do not cover 0-{lead}h; not plotting a partial total")
                return None
            total = None
            for window in plan:
                part = self._at_lead(window[1])._fetch_accumulation_field(
                    window_search_string(window), use_cache
                )
                if part is None:
                    logger.error(f"Missing accumulation record for {window[0]}-{window[1]}h")
                    return None
                total = part if total is None else total + part

        if total is None:
            logger.warning("Precipitation accumulation data unavailable")
            return None

        total.attrs.update(
            units="mm",
            long_name="Accumulated Precipitation",
            description=f"Accumulated precipitation, 0-{lead} h",
        )
        self._download_stats["variables_fetched"].append("precip_accum")
        return xr.Dataset({"precip_accum": total})

    def fetch_precipitation_accumulation_increment(
        self,
        use_cache: bool = True,
    ) -> Optional[xr.Dataset]:
        """Fetch precipitation since the previous available lead time.

        Returns a dataset with one variable, "precip_step", in mm, formed as
        the difference of two run totals.
        """
        current = self.fetch_precipitation_accumulation(use_cache)
        if current is None:
            return None
        step = current["precip_accum"]
        previous_lead = max(lt for lt in self.available_lead_times if lt < self.lead_time)
        if previous_lead > 0:
            previous = self._at_lead(previous_lead).fetch_precipitation_accumulation(use_cache)
            if previous is None:
                return None
            # GRIB packing can leave tiny negative differences.
            step = (step - previous["precip_accum"]).clip(min=0.0)
        step.attrs.update(
            units="mm",
            long_name="Precipitation Increment",
            description=f"Precipitation, {previous_lead}-{int(self.lead_time)} h",
        )
        self._download_stats["variables_fetched"].append("precip_step")
        return xr.Dataset({"precip_step": step})

    def _to_mm(self, da: xr.DataArray) -> xr.DataArray:
        """Convert precipitation-like fields to mm (best-effort)."""

        units = str(getattr(da, "attrs", {}).get("units", "") or "").strip().lower()
        model_u = (self.model_name or "").upper()

        da_mm = da
        if model_u == "ECMWF" or self._herbie_name == "ecmwf":
            # ECMWF tp is commonly meters of water equivalent.
            if units in {"m", "meter", "meters", "metre", "metres"} or units.startswith("m ") or units == "":
                da_mm = da * 1000.0
        else:
            # GFS APCP is commonly kg m-2 or mm; both are numerically mm.
            da_mm = da

        da_mm = da_mm.assign_attrs(da.attrs.copy() if hasattr(da, "attrs") else {})
        da_mm.attrs["units"] = "mm"
        return da_mm
    
    def fetch_categorical_precipitation(
        self, use_cache: bool = True
    ) -> Optional[Dict[str, xr.DataArray]]:
        """
        Fetch categorical precipitation types (rain, snow, freezing rain, sleet).
        
        Args:
            use_cache: Whether to use cached data if available
            
        Returns:
            Dictionary with keys 'rain', 'snow', 'frzr', 'sleet' mapping to
            binary DataArrays (0 or 1), or None if data unavailable
        """
        # ECMWF does not provide the same categorical precip-type flags as GFS.
        # Previously we mapped all types to total precipitation (tp), which
        # caused the renderer's priority logic to label all precip as freezing
        # rain. Treat ECMWF as "no categorical precip available".
        if self.model_name == "ECMWF" or self._herbie_name == "ecmwf":
            logger.info(
                "Skipping categorical precipitation fetch for ECMWF "
                "(model does not provide categorical precip-type flags)"
            )
            return None

        logger.info(
            f"Fetching categorical precipitation for {self.model_name} "
            f"fxx={self.lead_time}h"
        )
        
        precip_types = {}
        type_map = {
            "rain": "CRAIN",
            "snow": "CSNOW",
            "frzr": "CFRZR",
            "sleet": "CICEP"
        }
        
        for precip_type, var_name in type_map.items():
            search_string = self._get_search_string(precip_type)
            dataset = self._fetch_with_retry(search_string, use_cache)
            
            if dataset is not None:
                dataset = self._standardize_coordinates(dataset)
                
                # Extract the data array
                if var_name in dataset:
                    precip_types[precip_type] = dataset[var_name]
                elif var_name.lower() in dataset:
                    precip_types[precip_type] = dataset[var_name.lower()]
                else:
                    # Try to find any variable in the dataset
                    data_vars = list(dataset.data_vars)
                    if data_vars:
                        precip_types[precip_type] = dataset[data_vars[0]]
                
                logger.debug(f"Fetched {precip_type} data")
            else:
                logger.warning(f"Categorical {precip_type} data unavailable")
        
        if not precip_types:
            logger.warning("No categorical precipitation data available")
            return None
        
        # Validate all arrays have consistent grids
        if len(precip_types) > 1:
            ref_shape = list(precip_types.values())[0].shape
            for ptype, data in precip_types.items():
                if data.shape != ref_shape:
                    logger.warning(
                        f"Inconsistent grid shape for {ptype}: "
                        f"{data.shape} vs {ref_shape}"
                    )
        
        self._download_stats["variables_fetched"].append("categorical_precip")
        logger.info(
            f"Successfully fetched {len(precip_types)} categorical "
            f"precipitation types"
        )
        return precip_types
    
    def fetch_geopotential_heights(
        self, use_cache: bool = True
    ) -> Optional[Dict[str, xr.DataArray]]:
        """
        Fetch geopotential heights at 500mb and 1000mb.
        
        Args:
            use_cache: Whether to use cached data if available
            
        Returns:
            Dictionary with keys '500mb' and '1000mb' mapping to DataArrays
            with heights in geopotential meters, or None if unavailable
        """
        logger.info(
            f"Fetching geopotential heights for {self.model_name} "
            f"fxx={self.lead_time}h"
        )
        
        heights = {}
        
        # Fetch 500mb height
        search_500 = self._get_search_string("height_500")
        dataset_500 = self._fetch_with_retry(search_500, use_cache)
        
        if dataset_500 is not None:
            dataset_500 = self._standardize_coordinates(dataset_500)
            
            # Find height variable
            for var_name in ["HGT", "gh", "z", "height"]:
                if var_name in dataset_500:
                    heights["500mb"] = dataset_500[var_name]
                    logger.debug("Fetched 500mb height")
                    break
        else:
            logger.error("500mb height data unavailable (critical)")
            return None
        
        # Fetch 1000mb height
        search_1000 = self._get_search_string("height_1000")
        dataset_1000 = self._fetch_with_retry(search_1000, use_cache)
        
        if dataset_1000 is not None:
            dataset_1000 = self._standardize_coordinates(dataset_1000)
            
            # Find height variable
            for var_name in ["HGT", "gh", "z", "height"]:
                if var_name in dataset_1000:
                    heights["1000mb"] = dataset_1000[var_name]
                    logger.debug("Fetched 1000mb height")
                    break
        else:
            logger.warning("1000mb height data unavailable (may not exist over terrain)")
            # Explicitly set to None to indicate missing data
            heights["1000mb"] = None
        
        if "500mb" not in heights:
            logger.error("Critical: 500mb height missing")
            return None
        
        # Validate grids match (only if 1000mb exists)
        if "1000mb" in heights and heights["1000mb"] is not None:
            if heights["500mb"].shape != heights["1000mb"].shape:
                logger.warning(
                    f"Inconsistent grid shapes: 500mb={heights['500mb'].shape}, "
                    f"1000mb={heights['1000mb'].shape}"
                )
        
        self._download_stats["variables_fetched"].append("geopotential_heights")
        logger.info("Successfully fetched geopotential heights")
        return heights
    
    def fetch_all_data(self, use_cache: bool = True, *, include_precip: bool = True) -> Optional[Dict[str, Any]]:
        """
        Fetch all meteorological variables.
        
        Args:
            use_cache: Whether to use cached data if available
            
        Returns:
            Dictionary with keys:
                - 'mslp': xarray Dataset with MSLP
                - 'precip_rate': xarray Dataset with precipitation rate
                - 'precip_categorical': Dict of precipitation type DataArrays
                - 'geopotential_heights': Dict of height DataArrays
            Returns None if critical variables are missing
        """
        logger.info(
            f"Fetching all data for {self.model_name} "
            f"cycle={self.forecast_cycle.strftime('%Y-%m-%d %H:%M')} "
            f"fxx={self.lead_time}h"
        )
        
        start_time = time.time()
        
        # Fetch core variables
        mslp = self.fetch_mslp(use_cache)
        geopotential_heights = self.fetch_geopotential_heights(use_cache)

        # Fetch precipitation based on the configured mode.
        precip_mode = str(getattr(self.config, "precip_mode", "rate") or "rate").strip().lower()
        precip_rate = None
        precip_categorical = None
        precip_accum = None

        if include_precip:
            if precip_mode == "accumulated":
                precip_accum = self.fetch_precipitation_accumulation(use_cache)
            else:
                precip_rate = self.fetch_precipitation_rate(use_cache)
                precip_categorical = self.fetch_categorical_precipitation(use_cache)
        
        # Check critical variables
        if mslp is None or geopotential_heights is None:
            logger.error(
                "Cannot create complete dataset: missing critical variables "
                "(MSLP or geopotential heights)"
            )
            return None
        
        # Check that both height levels exist (1000mb may be None over terrain)
        if geopotential_heights.get("1000mb") is None:
            logger.error(
                "Cannot create complete dataset: 1000mb height unavailable "
                "(required for thickness calculations)"
            )
            return None
        
        # Build result dictionary
        result = {
            "mslp": mslp,
            "precip_rate": precip_rate,
            "precip_categorical": precip_categorical,
            "precip_accum": precip_accum,
            "geopotential_heights": geopotential_heights,
        }
        
        # Update statistics
        elapsed = time.time() - start_time
        self._download_stats["download_time"] = elapsed
        
        # Log summary
        available_vars = [k for k, v in result.items() if v is not None]
        logger.info(
            f"Fetch complete: {len(available_vars)}/4 variable groups available "
            f"(time: {elapsed:.2f}s)"
        )
        logger.info(f"Variables fetched: {self._download_stats['variables_fetched']}")
        
        return result
    
    def _fetch_with_retry(
        self,
        search_string: str,
        use_cache: bool = True,
        max_retries: int = 3
    ) -> Optional[xr.Dataset]:
        """
        Fetch data with exponential backoff retry logic.
        
        Args:
            search_string: GRIB2 search string for Herbie
            use_cache: Whether to use cached data (Note: Herbie controls caching
                      internally via save_dir. This parameter is kept for API
                      consistency but may not fully bypass cache. To force fresh
                      downloads, clear the cache directory or use a different
                      save_dir.)
            max_retries: Maximum number of retry attempts
            
        Returns:
            xarray Dataset or None if all retries fail
        """
        delays = [2, 4, 8]  # Exponential backoff delays in seconds

        # Best-effort preflight: check inventory for this search string.
        try:
            if not self._inventory_has_matches(search_string):
                logger.warning(
                    f"No inventory match for search '{search_string}' "
                    f"({self.model_name} cycle={self.forecast_cycle.strftime('%Y-%m-%d %H:%M')} fxx={self.lead_time}h)"
                )
                return None
        except Exception:
            # Inventory lookup is not guaranteed; proceed with direct fetch.
            pass
        
        # Note: Herbie's xarray() method automatically uses cached files from save_dir.
        # The use_cache parameter is documented but cannot be fully honored without
        # modifying Herbie's internal behavior or clearing the cache directory.
        if not use_cache:
            logger.debug(
                "use_cache=False requested, but Herbie may still use cached files. "
                "Consider clearing cache or using clear_cache() method."
            )
        
        for attempt in range(max_retries):
            try:
                # Try to fetch data
                try:
                    dataset = self._herbie.xarray(search_string)
                except TypeError:
                    # Herbie versions differ in xarray() kwargs.
                    dataset = self._herbie.xarray(search_string, remove_grib=False)

                # cfgrib may open multiple hypercubes; Herbie can return a list.
                bytes_downloaded = 0
                if isinstance(dataset, list):
                    datasets = [ds for ds in dataset if ds is not None]
                    if not datasets:
                        dataset = None
                    else:
                        try:
                            dataset = xr.merge(datasets, compat="override")
                        except Exception:
                            dataset = datasets[0]
                        try:
                            bytes_downloaded = sum(getattr(ds, "nbytes", 0) for ds in datasets)
                        except Exception:
                            bytes_downloaded = 0
                
                if dataset is not None:
                    if bytes_downloaded:
                        self._download_stats["bytes_downloaded"] += bytes_downloaded
                    else:
                        self._download_stats["bytes_downloaded"] += getattr(dataset, "nbytes", 0)
                    # Increment cache hits if file was likely from cache
                    # (Herbie downloads to save_dir, subsequent calls use cached file)
                    return dataset
                else:
                    logger.warning(f"No data returned for search: {search_string}")
                    
            except (ConnectionError, TimeoutError) as e:
                logger.warning(
                    f"Network error on attempt {attempt + 1}/{max_retries}: {e}"
                )
                if attempt < max_retries - 1:
                    delay = delays[attempt]
                    logger.info(f"Retrying in {delay}s...")
                    time.sleep(delay)
                    
            except FileNotFoundError as e:
                logger.warning(f"Data file not found: {e}")
                return None  # No point retrying if file doesn't exist

            except (ValueError, KeyError) as e:
                # Often indicates a search string mismatch / inventory miss.
                logger.error(
                    f"Herbie failed to open dataset for search '{search_string}': {e}"
                )
                return None
                
            except Exception as e:
                logger.error(f"Unexpected error fetching data: {e}")
                if attempt < max_retries - 1:
                    delay = delays[attempt]
                    logger.info(f"Retrying in {delay}s...")
                    time.sleep(delay)
        
        logger.error(
            f"Failed to fetch data after {max_retries} attempts: {search_string}"
        )
        return None
    
    def _validate_dataset(self, dataset: xr.Dataset) -> bool:
        """
        Validate that dataset has required structure and reasonable values.
        
        Args:
            dataset: xarray Dataset to validate
            
        Returns:
            True if dataset is valid, False otherwise
        """
        if dataset is None or len(dataset.data_vars) == 0:
            logger.error("Dataset is None or empty")
            return False
        
        # Check for coordinates
        required_coords = {"latitude", "longitude", "lat", "lon", "x", "y"}
        available_coords = set(dataset.coords.keys())
        
        if not any(coord in available_coords for coord in required_coords):
            logger.error(f"Missing required coordinates. Available: {available_coords}")
            return False
        
        # Check for excessive NaN values
        for var_name in dataset.data_vars:
            var = dataset[var_name]
            if var.size > 0:
                nan_fraction = np.isnan(var.values).sum() / var.size
                if nan_fraction > 0.5:
                    logger.warning(
                        f"Variable {var_name} has {nan_fraction*100:.1f}% NaN values"
                    )
        
        # Validate coordinate ranges
        lat_names = [c for c in dataset.coords if c in {"latitude", "lat", "y"}]
        lon_names = [c for c in dataset.coords if c in {"longitude", "lon", "x"}]
        
        if lat_names:
            lat_values = dataset[lat_names[0]].values
            if np.min(lat_values) < -90 or np.max(lat_values) > 90:
                logger.error(
                    f"Invalid latitude range: [{np.min(lat_values)}, {np.max(lat_values)}]"
                )
                return False
        
        if lon_names:
            lon_values = dataset[lon_names[0]].values
            if np.min(lon_values) < -180 or np.max(lon_values) > 360:
                logger.error(
                    f"Invalid longitude range: [{np.min(lon_values)}, {np.max(lon_values)}]"
                )
                return False
        
        return True
    
    def _get_search_string(self, variable: str) -> str:
        """
        Get GRIB2 search string for a variable.
        
        Args:
            variable: Variable identifier (mslp, precip_rate, rain, etc.)
            
        Returns:
            GRIB2 search string for Herbie
        """
        # GFS files hold both an instantaneous record ("24 hour fcst") and a
        # period average ("18-24 hour ave fcst") for rate and type. Take the
        # instantaneous one so precipitation matches the pressure field.
        instant = r"(?:anl|\d+ (?:hour|day) fcst)"

        # GFS search strings
        gfs_search_strings = {
            "mslp": ":PRMSL:mean sea level:",
            "precip_rate": f":PRATE:surface:{instant}",
            "precip_accum": ":APCP:surface:",
            "rain": f":CRAIN:surface:{instant}",
            "snow": f":CSNOW:surface:{instant}",
            "frzr": f":CFRZR:surface:{instant}",
            "sleet": f":CICEP:surface:{instant}",
            "height_500": ":HGT:500 mb:",
            "height_1000": ":HGT:1000 mb:"
        }
        
        # ECMWF search strings (different variable names)
        ecmwf_search_strings = {
            "mslp": ":msl:",  # mean sea level pressure
            "precip_rate": ":tp:",  # total precipitation
            "precip_accum": ":tp:",
            "rain": ":tp:",  # ECMWF doesn't have categorical precip types
            "snow": ":tp:",
            "frzr": ":tp:",
            "sleet": ":tp:",
            "height_500": ":gh:500:",  # geopotential height at 500mb
            "height_1000": ":gh:1000:"  # geopotential height at 1000mb
        }
        
        # Select search strings based on model
        if self.model_name == "ECMWF" or self._herbie_name == "ecmwf":
            search_strings = ecmwf_search_strings
        else:
            search_strings = gfs_search_strings
        
        if variable not in search_strings:
            logger.warning(f"Unknown variable: {variable}")
            return f":{variable}:"
        
        return search_strings[variable]
    
    def _standardize_coordinates(self, dataset: xr.Dataset) -> xr.Dataset:
        """
        Standardize coordinate names and values.
        
        Args:
            dataset: Input xarray Dataset
            
        Returns:
            Dataset with standardized coordinates
        """
        # Rename coordinates to standard names
        rename_map = {}
        
        # Find and standardize latitude
        for old_name in ["latitude", "y", "lat"]:
            if old_name in dataset.coords and old_name != "lat":
                rename_map[old_name] = "lat"
                break
        
        # Find and standardize longitude
        for old_name in ["longitude", "x", "lon"]:
            if old_name in dataset.coords and old_name != "lon":
                rename_map[old_name] = "lon"
                break
        
        if rename_map:
            dataset = dataset.rename(rename_map)
            logger.debug(f"Renamed coordinates: {rename_map}")
        
        # Convert longitude from 0-360 to -180-180 if needed
        if "lon" in dataset.coords:
            lon_values = dataset["lon"].values
            if np.max(lon_values) > 180:
                dataset = dataset.assign_coords(
                    lon=(dataset["lon"] + 180) % 360 - 180
                )
                # Sort by longitude if needed
                dataset = dataset.sortby("lon")
                logger.debug("Converted longitude to -180 to 180 range")
        
        # Add coordinate attributes
        if "lat" in dataset.coords:
            dataset["lat"].attrs.update({
                "units": "degrees_north",
                "standard_name": "latitude",
                "long_name": "Latitude"
            })
        
        if "lon" in dataset.coords:
            dataset["lon"].attrs.update({
                "units": "degrees_east",
                "standard_name": "longitude",
                "long_name": "Longitude"
            })
        
        return dataset
    
    def clear_cache(self, max_age_days: int = 7) -> int:
        """
        Remove old cached files.
        
        Args:
            max_age_days: Remove files older than this many days
            
        Returns:
            Number of files removed
        """
        cache_dir = Path(self.config.cache_dir)
        if not cache_dir.exists():
            return 0
        
        cutoff_time = datetime.now() - timedelta(days=max_age_days)
        removed_count = 0
        
        for file_path in cache_dir.glob("**/*"):
            if file_path.is_file():
                file_mtime = datetime.fromtimestamp(file_path.stat().st_mtime)
                if file_mtime < cutoff_time:
                    try:
                        file_path.unlink()
                        removed_count += 1
                        logger.debug(f"Removed old cache file: {file_path.name}")
                    except Exception as e:
                        logger.warning(f"Failed to remove {file_path}: {e}")
        
        logger.info(f"Cleared {removed_count} old cache files (>{max_age_days} days)")
        return removed_count
    
    def get_download_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics of download operations.
        
        Returns:
            Dictionary with download statistics
        """
        return {
            "model": self.model_name,
            "forecast_cycle": self.forecast_cycle.isoformat(),
            "lead_time": self.lead_time,
            "bytes_downloaded": self._download_stats["bytes_downloaded"],
            "cache_hits": self._download_stats["cache_hits"],
            "download_time_seconds": self._download_stats["download_time"],
            "variables_fetched": self._download_stats["variables_fetched"]
        }
