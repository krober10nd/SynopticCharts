"""
Surface feature detection for synoptic meteorological analysis.

This module provides functions for detecting and filtering surface pressure
features (highs and lows) from MSLP data using a closed-isobar test.
"""

import logging
import math
from typing import List, Tuple, Dict

import numpy as np
import xarray as xr
from scipy.ndimage import label, minimum_filter

from ..constants import EARTH_RADIUS

logger = logging.getLogger("synoptic_charts.calculations.features")


def calculate_haversine_distance(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float
) -> float:
    """
    Calculate great circle distance between two lat/lon points using haversine formula.
    
    Args:
        lat1: Latitude of first point in degrees
        lon1: Longitude of first point in degrees
        lat2: Latitude of second point in degrees
        lon2: Longitude of second point in degrees
        
    Returns:
        Distance in kilometers
        
    Example:
        >>> from synoptic_charts.calculations.features import calculate_haversine_distance
        >>> 
        >>> # Distance from New York to Los Angeles
        >>> dist = calculate_haversine_distance(40.7128, -74.0060, 34.0522, -118.2437)
        >>> print(f"Distance: {dist:.0f} km")
    """
    # Convert to radians
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)
    
    # Haversine formula
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    
    a = math.sin(dlat / 2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2)**2
    c = 2 * math.asin(math.sqrt(a))
    
    distance_km = EARTH_RADIUS * c
    
    return distance_km


def find_closed_minima(
    values: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    min_depth: float,
    max_radius_km: float = 2500.0,
) -> List[Tuple[int, int]]:
    """Find minima enclosed by a contour at least ``min_depth`` above them.

    A local minimum is kept when the connected region lying below
    (minimum + min_depth) is closed, and holds nothing deeper. This is what an
    analyst does by eye when looking for a closed isobar. It measures the
    system itself, so the answer does not depend on grid spacing or on how
    broad the system is.

    Args:
        values: 2-D field; NaN is treated as a wall.
        lats, lons: 1-D axes, or 2-D coordinate arrays for a curvilinear grid.
        min_depth: Required depth, in the units of ``values``.
        max_radius_km: Half-width of the area searched for closure
            (1-D axes only).

    Returns:
        (row, column) indices.
    """
    field = np.where(np.isfinite(values), values, np.inf)
    n_lat, n_lon = field.shape
    regular = np.ndim(lats) == 1 and np.ndim(lons) == 1

    # A full circle of longitude has no east or west edge.
    dlon = abs(float(lons[1] - lons[0])) if regular else 0.0
    periodic = regular and np.isclose(dlon * n_lon, 360.0, atol=dlon / 2)
    local = minimum_filter(field, size=3, mode=("nearest", "wrap" if periodic else "nearest"))
    # Tied neighbors form one flat-bottomed candidate, not one per grid cell.
    flats, _ = label((field == local) & np.isfinite(field), structure=np.ones((3, 3)))
    tied = np.argwhere(flats)
    order = np.argsort(flats[tuple(tied.T)], kind="stable")
    groups = np.split(tied[order], np.cumsum(np.bincount(flats[flats > 0])[1:])[:-1])
    candidates = [group[len(group) // 2] for group in groups if len(group)]

    found = []
    for i, j in candidates:
        # A center on the edge of the grid cannot be enclosed.
        if i in (0, n_lat - 1) or (not periodic and j in (0, n_lon - 1)):
            continue
        if regular:
            km_per_degree = math.radians(1.0) * EARTH_RADIUS
            half_i = math.ceil(max_radius_km / (km_per_degree * abs(float(lats[1] - lats[0]))))
            cos_lat = max(math.cos(math.radians(float(lats[i]))), 1e-3)
            half_j = math.ceil(max_radius_km / (km_per_degree * cos_lat * dlon))
        else:
            half_i, half_j = n_lat, n_lon

        rows = np.arange(max(0, i - half_i), min(n_lat, i + half_i + 1))
        if periodic:
            half_j = min(half_j, (n_lon - 1) // 2)
            cols = np.arange(j - half_j, j + half_j + 1) % n_lon
        else:
            cols = np.arange(max(0, j - half_j), min(n_lon, j + half_j + 1))

        window = field[np.ix_(rows, cols)]
        center = field[i, j]
        regions, _ = label(window < center + min_depth)
        row, col = int(np.flatnonzero(rows == i)[0]), int(np.flatnonzero(cols == j)[0])
        inside = regions == regions[row, col]
        open_edge = inside[0].any() or inside[-1].any() or inside[:, 0].any() or inside[:, -1].any()
        if not open_edge and window[inside].min() >= center:
            found.append((int(i), int(j)))
    return found


def detect_surface_features(
    mslp_data: xr.DataArray,
    min_pressure_difference: float = 2.0,
) -> Dict[str, List[Tuple[float, float, float]]]:
    """
    Detect surface high and low pressure centers.

    A center is reported when a closed isobar at least
    ``min_pressure_difference`` away from its central pressure surrounds it.

    Args:
        mslp_data: Smoothed MSLP data in hPa with lat/lon coordinates
        min_pressure_difference: Depth of the closed isobar in hPa (default: 2.0)

    Returns:
        Dictionary with keys 'highs' and 'lows', each containing a list of
        (latitude, longitude, pressure) tuples

    Raises:
        ValueError: If MSLP data is empty or lacks required coordinates
    """
    if mslp_data is None or mslp_data.size == 0:
        raise ValueError("MSLP data is None or empty")
    if 'lat' not in mslp_data.coords or 'lon' not in mslp_data.coords:
        raise ValueError("MSLP data must have 'lat' and 'lon' coordinates")

    pressure = np.asarray(mslp_data.values, dtype=float)
    lats = np.asarray(mslp_data.coords['lat'].values)
    lons = np.asarray(mslp_data.coords['lon'].values)

    def centers(field: np.ndarray) -> List[Tuple[float, float, float]]:
        return [
            (
                float(lats[i] if lats.ndim == 1 else lats[i, j]),
                float(lons[j] if lons.ndim == 1 else lons[i, j]),
                float(pressure[i, j]),
            )
            for i, j in find_closed_minima(field, lats, lons, min_pressure_difference)
        ]

    features = {'highs': centers(-pressure), 'lows': centers(pressure)}
    logger.info(
        f"Detected {len(features['highs'])} highs and {len(features['lows'])} lows "
        f"(before filtering)"
    )
    return features


def filter_nearby_features(
    features: List[Tuple[float, float, float]],
    min_distance_km: float = 500.0,
    feature_type: str = "high"
) -> List[Tuple[float, float, float]]:
    """
    Remove duplicate features that are too close together.
    
    Filters a list of pressure features to ensure minimum separation distance.
    When features are closer than min_distance_km, keeps only the strongest
    (highest pressure for highs, lowest for lows).
    
    Args:
        features: List of (latitude, longitude, pressure) tuples
        min_distance_km: Minimum separation distance in kilometers (default: 500.0)
        feature_type: Type of feature - "high" or "low" (affects which to keep)
        
    Returns:
        Filtered list of features with minimum separation enforced
        
    Example:
        >>> from synoptic_charts.calculations import detect_surface_features, filter_nearby_features
        >>> 
        >>> # Detect features
        >>> features = detect_surface_features(smoothed_mslp)
        >>> 
        >>> # Filter nearby highs
        >>> filtered_highs = filter_nearby_features(
        ...     features['highs'],
        ...     min_distance_km=500.0,
        ...     feature_type="high"
        ... )
        >>> 
        >>> # Filter nearby lows
        >>> filtered_lows = filter_nearby_features(
        ...     features['lows'],
        ...     min_distance_km=500.0,
        ...     feature_type="low"
        ... )
    """
    logger.info(
        f"Filtering nearby {feature_type}s (min_distance={min_distance_km} km, "
        f"input count={len(features)})"
    )
    
    if not features:
        return []
    
    if len(features) == 1:
        logger.debug("Only one feature, no filtering needed")
        return features
    
    # Sort by pressure (descending for highs, ascending for lows)
    if feature_type.lower() == "high":
        sorted_features = sorted(features, key=lambda x: x[2], reverse=True)
    else:
        sorted_features = sorted(features, key=lambda x: x[2])
    
    # Keep track of filtered features
    filtered = []
    
    # Iteratively keep strongest features and remove nearby ones
    for feature in sorted_features:
        lat, lon, pressure = feature
        
        # Check if this feature is too close to any already kept feature
        is_too_close = False
        
        for kept_feature in filtered:
            kept_lat, kept_lon, _ = kept_feature
            distance = calculate_haversine_distance(lat, lon, kept_lat, kept_lon)
            
            if distance < min_distance_km:
                is_too_close = True
                logger.debug(
                    f"Filtering {feature_type} at ({lat:.1f}°, {lon:.1f}°, {pressure:.1f} hPa) - "
                    f"{distance:.0f} km from stronger feature"
                )
                break
        
        # Keep this feature if it's not too close to others
        if not is_too_close:
            filtered.append(feature)
    
    logger.info(
        f"Filtered {feature_type}s: {len(features)} → {len(filtered)} "
        f"({len(features) - len(filtered)} removed)"
    )
    
    return filtered
