"""WP-MIP cyclone tracking — 3day forecast initialization schedule.

Author: Mingshi Yang
Affiliation: Department of Climate, Meteorology & Atmospheric Sciences,
             University of Illinois Urbana-Champaign
Methodological reference: Crawford's cyclone-tracking algorithm v13.2
https://github.com/alexcrawford0927/cyclonetracking/tree/v13.2

Usage (after configuring paths; see CODE_USAGE.md):
    python obj_based_tracking_3day.py SHIFT_HOURS INIT_MODE square 5 3 750
Example:
    python obj_based_tracking_3day.py 12 variable square 5 3 750

Inputs: original ERA5 reference track/index files, projected ERA5 SLP, projected
model SLP, and the EASE2 projection/terrain/grid-distance NetCDF file.
Outputs: per-reference-cyclone CSV tracks within the configured tracking root.
See CODE_USAGE.md for path variables, model selection, and compilation commands.
"""

import time
import functools
from collections import defaultdict
import fcntl

TIMING = defaultdict(lambda: {"n": 0, "total": 0.0})


def perf(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        out = func(*args, **kwargs)
        dt = time.perf_counter() - t0

        name = func.__name__
        TIMING[name]["n"] += 1
        TIMING[name]["total"] += dt

        return out

    return wrapper


def print_timing():
    print("\n=== Timing summary ===")
    rows = []
    for name, d in TIMING.items():
        n = d["n"]
        total = d["total"]
        rows.append((total, name, n, total / n if n > 0 else np.nan))

    for total, name, n, avg in sorted(rows, reverse=True):
        print(f"{name:40s} total={total:10.3f}s  n={n:6d}  avg={avg:10.6f}s")


import numpy as np
import pandas as pd
import xarray as xr

from scipy.ndimage import gaussian_filter, minimum_filter
from skimage.morphology import disk

import glob
import os
from pathlib import Path
from tqdm import tqdm

from numba import njit

# Filesystem configuration (paths can be overridden without editing source).
DATA_ROOT = Path(os.environ.get("WPMIP_DATA_ROOT", "./wpmip_data")).expanduser()
TRACKING_ROOT = Path(os.environ.get("WPMIP_TRACKING_ROOT", str(DATA_ROOT / "_tracking"))).expanduser()
REFERENCE_TRACKS = Path(os.environ.get("WPMIP_REFERENCE_TRACKS", str(DATA_ROOT / "era5_tracks/processed_data/all_tracks_v2.txt"))).expanduser()
REFERENCE_INDEX = Path(os.environ.get("WPMIP_REFERENCE_INDEX", str(DATA_ROOT / "era5_tracks/processed_data/all_tracks_idxs_v2.txt"))).expanduser()
PROJECTION_FILE = Path(os.environ.get("WPMIP_PROJECTION_FILE", "./external/EASE2_N0_100km_Projection.nc")).expanduser()
ERA5_SLP_GLOB = os.environ.get("WPMIP_ERA5_SLP_GLOB", "./external/SLP_projected/monthly_EASE2_N0_100km_msl_Hourly_*.nc")
FORECAST_GLOB = os.environ.get("WPMIP_FORECAST_GLOB", "{data_root}/reproj_msl/msl_{model}_sl_*_reproj.nc")

DEFAULT_MODELS = (
    "oic_babj_ai_00",
    "oic_cwao_ai_01",
    "oic_cwao_hy_01",
    "oic_cwao_pm_01",
    "oic_ecmf_ai_00",
    "oic_ecmf_hy_01",
    "oic_ecmf_pm_00",
    "oic_edzw_ai_01",
    "oic_edzw_pm_00",
    "oic_egrr_ai_00",
    "oic_egrr_pm_01",
    "oic_gfdl_pm_00",
    "oic_kwbc_ai_00",
    "oic_kwbc_pm_00",
    "oic_rjtd_ai_00",
    "oic_rjtd_pm_00",
    "oic_rksl_pm_00",
    "oic_rums_pm_01",
    "oic_sbsj_pm_01",
    "sic_cwao_ai_00",
    "sic_cwao_hy_00",
    "sic_cwao_pm_00",
    "sic_edzw_pm_00",
    "sic_egrr_pm_00",
    "sic_gfdl_pm_00",
    "sic_kwbc_ai_00",
    "sic_kwbc_pm_00",
    "sic_rums_pm_00",
    "sic_sbsj_pm_01",
)


def selected_models():
    """Optionally override DEFAULT_MODELS using comma-separated WPMIP_MODELS."""
    text = os.environ.get("WPMIP_MODELS", "").strip()
    items = [item.strip() for item in text.split(",") if item.strip()] if text else list(DEFAULT_MODELS)
    if not items or len(set(items)) != len(items):
        raise ValueError("WPMIP_MODELS must contain unique, nonempty identifiers.")
    return items

# =============================================================================
# COORDINATE / DATA HELPERS
# =============================================================================

def standardize_latlon_names(obj):
    """Rename latitude/longitude to lat/lon if needed."""
    rename_dict = {}
    names = set(obj.dims) | set(obj.coords)

    if "latitude" in names:
        rename_dict["latitude"] = "lat"
    if "longitude" in names:
        rename_dict["longitude"] = "lon"

    if rename_dict:
        obj = obj.rename(rename_dict)

    return obj


def get_dataarray(obj, varname=None):
    """
    Convert input object to a DataArray.

    obj can be:
      - xr.DataArray
      - xr.Dataset
    """
    obj = standardize_latlon_names(obj)

    if isinstance(obj, xr.DataArray):
        return obj

    if isinstance(obj, xr.Dataset):
        if varname is None:
            data_vars = list(obj.data_vars)
            if len(data_vars) == 1:
                varname = data_vars[0]
            else:
                raise ValueError(
                    f"varname is required because Dataset has multiple variables: {data_vars}"
                )

        if varname not in obj.data_vars:
            raise KeyError(f"{varname=} not found. Available: {list(obj.data_vars)}")

        return obj[varname]

    raise TypeError("obj must be an xarray DataArray or Dataset.")


def infer_time_dim(da):
    """
    Infer forecast/time dimension.

    For forecast arrays with a step dimension, returns 'step'.
    """
    dims = list(da.dims)

    if "step" in dims:
        return "step"
    if "valid_time" in dims:
        return "valid_time"
    if "time" in dims:
        return "time"

    spatial_like = {"u", "v", "x", "y", "lat", "lon"}
    non_spatial = [d for d in dims if d not in spatial_like]

    if len(non_spatial) == 1:
        return non_spatial[0]

    raise ValueError(f"Could not infer time/step dimension from dims: {dims}")


def infer_spatial_dims(da, time_dim):
    """
    Infer spatial dims.

    Typical projected forecast data:
      time_dim = 'step'
      spatial dims = ('v', 'u')
    """
    dims = [d for d in da.dims if d != time_dim]

    if "v" in dims and "u" in dims:
        return "v", "u"
    if "y" in dims and "x" in dims:
        return "y", "x"
    if "lat" in dims and "lon" in dims:
        return "lat", "lon"

    if len(dims) == 2:
        return dims[0], dims[1]

    raise ValueError(
        f"Could not infer two spatial dims from da.dims={da.dims}, time_dim={time_dim}"
    )


def get_lat_lon_arrays(da, ydim, xdim):
    """
    Return 2D LAT/LON arrays.

    Supports:
      - lat(v, u), lon(v, u)
      - lat(y, x), lon(y, x)
      - lat(v), lon(u)
    """
    if "lat" not in da.coords or "lon" not in da.coords:
        raise KeyError("DataArray must have lat/lon coordinates.")

    lat = da["lat"]
    lon = da["lon"]

    if lat.ndim == 2 and lon.ndim == 2:
        LAT = lat.values
        LON = lon.values % 360.0
    elif lat.ndim == 1 and lon.ndim == 1:
        if lat.dims[0] == ydim and lon.dims[0] == xdim:
            LON, LAT = np.meshgrid(lon.values % 360.0, lat.values)
        else:
            LON, LAT = np.meshgrid(lon.values % 360.0, lat.values)
    else:
        raise ValueError(f"Unsupported lat/lon shapes: lat={lat.shape}, lon={lon.shape}")

    return LAT, LON


def get_time_values(da, time_dim, start_step_index, max_steps=None):
    """
    Output time labels.

    Preference:
      1. valid_time(step), if available
      2. time + step, if available
      3. coordinate of time_dim
      4. integer indices
    """
    nall = da.sizes[time_dim]
    index_values = np.arange(nall)

    if "valid_time" in da.coords:
        vt = da["valid_time"]
        if time_dim in vt.dims:
            time_values = vt.values
        else:
            time_values = np.repeat(vt.values, nall)

    elif "time" in da.coords and "step" in da.coords:
        try:
            base_time = da["time"].values
            step_vals = da["step"].values

            if np.ndim(base_time) == 0:
                time_values = base_time + step_vals
            else:
                time_values = da[time_dim].values
        except Exception:
            time_values = da[time_dim].values if time_dim in da.coords else index_values

    elif time_dim in da.coords:
        time_values = da[time_dim].values

    else:
        time_values = index_values

    time_values = time_values[start_step_index:]

    if max_steps is not None:
        time_values = time_values[:max_steps]

    return time_values


def prepare_field_from_xarray(
    obj,
    varname=None,
    start_step_index=0,
    max_steps=None,
    divide_by_100=True,
):
    """
    Convert already-preprocessed xarray object to arrays used by tracker.

    This is where the dataset is truncated to align with the starting point:

        field = field[start_step_index:]
    """
    da = get_dataarray(obj, varname=varname)
    da = standardize_latlon_names(da)
    # Preserve the tracking dimension even when only one valid time remains.
    time_dim = infer_time_dim(da)
    da = da.squeeze(dim=[d for d in da.dims if d != time_dim and da.sizes[d] == 1])
    ydim, xdim = infer_spatial_dims(da, time_dim)

    da = da.transpose(time_dim, ydim, xdim)

    LAT, LON = get_lat_lon_arrays(da, ydim, xdim)

    field = da.values
    field = field[start_step_index:]

    if max_steps is not None:
        field = field[:max_steps]

    if divide_by_100:
        field = field / 100.0

    time_values = get_time_values(
        da,
        time_dim=time_dim,
        start_step_index=start_step_index,
        max_steps=max_steps,
    )

    # One-based input-step index. For forecast fields filtered to +6,...,+240 h,
    # index 1 corresponds to +6 h (not +12 h).
    original_indices = np.arange(1, da.sizes[time_dim] + 1)[start_step_index:]

    if max_steps is not None:
        original_indices = original_indices[:max_steps]

    if field.ndim != 3:
        raise ValueError(f"Expected field shape (time, y, x), got {field.shape}")

    if field.shape[-2:] != LAT.shape:
        raise ValueError(
            f"Field spatial shape {field.shape[-2:]} does not match LAT/LON shape {LAT.shape}"
        )

    return field, LAT, LON, time_values, original_indices, da


# =============================================================================
# DISTANCE / PROPAGATION
# =============================================================================

def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Accepts scalars or arrays."""
    lat1 = np.deg2rad(lat1)
    lon1 = np.deg2rad(lon1)
    lat2 = np.deg2rad(lat2)
    lon2 = np.deg2rad(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    )

    return 6371.0 * 2.0 * np.arcsin(np.sqrt(a))


def get_bearing(lat1, lon1, lat2, lon2):
    """Bearing from point 1 to point 2 in degrees."""
    dlon = np.deg2rad(lon2 - lon1)
    lat1 = np.deg2rad(lat1)
    lat2 = np.deg2rad(lat2)

    x = np.cos(lat2) * np.sin(dlon)
    y = (
        np.cos(lat1) * np.sin(lat2)
        - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    )

    return np.rad2deg(np.arctan2(x, y))


def p1top2(lat1, lon1, d, brng):
    """Move from point 1 by distance d km and bearing brng."""
    brng = np.deg2rad(brng)
    R = 6371.0

    lat1 = np.deg2rad(lat1)
    lon1 = np.deg2rad(lon1)

    lat2 = np.arcsin(
        np.sin(lat1) * np.cos(d / R)
        + np.cos(lat1) * np.sin(d / R) * np.cos(brng)
    )

    lon2 = lon1 + np.arctan2(
        np.sin(brng) * np.sin(d / R) * np.cos(lat1),
        np.cos(d / R) - np.sin(lat1) * np.sin(lat2)
    )

    return np.rad2deg(lat2), np.rad2deg(lon2) % 360.0


# =============================================================================
# ELEVATION FILTERING
# =============================================================================

def make_allowed_mask_from_elevation(
    LAT,
    LON,
    elevation_da=None,
    elevation_on_grid=None,
    max_elev_m=1500.0,
):
    """
    Build allowed mask.

    Fast option:
      elevation_on_grid: ndarray with same shape as LAT/LON

    Flexible option:
      elevation_da: xarray DataArray with lat/lon coords
    """
    allowed = np.isfinite(LAT) & np.isfinite(LON) & (LAT >= 5.0)

    if elevation_on_grid is not None:
        elev_arr = np.asarray(elevation_on_grid)

        if elev_arr.shape != LAT.shape:
            raise ValueError(
                f"elevation_on_grid shape {elev_arr.shape} does not match {LAT.shape}"
            )

        return allowed & (elev_arr <= max_elev_m)

    if elevation_da is None:
        return allowed

    elevation_da = standardize_latlon_names(elevation_da)

    if isinstance(elevation_da, xr.Dataset):
        if len(elevation_da.data_vars) != 1:
            raise ValueError(
                f"elevation_da Dataset has multiple variables: {list(elevation_da.data_vars)}"
            )
        elevation_da = elevation_da[list(elevation_da.data_vars)[0]]

    elevation_da = elevation_da.squeeze()

    if "time" in elevation_da.dims:
        elevation_da = elevation_da.isel(time=0)

    if elevation_da.ndim == 2 and elevation_da.shape == LAT.shape:
        return allowed & (elevation_da.values <= max_elev_m)

    if "lon" in elevation_da.coords:
        try:
            elevation_da = elevation_da.assign_coords(lon=elevation_da["lon"] % 360.0)
            elevation_da = elevation_da.sortby("lon")
        except Exception:
            pass

    flat_lat = LAT.ravel()
    flat_lon = LON.ravel() % 360.0
    vals = np.empty(flat_lat.shape, dtype=float)

    for i, (la, lo) in enumerate(zip(flat_lat, flat_lon)):
        vals[i] = float(elevation_da.sel(lat=la, lon=lo, method="nearest").values)

    elev_grid = vals.reshape(LAT.shape)

    return allowed & (elev_grid <= max_elev_m)


# =============================================================================
# LOCAL MINIMA / TRACKING
# =============================================================================

@njit
def filter_minima_by_1000km_gradient_numba_core(slp, candidates, valid_mask,
                                                y_dist, x_dist, radius, threshold_gradient):
    """Numba version of Crawford ringDistance() + kernelGradient().

    At each candidate use local xDistance/yDistance; retain cells where
    radius - mean(yDist, xDist) < distance <= radius, and average individual
    (P_ring - P_center) / distance values, excluding masked/NaN cells.
    """
    ny, nx = slp.shape
    filtered = np.zeros((ny, nx), dtype=np.bool_)
    for j in range(candidates.shape[0]):
        y, x = candidates[j, 0], candidates[j, 1]
        cy, cx = y_dist[y, x], x_dist[y, x]
        center = slp[y, x]
        if not np.isfinite(center) or not np.isfinite(cy) or not np.isfinite(cx) or cy <= 0 or cx <= 0:
            continue
        kradius = int(np.ceil(radius / min(cy, cx)))
        lower = radius - (cy + cx) / 2.0
        total, count = 0.0, 0
        for dy in range(-kradius, kradius + 1):
            yy = y + dy
            if yy < 0 or yy >= ny:
                continue
            for dx in range(-kradius, kradius + 1):
                xx = x + dx
                if xx < 0 or xx >= nx or not valid_mask[yy, xx]:
                    continue
                distance = np.sqrt((dy * cy)**2 + (dx * cx)**2)
                if not (lower < distance <= radius):
                    continue
                val = slp[yy, xx]
                if np.isfinite(val):
                    total += (val - center) / distance
                    count += 1
        # Original findCenters removes only when gradient < threshold.
        # np.nanmean(all-NaN ring) yields NaN, so the original keeps it.
        if count == 0 or total / count >= threshold_gradient:
            filtered[y, x] = True
    return filtered


@perf
def filter_minima_by_1000km_gradient_fast(slp, local_min_mask, radius_km=1000.0,
                                          dx_km=100.0, threshold=7.5, n_angles=144,
                                          min_valid_fraction=0.5, allowed_mask=None,
                                          y_dist=None, x_dist=None):
    """Crawford kernelGradient() with local xDistance/yDistance, Numba accelerated.

    x_dist/y_dist must be in the same distance units as radius_km (original
    projection file uses meters, so the caller converts to km). n_angles and
    min_valid_fraction are accepted for backwards compatibility but unused.
    """
    slp = np.asarray(slp, dtype=np.float64)
    candidates = np.argwhere(np.asarray(local_min_mask, dtype=np.bool_))
    valid_mask = (np.ones(slp.shape, dtype=np.bool_) if allowed_mask is None
                  else np.asarray(allowed_mask, dtype=np.bool_))
    if y_dist is None or x_dist is None:
        raise ValueError('Supply Crawford yDistance and xDistance arrays for original gradient detection')
    y_dist = np.asarray(y_dist, dtype=np.float64)
    x_dist = np.asarray(x_dist, dtype=np.float64)
    if slp.ndim != 2 or any(a.shape != slp.shape for a in (valid_mask, y_dist, x_dist)):
        raise ValueError('SLP, mask, yDistance and xDistance arrays must have identical 2D shapes')
    return filter_minima_by_1000km_gradient_numba_core(
        slp, candidates, valid_mask, y_dist, x_dist, float(radius_km), float(threshold)/float(radius_km)
    )


@perf
def circle_offsets(radius_km=1000.0, dx_km=100.0, n_angles=144):
    """
    Return integer grid offsets approximately along a radius_km circle.

    For dx=dy=100 km and radius=1000 km, this samples a circle with
    radius_grid = 10 grid cells.
    """
    radius_grid = radius_km / dx_km

    angles = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)

    offsets = []
    for a in angles:
        dv = int(np.round(radius_grid * np.sin(a)))
        du = int(np.round(radius_grid * np.cos(a)))
        offsets.append((dv, du))

    # remove duplicates while preserving order
    offsets = list(dict.fromkeys(offsets))

    # remove accidental center point, although it should not happen for radius 10
    offsets = [(dv, du) for dv, du in offsets if not (dv == 0 and du == 0)]

    return offsets

@perf
def filter_minima_by_1000km_gradient(
    slp,
    local_min_mask,
    radius_km=1000.0,
    dx_km=100.0,
    threshold=7.5,
    n_angles=144,
    min_valid_fraction=0.5,
    ):
    """
    Keep only minima whose surrounding 1000-km-radius circle is sufficiently
    higher in pressure.

    Criterion:
        mean(SLP_circle_1000km) - SLP_center >= threshold

    For cyclone tracking:
        center pressure must be at least threshold lower than the average
        pressure along the 1000-km circle.

    Parameters
    ----------
    slp : 2D ndarray
        Pressure field at one time step.
        Units must match threshold.
        If slp is hPa, threshold=7.5.
        If slp is Pa, threshold=750.
    local_min_mask : 2D bool ndarray
        Candidate local minima.
    radius_km : float
        Radius for pressure-gradient test.
    dx_km : float
        Grid spacing. Here dx=dy=100 km.
    threshold : float
        Required pressure difference.
    n_angles : int
        Number of circle samples before duplicate removal.
    min_valid_fraction : float
        Minimum fraction of circle points that must be finite/in bounds.
        Useful near domain boundaries.

    Returns
    -------
    filtered_mask : 2D bool ndarray
        Local minima that pass the 1000-km gradient test.
    """
    offsets = circle_offsets(
        radius_km=radius_km,
        dx_km=dx_km,
        n_angles=n_angles,
    )

    min_valid_points = max(1, int(np.ceil(len(offsets) * min_valid_fraction)))

    ny, nx = slp.shape
    filtered = np.zeros_like(local_min_mask, dtype=bool)

    candidate_yx = np.argwhere(local_min_mask)

    for y, x in candidate_yx:
        center_slp = slp[y, x]

        if not np.isfinite(center_slp):
            continue

        circle_vals = []

        for dv, du in offsets:
            yy = y + dv
            xx = x + du

            if yy < 0 or yy >= ny or xx < 0 or xx >= nx:
                continue

            val = slp[yy, xx]

            if np.isfinite(val):
                circle_vals.append(val)

        if len(circle_vals) < min_valid_points:
            continue

        circle_mean = np.mean(circle_vals)
        delta_p = circle_mean - center_slp

        if delta_p >= threshold:
            filtered[y, x] = True

    return filtered

@perf
def find_local_mins(
    field,
    smooth_sigma=0.0,
    min_filter_size=5,
    allowed_mask=None,
    use_1000km_gradient_filter=True,
    gradient_radius_km=1000.0,
    dx_km=100.0,
    gradient_threshold=7.5,
    y_dist=None, x_dist=None,
    minima_kernel_shape="circle",   # "circle" or "square"
    ):
    """
    Find local minima at each time step.

    minima_kernel_shape:
        "circle" : use a disk-shaped local-minimum footprint.
        "square" : use full kSize x kSize square kernel, closer to detectMinima().

    If use_1000km_gradient_filter=True, keep only minima where:

        mean(SLP along 1000-km circle) - SLP_center >= gradient_threshold

    Use gradient_threshold=7.5 if field is in hPa.
    Use gradient_threshold=750 if field is in Pa.
    """
    minima_kernel_shape = minima_kernel_shape.lower()

    if minima_kernel_shape not in ["circle", "square"]:
        raise ValueError("minima_kernel_shape must be 'circle' or 'square'.")

    if minima_kernel_shape == "circle":
        radius = (min_filter_size - 1) // 2
        footprint = disk(radius).astype(bool)
    else:
        footprint = None

    local_mins = []

    for slp in field:
        if smooth_sigma > 0:
            smoothed = gaussian_filter(slp, smooth_sigma)
        else:
            smoothed = slp

        # ------------------------------------------------------------
        # Local-minimum detection
        # ------------------------------------------------------------
        if minima_kernel_shape == "circle":
            lm = minimum_filter(smoothed, footprint=footprint) == smoothed

        elif minima_kernel_shape == "square":
            lm = minimum_filter(smoothed, size=min_filter_size) == smoothed

        lm = lm & np.isfinite(slp)

        if allowed_mask is not None:
            lm = lm & allowed_mask

        # ------------------------------------------------------------
        # 1000-km pressure-gradient / depression filter
        # ------------------------------------------------------------
        if use_1000km_gradient_filter:
            lm = filter_minima_by_1000km_gradient_fast(
                slp=slp,
                local_min_mask=lm,
                radius_km=gradient_radius_km,
                dx_km=dx_km,
                threshold=gradient_threshold,
                n_angles=90,
                min_valid_fraction=0.5,
                allowed_mask=allowed_mask,
                y_dist=y_dist, x_dist=x_dist,
            )

            if allowed_mask is not None:
                lm = lm & allowed_mask

        local_mins.append(lm)

    return local_mins

@perf
def correct_track_to_unsmoothed_minima(
    besttrack_latlon,
    field,
    LAT,
    LON,
    min_filter_size=5,
    allowed_mask=None,
    minima_kernel_shape="circle",   # "circle" or "square"
    ):
    """
    After tracking smoothed minima, locate the nearest actual unsmoothed
    local minimum and use that lat/lon/value.

    minima_kernel_shape:
        "circle" : use disk-shaped footprint.
        "square" : use full kSize x kSize square kernel, closer to detectMinima().
    """
    minima_kernel_shape = minima_kernel_shape.lower()

    if minima_kernel_shape not in ["circle", "square"]:
        raise ValueError("minima_kernel_shape must be 'circle' or 'square'.")

    if minima_kernel_shape == "circle":
        radius = (min_filter_size - 1) // 2
        footprint = disk(radius).astype(bool)
    else:
        footprint = None

    corrected = []

    for i, (lat, lon) in enumerate(besttrack_latlon):
        slp = field[i]

        if minima_kernel_shape == "circle":
            lm = minimum_filter(slp, footprint=footprint) == slp

        elif minima_kernel_shape == "square":
            lm = minimum_filter(slp, size=min_filter_size) == slp

        lm = lm & np.isfinite(slp)

        if allowed_mask is not None:
            lm = lm & allowed_mask

        cand_lat = LAT[lm]
        cand_lon = LON[lm] % 360.0
        cand_val = slp[lm]

        if len(cand_lat) == 0:
            corrected.append([lat, lon % 360.0, np.nan])
            continue

        dist = haversine(lat, lon, cand_lat, cand_lon)
        j = np.argmin(dist)

        corrected.append([cand_lat[j], cand_lon[j] % 360.0, cand_val[j]])

    return np.asarray(corrected)

@perf
def run_tracker_from_start(
    local_mins,
    field,
    LAT,
    LON,
    start_lat,
    start_lon,
    min_filter_size=5,
    minima_kernel_shape="circle",
    pred_mode=2,
    reference_motion_positions=None,
    max_step_km=1800.0,
    allowed_mask=None,
    correct_to_unsmoothed=True,
    verbose=False,
    ):
    """
    Generate a track from one starting lat/lon.

    Core:
      first point = local minimum nearest to start
      later points = nearest valid local minimum to predicted/current center

    pred_mode=3 uses the previous/current reference ERA5 positions to predict
    only the second track point (0.75 * ERA5 6-h displacement from the detected
    first point); thereafter identical to pred_mode=2. With no reference motion,
    pred_mode=3 falls back to pred_mode=2.
    """
    start_lon = start_lon % 360.0
    besttrack_latlon = []

    # First point
    cand_mask = local_mins[0]
    cand_lat = LAT[cand_mask]
    cand_lon = LON[cand_mask] % 360.0
    cand_val = field[0][cand_mask]

    if len(cand_lat) == 0:
        return np.empty((0, 3))

    distance = haversine(start_lat, start_lon, cand_lat, cand_lon)
    order = np.argsort(distance)

    found_first = False

    for j in order:
        if distance[j] <= max_step_km:
            bestlat = cand_lat[j]
            bestlon = cand_lon[j] % 360.0
            bestval = cand_val[j]
            found_first = True
            break

    if not found_first:
        return np.empty((0, 3))

    besttrack_latlon.append([bestlat, bestlon])

    if verbose:
        print(
            f"0 lat={bestlat:.3f} lon={bestlon:.3f} value={bestval:.3f} "
            f"dist_from_start={distance[j]:.1f} km",
            flush=True,
        )

    # Later points
    for i in range(1, len(local_mins)):
        cand_mask = local_mins[i]
        cand_lat = LAT[cand_mask]
        cand_lon = LON[cand_mask] % 360.0
        cand_val = field[i][cand_mask]

        if len(cand_lat) == 0:
            break

        if pred_mode == 3 and i == 1 and reference_motion_positions is not None:
            # Match pred_mode=2 exactly: reverse bearing (current -> previous),
            # then add 180 degrees and extrapolate 0.75 * displacement.
            # Use ERA5 solely for the motion vector, NOT the forecast/retracked center.
            (ref_prev_lat, ref_prev_lon), (ref_curr_lat, ref_curr_lon) = reference_motion_positions
            d = haversine(ref_curr_lat, ref_curr_lon, ref_prev_lat, ref_prev_lon)
            b = get_bearing(ref_curr_lat, ref_curr_lon, ref_prev_lat, ref_prev_lon)
            plat, plon = p1top2(bestlat, bestlon, d * 0.75, b + 180.0)
            clat, clon = bestlat, bestlon
        elif pred_mode >= 1:
            if i > 2 or (i > 1 and pred_mode in (2, 3)):
                lat1, lon1 = bestlat, bestlon
                lat0, lon0 = besttrack_latlon[-2][0], besttrack_latlon[-2][1]

                d = haversine(lat1, lon1, lat0, lon0)
                b = get_bearing(lat1, lon1, lat0, lon0)

                plat, plon = p1top2(lat1, lon1, d * 0.75, b + 180.0)
                clat, clon = lat1, lon1
            else:
                if i > 1:
                    clat, clon = bestlat, bestlon
                else:
                    clat, clon = start_lat, start_lon
                plat, plon = bestlat, bestlon
        else:
            if i > 1:
                clat, clon = bestlat, bestlon
            else:
                clat, clon = start_lat, start_lon
            plat, plon = bestlat, bestlon

        distance = haversine(plat, plon, cand_lat, cand_lon)
        order = np.argsort(distance)

        found = False

        for sd in order:
            trial_lat = cand_lat[sd]
            trial_lon = cand_lon[sd] % 360.0
            trial_val = cand_val[sd]

            propd = haversine(trial_lat, trial_lon, clat, clon)

            if distance[sd] <= max_step_km and propd <= max_step_km:
                bestlat = trial_lat
                bestlon = trial_lon
                bestval = trial_val
                found = True
                break

            if distance[sd] > max_step_km:
                break

        if not found:
            break

        besttrack_latlon.append([bestlat, bestlon])

        if verbose:
            print(
                f"{i} lat={bestlat:.3f} lon={bestlon:.3f} value={bestval:.3f} "
                f"dist_to_prediction={distance[sd]:.1f} km",
                flush=True,
            )

    besttrack_latlon = np.asarray(besttrack_latlon)

    if correct_to_unsmoothed:
        return correct_track_to_unsmoothed_minima(
            besttrack_latlon=besttrack_latlon,
            field=field,
            LAT=LAT,
            LON=LON,
            min_filter_size=min_filter_size,
            allowed_mask=allowed_mask,
            minima_kernel_shape=minima_kernel_shape,
        )

    track = []

    for i, (lat, lon) in enumerate(besttrack_latlon):
        dist_grid = haversine(lat, lon, LAT, LON)
        yy, xx = np.unravel_index(np.nanargmin(dist_grid), dist_grid.shape)
        track.append([lat, lon % 360.0, field[i, yy, xx]])

    return np.asarray(track)


def track_from_xarray_object(
    obj,
    varname="msl",
    start_step_index=0,
    start_lat=None,
    start_lon=None,
    divide_by_100=True,
    max_steps=None,
    min_filter_size=5,
    minima_kernel_shape="circle",
    smooth_sigma=0.0,
    pred_mode=2,
    reference_motion_positions=None,
    max_step_km=1800.0,
    gradient_threshold=750.0,  # Pa; input field is not divided by 100
    y_dist=None, x_dist=None,  # Crawford projected grid-cell distances, km
    elevation_da=None,
    elevation_on_grid=None,
    max_elev_m=1500.0,
    correct_to_unsmoothed=True,
    verbose=True,
    ):
    """
    Complete in-memory tracking workflow.

    Parameters
    ----------
    obj : xr.DataArray or xr.Dataset
        Already-preprocessed/reprojected object.
    varname : str
        Variable to use if obj is Dataset.
    start_step_index : int
        Zero-based index used internally to slice the input step/time dimension.
        The output original_step_index is one-based. After forecast steps
        are filtered to 6, 12, ..., 240 h, output index 1 denotes +6 h.
    start_lat, start_lon : float
        Starting point used to identify first local minimum.
    elevation_da : xr.DataArray or xr.Dataset, optional
        Elevation with lat/lon coords. Nearest-neighbor sampled to the grid.
    elevation_on_grid : ndarray, optional
        Elevation already on the same v/u or y/x grid.
    """
    if start_lat is None or start_lon is None:
        raise ValueError("start_lat and start_lon must be provided.")

    field, LAT, LON, time_values, original_indices, da = prepare_field_from_xarray(
        obj=obj,
        varname=varname,
        start_step_index=start_step_index,
        max_steps=max_steps,
        divide_by_100=divide_by_100,
    )

    field = np.where((field < 80000) | (field > 200000), np.nan, field)

    allowed_mask = make_allowed_mask_from_elevation(
        LAT=LAT,
        LON=LON,
        elevation_da=elevation_da,
        elevation_on_grid=elevation_on_grid,
        max_elev_m=max_elev_m,
    )

    local_mins = find_local_mins(
        field=field,
        smooth_sigma=smooth_sigma,
        min_filter_size=min_filter_size,
        minima_kernel_shape=minima_kernel_shape,
        allowed_mask=allowed_mask,
        use_1000km_gradient_filter=True,
        gradient_radius_km=1000.0,
        dx_km=100.0,
        gradient_threshold=gradient_threshold,
        y_dist=y_dist, x_dist=x_dist,
    )

    track_arr = run_tracker_from_start(
        local_mins=local_mins,
        field=field,
        LAT=LAT,
        LON=LON,
        start_lat=start_lat,
        start_lon=start_lon,
        min_filter_size=min_filter_size,
        minima_kernel_shape=minima_kernel_shape,
        pred_mode=pred_mode,
        reference_motion_positions=reference_motion_positions,
        max_step_km=max_step_km,
        allowed_mask=allowed_mask,
        correct_to_unsmoothed=correct_to_unsmoothed,
        verbose=verbose,
    )

    if len(track_arr) == 0:
        return pd.DataFrame(
            columns=[
                "time",
                "original_step_index",
                "track_step",
                "lat",
                "lon",
                "value",
            ]
        )

    n = len(track_arr)

    track = pd.DataFrame(
        {
            "time": time_values[:n],
            "original_step_index": original_indices[:n],
            "track_step": np.arange(n),
            "lat": track_arr[:, 0],
            "lon": track_arr[:, 1],
            "value": track_arr[:, 2],
        }
    )

    return track


# =============================================================================
# REFERENCE SHIFT / FORECAST INITIALIZATION HELPERS
# =============================================================================

def choose_initialization(model_times, step_hours, original_genesis, shifted_genesis, mode):
    """Return (init index, zero-based field step index), or None.

    fixed: select latest usable init before ORIGINAL genesis; then track at
           the shifted genesis valid time using that same forecast.
    variable: select latest usable init before SHIFTED genesis instead.
    Both modes exclude lead +0 h; first eligible step is +6 h.
    """
    if mode not in ("fixed", "variable"):
        raise ValueError("init_mode must be 'fixed' or 'variable'.")
    anchor = original_genesis if mode == "fixed" else shifted_genesis
    model_times = np.asarray(model_times, dtype="datetime64[ns]")
    step_hours = np.asarray(step_hours, dtype=int)

    anchor_leads = (np.datetime64(anchor, "ns") - model_times) / np.timedelta64(1, "h")
    usable = (anchor_leads >= 6) & (anchor_leads <= 240) & np.isin(anchor_leads, step_hours)
    if not np.any(usable):
        return None

    # Latest chronological initialization (rather than simply last in array).
    candidates = np.flatnonzero(usable)
    idx_init = int(candidates[np.argmax(model_times[candidates])])
    shifted_lead = (np.datetime64(shifted_genesis, "ns") - model_times[idx_init]) / np.timedelta64(1, "h")
    step_matches = np.flatnonzero(step_hours == shifted_lead)
    if len(step_matches) == 0:
        return None  # Shifted time not represented in selected forecast.
    return idx_init, int(step_matches[0])


def get_shifted_reference_start(reference_track, shift_steps):
    """Return original and shifted ERA5 genesis information for BOTH workflows.

    The reference track has 6-hourly rows. A shift of N steps selects row N,
    preserving the same cyclone ID in both ERA5 retracking and model tracking.
    Return None if the selected reference center does not exist or is invalid.
    """
    if len(reference_track) <= shift_steps:
        return None
    original, shifted = reference_track[0], reference_track[shift_steps]
    if not np.all(np.isfinite(original[:3])) or not np.all(np.isfinite(shifted[:3])):
        return None
    original_time = pd.to_datetime(str(int(original[0])), format="%Y%m%d%H")
    shifted_time = pd.to_datetime(str(int(shifted[0])), format="%Y%m%d%H")
    return original_time, shifted_time, float(shifted[1]), float(shifted[2])


def get_reference_motion_positions(reference_track, shift_steps):
    """Return (previous, current) ERA5 lat/lon for a valid preceding 6-h step.

    None at genesis (shift 0), or if the reference points are missing/nonconsecutive.
    Used only at the FIRST tracking transition in pred_mode=3.
    """
    if shift_steps < 1 or len(reference_track) <= shift_steps:
        return None
    prev, curr = reference_track[shift_steps - 1], reference_track[shift_steps]
    if not np.all(np.isfinite(prev[:3])) or not np.all(np.isfinite(curr[:3])):
        return None
    try:
        t0 = pd.to_datetime(str(int(prev[0])), format="%Y%m%d%H")
        t1 = pd.to_datetime(str(int(curr[0])), format="%Y%m%d%H")
    except (ValueError, OverflowError):
        return None
    if t1 - t0 != pd.Timedelta(hours=6):
        return None
    return ((float(prev[1]), float(prev[2])), (float(curr[1]), float(curr[2])))


def original_reference_time(reference_track):
    """Original ERA5 genesis time, if available; used for -2 placeholders."""
    if len(reference_track) and np.isfinite(reference_track[0, 0]):
        return pd.to_datetime(str(int(reference_track[0, 0])), format="%Y%m%d%H")
    return None


def make_placeholder(reference_time, status, step_index=None):
    """One-row placeholder with the same six CSV columns for both workflows.

    -1: cyclone not detected (step_index is one-based at attempted detection).
    -2: no valid shifted ERA5 reference center (track too short/invalid).
    -3: no eligible forecast initialization or ERA5 reanalysis target time.
    """
    return pd.DataFrame({
        "time": [int(pd.Timestamp(reference_time).strftime("%Y%m%d%H")) if reference_time is not None else -2],
        "original_step_index": [int(step_index) if status == -1 else status],
        "track_step": [status], "lat": [float(status)],
        "lon": [float(status)], "value": [float(status)],
    })


def csv_completed(path):
    """A nonempty existing track CSV counts as completed, including status rows."""
    try:
        with open(path, 'r') as f:
            header = f.readline().strip()
            row = f.readline().strip()
        return header == 'time,original_step_index,track_step,lat,lon,value' and len(row.split(',')) == 6
    except OSError:
        return False


def save_track_csv(track, outfile):
    """Atomic replacement avoids treating interrupted CSV writes as complete."""
    tmp = f"{outfile}.tmp.{os.getpid()}"
    try:
        track.to_csv(tmp, index=False)
        os.replace(tmp, outfile)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


if __name__ == "__main__":

    
    import sys

    # Algorithm parameters; override using positional command-line arguments
    minima_kernel_shape = "square"  # "circle" or "square"
    min_filter_size = 5
    pred_mode = 3
    gradient_threshold = 750.0  # Pa
    genesis_shift_hours = 0
    init_mode = "variable"

    if len(sys.argv) not in (1, 3, 6, 7):
        raise SystemExit(
            f"Usage: {sys.argv[0]} [SHIFT_HOURS INIT_MODE [MINIMA_KERNEL_SHAPE MIN_FILTER_SIZE PRED_MODE [GRADIENT_THRESHOLD_PA]]]"
        )

    if len(sys.argv) >= 3:
        genesis_shift_hours = int(sys.argv[1])
        init_mode = sys.argv[2]

    if len(sys.argv) >= 6:
        minima_kernel_shape = sys.argv[3].lower()
        min_filter_size = int(sys.argv[4])
        pred_mode = int(sys.argv[5])
    if len(sys.argv) == 7:
        gradient_threshold = float(sys.argv[6])

    if genesis_shift_hours < 0 or genesis_shift_hours % 6 != 0:
        raise ValueError("genesis_shift_hours must be a nonnegative multiple of 6.")
    if init_mode not in ("fixed", "variable"):
        raise ValueError("init_mode must be fixed or variable.")
    if minima_kernel_shape not in ("square", "circle"):
        raise ValueError("minima_kernel_shape must be square or circle.")
    if min_filter_size < 1 or min_filter_size % 2 == 0:
        raise ValueError("min_filter_size must be a positive odd integer.")
    if pred_mode not in (0, 1, 2, 3):
        raise ValueError("pred_mode must be 0, 1, 2, or 3.")
    if not np.isfinite(gradient_threshold) or gradient_threshold < 0:
        raise ValueError("gradient_threshold must be a finite, nonnegative value in Pa.")

    config_suffix = (f"mks_{minima_kernel_shape}-mfs_{min_filter_size}-pm_{pred_mode}"
                     f"-gt_{gradient_threshold:g}")
    genesis_shift_steps = genesis_shift_hours // 6

    print(f"Settings: shift={genesis_shift_hours}h, mode={init_mode}, "
        f"kernel={minima_kernel_shape}, filter_size={min_filter_size}, "
        f"pred_mode={pred_mode}, gradient_threshold={gradient_threshold:g} Pa")


    for label, required in (("reference tracks", REFERENCE_TRACKS),
                            ("reference index", REFERENCE_INDEX),
                            ("projection file", PROJECTION_FILE)):
        if not required.is_file():
            raise FileNotFoundError(f"Missing {label}: {required}. See CODE_USAGE.md for path settings.")

    print('Loading Crawford EASE2 projection: elevation, grid distances and coordinates')
    from netCDF4 import Dataset
    projpath = str(PROJECTION_FILE)

    with Dataset(projpath) as projnc:
        def get_proj(name):
            return np.asarray(np.ma.filled(projnc.variables[name][:], np.nan), dtype=np.float64)
        elevation_grid = get_proj('z')
        y_dist = get_proj('yDistance') / 1000.0  # Crawford file: meters -> km
        x_dist = get_proj('xDistance') / 1000.0
        def get_coord(names):
            for name in names:
                if name in projnc.variables:
                    return get_proj(name)
            raise KeyError(f'Cannot find any of {names} in projection variables: {list(projnc.variables)}')
        lat_grid = get_coord(('lat', 'latitude', 'lats', 'Latitude', 'LAT'))
        lon_grid = get_coord(('lon', 'longitude', 'lons', 'Longitude', 'LON'))

    assert elevation_grid.shape == y_dist.shape == x_dist.shape == lat_grid.shape == lon_grid.shape, \
        'Crawford projection variables have inconsistent shapes'
    print(f'Projection grid: {elevation_grid.shape}; x/y cell sizes in km')

    for datamode in ['ERA5','forecast']:
        if datamode == 'ERA5':
            outdir = (
                str(TRACKING_ROOT) + "/"
                f"era5_retracked_3day_fix-split_shift{genesis_shift_hours}h/"
                f"{config_suffix}"
            )
            os.makedirs(outdir, exist_ok=True)
            lock_path = os.path.join(outdir, '.era5_tracking.lock')

            # Lock before checking completeness: parallel fixed/variable jobs
            # cannot both regenerate the same ERA5 files.
            with open(lock_path, 'a+') as lock_file:
                fcntl.flock(lock_file, fcntl.LOCK_EX)
                try:
                    idx_file = str(REFERENCE_INDEX)
                    expected_tracks = len(np.loadtxt(idx_file, dtype=np.int64, ndmin=2))

                    missing = [i for i in range(expected_tracks)
                               if not csv_completed(os.path.join(outdir, f'{i:05d}.csv'))]
                    if not missing:
                        print(f'Skip ERA5: {expected_tracks} CSVs already completed in {outdir}', flush=True)
                    else:
                        print(f'ERA5: {len(missing)}/{expected_tracks} CSVs missing or header-only; resuming.', flush=True)
                        print('Loading Tracks')
                        TK_e5 = np.loadtxt(str(REFERENCE_TRACKS))
                        idx_e5 = np.loadtxt(str(REFERENCE_INDEX)).astype(np.int64)
                        tk_obj = [TK_e5[idx[0]:idx[1]] for idx in idx_e5]
                        print(len(tk_obj), 'tracks')

                        print('Loading ERA5 reprojected MSL')
                        # ERA5 input is six-hourly; retain 40 six-hourly steps from shifted genesis.
                        era5_files = sorted(glob.glob(ERA5_SLP_GLOB))
                        if not era5_files:
                            raise FileNotFoundError(f"No ERA5 SLP files match: {ERA5_SLP_GLOB}")
                        ds0 = xr.open_mfdataset(era5_files)
                        ds0 = ds0.rename({'MSL':'msl','x':'u','y':'v'})
                        ds0 = ds0.assign_coords({
                            "lat": (("v", "u"), lat_grid),
                            "lon": (("v", "u"), lon_grid),
                        })
                        # The tracking loop advances by one array index per six-hour step.
                        # Reject hourly or irregular input rather than silently mislabeling time.
                        raw_times = pd.to_datetime(ds0['time'].values).values
                        if len(raw_times) > 1 and not np.all(np.diff(raw_times) == np.timedelta64(6, 'h')):
                            raise ValueError(
                                'ERA5 projected SLP must have continuous 6-hourly time steps. '
                                'Supply a six-hourly selection of the projected fields.'
                            )
                        ds0 = ds0.compute()
                        print(ds0['msl'].shape, ds0.nbytes / 1024**3)

                        # Avoid calling np.where(...) on every cyclone in the full hourly archive.
                        era5_times = pd.to_datetime(ds0['time'].values)
                        time_index = pd.Index(era5_times)
                        counts = defaultdict(int)
                        print('Start ERA5 re-tracking; shift=', genesis_shift_hours)
                        for i in tqdm(range(len(tk_obj)), desc='ERA5', dynamic_ncols=True):
                            outfile = os.path.join(outdir, f"{i:05d}.csv")
                            if csv_completed(outfile):
                                counts['already_exists'] += 1
                                continue

                            reference_track = tk_obj[i]
                            reference_start = get_shifted_reference_start(reference_track, genesis_shift_steps)
                            if reference_start is None:
                                track = make_placeholder(original_reference_time(reference_track), -2)
                                counts['short_reference'] += 1
                                save_track_csv(track, outfile)
                                continue

                            orig_time, shifted_time, start_lat, start_lon = reference_start
                            # The matching timestamp and ERA5 center are IDENTICAL to those used
                            # in the forecast workflow for this genesis_shift_hours setting.
                            i0 = time_index.get_indexer([shifted_time])[0]
                            if i0 < 0:
                                track = make_placeholder(shifted_time, -3)
                                counts['missing_era5_time'] += 1
                                save_track_csv(track, outfile)
                                continue

                            # Select 40 ERA5 analysis fields starting at the reference
                            # center's valid time (now shifted, rather than real genesis).
                            ds_track = ds0.isel(time=slice(i0, i0 + 40))
                            track = track_from_xarray_object(
                                obj=ds_track,
                                varname='msl',
                                start_step_index=0,
                                start_lat=start_lat,
                                start_lon=start_lon,
                                divide_by_100=False,
                                max_steps=None,
                                min_filter_size=min_filter_size,
                                minima_kernel_shape=minima_kernel_shape,
                                smooth_sigma=0.0,
                                pred_mode=pred_mode,
                                reference_motion_positions=(get_reference_motion_positions(reference_track, genesis_shift_steps)
                                                            if pred_mode == 3 else None),
                                gradient_threshold=gradient_threshold,
                                y_dist=y_dist, x_dist=x_dist,
                                max_step_km=900.0,
                                elevation_on_grid=elevation_grid,
                                max_elev_m=1500.0,
                                correct_to_unsmoothed=False,
                                verbose=False,
                            )

                            if len(track) == 0:
                                # One-based original_step_index: 1 is the first ERA5 six-hourly
                                # field at the shifted reference time (not a forecast lead).
                                track = make_placeholder(shifted_time, -1, step_index=1)
                                counts['detection_failed'] += 1
                            else:
                                track = track.copy()
                                track['time'] = pd.to_datetime(track['time']).dt.strftime('%Y%m%d%H').astype(int)
                                counts['detected'] += 1

                            save_track_csv(track, outfile)

                        print('ERA5 tracking summary:', dict(counts))
                        print_timing()
                        TIMING.clear()
                        ds0.close()
                finally:
                    fcntl.flock(lock_file, fcntl.LOCK_UN)

        if datamode == 'forecast':
            
            models = selected_models()
            print(f"Processing {len(models)} configured models")

            print('Loading ERA5 Tracks')

            TK_e5 = np.loadtxt(str(REFERENCE_TRACKS))
            idx_e5 = np.loadtxt(str(REFERENCE_INDEX)).astype(np.int64)

            tk_obj = []
            for idx in idx_e5:
                tk_obj.append(TK_e5[idx[0]:idx[1]])

            print(len(tk_obj), 'tracks')

            for model in models:
                # Skip model entirely if all track CSVs are already complete
                outdir = (
                    str(TRACKING_ROOT) + "/"
                    f"model_tracks_3day_fix-split_shift{genesis_shift_hours}h_{init_mode}/"
                    f"{model}-{config_suffix}"
                )

                if os.path.isdir(outdir) and all(
                    csv_completed(os.path.join(outdir, f"{i:05d}.csv"))
                    for i in range(len(tk_obj))
                ):
                    print(f"Skipping {model}: all {len(tk_obj)} tracks already completed.", flush=True)
                    continue

                print("Loading model data", model)
                files = sorted(glob.glob(
                    FORECAST_GLOB.format(model=model, data_root=DATA_ROOT)
                ))
                if not files:
                    print(f"Skipping {model}: no model files found.")
                    continue

                ds = xr.open_mfdataset(files)

                # Apply a common 72-hour initialization schedule, including to daily
                # models. Anchor to January 1 of the first data year without restarting.
                model_times_all = pd.to_datetime(ds["time"].values)
                if len(model_times_all) == 0:
                    print(f"Skipping {model}: no initialization times available.")
                    ds.close()
                    continue
                t0 = np.datetime64(f"{model_times_all[0].year}-01-01", "ns")
                day_from_jan1 = ((model_times_all.values.astype("datetime64[ns]") - t0)
                                 / np.timedelta64(1, "D")).astype(int)
                keep_time = (day_from_jan1 % 3 == 0)
                ds = ds.isel(time=np.flatnonzero(keep_time))
                model_times = pd.to_datetime(ds["time"].values)
                print(f"3-day initialization schedule: {len(model_times)}/{len(model_times_all)} "
                      f"initializations retained; anchor={t0}")
                if len(model_times) == 0:
                    print(f"Skipping {model}: no initializations on the common 3-day schedule.")
                    ds.close()
                    continue

                os.makedirs(outdir, exist_ok=True)

                # Retain forecast leads +6, +12, ..., +240 h (not lead zero).
                step_hours_all = (ds["step"].values / np.timedelta64(1, "h")).astype(int)
                keep_step = (step_hours_all % 6 == 0) & (step_hours_all >= 6) & (step_hours_all <= 240)
                ds = ds.isel(step=np.where(keep_step)[0])
                step_hours = (ds["step"].values / np.timedelta64(1, "h")).astype(int)
                print("steps:", step_hours, "nstep =", len(step_hours))
                if len(step_hours) == 0:
                    print(f"Skipping {model}: no valid +6 to +240 h forecast steps.")
                    ds.close()
                    continue

                # Compute and cache one selected 3-day initialization at a time;
                # do not load all forecast initializations into memory.
                cached_init_idx, cached_ds_track = None, None
                counts = defaultdict(int)
                print("Start", model, "shift=", genesis_shift_hours, "init_mode=", init_mode)
                for i in tqdm(range(len(tk_obj)), desc=model, dynamic_ncols=True):
                    outfile = os.path.join(outdir, f"{i:05d}.csv")
                    if csv_completed(outfile):
                        counts["already_exists"] += 1
                        continue

                    reference_track = tk_obj[i]
                    reference_start = get_shifted_reference_start(reference_track, genesis_shift_steps)
                    if reference_start is None:
                        # The SAME -2 condition is applied in ERA5 re-tracking.
                        track = make_placeholder(original_reference_time(reference_track), -2)
                        counts["short_reference"] += 1
                        save_track_csv(track, outfile)
                        continue

                    orig_time, shifted_time, start_lat, start_lon = reference_start

                    selection = choose_initialization(
                        model_times, step_hours, orig_time, shifted_time, init_mode
                    )
                    if selection is None:
                        # A valid shifted reference point exists, but no eligible
                        # initialization/forecast lead exists under the chosen mode.
                        track = make_placeholder(shifted_time, -3)
                        counts["no_eligible_init"] += 1
                        save_track_csv(track, outfile)
                        continue

                    idx_init, start_step_index = selection  # internal zero-based index
                    if idx_init != cached_init_idx:
                        cached_ds_track = ds.isel(time=idx_init).compute()
                        cached_init_idx = idx_init

                    track = track_from_xarray_object(
                        obj=cached_ds_track,
                        varname="msl",
                        start_step_index=start_step_index,
                        start_lat=start_lat,
                        start_lon=start_lon,
                        divide_by_100=False,
                        max_steps=None,
                        min_filter_size=min_filter_size,
                        minima_kernel_shape=minima_kernel_shape,
                        smooth_sigma=0.0,
                        pred_mode=pred_mode,
                        reference_motion_positions=(get_reference_motion_positions(reference_track, genesis_shift_steps)
                                                    if pred_mode == 3 else None),
                        gradient_threshold=gradient_threshold,
                        y_dist=y_dist, x_dist=x_dist,
                        max_step_km=900.0,
                        elevation_on_grid=elevation_grid,
                        max_elev_m=1500.0,
                        correct_to_unsmoothed=False,
                        verbose=False,
                    )

                    if len(track) == 0:
                        # Output step is 1-based: +6 h -> index 1.
                        track = make_placeholder(shifted_time, -1, step_index=start_step_index + 1)
                        counts["detection_failed"] += 1
                    else:
                        track = track.copy()
                        track["time"] = pd.to_datetime(track["time"]).dt.strftime("%Y%m%d%H").astype(int)
                        counts["detected"] += 1

                    save_track_csv(track, outfile)

                print("Tracking summary:", model, dict(counts))
                print_timing()
                TIMING.clear()
                ds.close()
