# Tracking Code

The `code/` directory contains the source used to detect and link cyclone centers in ERA5 and WP-MIP forecasts and to organize the resulting tracks into indexed files. The released data can be read without rerunning these scripts.

## Scripts

| Script | Purpose |
| --- | --- |
| `obj_based_tracking_1day.py` | Track ERA5 and the 13 models with daily forecast initializations. |
| `obj_based_tracking_3day.py` | Track ERA5 and all 29 models using the common 72-hour initialization schedule. |
| `organize_tracks_1day.py` | Compile daily-initialized, per-cyclone CSVs into track/index pairs. |
| `organize_tracks_3day.py` | Compile three-day-initialized, per-cyclone CSVs into track/index pairs. |

The tracking algorithm identifies SLP minima within a 5×5 square neighborhood, requires a pressure difference of 750 Pa over 1,000 km, excludes elevations above 1,500 m and latitudes south of 5°N, and uses a 900-km maximum search distance. The position predictor uses a 0.75 motion factor; for shifted starts, the first linking prediction uses the preceding displacement of the original ERA5 reference cyclone, then subsequent predictions use newly tracked displacements. 

**Grid and preprocessing:** The original ERA5 catalog, ERA5 retracking, and model tracking are all based on SLP reprojected onto a **100-km EASE2 North Polar grid**. Reprojection scripts are not included; refer to Crawford et al. (2021), and [Crawford's cyclone-tracking source, v13.2](https://github.com/alexcrawford0927/cyclonetracking/tree/v13.2) for the projection/preprocessing implementation and methodological background. 

## Inputs and dependencies

Provide the original ERA5 reference track/index pair, projected six-hourly ERA5 SLP, projected forecast SLP (with initialization-time and lead-time coordinates), and the matching EASE2 grid file containing terrain and grid-distance information. SLP inputs should be in Pa. The source assumes a Linux/Unix environment and uses NumPy, pandas, xarray, SciPy, scikit-image, Numba, tqdm, netCDF4, and Dask.

Paths and model selection can be configured without changing the tracking logic:

| Environment variable | Purpose |
| --- | --- |
| `WPMIP_DATA_ROOT` | Root for source inputs and default tracking output. |
| `WPMIP_TRACKING_ROOT` | Destination for per-cyclone CSVs and compiled tracks. |
| `WPMIP_REFERENCE_TRACKS` | Original ERA5 reference `tracks.txt` (four columns). |
| `WPMIP_REFERENCE_INDEX` | Original ERA5 reference `track_indices.txt`. |
| `WPMIP_PROJECTION_FILE` | EASE2 100-km projection/terrain/grid-distance NetCDF file. |
| `WPMIP_ERA5_SLP_GLOB` | Glob for projected ERA5 SLP files. |
| `WPMIP_FORECAST_GLOB` | Forecast-file template containing `{model}` (optionally `{data_root}`). |
| `WPMIP_MODELS` | Comma-separated list of model identifiers; overrides default model list. |

For example:

```bash
export WPMIP_DATA_ROOT=/path/to/wpmip_data
export WPMIP_TRACKING_ROOT=/path/to/tracking_output
export WPMIP_REFERENCE_TRACKS=/path/to/data/ERA5_reference/tracks.txt
export WPMIP_REFERENCE_INDEX=/path/to/data/ERA5_reference/track_indices.txt
export WPMIP_PROJECTION_FILE=/path/to/EASE2_N0_100km_Projection.nc
export WPMIP_ERA5_SLP_GLOB='/path/to/reprojected_era5/*.nc'
export WPMIP_MODELS='oic_cwao_ai_01,oic_cwao_hy_01,oic_cwao_pm_01'
```

To add another model, include its identifier in `WPMIP_MODELS` (or update `DEFAULT_MODELS` in the trackers) and provide matching forecast files via `WPMIP_FORECAST_GLOB`. The `1day` driver processes models with native daily initializations; the `3day` driver selects cycles on the common schedule anchored to 2024-01-01 00 UTC.

## Execution

The tracker arguments are `SHIFT_HOURS INIT_MODE KERNEL FILTER_SIZE PRED_MODE GRADIENT_THRESHOLD_PA`; the organizers accept `KERNEL FILTER_SIZE PRED_MODE GRADIENT_THRESHOLD_PA N_WORKERS`:

```bash
python code/obj_based_tracking_1day.py 12 fixed square 5 3 750
python code/obj_based_tracking_3day.py 12 variable square 5 3 750

# Run the matching organizer after all selected shifts and modes are complete.
python code/organize_tracks_1day.py square 5 3 750 8
python code/organize_tracks_3day.py square 5 3 750 8
```

Each tracker produces one CSV per reference cyclone; each organizer compiles these into `tracks.txt` and `track_indices.txt`-equivalent output files. Source-data locations, the selected model list, and additional runs can be changed independently for each cadence. See [DATA_DESCRIPTION.md](DATA_DESCRIPTION.md) for the released output format.

## Method reference

Crawford, A. D., Schreiber, E. A. P., Sommer, N., Serreze, M. C., Stroeve, J. C., & Barber, D. G. (2021). *Sensitivity of Northern Hemisphere Cyclone Detection and Tracking Results to Fine Spatial and Temporal Resolution Using ERA5*. **Monthly Weather Review, 149**, 2581–2598. https://doi.org/10.1175/MWR-D-20-0417.1

Upstream source: [Alex Crawford's cyclone-tracking algorithm (v13.2)](https://github.com/alexcrawford0927/cyclonetracking/tree/v13.2).
