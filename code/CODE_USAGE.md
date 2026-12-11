# WP-MIP cyclone tracking: source code and usage

**Author:** Mingshi Yang  
**Affiliation:** Department of Climate, Meteorology & Atmospheric Sciences, University of Illinois Urbana-Champaign

These scripts identify and link six-hourly cyclone centers in ERA5 and WP-MIP sea-level pressure (SLP) fields, then compile the resulting tracks into indexed datasets. Tracking is initialized using cyclone times and positions from a common ERA5 reference catalog. The scripts support daily and three-day forecast initialization schedules, shifted tracking starts, and fixed or variable forecast initialization selection.

## Scripts

| Script | Purpose |
| --- | --- |
| `obj_based_tracking_1day.py` | Track ERA5 and WP-MIP models with daily forecast initializations. |
| `obj_based_tracking_3day.py` | Track ERA5 and WP-MIP models on a common 72-hour initialization schedule. |
| `organize_tracks_1day.py` | Compile daily-initialization per-cyclone CSV files into indexed text datasets. |
| `organize_tracks_3day.py` | Compile three-day-initialization per-cyclone CSV files into indexed text datasets. |

## Requirements

**Environment:** Linux or another Unix-compatible system with Python and the following packages:

```bash
python -m pip install numpy pandas xarray scipy scikit-image numba tqdm netCDF4 'dask[array]'
```

**Input data:**

1. **ERA5 reference catalog:** A track file and corresponding index file. Reference records begin with UTC time (`YYYYMMDDHH`), latitude, and longitude, at six-hour intervals. The index file identifies each reference cyclone.
2. **100-km EASE2 North Polar projection:** A NetCDF grid file (`EASE2_N0_100km_Projection.nc`) containing the latitude/longitude coordinates, elevation (`z`), and grid distances (`xDistance`, `yDistance`).
3. **Projected ERA5 SLP:** NetCDF files containing `MSL(time, y, x)` in Pa on the projection grid, with consecutive six-hourly time coordinates.
4. **Projected WP-MIP forecast SLP:** NetCDF files containing `msl(time, step, v, u)` or compatible coordinates, with SLP in Pa, forecast initialization times in `time`, and `timedelta64` lead times in `step`.

The reference-catalog generation and ERA5/forecast tracking use the same **100-km EASE2 projection**. Reprojection scripts are not included; see [Crawford's cyclone-tracking implementation (v13.2)](https://github.com/alexcrawford0927/cyclonetracking/tree/v13.2) for the projection methodology.

## Configure paths and models

Set the input and output directories through environment variables:

```bash
export WPMIP_DATA_ROOT=/path/to/wpmip_data
export WPMIP_TRACKING_ROOT=/path/to/tracking_output
export WPMIP_REFERENCE_TRACKS=/path/to/ERA5_reference/tracks.txt
export WPMIP_REFERENCE_INDEX=/path/to/ERA5_reference/track_indices.txt
export WPMIP_PROJECTION_FILE=/path/to/EASE2_N0_100km_Projection.nc
export WPMIP_ERA5_SLP_GLOB='/path/to/projected_era5/*.nc'
export WPMIP_FORECAST_GLOB='{data_root}/reproj_msl/msl_{model}_sl_*_reproj.nc'
```

The `{model}` placeholder in `WPMIP_FORECAST_GLOB` is replaced by the model identifier. The optional `{data_root}` placeholder refers to `WPMIP_DATA_ROOT`. All input fields must use compatible coordinates and units.

Each tracker contains a `DEFAULT_MODELS` list. To select or add models without editing the scripts, set `WPMIP_MODELS` to a comma-separated list:

```bash
export WPMIP_MODELS='oic_cwao_ai_01,oic_cwao_pm_01,oic_cwao_hy_01'
```

The `1day` tracker selects models with daily forecast initialization. The `3day` tracker uses a common 72-hour schedule anchored to January 1 of the first forecast year; models with daily initializations are sampled onto this schedule.

## Run tracking

The tracking command accepts, in order, the **tracking-start shift (hours)**, **initialization mode**, **minimum-kernel shape**, **minimum-filter size**, **prediction mode**, and **pressure-gradient threshold (Pa)**.

```bash
# Daily initialization; 12-hour shift; fixed forecast initialization
python obj_based_tracking_1day.py 12 fixed square 5 3 750

# Three-day initialization; 12-hour shift; variable forecast initialization
python obj_based_tracking_3day.py 12 variable square 5 3 750
```

The supported tracking-start shifts for this dataset are `0`, `6`, `12`, `18`, and `24` hours. In `fixed` mode, the forecast initialization is selected relative to the original ERA5 genesis and retained across shifts. In `variable` mode, it is selected relative to each shifted tracking start. ERA5 retracking is shared between the two initialization modes.

Each tracking run writes per-cyclone CSV files, such as `00052.csv`, with reference cyclone IDs retained.

## Compile track files

After the relevant tracking runs have finished, run the corresponding organizer:

```bash
# Last argument: number of parallel directory workers
python organize_tracks_1day.py square 5 3 750 8
python organize_tracks_3day.py square 5 3 750 8
```

Each organizer discovers matching experiment directories under `WPMIP_TRACKING_ROOT` and produces:

- `_all_tracks.txt` — six-column cyclone-center records;
- `_all_tracks_idxs.txt` — two-column (`start`, `end`) index into the track file.

Index row `i` corresponds to reference cyclone ID `i`; the row range is half-open (`tracks[start:end]`). A missing or unreadable per-cyclone source file raises a compilation error by default.

## Method reference

The cyclone-center detection and tracking approach follows Crawford et al. (2021), with implementation details in [Crawford's cyclone-tracking repository, v13.2](https://github.com/alexcrawford0927/cyclonetracking/tree/v13.2).

Crawford, A. D., Schreiber, E. A. P., Sommer, N., Serreze, M. C., Stroeve, J. C., & Barber, D. G. (2021). Sensitivity of Northern Hemisphere Cyclone Detection and Tracking Results to Fine Spatial and Temporal Resolution Using ERA5. *Monthly Weather Review, 149*, 2581–2598. https://doi.org/10.1175/MWR-D-20-0417.1
