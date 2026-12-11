# Data Description

This document describes the released model coverage, experiment settings, and file formats. See [README.md](README.md) for the dataset overview.

## Model coverage

The release contains **13 daily-initialized models** and **29 models on the common three-day schedule**. The `3day` data use the original three-day forecast cycles for models without daily products and subsample the daily cycles for the other models. All three-day cycles are selected on a 72-hour schedule anchored to **2024-01-01 00 UTC**.

| WP-MIP model | `1day` | `3day` source |
| --- | :---: | --- |
| `oic_babj_ai_00` | — | Native 3-day |
| `oic_cwao_ai_01` | ✓ | Subsampled from daily |
| `oic_cwao_hy_01` | ✓ | Subsampled from daily |
| `oic_cwao_pm_01` | ✓ | Subsampled from daily |
| `oic_ecmf_ai_00` | ✓ | Subsampled from daily |
| `oic_ecmf_hy_01` | ✓ | Subsampled from daily |
| `oic_ecmf_pm_00` | ✓ | Subsampled from daily |
| `oic_edzw_ai_01` | ✓ | Subsampled from daily |
| `oic_edzw_pm_00` | ✓ | Subsampled from daily |
| `oic_egrr_ai_00` | — | Native 3-day |
| `oic_egrr_pm_01` | — | Native 3-day |
| `oic_gfdl_pm_00` | ✓ | Subsampled from daily |
| `oic_kwbc_ai_00` | — | Native 3-day |
| `oic_kwbc_pm_00` | ✓ | Subsampled from daily |
| `oic_rjtd_ai_00` | ✓ | Subsampled from daily |
| `oic_rjtd_pm_00` | ✓ | Subsampled from daily |
| `oic_rksl_pm_00` | — | Native 3-day |
| `oic_rums_pm_01` | — | Native 3-day |
| `oic_sbsj_pm_01` | — | Native 3-day |
| `sic_cwao_ai_00` | — | Native 3-day |
| `sic_cwao_hy_00` | — | Native 3-day |
| `sic_cwao_pm_00` | — | Native 3-day |
| `sic_edzw_pm_00` | — | Native 3-day |
| `sic_egrr_pm_00` | — | Native 3-day |
| `sic_gfdl_pm_00` | ✓ | Subsampled from daily |
| `sic_kwbc_ai_00` | — | Native 3-day |
| `sic_kwbc_pm_00` | — | Native 3-day |
| `sic_rums_pm_00` | — | Native 3-day |
| `sic_sbsj_pm_01` | — | Native 3-day |

The model's `_pm_`, `_ai_`, or `_hy_` suffix indicates physical, AI, or hybrid forecast class. In contrast, `pm_3` in the tracking-configuration directory means *prediction mode 3*.

## Tracking configurations

All supplied datasets use `mks_square-mfs_5-pm_3-gt_750`: a 5×5 square local-minimum filter, motion-prediction mode 3, and a 750-Pa pressure-difference threshold over 1,000 km. ERA5 reference generation, ERA5 retracking, and forecast tracking use the same **100-km EASE2 North Polar grid**.

Each cadence provides shifts of **0, 6, 12, 18, and 24 h** and both initialization modes:

| Mode | Forecast initialization selection |
| --- | --- |
| `fixed` | Latest eligible initialization preceding *original* ERA5 genesis, held constant across shifts. |
| `variable` | Latest eligible initialization preceding the *shifted* tracking start; may vary between shifts. |
| `shared` | ERA5 retracking, which has no forecast initialization selection. |

The two forecast modes are equivalent at shift 0 h. ERA5 retracking is stored once per cadence, configuration, and shift. The reference-track identifier is shared across all products, independently of whether an individual model successfully detects the cyclone.

## Track and index formats

**Model and ERA5-retracked `tracks.txt`:** six whitespace-separated columns without a header.

| Column | Name | Interpretation |
| --- | --- | --- |
| 1 | `time` | UTC valid time as `YYYYMMDDHH`. |
| 2 | `original_step_index` | Forecast lead index (`n` = +6n h); for ERA5, analysis-sequence index instead. |
| 3 | `track_step` | Zero-based time step since tracking start, or a status code. |
| 4–5 | `lat`, `lon` | Center latitude (°N) and longitude (°E, 0–360). |
| 6 | `value` | Central SLP (Pa). |

Model forecast lead 0 h is excluded; valid forecast leads are **+6 to +240 h**. Tracking samples are six-hourly. ERA5 retracking considers up to 40 six-hourly fields from the shifted tracking start; model tracks use the selected initialization's available leads. A tracked cyclone may continue beyond the end of its original reference track.

**`track_indices.txt`:** two integer columns, `start` and `end`, identifying the half-open row interval `[start, end)` in `tracks.txt`. Reference cyclone ID `i` is implicitly the **zero-based row number `i`** in the index file. Each generated index file contains **1,396 reference IDs** in the present release.

**Original ERA5 reference, `data/ERA5_reference/`:** `tracks.txt` has **four columns** (`time`, `lat`, `lon`, `SLP`) with SLP in **Pa**; its `track_indices.txt` uses the same half-open index convention. This reference catalog provides the original cyclone genesis times and search locations.

If tracking cannot begin, one record contains a negative status in column 3: `-1` (no eligible center detected), `-2` (shifted reference point unavailable), or `-3` (required initialization, forecast lead, or analysis time unavailable). Status rows are not physical center observations. A successfully initiated track contains only the centers it was able to link.
