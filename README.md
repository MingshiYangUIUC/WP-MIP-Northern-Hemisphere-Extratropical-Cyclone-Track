# WP-MIP Northern Hemisphere Extratropical Cyclone Tracks

**Six-hourly cyclone tracks from WP-MIP forecasts and ERA5**

## Overview

This dataset provides cyclone-center locations and central sea-level pressure (SLP) from the 2024 WP-MIP forecasts and ERA5, using a common reference-cyclone catalog to link corresponding events across physical, AI, and hybrid forecast models.

The reference catalog was generated from ERA5 for **November 2023–January 2025** using [Crawford's cyclone-tracking algorithm (v13.2)](https://github.com/alexcrawford0927/cyclonetracking/tree/v13.2), with minimum cyclone duration and propagation distance of **24 h** and **1,000 km**, respectively. Reference times and positions provide starting locations for targeted center searches in the forecast and ERA5 SLP fields. Both the reference catalog and the subsequent ERA5/model tracking use a **100-km EASE2 North Polar projection grid**. ERA5 is retracked with the same center-detection and linking procedure applied to forecast data.

## Data products

The release provides **13 models with daily initialization** (`1day`) and **29 models on a common three-day initialization schedule** (`3day`). For the 13 daily models, the `3day` product uses forecast cycles subsampled to the common 72-hour schedule; the other 16 models contribute three-day-initialized forecasts. The schedule is anchored to **2024-01-01 00 UTC**. Full model coverage is listed in [DATA_DESCRIPTION.md](DATA_DESCRIPTION.md).

Each product includes tracking starts shifted **0, 6, 12, 18, or 24 hours** after original ERA5 cyclone genesis. These shifted starts accommodate differences in cyclone development timing and support comparisons across models. Two forecast-initialization options are provided:

- **`fixed`** — retain the latest eligible initialization preceding the original ERA5 genesis as the tracking start is shifted.
- **`variable`** — select the latest eligible initialization preceding the shifted tracking start.

At shift 0 h, the initialization choices are equivalent. ERA5 retracking is independent of this choice. All released tracks use **prediction mode 3**, which uses reference motion to guide the initial linking step after a shifted start, followed by motion estimated from the newly detected centers.

## Files

```text
wpmip-cyclone-tracks/
├── README.md
├── DATA_DESCRIPTION.md
├── CODE_DESCRIPTION.md
├── CITATION.tff
├── code/                              # Tracking and track-organization source
└── data/
    ├── ERA5_reference/                # Original reference catalog
    │   ├── tracks.txt
    │   └── track_indices.txt
    ├── 1day/
    └── 3day/
        └── mks_square-mfs_5-pm_3-gt_750/
            └── shift12h/
                ├── ERA5_retracked/
                ├── fixed/<model>/
                └── variable/<model>/
```


## Reference and citation

**Method:** Crawford, A. D., Schreiber, E. A. P., Sommer, N., Serreze, M. C., Stroeve, J. C., & Barber, D. G. (2021). *Sensitivity of Northern Hemisphere Cyclone Detection and Tracking Results to Fine Spatial and Temporal Resolution Using ERA5*. **Monthly Weather Review, 149**, 2581–2598. https://doi.org/10.1175/MWR-D-20-0417.1

**Dataset citation:** Yang, M., & Wang, Z. (2026). *WP-MIP Northern Hemisphere Extratropical Cyclone Tracks* (Version 1.0.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25076937

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25076937.svg)](https://doi.org/10.5281/zenodo.25076937)

**Repository:** [https://github.com/MingshiYangUIUC/WP-MIP-Northern-Hemisphere-Extratropical-Cyclone-Track](https://github.com/MingshiYangUIUC/WP-MIP-Northern-Hemisphere-Extratropical-Cyclone-Track)

**Contact:** mingshi3@illinois.edu  
**Data and documentation license:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)  
**Source code license:** [GNU General Public License v3.0 (GPL-3.0)](https://www.gnu.org/licenses/gpl-3.0.html)
