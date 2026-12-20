# HRP analysis scripts

Analysis code for "Settlement patterns around rivers amplify future flood exposure
in the Global South". The scripts cover basin selection and river networks,
classification of human–river proximity (HRP) types, temporal trends, and flood
exposure. Figure layout and the supplementary sensitivity analyses are not included.

## Scripts in order of use

**1. Basins and river networks**

| Script | Purpose |
|---|---|
| `01_networks/select_hydrobasins_tributaries_v2.py` | Select tributary sub-basins from HydroBASINS |
| `01_networks/extract_subbasin_rivers_hydrorivers.py` | Extract river networks from HydroRIVERS and check outlets; gives the final sub-basin list |
| `01_networks/correct_negro_boundary.py` | Keep the Argentine Rio Negro in the NEGRO basin and write the major-basin input table |

**2. HRP types and trends**

| Script | Purpose |
|---|---|
| `02_hrp/hrp_rerun_v3.py` | Population–distance profiles, effective radius, threshold, static and annual HRP types |
| `02_hrp/match_hydroclimatic_belts.py` | Assign basins to hydroclimatic belts |
| `02_hrp/hrp_downstream_v3.py` | Assign basins to the Global North or South; type composition, type changes, Gini coefficients |
| `02_hrp/gini_trends.py` | Gini trends by type and region, and comparison of 1990–2005 with 2005–2020 (Fig. 2c, d) |
| `02_hrp/fig2b_zone_shares.py` | Population shares within concentration zones (Fig. 2b) |
| `02_hrp/major_pixel_distance_trends.py` | Trends in population-weighted mean distance to rivers, major basins |
| `02_hrp/02_rerun_subbasin_riverward.py` | The same trends for sub-basins |
| `02_hrp/fit_fig1c.py` | Pareto fits to cumulative population–distance profiles (Fig. 1c) |
| `02_hrp/calculate_fig1d_distances.py` | Concentration-zone midpoint distances |
| `02_hrp/scaling_regressions.py` | Scaling of midpoint distance with basin area (Fig. 1d); run with `--input method1_midpoint_all375.csv` from the previous script |

**3. Flood exposure**

| Script | Purpose |
|---|---|
| `03_flood/flood_exposure.py` | Exposed population and flood-zone fractions, 1990–2020 and 2030–2080 |
| `03_flood/flood_area_weighted.py` | Area-weighted flood-zone extent |
| `03_flood/flood_concentration_analysis.py` | Exposed share, concentration ratio and regional tests for major basins (Fig. 3) |
| `03_flood/subbasin_future_changes.py` | Projected changes for sub-basins |

## Setup

Install the packages in `requirements.txt`. Set the data and output locations in
`paths.json`; `DATA_PATHS.md` describes each entry. Input datasets are public and
are not included here. Sources are listed in the Supplementary Information of the
article (Table S5).

Output folders are timestamped. After a new run, update the entries in `paths.json`
that later scripts read.

## Version history

**v1.1.0**
- Updated the major-basin inputs and results.
- Standard errors and confidence bands of the scaling regressions are clustered by
  parent major basin.
- Added scripts for Gini trends and for sub-basin flood exposure.

**v1.0.0**
- Initial release.
