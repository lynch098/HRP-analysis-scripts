# Data paths

Set these entries in `paths.json` before running the scripts. Use absolute paths with forward
slashes. Entries under `results/` are written by the scripts.

| Key | Content |
|---|---|
| `HYDRORIVERS` | HydroRIVERS v1.0, global shapefile |
| `HYDROBASINS_DIR` | HydroBASINS v1c, standard format, levels 1–12, one shapefile per region and level |
| `MAJOR_MANIFEST` | List of the 80 major basins with columns `basin_name`, `basin_shp` and `river_shp` |
| `SELECTION_OUTPUT_ROOT` | Output folder of the sub-basin selection |
| `SELECTION_RUN` | Selection run to use |
| `NETWORK_OUTPUT_ROOT` | Output folder of the river-network extraction |
| `NETWORK_RUN` | Network run to use; holds `04_subbasin_master.csv` and `06_major_rule_networks.csv` |
| `MAJOR_HRP_INPUTS` | Major-basin input table written by `correct_negro_boundary.py` |
| `POP_DIR` | GlobPOP counts, `GlobPOP_Count_30arc_{year}_I32.tiff`, 1990–2020 |
| `HRP_OUTPUT_ROOT` | Output folder of the HRP classification |
| `HRP_RUN` | HRP run to use |
| `STATIC_CSV` | Static HRP types of the HRP run |
| `SOUTH_SHP` | Polygon of Global South countries |
| `REGION_CSV` | Region table written by `hrp_downstream_v3.py` |
| `BELT_SHP` | Hydroclimatic belts (Meybeck et al., 2013) |
| `MAJOR_TREND_OUTPUT_ROOT` | Output folder of the distance trends, major basins |
| `SUBBASIN_TREND_OUTPUT_ROOT` | Output folder of the distance trends, sub-basins |
| `AQUEDUCT_DIR` | Aqueduct Floods Hazard Maps v2, riverine, 100-year return period; keep the original file names |
| `WATER_JRC_DIR` | JRC yearly water classification, 1990–2020 |
| `WATER_RASTER` | Single water raster; only used with `WATER_MODE = "raster"` |
| `SSP_POP_DIR` | Gridded SSP population projections |
| `GDP_RASTER` | Gridded total GDP (PPP) |
| `FLOOD_OUTPUT_ROOT` | Output folder of the flood exposure analysis |
| `LEVELS_CSV` | Exposure table of the flood run |
| `FLOOD_AREA_OUTPUT_ROOT` | Output folder of the area-weighted flood-zone extent |
| `AREA_CSV` | Table written by `flood_area_weighted.py` |

Shapefile paths stored inside the CSV tables must also be valid on the computer used. Keep the
HRP run, the region table and the flood tables from the same set of runs.
