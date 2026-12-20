"""Keep only the Argentine Rio Negro in the NEGRO major basin.

The MRB layer holds two basins named NEGRO: the Rio Negro of Argentina and a small basin that
drains to the North Pacific in Central America. This script keeps the Argentine polygon and the
river features that intersect it, and writes the major-basin input table (MAJOR_HRP_INPUTS)
read by the HRP and distance-trend scripts. Source shapefiles are not modified.
"""
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

PATHS = json.loads((Path(__file__).resolve().parents[1] / "paths.json").read_text(encoding="utf-8"))
NETWORK_TABLE = Path(PATHS["NETWORK_RUN"]) / "06_major_rule_networks.csv"
OUTPUT_TABLE = Path(PATHS["MAJOR_HRP_INPUTS"])
# Interior point of the retained polygon: longitude -80 to -50, latitude -55 to -25.
LON, LAT = (-80, -50), (-55, -25)


def polygons(geom):
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [p for g in getattr(geom, "geoms", []) for p in polygons(g)]


def main():
    table = pd.read_csv(NETWORK_TABLE)
    if len(table) != 80 or not table.major.is_unique:
        raise ValueError("Expected 80 uniquely named major basins")
    row = table.set_index("major").loc["NEGRO"]
    basin = gpd.read_file(row.basin_shp).to_crs(4326)
    parts = [p for g in basin.geometry for p in polygons(shapely.make_valid(g))]
    keep = [p for p in parts if LON[0] < p.representative_point().x < LON[1]
            and LAT[0] < p.representative_point().y < LAT[1]]
    if len(keep) != 1:
        raise ValueError(f"Expected one Argentine polygon, found {len(keep)}")
    target = gpd.GeoDataFrame({"major": ["NEGRO"]}, geometry=keep, crs=4326)
    rivers = gpd.read_file(row.river_shp_original).to_crs(4326)
    rivers_kept = rivers[rivers.intersects(keep[0])].copy()
    if rivers_kept.empty:
        raise ValueError("No river feature intersects the retained polygon")

    out = OUTPUT_TABLE.parent
    out.mkdir(parents=True, exist_ok=True)
    basin_path = out / "NEGRO_argentina_basin.gpkg"
    river_path = out / "NEGRO_argentina_original_rivers.gpkg"
    target.to_file(basin_path, driver="GPKG", index=False)
    rivers_kept.to_file(river_path, driver="GPKG", index=False)
    mask = table.major.eq("NEGRO")
    table.loc[mask, "basin_shp"] = str(basin_path)
    table.loc[mask, "river_shp_original"] = str(river_path)
    table[["major", "basin_shp", "river_shp", "river_shp_original"]].to_csv(
        OUTPUT_TABLE, index=False, encoding="utf-8-sig")
    area = float(target.to_crs(6933).area.iloc[0] / 1e6)
    print(f"Polygons: {len(parts)} -> 1; area {area:,.0f} km2; "
          f"river features: {len(rivers)} -> {len(rivers_kept)}\nWritten: {OUTPUT_TABLE}")


if __name__ == "__main__":
    main()
