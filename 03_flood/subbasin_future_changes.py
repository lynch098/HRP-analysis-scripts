"""Projected changes in flood exposure for sub-basins, 2030-2080, with population fixed at 2020.

Regional values pool exposed population and flood-zone area over sub-basins after averaging the
five climate models. The South-North difference is tested on the log ratio of regional changes by
permuting region labels among parent major basins, because sub-basins are nested within them.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PATHS = json.loads((Path(__file__).resolve().parents[1] / "paths.json").read_text(encoding="utf-8"))
OUT = Path(__file__).resolve().parent / "subbasin_results"
KEYS = ["unit_key", "hazard", "gcm", "hazard_year"]
Y0, Y1, RCP = 2030, 2080, "rcp8p5"
N_PERM, SEED = 5000, 20261204


def load():
    """One row per sub-basin: region, parent basin, and mean exposure (E) and flood area (F)."""
    lv = pd.read_csv(PATHS["LEVELS_CSV"], low_memory=False)
    lv = lv[lv.level.eq("sub") & lv.pop_product.eq("SSP2") & lv.pop_year.eq(2020)
            & lv.hazard.eq(RCP) & lv.hazard_year.isin([Y0, Y1])]
    ar = pd.read_csv(PATHS["AREA_CSV"])
    ar = ar[ar.grid.eq("SSP")][KEYS + ["flood_area_km2", "area_km2"]]
    d = lv.merge(ar, on=KEYS, how="left", validate="one_to_one")
    if d[["E", "flood_area_km2"]].isna().any().any():
        raise ValueError("Missing exposure or flood-zone area")
    m = d.groupby(["unit_key", "hazard_year"])[["E", "flood_area_km2"]].mean().unstack()
    t = pd.DataFrame({f"{a}{y}": m[c][y] for a, c in (("E", "E"), ("F", "flood_area_km2")) for y in (Y0, Y1)})
    t["south"] = d.drop_duplicates("unit_key").set_index("unit_key").region.eq("South")
    t["parent"] = t.index.str.split("__").str[0]
    return t.loc[lv.unit_key.drop_duplicates()]


def log_ratio(labels, t):
    """Log of the South change over the North change; labels: (k, n) array, 1 = Global South."""
    s = np.atleast_2d(labels).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = {a: np.log((s @ t[f"{a}{Y1}"]) / (s @ t[f"{a}{Y0}"]))
             - np.log(((1 - s) @ t[f"{a}{Y1}"]) / ((1 - s) @ t[f"{a}{Y0}"])) for a in "EF"}
    return {"Exposed share": r["E"], "Concentration ratio": r["E"] - r["F"], "Flood-zone area share": r["F"]}


def main():
    t = load()
    own = t.south.to_numpy()
    parents = t.groupby("parent").south.mean().ge(0.5)
    pos = pd.Index(parents.index).get_indexer(t.parent)
    flip = own != parents.to_numpy()[pos]      # sub-basins whose region differs from their parent
    rng = np.random.default_rng(SEED)
    perm = np.array([rng.permutation(parents.to_numpy()) for _ in range(N_PERM)])[:, pos] ^ flip
    obs, null = log_ratio(own, t), log_ratio(perm, t)
    rows = []
    for q in obs:
        v = null[q][np.isfinite(null[q])]
        change = {}
        for reg, sel in (("South", own), ("North", ~own)):
            e = t.E2080[sel].sum() / t.E2030[sel].sum()
            f = t.F2080[sel].sum() / t.F2030[sel].sum()
            change[reg] = {"Exposed share": e, "Flood-zone area share": f, "Concentration ratio": e / f}[q]
        rows.append(dict(quantity=q, change_South=change["South"], change_North=change["North"],
                         p=(1 + np.sum(np.abs(v) >= abs(obs[q][0]) - 1e-12)) / (1 + len(v))))
    res = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    res.to_csv(OUT / "subbasin_changes_2030_2080.csv", index=False)
    print(f"Sub-basins: {len(t)} (South {own.sum()}, North {(~own).sum()}); parent basins: {len(parents)}")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
