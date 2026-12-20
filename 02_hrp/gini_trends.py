"""Regional Gini trends by HRP type and the comparison between two periods.

Trends: annual mean Gini coefficient of major basins by static HRP type and region, with
Theil-Sen slopes (x100 = percentage points per year) and two-sided Mann-Kendall tests.
Periods: mean annual change (last minus first value, divided by 15) in 1990-2005 and 2005-2020,
compared within each region with two-sided paired Wilcoxon signed-rank tests.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pymannkendall as mk
from scipy import stats

PATHS = json.loads((Path(__file__).resolve().parents[1] / "paths.json").read_text(encoding="utf-8"))
RUN = Path(PATHS["HRP_RUN"])
OUT = Path(__file__).resolve().parent / "gini_results"
YEARS = list(range(1990, 2021))
TYPES = {"Near-river": "River-adjacent", "Dispersion": "Diffuse", "Far-river": "River-detached"}


def gini(path):
    """Distance-ordered Gini coefficient of each annual profile of 100 bands."""
    d = pd.read_csv(path)
    w = d.pivot(index="year", columns="gradient", values="SUM").reindex(index=YEARS, columns=range(1, 101))
    a = w.to_numpy(float)
    if not np.isfinite(a).all() or (a < 0).any() or (a.sum(axis=1) <= 0).any():
        raise ValueError(f"Invalid profile: {path}")
    q = a / a.sum(axis=1, keepdims=True)
    centre = (np.arange(1, 101) - 0.5) / 100
    return np.abs(2 * (q * centre).sum(axis=1) - 1 + q[:, 0] / 100)


def main():
    static = pd.read_csv(RUN / "main/static_hrp.csv")
    major = static[static.level.eq("major")].set_index("unit_key")
    region = pd.read_csv(PATHS["REGION_CSV"]).set_index("unit_key").region.reindex(major.index)
    if len(major) != 80 or region.isna().any():
        raise ValueError("Expected 80 major basins with a region each")
    g = pd.DataFrame({k: gini(RUN / "profiles/major" / f"{k}_profiles.csv") for k in major.index}, index=YEARS).T
    g.columns.name = "year"

    trends = []
    for code, name in TYPES.items():
        for reg in ("North", "South"):
            sel = major.HRP_type.eq(code) & region.eq(reg)
            r = mk.original_test(g[sel].mean().to_numpy())
            trends.append(dict(HRP_type=name, region=f"Global {reg}", n=int(sel.sum()),
                               slope_pp_per_year=100 * r.slope, p=r.p, trend=r.trend))
    p1, p2 = (g[2005] - g[1990]) / 15, (g[2020] - g[2005]) / 15
    periods = []
    for reg in ("North", "South"):
        sel = region.eq(reg)
        periods.append(dict(region=f"Global {reg}", n=int(sel.sum()), mean_1990_2005=p1[sel].mean(),
                            mean_2005_2020=p2[sel].mean(), wilcoxon_p=stats.wilcoxon(p1[sel], p2[sel]).pvalue))

    OUT.mkdir(exist_ok=True)
    trends, periods = pd.DataFrame(trends), pd.DataFrame(periods)
    g.to_csv(OUT / "annual_gini_major_basins.csv")
    trends.to_csv(OUT / "gini_trends_by_type_region.csv", index=False)
    periods.to_csv(OUT / "gini_period_comparison.csv", index=False)
    print(trends.to_string(index=False), "\n\n", periods.to_string(index=False), sep="")


if __name__ == "__main__":
    main()
