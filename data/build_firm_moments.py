"""Firm-level initial conditions and empirical moments from the AIDA files.

Run after data/build_regions.py.

Inputs (DATA_DIR): firm_characteristics.pkl, firms_panel.pkl, flooding_measures.pkl,
                   df_matching.csv (incorporation year only),
                   derived/firm_regions.parquet
Outputs (DATA_DIR/derived, outside the repo):
  firm_initial_conditions.parquet  2022 cross-section used to seed the model
  firm_moments.json                aggregate moments (no firm-level data)

CAVEAT - survivorship: the AIDA export contains only firms active in 2023.
Firms that closed before the download are missing, so (i) exit rates cannot
be measured, (ii) pre-2023 entry counts are biased down for early years, and
(iii) post-flood changes are conditional on survival (upper bound on firms'
performance in flooded areas).
"""
import json
import sys
import pathlib

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from config import DATA_DIR, DERIVED_DIR  # noqa: E402

REF_YEAR = 2022  # last full pre-flood year (flood: May 2023)

# Capital-good producers in the model: fabricated metals, electronics, electrical
# equipment, machinery, vehicles, repair/installation, construction.
CAPITAL_NACE2 = {25, 26, 27, 28, 29, 30, 33, 41, 42, 43}
# Left out of the model's goods economy: finance/insurance, real-estate holding,
# public administration, extraterritorial bodies.
EXCLUDED_NACE2 = {64, 65, 66, 68, 84, 99}


def sector_class(nace4: pd.Series) -> pd.Series:
    n2 = (nace4 // 100).astype("Int64")
    cls = pd.Series("consumption", index=nace4.index)
    cls[n2.isin(CAPITAL_NACE2)] = "capital"
    cls[n2.isin(EXCLUDED_NACE2) | n2.isna()] = "excluded"
    return cls


def q(s: pd.Series, ps=(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)) -> dict:
    return {f"p{int(p*100)}": float(s.quantile(p)) for p in ps}


def lognormal_fit(x: pd.Series) -> dict:
    lx = np.log(x[x > 0])
    return {"mu": float(lx.mean()), "sigma": float(lx.std()), "n": int(lx.size)}


def growth_table(panel: pd.DataFrame, group_cols, y0, y1, var) -> pd.DataFrame:
    a = panel[panel.year == y0].set_index("id_aida")[var]
    b = panel[panel.year == y1].set_index("id_aida")[var]
    d = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    d = d[(d.a > 0) & (d.b > 0)]
    d["dlog"] = np.log(d.b) - np.log(d.a)
    d = d.join(group_cols)
    return d


def main():
    fi = pd.read_pickle(DATA_DIR / "firm_characteristics.pkl")
    p = pd.read_pickle(DATA_DIR / "firms_panel.pkl")
    p["year"] = p["year"].astype(int)
    fm = pd.read_pickle(DATA_DIR / "flooding_measures.pkl")
    fr = pd.read_parquet(DERIVED_DIR / "firm_regions.parquet")

    info = (fi[["id_aida", "nace_rev_2"]]
            .merge(fm[["id_aida", "is_hq_flooded", "is_ou_flooded"]], on="id_aida", how="left")
            .merge(fr[["id_aida", "pro_com", "region"]], on="id_aida", how="left"))
    info["sector"] = sector_class(info.nace_rev_2)
    info["flooded"] = (info.is_hq_flooded.astype("boolean").fillna(False)
                       | info.is_ou_flooded.astype("boolean").fillna(False)).astype(bool)

    # incorporation year: stored as an Excel date serial in the raw export
    inc = pd.read_csv(DATA_DIR / "df_matching.csv", usecols=["id_aida", "incorporation_year"],
                      low_memory=False)
    serial = pd.to_numeric(inc.incorporation_year, errors="coerce")
    inc["inc_year"] = (pd.Timestamp("1899-12-30") + pd.to_timedelta(serial, unit="D")).dt.year
    info = info.merge(inc[["id_aida", "inc_year"]], on="id_aida", how="left")

    ref = p[p.year == REF_YEAR].merge(info, on="id_aida")  # info carries nace_rev_2
    model_pop = ref[(ref.sector != "excluded") & (ref.region != "outside_ER") & ref.region.notna()
                    & (ref.employees > 0) & (ref.revenue > 0)].copy()
    model_pop["area"] = model_pop.region.str.split("_").str[0]
    model_pop["lab_prod"] = model_pop.revenue / model_pop.employees        # kEUR per worker
    model_pop["cap_per_worker"] = model_pop.tangible.clip(lower=0) / model_pop.employees
    cols = ["id_aida", "pro_com", "region", "sector", "flooded", "employees", "revenue",
            "tangible", "lab_prod", "cap_per_worker", "inc_year"]
    model_pop[cols].to_parquet(DERIVED_DIR / "firm_initial_conditions.parquet")

    m = {"reference_year": REF_YEAR,
         "caveat": "AIDA export contains only firms active in 2023 (survivorship bias): "
                   "no exits observable; post-flood changes are conditional on survival.",
         "sector_definition": {"capital_nace2": sorted(CAPITAL_NACE2),
                               "excluded_nace2": sorted(EXCLUDED_NACE2)},
         "counts": {}, "by_cell": {}, "flood_exposure": {}, "pre_post": {}, "entry": {}}

    m["counts"] = {
        "firms_in_export": int(len(fi)),
        "firms_ref_year_with_employees_and_revenue": int(len(model_pop)),
        "firms_by_region_all": info.region.value_counts(dropna=False).to_dict(),
        "employees_by_region_ref": model_pop.groupby("region").employees.sum().astype(float).to_dict(),
        "firms_by_region_sector_ref": {f"{r}|{s}": int(n) for (r, s), n in
                                       model_pop.groupby(["region", "sector"]).size().items()},
    }

    for (r, s), g in model_pop.groupby(["region", "sector"]):
        m["by_cell"][f"{r}|{s}"] = {
            "n_firms": int(len(g)),
            "employees_total": float(g.employees.sum()),
            "employees": {**q(g.employees), "mean": float(g.employees.mean()),
                          "lognormal": lognormal_fit(g.employees)},
            "lab_prod_keur": {**q(g.lab_prod), "lognormal": lognormal_fit(g.lab_prod)},
            "cap_per_worker_keur": q(g.cap_per_worker),
        }

    # productivity-size link (replaces the hand-set size classes of the Julia model):
    # within-NACE-2 regression of log revenue per worker on log employees
    mp = model_pop.copy()
    mp["n2"] = (mp.nace_rev_2 // 100) if "nace_rev_2" in mp else 0
    mp["lp"] = np.log(mp.lab_prod)
    mp["ls"] = np.log(mp.employees)
    dm = mp[["lp", "ls"]] - mp.groupby("n2")[["lp", "ls"]].transform("mean")
    beta = float((dm.lp * dm.ls).sum() / (dm.ls ** 2).sum())
    resid_sd = float((dm.lp - beta * dm.ls).std())
    m["productivity_size"] = {
        "elasticity_within_nace2": beta,
        "residual_sd_log_productivity_within_nace2": resid_sd,
        "sd_log_productivity_within_nace2": float(dm.lp.std()),
        "note": "revenue per worker, not value added; biased up for wholesale/trade-heavy firms"}

    # size classes (EU: micro <10, small 10-49, medium 50-249, large 250+) and age, used for
    # the flood give-up channel (Clo, David & Segoni 2024: effects largest in micro/young firms)
    cls_ = pd.cut(model_pop.employees, [0, 9.5, 49.5, 249.5, np.inf], labels=["micro", "small", "medium", "large"])
    age = REF_YEAR - model_pop.inc_year
    m["size_age"] = {"size_class_shares": cls_.value_counts(normalize=True).reindex(
                         ["micro", "small", "medium", "large"]).round(4).to_dict(),
                     "age_mean_years": float(age.mean()), "age_median_years": float(age.median()),
                     "share_younger_than_5y": float((age < 5).mean())}

    tot_emp = model_pop.employees.sum()
    m["flood_exposure"] = {
        "share_firms_flooded_all_export": float(info.flooded.mean()),
        "share_firms_flooded_model_pop": float(model_pop.flooded.mean()),
        "share_employees_flooded_model_pop": float(model_pop.loc[model_pop.flooded, "employees"].sum() / tot_emp),
        "share_employees_in_exposed_region": float(model_pop.loc[model_pop.area == "exposed", "employees"].sum() / tot_emp),
        "share_of_exposed_region_employees_flooded": float(
            model_pop.loc[(model_pop.area == "exposed") & model_pop.flooded, "employees"].sum()
            / model_pop.loc[model_pop.area == "exposed", "employees"].sum()),
        "flooded_employee_share_by_region": {
            r: float(g.loc[g.flooded, "employees"].sum() / g.employees.sum())
            for r, g in model_pop.groupby("region")},
        "flooded_share_by_sector_employees": {
            s: float(g.loc[g.flooded, "employees"].sum() / g.employees.sum())
            for s, g in model_pop.groupby("sector")},
    }

    # pre/post descriptive changes (survivors only), employees and revenue
    grp = info.set_index("id_aida")[["flooded", "region", "sector"]]
    for var in ["employees", "revenue"]:
        res = {}
        for (y0, y1) in [(2020, 2021), (2021, 2022), (2022, 2023)]:
            d = growth_table(p, grp, y0, y1, var)
            d = d[d.sector != "excluded"]
            res[f"{y0}-{y1}"] = {
                "flooded": float(d.loc[d.flooded, "dlog"].mean()),
                "not_flooded": float(d.loc[~d.flooded, "dlog"].mean()),
                "exposed_region": float(d.loc[d.region.str.startswith("exposed", na=False), "dlog"].mean()),
                "rest_region": float(d.loc[d.region.str.startswith("rest", na=False), "dlog"].mean()),
                **{f"region_{r}": float(g.dlog.mean()) for r, g in d.groupby("region")},
                "n_flooded": int(d.flooded.sum()), "n_total": int(len(d)),
            }
        pre = res["2021-2022"]
        post = res["2022-2023"]
        res["did_flooded_vs_not_2023_minus_2022"] = (post["flooded"] - post["not_flooded"]) - \
                                                     (pre["flooded"] - pre["not_flooded"])
        res["did_exposed_vs_rest_2023_minus_2022"] = (post["exposed_region"] - post["rest_region"]) - \
                                                      (pre["exposed_region"] - pre["rest_region"])
        m["pre_post"][var] = res

    # entry proxy: incorporations per year among surviving firms (biased by survivorship)
    inc_counts = info[info.sector != "excluded"].groupby(["inc_year", "region"]).size().unstack(fill_value=0)
    inc_counts = inc_counts.loc[(inc_counts.index >= 2014) & (inc_counts.index <= 2023)]
    m["entry"] = {"incorporations_by_year_surviving_firms": {
        int(y): {k: int(v) for k, v in row.items()} for y, row in inc_counts.iterrows()}}

    out = DERIVED_DIR / "firm_moments.json"
    out.write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    print(json.dumps({k: m[k] for k in ["counts", "flood_exposure"]}, indent=1))
    print(json.dumps(m["pre_post"], indent=1))


if __name__ == "__main__":
    main()
