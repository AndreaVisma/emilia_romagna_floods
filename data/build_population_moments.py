"""Population initial conditions and migration moments from ISTAT.

Run after data/download_public_data.py and data/build_regions.py.

Inputs : DATA_DIR/raw/istat_demography/Bilancio_demografico_mensile_<y>.zip (2019-2025)
         DATA_DIR/derived/municipalities.parquet
Outputs: DATA_DIR/derived/population_quarterly.parquet  municipality x quarter balance
         DATA_DIR/derived/population_moments.json        region-level moments for the model

Moments (per model region, quarterly rates per 1,000 residents):
  internal net migration, foreign net migration, natural balance,
  pre-flood mean (2019Q1-2023Q1, excluding 2020 lockdown quarters) vs
  post-flood (2023Q2-2023Q4, 2024, 2025), and the exposed-minus-rest gap.
"""
import json
import sys
import pathlib
import zipfile

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from config import RAW_DIR, DERIVED_DIR  # noqa: E402

ER_REGION_CODE = "08"
COLS = {
    "Popolazione inizio periodo": "pop_start",
    "Nati vivi": "births", "Morti": "deaths",
    "Immigrati da altro comune": "in_internal", "Emigrati per altro comune": "out_internal",
    "Immigrati dall'estero": "in_foreign", "Emigrati per l'estero": "out_foreign",
    "Popolazione fine periodo": "pop_end",
}


def read_month_file(z: pathlib.Path) -> pd.DataFrame:
    with zipfile.ZipFile(z) as f:
        name = [n for n in f.namelist() if n.endswith(".csv")][0]
        with f.open(name) as fh:
            df = pd.read_csv(fh, sep=";", encoding="latin1", dtype={"Codice comune": str,
                                                                     "Codice regione": str})
    df = df[(df["Codice regione"] == ER_REGION_CODE) & (df["Sesso"] == "Totale")]
    df = df.rename(columns={"Anno": "year", "Mese": "month", "Codice comune": "pro_com",
                            "Comune": "comune", **COLS})
    return df[["year", "month", "pro_com", "comune", *COLS.values()]]


def main():
    files = sorted((RAW_DIR / "istat_demography").glob("Bilancio_demografico_mensile_*.zip"))
    m = pd.concat([read_month_file(f) for f in files], ignore_index=True)
    m["quarter"] = (m.month - 1) // 3 + 1
    agg = {c: "sum" for c in ["births", "deaths", "in_internal", "out_internal", "in_foreign", "out_foreign"]}
    q = (m.sort_values(["pro_com", "year", "month"])
         .groupby(["pro_com", "year", "quarter"])
         .agg({**agg, "pop_start": "first", "pop_end": "last", "comune": "first"}).reset_index())

    muni = pd.read_parquet(DERIVED_DIR / "municipalities.parquet")[["pro_com", "region", "area", "flood_share_2023"]]
    q = q.merge(muni, on="pro_com", how="left")
    if q.region.isna().any():
        # municipalities merged/renamed between years: keep them in 'rest_rural'
        print(f"note: {q[q.region.isna()].pro_com.nunique()} municipality codes not in 2024 boundaries -> rest_rural")
        q["region"] = q.region.fillna("rest_rural")
        q["area"] = q.area.fillna("rest")
    q.to_parquet(DERIVED_DIR / "population_quarterly.parquet")

    cols = ["in_internal_per1000", "out_internal_per1000", "net_internal_per1000",
            "in_foreign_per1000", "out_foreign_per1000", "net_foreign_per1000", "natural_per1000"]

    def rates(group_col):
        r = q.groupby([group_col, "year", "quarter"]).sum(numeric_only=True).reset_index()
        for k in ["internal", "foreign"]:
            r[f"in_{k}_per1000"] = 1000 * r[f"in_{k}"] / r.pop_start
            r[f"out_{k}_per1000"] = 1000 * r[f"out_{k}"] / r.pop_start
            r[f"net_{k}_per1000"] = r[f"in_{k}_per1000"] - r[f"out_{k}_per1000"]
        r["natural_per1000"] = 1000 * (r.births - r.deaths) / r.pop_start
        r["t"] = r.year + (r.quarter - 1) / 4
        return r.rename(columns={group_col: "unit"})

    windows = {"pre_2019Q1_2023Q1": (2019.0, 2023.25), "post_2023Q2_2023Q4": (2023.25, 2024.0),
               "y2024": (2024.0, 2025.0), "y2025": (2025.0, 2026.0)}

    def window_means(r):
        out = {}
        for label, (a, b) in windows.items():
            w = r[(r.t >= a) & (r.t < b) & ~((r.year == 2020) & (r.quarter == 2))]
            w = w.groupby("unit")[cols].mean()
            out[label] = {u: w.loc[u].round(4).to_dict() for u in w.index}
        return out

    by_region, by_area = rates("region"), rates("area")
    pop23 = by_region[(by_region.year == 2023) & (by_region.quarter == 1)].set_index("unit").pop_start
    mom = {"source": "ISTAT Bilancio demografico mensile 2019-2025, Emilia-Romagna",
           "unit": "quarterly rate per 1000 residents; 'internal' = change of municipality "
                   "(within ER or with other Italian regions; ISTAT does not split them here), "
                   "'foreign' = to/from abroad",
           "population_2023Q1": pop23.to_dict(),
           "by_region": window_means(by_region),
           "by_area": window_means(by_area)}
    pre = mom["by_area"]["pre_2019Q1_2023Q1"]
    post = mom["by_area"]["post_2023Q2_2023Q4"]
    mom["did_post2023_minus_pre"] = {
        c: round((post["exposed"][c] - post["rest"][c]) - (pre["exposed"][c] - pre["rest"][c]), 4) for c in cols}
    # whole-ER baseline channel rates (priors for the model's migration parameters)
    er = q.groupby(["year", "quarter"]).sum(numeric_only=True)
    er = er[(er.index.get_level_values(0) < 2023)]
    mom["er_baseline_2019_2022"] = {
        k: round(float((1000 * er[k] / er.pop_start).mean()), 3)
        for k in ["in_internal", "out_internal", "in_foreign", "out_foreign", "births", "deaths"]}
    out = DERIVED_DIR / "population_moments.json"
    out.write_text(json.dumps(mom, indent=1), encoding="utf-8")
    by_region.to_parquet(DERIVED_DIR / "population_region_quarterly.parquet")
    print(json.dumps({k: mom[k] for k in ["population_2023Q1", "did_post2023_minus_pre", "er_baseline_2019_2022"]}, indent=1))
    print(json.dumps(mom["by_region"]["pre_2019Q1_2023Q1"], indent=1))


if __name__ == "__main__":
    main()
