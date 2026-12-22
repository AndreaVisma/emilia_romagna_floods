"""Model analogues of the empirical moments, for calibration (method of simulated moments).

`model_moments(ts)` takes the long time-series table from model.run and returns,
per scenario, the same quantities that data/build_firm_moments.py and
data/build_population_moments.py compute from AIDA and ISTAT:

  did_employment_zone   change in log employment of flood-zone firms minus other firms of the
                        exposed region, 2022->2023 minus 2021->2022 (data: flooded HQ vs not,
                        moment pre_post.employees.did_flooded_vs_not_2023_minus_2022)
  did_employment_region same for the exposed area vs the rest (data: did_exposed_vs_rest)
  did_exit_3y_exposed   3-year exit rate (2023Q1 cohort, to 2026Q1) of ALL firms in the exposed area
                        minus the rest, minus the same gap in the no-flood run with the same seed.
                        Target +0.011 (EXIT_TARGET_3Y). Needs the "baseline" scenario in `ts`.
  exit_3y_hit_minus_not_hit  same exit rate, flooded minus other firms. Diagnostic, no data target
  zone_exit_rate_3y     share of flood-zone firms alive in 2023Q1 that exited by 2026Q1. No target
                        (our AIDA extract has no exits)
  did_net_internal_per1000  exposed-minus-rest area net internal migration (moves between the
                        areas and to/from the rest of Italy) per 1000 residents per quarter,
                        2023Q2-2023Q4 minus 2019Q1-2023Q1 (data: ISTAT, same definition but
                        also counting moves between municipalities of the same area)
  did_net_foreign_per1000   same for migration to/from abroad (emigration, returns, immigrants)

`compare(ts, derived_dir)` puts model and data side by side.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd


# Clo, David & Segoni (2024, JEEM): firms in hit municipalities (flooded or not) face a 7.3% higher
# hazard of exit: slightly below 6% per year for the controls, about 40 basis points more for the treated.
# This is a relative effect and an average over whole municipalities, NOT +7.3 pp per flooded firm.
_H0, _DH = 0.06, 0.004
EXIT_TARGET_3Y = (1 - _H0) ** 3 - (1 - _H0 - _DH) ** 3   # = 0.0105


def _area(c: pd.DataFrame) -> pd.DataFrame:
    """Sum the model regions into the exposed / rest areas."""
    keys = ["population", "employment_in_firms", "zone_employment", "zone_firms", "zone_exits",
            "zone_moves", "out_within", "in_within", "out_italy", "in_italy", "out_abroad",
            "in_abroad", "returns", "imm_hired"]
    a = c.groupby(["t", "quarter", "area"])[keys].sum().reset_index()
    a["year"] = a.quarter.str[:4].astype(int)
    a["t_cal"] = a.year + (a.quarter.str[-1].astype(int) - 1) / 4
    # ISTAT 'internal' = changes of municipality inside Italy; 'foreign' = to/from abroad.
    # Moves between the two areas count as internal; moves inside an area are not in the model.
    a["net_internal"] = a.in_within + a.in_italy - a.out_within - a.out_italy
    a["net_foreign"] = a.in_abroad + a.returns + a.imm_hired - a.out_abroad
    return a


def _one(c: pd.DataFrame) -> dict:
    a = _area(c)
    ex, re = a[a.area == "exposed"].set_index("t"), a[a.area == "rest"].set_index("t")

    def ann(df, col, y):
        return df[df.year == y][col].mean()

    other = ex.employment_in_firms - ex.zone_employment
    ex = ex.assign(other_emp=other)
    lz = {y: np.log(max(ann(ex, "zone_employment", y), 1e-9)) for y in (2021, 2022, 2023)}
    lo = {y: np.log(max(ann(ex, "other_emp", y), 1e-9)) for y in (2021, 2022, 2023)}
    did_zone = ((lz[2023] - lz[2022]) - (lo[2023] - lo[2022])) - ((lz[2022] - lz[2021]) - (lo[2022] - lo[2021]))
    le = {y: np.log(ann(ex, "employment_in_firms", y)) for y in (2021, 2022, 2023)}
    lr = {y: np.log(ann(re, "employment_in_firms", y)) for y in (2021, 2022, 2023)}
    did_reg = ((le[2023] - le[2022]) - (lr[2023] - lr[2022])) - ((le[2022] - le[2021]) - (lr[2022] - lr[2021]))
    z0 = ex[ex.quarter == "2023Q1"].zone_firms.mean()
    win = ex[(ex.t_cal >= 2023.25) & (ex.t_cal < 2026.0)]
    out = {"did_employment_zone": did_zone, "did_employment_region": did_reg,
           "zone_exit_rate_3y": win.zone_exits.sum() / z0 if z0 else np.nan,
           "exit_3y_hit_minus_not_hit": (c.cohort_exit_hit.iloc[0] - c.cohort_exit_not_hit.iloc[0])
           if "cohort_exit_hit" in c else np.nan,
           "gap_exit_3y": (c.cohort_exit_exposed.iloc[0] - c.cohort_exit_rest.iloc[0])
           if "cohort_exit_exposed" in c else np.nan,
           "zone_move_rate_3y": win.zone_moves.sum() / z0 if z0 else np.nan}
    for k in ("net_internal", "net_foreign"):
        gap = 1000 * ex[k] / ex.population - 1000 * re[k] / re.population
        tc = ex.t_cal
        pre = gap[(tc >= 2019.0) & (tc < 2023.25)].mean()
        post = gap[(tc >= 2023.25) & (tc < 2024.0)].mean()
        out[f"did_{k}_per1000"] = post - pre
    return out


def model_moments(ts: pd.DataFrame) -> pd.DataFrame:
    cal = ts[ts.phase == "calendar"]
    rows = [{"scenario": sc, "seed": sd, **_one(g)} for (sc, sd), g in cal.groupby(["scenario", "seed"])]
    m = pd.DataFrame(rows)
    base = m[m.scenario == "baseline"].set_index("seed").gap_exit_3y
    m["did_exit_3y_exposed"] = m.gap_exit_3y - m.seed.map(base)   # NaN without a baseline run
    return m.drop(columns="gap_exit_3y").groupby("scenario").mean(numeric_only=True).drop(columns="seed")


def data_moments(derived_dir) -> dict:
    d = pathlib.Path(derived_dir)
    out = {}
    fm, pm = d / "firm_moments.json", d / "population_moments.json"
    if fm.exists():
        f = json.loads(fm.read_text(encoding="utf-8"))["pre_post"]["employees"]
        out["did_employment_zone"] = f["did_flooded_vs_not_2023_minus_2022"]
        out["did_employment_region"] = f["did_exposed_vs_rest_2023_minus_2022"]
    out["did_exit_3y_exposed"] = EXIT_TARGET_3Y
    if pm.exists():
        d = json.loads(pm.read_text(encoding="utf-8"))["did_post2023_minus_pre"]
        out["did_net_internal_per1000"] = d["net_internal_per1000"]
        out["did_net_foreign_per1000"] = d["net_foreign_per1000"]
    return out


def compare(ts: pd.DataFrame, derived_dir) -> pd.DataFrame:
    m = model_moments(ts).T
    m["data"] = pd.Series(data_moments(derived_dir))
    return m
