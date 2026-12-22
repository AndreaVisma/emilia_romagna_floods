"""Run scenarios and write tidy outputs + diagnostic plots.

    python -m model.run                      # 3 scenarios x 5 seeds, data-calibrated params
    python -m model.run --seeds 10 --no-data
    python -m model.run --scenarios flood_2023 --set aid_share=0.0

Outputs (git-ignored): outputs/<run_name>/
    timeseries.parquet   long table: scenario, seed, t, quarter, region, variables...
    summary.csv          scenario x region averages of key outcomes, relative to baseline
    params.json          parameters used
    fig_*.png            diagnostic plots
"""
from __future__ import annotations

import argparse
import json
import sys
import pathlib
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from config import DERIVED_DIR, OUTPUT_DIR  # noqa: E402
from model.params import Params, SCENARIOS  # noqa: E402
from model.economy import Model  # noqa: E402


def _one(args):
    params, scenario, seed = args
    p = Params(**{**params, "floods": SCENARIOS[scenario], "seed": seed})
    m = Model(p)
    df = m.run()
    df["scenario"], df["seed"] = scenario, seed
    # 3-year exits of firms alive in 2023Q1: all firms of the exposed vs the rest area (the unit of
    # Clo et al. 2024, who treat whole municipalities), and hit vs not hit firms (diagnostic only)
    c = m.cohort
    if c is not None and "exited" in c:
        ex = c.region.str.startswith("exposed")
        df["cohort_exit_exposed"], df["cohort_exit_rest"] = c[ex].exited.mean(), c[~ex].exited.mean()
    else:
        df["cohort_exit_exposed"] = df["cohort_exit_rest"] = float("nan")
    if c is not None and "exited" in c and c.hit.any():
        df["cohort_exit_hit"] = c[c.hit].exited.mean()
        df["cohort_exit_not_hit"] = c[~c.hit].exited.mean()
    else:
        df["cohort_exit_hit"] = df["cohort_exit_not_hit"] = float("nan")
    return df


def parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = json.loads(v) if v[:1] in "[{" or v.replace(".", "", 1).lstrip("-").isdigit() else v
        if isinstance(out[k], str) and out[k] in ("True", "False"):
            out[k] = out[k] == "True"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--no-data", action="store_true", help="use defaults, not DATA_DIR/derived moments")
    ap.add_argument("--set", nargs="*", help="parameter overrides, e.g. aid_share=0.0")
    ap.add_argument("--name", default="default")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--scale", type=int, default=1, help="multiply firms and households")
    a = ap.parse_args(argv)

    from model.experiments import scale_overrides
    overrides = {**scale_overrides(a.scale), **parse_set(a.set)}
    p = Params(**overrides) if a.no_data else Params.from_data(DERIVED_DIR, **overrides)
    params = {k: v for k, v in p.to_dict().items() if k not in ("floods", "seed")}
    jobs = [(params, s, seed) for s in a.scenarios for seed in range(a.seeds)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        dfs = list(ex.map(_one, jobs))
    ts = pd.concat(dfs, ignore_index=True)

    out = OUTPUT_DIR / a.name
    out.mkdir(parents=True, exist_ok=True)
    ts.to_parquet(out / "timeseries.parquet")
    (out / "params.json").write_text(json.dumps({**params, "scenarios": {s: SCENARIOS[s] for s in a.scenarios}},
                                                indent=1, default=str), encoding="utf-8")
    from model.plots import make_plots, summary_table
    summary_table(ts).to_csv(out / "summary.csv")
    make_plots(ts, out)
    from model import concentration as conc
    cc = pd.concat([conc.exposed_series(g).assign(scenario=sc, seed=sd)
                    for (sc, sd), g in ts.groupby(["scenario", "seed"])], ignore_index=True)
    if "baseline" in a.scenarios:
        CH = conc.changes(cc.assign(channels="full"), ["channels"])
        CT = conc.table(CH, ["channels"])
        CT.to_csv(out / "concentration.csv", index=False)
        conc.plot(CH, out, None)
    from model.moments import compare
    mom = compare(ts, DERIVED_DIR)
    mom.to_csv(out / "moments.csv")
    print(f"wrote {out}")
    print(summary_table(ts).round(3).to_string())
    print("\nModel vs data moments (see model/moments.py):")
    print(mom.round(4).to_string())


if __name__ == "__main__":
    main()
