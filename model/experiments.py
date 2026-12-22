"""Experiments on the migration <-> firm-damage feedback loop.

    python -m model.experiments decompose --seeds 10      # (a0) direct / (a) +failures / (b) +migration / (c) +firm location
    python -m model.experiments tipping --seeds 4         # footprint x migration-sensitivity map

decompose
    For each channel set in params.CHANNEL_SETS and each flood scenario, runs the flood and
    the no-flood baseline with the same seeds (common random numbers up to the flood) and
    reports the loss of the exposed area relative to its own baseline:
        loss_X(t) = 1 - flood_X(t) / baseline_X(t)      (X = direct, migration, full)
    Indirect losses: migration channel = loss_migration - loss_direct,
                     firm-location channel = loss_full - loss_migration.
tipping
    Grid over the flood footprint (multiple of the 2023 flooded share of firms and residents)
    and the migration sensitivity mig_beta. For each cell: exposed-area losses at the end of
    the horizon, and whether losses keep growing after the shock ("spiral") or fade ("recovery").

Outputs: outputs/<name>/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from config import DERIVED_DIR, OUTPUT_DIR  # noqa: E402
from model.params import Params, SCENARIOS, CHANNEL_SETS  # noqa: E402
from model.economy import Model  # noqa: E402
from model import concentration as conc  # noqa: E402

VARS = ["output", "employment_in_firms", "employed", "population", "firms", "local_demand", "revenue"]
FLOW_VARS = ["out_within", "out_italy", "out_abroad", "in_italy", "in_abroad", "returns",
             "imm_hired", "exits", "entries", "firm_moves_out", "zone_exits"]


def _area_series(df: pd.DataFrame) -> pd.DataFrame:
    """Exposed-area totals per quarter (calendar period only)."""
    c = df[(df.phase == "calendar") & (df.area == "exposed")]
    out = c.groupby(["t", "quarter"])[VARS + FLOW_VARS].sum().reset_index()
    out["year"] = out.quarter.str[:4].astype(int) + (out.quarter.str[-1].astype(int) - 1) / 4
    return out


def _job(args):
    params, tag = args
    m = Model(Params(**params))
    df = m.run()
    s = _area_series(df)
    c = m.cohort.copy() if m.cohort is not None and "exited" in m.cohort else pd.DataFrame()
    k_ = conc.exposed_series(df)
    for k, v in tag.items():
        s[k] = v
        c[k] = v
        k_[k] = v
    return s, c, k_


def _base_params(overrides=None):
    p = Params.from_data(DERIVED_DIR, **(overrides or {}))
    d = p.to_dict()
    d.pop("floods"), d.pop("seed")
    return d


def scale_overrides(scale: int) -> dict:
    """More firms and households in the same proportions (agent ~ residents / scale)."""
    if scale <= 1:
        return {}
    d = Params()
    return {"n_firms": d.n_firms * scale, "max_firms": d.max_firms * scale,
            "n_households": d.n_households * scale}


def run_jobs(jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_job, jobs))
    return tuple(pd.concat([r[i] for r in res], ignore_index=True) for i in range(3))


# ---------------------------------------------------------------------- decomposition
def decompose(seeds=10, workers=4, scenarios=("flood_2023", "floods_2023_2024"), overrides=None):
    base = _base_params(overrides)
    jobs = []
    for cs, flags in CHANNEL_SETS.items():
        for sc in ("baseline",) + tuple(scenarios):
            for seed in range(seeds):
                jobs.append(({**base, **flags, "floods": SCENARIOS[sc], "seed": seed},
                             {"channels": cs, "scenario": sc, "seed": seed}))
    ts, coh, cc = run_jobs(jobs, workers)
    return ts, losses(ts), coh, cc


def exits_by_size(coh: pd.DataFrame) -> pd.DataFrame:
    """3-year exit rates of firms alive in 2023Q1 (to 2026Q1), hit vs not hit, by size class
    and age. diff_pp = hit minus not hit, percentage points. Not comparable with Clo, David & Segoni
    (2024), who compare all firms of hit municipalities with the others (see model/moments.py)."""
    rows = []
    for (cs, sc), g in coh.groupby(["channels", "scenario"]):
        for grp, col in (("all", None), ("size", "size_class"), ("age", "young")):
            keys = [("all", g)] if col is None else list(g.groupby(col))
            for k, x in keys:
                hit, non = x[x.hit].exited, x[~x.hit].exited
                rows.append({"channels": cs, "scenario": sc, "group": grp,
                             "class": ("young" if k is True else "old") if col == "young" else k,
                             "n_hit": len(hit), "exit_hit": hit.mean(), "exit_not_hit": non.mean(),
                             "diff_pp": 100 * (hit.mean() - non.mean())})
    return pd.DataFrame(rows)


def losses(ts: pd.DataFrame) -> pd.DataFrame:
    """Loss relative to the same channel set's baseline, averaged over seeds (ratio of means)."""
    m = ts.groupby(["channels", "scenario", "t", "quarter", "year"])[VARS].mean().reset_index()
    b = m[m.scenario == "baseline"].drop(columns="scenario")
    f = m[m.scenario != "baseline"]
    j = f.merge(b, on=["channels", "t", "quarter", "year"], suffixes=("", "_base"))
    for v in VARS:
        j[f"loss_{v}"] = 1 - j[v] / j[f"{v}_base"]
    return j[["channels", "scenario", "t", "quarter", "year"] + [f"loss_{v}" for v in VARS]]


def decomposition_table(L: pd.DataFrame) -> pd.DataFrame:
    """Average losses by window, and the indirect parts."""
    windows = {"2023Q2-2024Q1": (2023.25, 2024.25), "2024-2026": (2024.25, 2027.0),
               "2030-2034": (2030.0, 2035.0)}
    rows = []
    for (sc, cs), g in L.groupby(["scenario", "channels"]):
        for w, (a, b) in windows.items():
            x = g[(g.year >= a) & (g.year < b)]
            rows.append({"scenario": sc, "channels": cs, "window": w,
                         **{v: x[f"loss_{v}"].mean() for v in VARS}})
    T = pd.DataFrame(rows).set_index(["scenario", "window", "channels"])[VARS]
    out = []
    for (sc, w), g in T.groupby(level=[0, 1]):
        g = g.droplevel([0, 1])
        d, mg, fu = g.loc["direct"], g.loc["migration"], g.loc["full"]
        d0 = g.loc["direct_nofail"]
        for name, row in (("(a0) direct, no immediate failures", d0), ("(a) + immediate failures", d),
                          ("(b) + migration", mg), ("(c) + firm exit/entry/relocation", fu),
                          ("direct failures = a - a0", d - d0),
                          ("indirect: migration = b - a", mg - d),
                          ("indirect: firm location = c - b", fu - mg),
                          ("indirect total = c - a", fu - d)):
            out.append({"scenario": sc, "window": w, "row": name, **row.to_dict()})
    return pd.DataFrame(out).set_index(["scenario", "window", "row"])


def plot_decomposition(L: pd.DataFrame, out: pathlib.Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [("output", "Output"), ("employment_in_firms", "Jobs in exposed-area firms"),
            ("population", "Population"), ("firms", "Firms")]
    colors = {"direct_nofail": "#bdbdbd", "direct": "#636363", "migration": "#1f77b4", "full": "#d62728"}
    labels = {"direct_nofail": "(a0) direct damage, no failures", "direct": "(a) + immediate failures",
              "migration": "(b) + migration", "full": "(c) + firm exit/entry/relocation"}
    for sc, g in L.groupby("scenario"):
        fig, axes = plt.subplots(1, len(show), figsize=(4.2 * len(show), 3.4), sharex=True)
        for ax, (v, title) in zip(axes, show):
            for cs in ("direct_nofail", "direct", "migration", "full"):
                x = g[g.channels == cs].sort_values("year")
                ax.plot(x.year, 100 * x[f"loss_{v}"], color=colors[cs], label=labels[cs], lw=1.6)
            for fl in SCENARIOS[sc]:
                y, q = fl[0].split("Q")
                ax.axvline(int(y) + (int(q) - 1) / 4, color="k", ls=":", lw=0.8)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_title(title, fontsize=10)
            ax.set_xlim(2022, 2035)
        axes[0].set_ylabel("loss vs no-flood baseline, %")
        axes[0].legend(fontsize=8, frameon=False)
        fig.suptitle(f"Exposed area, {sc}: direct vs indirect losses", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / f"fig_decomposition_{sc}.png", dpi=130)
        plt.close(fig)


# ---------------------------------------------------------------------- tipping map
FOOTPRINTS = (0.5, 1, 2, 3, 4, 6)
BETAS = (0.0, 2.4, 4.8, 9.6, 14.4, 19.2)


def tipping(seeds=4, workers=4, scenario="floods_2023_2024", footprints=FOOTPRINTS, betas=BETAS,
            overrides=None):
    base = _base_params(overrides)
    jobs = []
    for beta in betas:
        for seed in range(seeds):
            jobs.append(({**base, "mig_beta": beta, "floods": [], "seed": seed},
                         {"beta": beta, "footprint": 0.0, "seed": seed}))
            for fp in footprints:
                zf = tuple(min(1.0, z * fp) for z in base["zone_share_firms"])
                zh = tuple(min(1.0, z * fp) for z in base["zone_share_households"])
                jobs.append(({**base, "mig_beta": beta, "zone_share_firms": zf, "zone_share_households": zh,
                              "floods": SCENARIOS[scenario], "seed": seed},
                             {"beta": beta, "footprint": fp, "seed": seed}))
    ts, _, _ = run_jobs(jobs, workers)
    return ts, tipping_table(ts)


def tipping_table(ts: pd.DataFrame) -> pd.DataFrame:
    m = ts.groupby(["beta", "footprint", "t", "year"])[VARS].mean().reset_index()
    b = m[m.footprint == 0].drop(columns="footprint")
    f = m[m.footprint > 0].merge(b, on=["beta", "t", "year"], suffixes=("", "_base"))
    rows = []
    for (beta, fp), g in f.groupby(["beta", "footprint"]):
        r = {"beta": beta, "footprint": fp}
        for v in ("output", "population", "firms", "employment_in_firms"):
            loss = 1 - g[v] / g[f"{v}_base"]
            early = loss[(g.year >= 2024.75) & (g.year < 2026.75)].mean()   # first two years after 2nd flood
            end = loss[g.year >= 2032.0].mean()
            r[f"{v}_loss_early"] = early
            r[f"{v}_loss_end"] = end
            r[f"{v}_persistence"] = end / early if abs(early) > 1e-3 else np.nan
        # regime, from how the output loss evolves after the shock:
        #   recovery   - end loss below half of the early loss
        #   persistent - loss locks in (hysteresis)
        #   spiral     - loss deepens (>20% larger at the end) and population keeps falling
        pers = r["output_persistence"]
        if not np.isfinite(pers) or pers < 0.5:
            regime = "recovery"
        elif pers > 1.2 and r["population_loss_end"] > r["population_loss_early"]:
            regime = "spiral"
        else:
            regime = "persistent"
        r["regime"] = regime
        r["spiral"] = regime == "spiral"
        rows.append(r)
    return pd.DataFrame(rows)


def plot_tipping(T: pd.DataFrame, out: pathlib.Path, scenario: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fps = sorted(T.footprint.unique())
    bts = sorted(T.beta.unique())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (col, title) in zip(axes, [("output_loss_end", "Output loss 2032-34, %"),
                                       ("population_loss_end", "Population loss 2032-34, %"),
                                       ("output_persistence", "Output loss: 2032-34 / 2025-26")]):
        Z = T.pivot(index="beta", columns="footprint", values=col).loc[bts, fps].values
        scale = 1 if "persistence" in col else 100
        if "persistence" in col:
            im = ax.imshow(Z, origin="lower", cmap="RdBu_r", vmin=0, vmax=2, aspect="auto")
        else:
            vmax = np.nanmax(np.abs(Z * scale)) or 1
            im = ax.imshow(Z * scale, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(len(bts)):
            for j in range(len(fps)):
                ax.text(j, i, f"{Z[i, j] * scale:.1f}" if np.isfinite(Z[i, j]) else "", ha="center",
                        va="center", fontsize=7)
        S = T.pivot(index="beta", columns="footprint", values="regime").loc[bts, fps].values
        for i in range(len(bts)):
            for j in range(len(fps)):
                if S[i, j] == "spiral":
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="k", lw=1.8))
                if "persistence" in col:
                    ax.text(j, i - 0.32, {"recovery": "R", "persistent": "P", "spiral": "S"}[S[i, j]],
                            ha="center", va="center", fontsize=7, color="0.3")
        ax.set_xticks(range(len(fps)), [f"{f:g}x" for f in fps])
        ax.set_yticks(range(len(bts)), [f"{b:g}" for b in bts])
        ax.set_xlabel("flood footprint (multiple of 2023 flooded share)")
        ax.set_ylabel("migration sensitivity (mig_beta)")
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(f"Exposed area, {scenario}: R = recovery (end loss < half of early loss), "
                 f"P = persistent, S = spiral (boxed: loss deepens and population keeps falling)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"fig_tipping_{scenario}.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    from model.run import parse_set
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["decompose", "tipping"])
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--scenario", default="floods_2023_2024", help="tipping only")
    ap.add_argument("--set", nargs="*", help="parameter overrides, e.g. local_share=0.7")
    ap.add_argument("--name", default=None)
    ap.add_argument("--scale", type=int, default=1,
                    help="multiply firms and households (smoother concentration measures, ~linear run time)")
    a = ap.parse_args(argv)
    ov = {**scale_overrides(a.scale), **parse_set(a.set)}
    out = OUTPUT_DIR / (a.name or a.what)
    out.mkdir(parents=True, exist_ok=True)
    (out / "overrides.json").write_text(json.dumps(ov, indent=1), encoding="utf-8")
    if a.what == "decompose":
        ts, L, coh, cc = decompose(a.seeds, a.workers, overrides=ov)
        ts.to_parquet(out / "area_timeseries.parquet")
        cc.to_parquet(out / "concentration_timeseries.parquet")
        CH = conc.changes(cc, ["channels"])
        CT = conc.table(CH, ["channels"])
        CT.to_csv(out / "concentration.csv", index=False)
        conc.plot(CH, out, "channels", labels={
            "direct_nofail": "(a0) direct, no failures", "direct": "(a) + immediate failures",
            "migration": "(b) + migration", "full": "(c) + firm responses"},
            colors={"direct_nofail": "#bdbdbd", "direct": "#636363", "migration": "#1f77b4", "full": "#d62728"})
        E = exits_by_size(coh)
        E.to_csv(out / "exits_by_size.csv", index=False)
        L.to_csv(out / "losses.csv", index=False)
        T = decomposition_table(L)
        T.to_csv(out / "decomposition.csv")
        plot_decomposition(L, out)
        pd.set_option("display.width", 200)
        print((100 * T).round(2).to_string())
        print("\n3-year exit rates of firms alive in 2023Q1 (hit vs not hit):")
        print(E[E.scenario == "flood_2023"].round(3).to_string(index=False))
        print("\nMarket structure vs baseline (HHI/shares: differences; firm counts: % change):")
        print(CT.round(4).to_string(index=False))
    else:
        ts, T = tipping(a.seeds, a.workers, a.scenario, overrides=ov)
        ts.to_parquet(out / "area_timeseries.parquet")
        T.to_csv(out / "tipping.csv", index=False)
        plot_tipping(T, out, a.scenario)
        pd.set_option("display.width", 200)
        print(T.round(3).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
