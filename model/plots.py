"""Diagnostic plots and summary tables for model output."""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"baseline": "#7f7f7f", "flood_2023": "#1f77b4", "floods_2023_2024": "#d62728"}
VARS = [("population", "Population (agents)"), ("employed", "Employed"),
        ("unemployment", "Unemployment rate"), ("wage", "Nominal wage"),
        ("firms", "Firms alive"), ("output_c", "Consumption-good output"),
        ("perceived_risk", "Perceived flood risk"), ("zone_employment", "Employment in flood-zone firms")]


def _cal(ts):
    return ts[ts.phase == "calendar"]


def summary_table(ts: pd.DataFrame) -> pd.DataFrame:
    """Average 2024Q1-2026Q4 relative to the pre-flood level (2022), by scenario and region."""
    c = _cal(ts).copy()
    c["year"] = c.quarter.str[:4].astype(int)
    keys = ["population", "employed", "firms", "output_c", "zone_employment", "wage"]
    pre = c[c.year == 2022].groupby(["scenario", "seed", "region"])[keys].mean()
    post = c[c.year.between(2024, 2026)].groupby(["scenario", "seed", "region"])[keys].mean()
    rel = (post / pre - 1).groupby(["scenario", "region"]).mean()
    flows = c[c.year.between(2023, 2026)].groupby(["scenario", "seed", "region"])[
        ["hh_moves_out", "hh_moves_in", "firm_moves_out", "exits", "entries", "zone_exits"]].sum()
    flows = flows.groupby(["scenario", "region"]).mean()
    rel.columns = [f"{k}_chg_2024_26_vs_2022" for k in rel.columns]
    flows.columns = [f"{k}_2023_26" for k in flows.columns]
    return rel.join(flows)


def make_plots(ts: pd.DataFrame, out: pathlib.Path):
    out = pathlib.Path(out)
    c = _cal(ts)
    for region in c.region.unique():
        fig, axes = plt.subplots(4, 2, figsize=(12, 13), sharex=True)
        for ax, (v, title) in zip(axes.flat, VARS):
            for sc, g in c[c.region == region].groupby("scenario"):
                m = g.groupby("t")[v].agg(["mean", "std"])
                ax.plot(m.index, m["mean"], color=COLORS.get(sc), label=sc)
                ax.fill_between(m.index, m["mean"] - m["std"], m["mean"] + m["std"],
                                color=COLORS.get(sc), alpha=0.15)
            ax.set_title(title, fontsize=10)
        ticks = c.drop_duplicates("t")[["t", "quarter"]]
        ticks = ticks[ticks.quarter.str.endswith("Q1")]
        for ax in axes[-1]:
            ax.set_xticks(ticks.t, ticks.quarter.str[:4], rotation=45)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"Region: {region}  (mean ± sd across seeds)")
        fig.tight_layout()
        fig.savefig(out / f"fig_{region}.png", dpi=110)
        plt.close(fig)

    # burn-in stability check
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
    b = ts[ts.scenario == ts.scenario.iloc[0]]
    for ax, v in zip(axes, ["employed", "firms", "price_c"]):
        for region, g in b.groupby("region"):
            m = g.groupby("t")[v].mean()
            ax.plot(m.index, m.values, label=region)
        ax.axvline(b[b.phase == "calendar"].t.min(), color="k", ls=":", lw=1)
        ax.set_title(f"{v} incl. burn-in")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "fig_burn_in.png", dpi=110)
    plt.close(fig)

    # flows around the floods in the exposed region
    ex = c[c.region == c.region.iloc[0]]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
    for ax, v in zip(axes, ["hh_moves_out", "firm_moves_out", "exits"]):
        for sc, g in ex.groupby("scenario"):
            m = g.groupby("t")[v].mean().rolling(2, min_periods=1).mean()
            ax.plot(m.index, m.values, color=COLORS.get(sc), label=sc)
        ax.set_title(f"{v} ({ex.region.iloc[0]})")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_flows_exposed.png", dpi=110)
    plt.close(fig)
