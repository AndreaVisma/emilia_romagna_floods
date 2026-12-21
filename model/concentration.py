"""Market-structure outputs: firm counts by size class, concentration (HHI, top-5 and top-10%
shares of sales) and the sales share of firms born after the first flood.

Measurement only: market power is not modelled (prices follow the leader with a fixed markup),
so concentration changes the structure of local markets, not prices.

Per-quarter values are recorded by the model (economy.Model._record):
  firms_micro, firms_small, firms_medium_plus      per region (fixed size thresholds set at t=0
                                                   to match AIDA micro/small shares)
  hhi_local, top5_local, top10pct_local            each region's local consumption market
                                                   (the local_share part of household demand)
  hhi_nat_c, top5_nat_c, top10pct_nat_c            national consumption market (same on all rows)
  hhi_nat_k, top5_nat_k, top10pct_nat_k            national capital-goods market
  sales_share_new_firms                            region's sales by firms born >= new_firm_since
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

LOCAL = ["hhi_local", "top5_local", "top10pct_local", "sales_share_new_firms"]
NATIONAL = ["hhi_nat_c", "top5_nat_c", "top10pct_nat_c", "hhi_nat_k", "top5_nat_k", "top10pct_nat_k"]
COUNTS = ["firms_micro", "firms_small", "firms_medium_plus"]
CONC_VARS = LOCAL + NATIONAL + COUNTS


def exposed_series(df: pd.DataFrame) -> pd.DataFrame:
    """Exposed-area measures per quarter (calendar only): local-market measures averaged over
    the exposed regions (each region is its own local market), firm counts summed, national
    measures taken as they are."""
    c = df[df.phase == "calendar"]
    ex = c[c.area == "exposed"]
    out = ex.groupby(["t", "quarter"])[LOCAL].mean()
    out = out.join(ex.groupby(["t", "quarter"])[COUNTS].sum())
    out = out.join(c.groupby(["t", "quarter"])[NATIONAL].first())
    out = out.reset_index()
    out["year"] = out.quarter.str[:4].astype(int) + (out.quarter.str[-1].astype(int) - 1) / 4
    return out


def changes(conc: pd.DataFrame, by: list) -> pd.DataFrame:
    """Flood minus no-flood baseline (same `by` groups, e.g. channel set), means over seeds.
    Firm counts as % change, the other measures as differences (HHI points, share points)."""
    m = conc.groupby(by + ["scenario", "t", "quarter", "year"])[CONC_VARS].mean().reset_index()
    b = m[m.scenario == "baseline"].drop(columns="scenario")
    f = m[m.scenario != "baseline"]
    j = f.merge(b, on=by + ["t", "quarter", "year"], suffixes=("", "_base"))
    for v in CONC_VARS:
        j[f"d_{v}"] = (100 * (j[v] / j[f"{v}_base"] - 1)) if v in COUNTS else (j[v] - j[f"{v}_base"])
    return j[by + ["scenario", "t", "quarter", "year"] + [f"d_{v}" for v in CONC_VARS]
             + [f"{v}_base" for v in CONC_VARS]]


WINDOWS = {"2023Q2-2024Q1": (2023.25, 2024.25), "2024-2026": (2024.25, 2027.0), "2030-2034": (2030.0, 2035.0)}


def table(ch: pd.DataFrame, by: list) -> pd.DataFrame:
    rows = []
    for keys, g in ch.groupby(by + ["scenario"]):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for w, (a, b) in WINDOWS.items():
            x = g[(g.year >= a) & (g.year < b)]
            rows.append({**dict(zip(by + ["scenario"], keys)), "window": w,
                         **{v: x[f"d_{v}"].mean() for v in CONC_VARS}})
    return pd.DataFrame(rows)


PANELS = [("d_hhi_local", "Local consumption HHI (exposed regions), change"),
          ("d_top10pct_local", "Top-10% firms' local sales share, change"),
          ("d_firms_micro", "Micro firms in exposed area, % change"),
          ("d_firms_medium_plus", "Medium+ firms in exposed area, % change"),
          ("d_sales_share_new_firms", "Sales share of firms born since 2023Q2, change"),
          ("d_hhi_nat_c", "National consumption HHI, change")]


def plot(ch: pd.DataFrame, out: pathlib.Path, by: str | None, name: str = "fig_concentration.png",
         labels: dict | None = None, colors: dict | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scen = sorted(ch.scenario.unique())
    fig, axes = plt.subplots(len(PANELS), len(scen), figsize=(5.2 * len(scen), 2.3 * len(PANELS)),
                             sharex=True, squeeze=False)
    groups = list(ch[by].unique()) if by else [None]
    for j, sc in enumerate(scen):
        for i, (v, title) in enumerate(PANELS):
            ax = axes[i, j]
            for g in groups:
                x = ch[(ch.scenario == sc) & ((ch[by] == g) if by else True)].sort_values("year")
                # 4-quarter moving average to show the trend through quarterly noise
                y = x[v].rolling(4, min_periods=1, center=True).mean()
                ax.plot(x.year, y, lw=1.5, label=(labels or {}).get(g, g) if g else sc,
                        color=(colors or {}).get(g))
            ax.axhline(0, color="k", lw=0.5)
            for yv in (2023.25, 2024.5) if "2024" in sc else (2023.25,):
                ax.axvline(yv, color="k", ls=":", lw=0.7)
            ax.set_xlim(2022, 2035)
            ax.set_title(title if j == 0 else "", fontsize=9, loc="left")
            if i == 0:
                ax.set_title(f"{sc}\n{title}", fontsize=9, loc="left")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("Market structure vs no-flood baseline (4-quarter moving average)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / name, dpi=120)
    plt.close(fig)
