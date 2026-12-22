"""Smoke tests for the ABM. Run with:  python -m pytest tests -q

They use the default parameters (no data needed) and several seeds, so they check
qualitative behaviour, not exact numbers.
"""
import sys
import pathlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from model import Params, SCENARIOS, Model, run  # noqa: E402
from model.params import CHANNEL_SETS  # noqa: E402
from model.economy import move_rate  # noqa: E402

SEEDS = range(4)
MIG_FLOWS = ["out_within", "in_within", "out_italy", "in_italy", "out_abroad", "in_abroad",
             "returns", "imm_hired"]


def _runs(scenario, **kw):
    return [run(Params(seed=s, floods=SCENARIOS[scenario], **kw)) for s in SEEDS]


@pytest.fixture(scope="module")
def runs():
    return {sc: _runs(sc) for sc in SCENARIOS}


def _cal(df):
    df = df[df.phase == "calendar"].copy()
    df["year"] = df.quarter.str[:4].astype(int)
    return df


def _exposed_mean(dfs, var, years):
    """Exposed-area total of `var`, averaged over quarters in `years` and over runs."""
    vals = []
    for d in dfs:
        c = _cal(d)
        c = c[(c.area == "exposed") & c.year.isin(years)]
        vals.append(c.groupby("t")[var].sum().mean())
    return np.mean(vals)


def test_reproducible():
    a = run(Params(seed=7, burn_in=20, horizon=8))
    b = run(Params(seed=7, burn_in=20, horizon=8))
    assert a.drop(columns="phase").equals(b.drop(columns="phase"))


def test_move_rate():
    dU = np.linspace(-50, 50, 1001)
    r = move_rate(0.002, 0.05, 4.8, dU)
    assert r.min() >= 0 and r.max() <= 0.05 + 1e-12
    assert np.isclose(move_rate(0.002, 0.05, 4.8, 0.0), 0.002)
    assert np.all(np.diff(r) >= 0)
    assert np.allclose(move_rate(0.002, 0.05, 0.0, dU), 0.002)   # beta = 0: no response


def test_baseline_is_stable(runs):
    p = Params()
    for df in runs["baseline"]:
        c = _cal(df)
        assert not c.isna().any().any()
        pop = c.groupby("t").population.sum()
        assert abs(pop.iloc[-1] / pop.iloc[0] - 1) < 0.15
        g = c.groupby("t")[["employed", "population"]].sum()
        u = 1 - g.employed / g.population
        assert 0.0 <= u.mean() <= 0.15, u.mean()
        assert u.max() < 0.3
        firms = c.groupby("t").firms.sum()
        assert firms.min() > 0.5 * p.n_firms
        out = c.groupby("t").output_c.sum()
        assert out.min() > 0.7 * out.iloc[0]
        assert abs(out.iloc[-4:].mean() / out.iloc[:4].mean() - 1) < 0.2


def test_flood_hits_exposed_area(runs):
    yrs = [2023, 2024]
    assert _exposed_mean(runs["flood_2023"], "output_c", yrs) < _exposed_mean(runs["baseline"], "output_c", yrs)
    later = [2024, 2025, 2026]
    assert (_exposed_mean(runs["flood_2023"], "zone_employment", later)
            < _exposed_mean(runs["baseline"], "zone_employment", later))
    # perceived risk jumps after the flood and decays
    c = _cal(runs["flood_2023"][0])
    risk = c[c.region == "exposed_rural"].set_index("quarter").perceived_risk
    i = list(risk.index).index("2023Q2")
    assert risk.iloc[i] > risk.iloc[i - 1] + 0.03
    assert risk.iloc[-1] < risk.iloc[i]


def test_repeated_floods_worse_than_single(runs):
    yrs = [2025, 2026, 2027]
    assert (_exposed_mean(runs["floods_2023_2024"], "zone_employment", yrs)
            < _exposed_mean(runs["flood_2023"], "zone_employment", yrs))
    assert (_exposed_mean(runs["floods_2023_2024"], "output_c", [2024, 2025])
            < _exposed_mean(runs["flood_2023"], "output_c", [2024, 2025]))


def test_flood_raises_out_migration(runs):
    yrs = [2023, 2024]
    assert (_exposed_mean(runs["flood_2023"], "hh_moves_out", yrs)
            > _exposed_mean(runs["baseline"], "hh_moves_out", yrs))


def test_channel_switches():
    short = dict(burn_in=30, horizon=24, floods=SCENARIOS["flood_2023"], seed=1)
    d = run(Params(**short, **CHANNEL_SETS["direct"]))
    assert (d[MIG_FLOWS + ["firm_moves_out"]] == 0).all().all()
    for flag, cols in [("mig_within", ["out_within"]), ("mig_italy", ["out_italy"]),
                       ("mig_abroad", ["out_abroad"]), ("return_migration", ["returns"]),
                       ("immigration", ["in_italy", "in_abroad"]), ("firm_relocation", ["firm_moves_out"])]:
        df = run(Params(**short, **{flag: False}))
        assert (df[cols] == 0).all().all(), flag
    full = run(Params(**short))
    assert full[["out_within", "out_italy", "out_abroad", "in_italy", "in_abroad"]].sum().min() > 0


@pytest.mark.parametrize("scenario,channels", [(s, "full") for s in SCENARIOS]
                         + [("floods_2023_2024", "direct"), ("floods_2023_2024", "direct_nofail")])
def test_stock_flow_balance(scenario, channels):
    """Ported from the Julia model's initialisation balance test, but checked every quarter:
    money only enters/leaves through net exports, bank interest, entry, exit write-offs,
    flood losses and wealth carried by people crossing the ER border."""
    m = Model(Params(seed=3, floods=SCENARIOS[scenario], **CHANNEL_SETS[channels]))
    scale = abs(m.net_financial_wealth0)
    for _ in range(m.p.burn_in + m.p.horizon):
        m.step()
        assert abs(m.check_balance()) < 1e-8 * scale


def test_indirect_losses_positive():
    """The feedback loop adds population losses on top of direct damage."""
    def pop_loss(flags):
        loss = []
        for s in range(3):
            kw = dict(seed=s, burn_in=60, horizon=32, **flags)
            b = _exposed_mean([run(Params(**kw))], "population", [2024, 2025, 2026])
            f = _exposed_mean([run(Params(floods=SCENARIOS["floods_2023_2024"], **kw))],
                              "population", [2024, 2025, 2026])
            loss.append(1 - f / b)
        return np.mean(loss)
    assert pop_loss(CHANNEL_SETS["full"]) > pop_loss(CHANNEL_SETS["direct"]) + 0.005


def test_capital_firms_hold_and_lose_capital():
    m = Model(Params(seed=2, burn_in=40, horizon=24, floods=SCENARIOS["flood_2023"]))
    cap = m.f_alive & (m.f_kind == 0)
    assert (m.f_K[cap] > 0).all()
    t_flood = m.p.quarter_index("2023Q2")
    while m.t < t_flood:
        m.step()
    hit = m.f_alive & (m.f_kind == 0) & m.f_zone
    before = m.f_K[hit].copy()
    ev = {k: np.zeros(m.p.n_regions) for k in m.EV_KEYS}
    m._floods(ev)
    still = m.f_alive[hit]
    assert hit.sum() == 0 or (m.f_K[hit][still] < before[still]).all()
    assert hit.sum() == 0 or (m.f_gap[hit][still] > 0).all()


def test_rebuild_shows_up_as_capital_demand():
    kw = dict(seed=4, burn_in=40, horizon=24)
    f = run(Params(floods=SCENARIOS["flood_2023"], **kw))
    c = _cal(f)
    ex = c[c.area == "exposed"].groupby("quarter").rebuild_orders.sum()
    assert ex.loc["2023Q2":"2024Q2"].sum() > 0
    assert ex.loc[:"2023Q1"].sum() == 0


def test_direct_failures_raise_hit_firm_exits():
    def diff(flags):
        d = []
        for s in range(6):
            m = Model(Params(seed=s, burn_in=40, horizon=30, floods=SCENARIOS["flood_2023"], **flags))
            m.run()
            c = m.cohort
            d.append(c[c.hit].exited.mean() - c[~c.hit].exited.mean())
        return np.nanmean(d)
    assert diff({}) > diff(dict(fail_insolvency=False, fail_giveup=False)) + 0.02


def test_damage_heterogeneity():
    m = Model(Params(seed=5, burn_in=40, horizon=24, floods=SCENARIOS["flood_2023"], fail_giveup=False,
                     fail_insolvency=False))
    while m.t < m.p.quarter_index("2023Q2"):
        m.step()
    hit = np.where(m.f_alive & m.f_zone & (m.f_K > 0))[0]
    before = m.f_K[hit].copy()
    m._floods({k: np.zeros(m.p.n_regions) for k in m.EV_KEYS})
    share = 1 - m.f_K[hit] / before
    assert share.std() > 0.05
    assert abs(share.mean() - m.p.capital_damage) < 0.15


def test_concentration_measures(runs):
    c = _cal(runs["floods_2023_2024"][0])
    for col in ["hhi_local", "top5_local", "top10pct_local", "hhi_nat_c", "hhi_nat_k", "sales_share_new_firms"]:
        x = c[col].dropna()
        assert ((x >= 0) & (x <= 1 + 1e-12)).all(), col
    # HHI is at least 1/n of the selling firms; top-5 share >= top-10% share when n <= 50
    assert (c.hhi_local >= 1 / c.firms_consumption.clip(lower=1) - 1e-9).all()
    assert (c.firms_micro + c.firms_small + c.firms_medium_plus == c.firms).all()
    # no firm born after 2023Q2 before then
    assert (c[c.quarter < "2023Q2"].sales_share_new_firms.fillna(0) == 0).all()


def test_debug_balance_flag_runs():
    run(Params(seed=2, burn_in=30, horizon=24, floods=SCENARIOS["floods_2023_2024"], debug_balance=True))


def test_measurement_does_not_change_behaviour():
    """Concentration outputs are measurement only: same seed, same path as with the flag off."""
    a = run(Params(seed=6, burn_in=30, horizon=12))
    b = run(Params(seed=6, burn_in=30, horizon=12, debug_balance=True))
    assert a.drop(columns="phase").equals(b.drop(columns="phase"))


def test_n_regions_generalises():
    p = Params(regions=("exposed", "middle", "rest"), region_pop_share=(0.1, 0.3, 0.6),
               region_firm_share=(0.1, 0.3, 0.6), burn_in=30, horizon=12,
               floods=[("2019Q3", "exposed", 1.0)])
    df = Model(p).run()
    assert set(df.region) == {"exposed", "middle", "rest"}
    assert df[df.region == "exposed"].zone_firms.max() > 0


def test_exit_moment_compares_areas_with_no_flood_run():
    from model.moments import model_moments, EXIT_TARGET_3Y
    from model.run import _one
    kw = dict(burn_in=40, horizon=30)
    ts = pd.concat([_one((kw, sc, s)) for sc in ("baseline", "flood_2023") for s in range(2)])
    m = model_moments(ts).did_exit_3y_exposed
    assert m["baseline"] == 0 and np.isfinite(m["flood_2023"])
    assert 0.010 < EXIT_TARGET_3Y < 0.012   # 7.3% higher hazard, not +7.3 pp
    assert np.isnan(model_moments(ts[ts.scenario != "baseline"]).did_exit_3y_exposed).all()
