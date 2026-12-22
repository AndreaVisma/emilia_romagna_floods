"""Model parameters.

Every parameter has a default so the model runs without data. `Params.from_data()`
overwrites the data-disciplined ones with the moments built by the data/ scripts
(see model/NOTES.md for the mapping parameter -> moment).

Channel switches (one line each, used by the decomposition in model/experiments.py):
    mig_within, mig_italy, mig_abroad, return_migration, immigration,
    risk_migration, firm_relocation, entry_responds
`CHANNEL_SETS` bundles them into the three decomposition cases.
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field, asdict

REGIONS4 = ("exposed_rural", "exposed_urban", "rest_rural", "rest_urban")


@dataclass
class Params:
    # ---------------------------------------------------------------- scale
    # region names: those starting with "exposed" form the exposed area (flood target "exposed")
    regions: tuple = REGIONS4
    n_households: int = 6000            # resident worker agents in Emilia-Romagna (all regions)
    outside_pool: float = 0.5           # agents living in rest of Italy / abroad, each, as share of n_households
    n_firms: int = 500                  # initial firms (all regions)
    max_firms: int = 900                # array capacity (entrants reuse dead slots)
    region_pop_share: tuple = (0.047, 0.090, 0.527, 0.336)     # DATA: ISTAT residents 2023Q1
    region_firm_share: tuple = (0.037, 0.094, 0.484, 0.394)    # DATA: AIDA firms with staff, 2022
    capital_firm_share: float = 0.274   # DATA: AIDA share of firms in capital-goods NACE
    firm_size_sigma: float = 1.26       # DATA: sd of log employees (AIDA 2022)
    firm_size_sigma_cap: float = 0.8    # model cap on size dispersion (few hundred firms)

    # ---------------------------------------------------------------- time
    burn_in: int = 120                  # quarters before calendar start
    start_year: int = 2019              # calendar time of first recorded quarter
    horizon: int = 64                   # recorded quarters (2019Q1-2034Q4)

    # ---------------------------------------------------------------- technology
    prod_sigma: float = 0.12            # sd of log labour productivity (idiosyncratic part)
    prod_sigma_data: float = 1.12       # DATA: within-NACE-2 sd of log revenue/worker (not used, see NOTES)
    prod_size_elasticity: float = 0.026 # DATA: within-NACE-2 elasticity of revenue/worker to size (AIDA);
                                        # Julia sheets implied ~0.06. Bigger firms are more productive and,
                                        # with a common leader price, earn higher margins (size-markup gradient)
    k: float = 12.0                     # capital per worker (Leontief, consumption firms)
    k_K: float = 4.0                    # capital per worker in capital-good firms (output = min(L, K/k_K)*gamma;
                                        # raw materials are imported and never bind)
    h: float = 0.4                      # raw-material units per unit of capital output
    p_raw: float = 1.0                  # import price of raw materials (fixed)
    delta_k: float = 0.025              # capital depreciation per quarter
    inv_target: float = 0.1             # alpha: target inventories as share of demand (Julia: 0.1)
    markup_c: float = 0.30
    markup_k: float = 0.30
    leader_quantile: float = 0.9        # price leader = firm at this productivity quantile
    user_cost: float | None = None      # capital cost in UVC_c; None -> delta_k (1.0 = draft's literal formula)

    # ---------------------------------------------------------------- labour
    w0: float = 1.0                     # initial nominal wage
    u_star: float = 0.06                # wage-neutral unemployment rate
    phi_w: float = 0.05                 # wage response to unemployment gap (Julia: 0.05)
    max_wage_change: float = 0.02       # per quarter
    fire_share: float = 0.5             # share of excess workers fired per quarter
    max_growth: float = 0.2             # max planned workforce growth per quarter
    invest_adjust: float = 0.15         # share of the capital gap ordered per quarter
    rebuild_adjust: float = 0.5         # share of the flood-damage gap ordered per quarter (reconstruction priority)
    finance_investment: bool = True     # orders capped by cash + unused credit line (aid arrives as cash)
    invest_growth: float = 0.05         # capital ordered for at most this workforce growth per quarter
    demand_smoothing: float = 0.5       # weight on past expected demand (adaptive expectations)
    cross_region_hire_prob: float = 0.05   # vacancy with no local unemployed filled from another ER region
    immig_hire_prob: float = 0.10       # ... else filled by a worker from abroad (Julia: hire migrants
                                        # when no one is unemployed)

    # ---------------------------------------------------------------- households
    rho1: float = 0.05                  # autonomous real consumption per household
    rho2: float = 0.8                   # propensity to consume out of disposable income (Julia: 0.8)
    rho3: float = 0.05                  # propensity to consume out of wealth
    local_share: float = 0.5            # share of household consumption bought in own region
    w_init_wealth: float = 2.0          # initial wealth in wage units

    # migration: rate = base * g(dU), g(0) = 1, g bounded by pmax/base (logistic in dU).
    # dU = wage_weight * log(expected income at destination / at origin)
    #      + job_weight * (unemployment at origin - at destination)
    #      + risk_weight * (own perceived risk - destination's perceived risk)
    # base rates per quarter: DATA priors from ISTAT 2019-22 (see NOTES); the model has no
    # births/deaths, so inflows equal outflows at dU = 0.
    mig_within: bool = True             # channel 1: between ER regions (rural <-> urban, exposed <-> rest)
    mig_italy: bool = True              # channel 2: to / from the rest of Italy
    mig_abroad: bool = True             # channel 3: emigration abroad
    return_migration: bool = True       # emigrants abroad return
    immigration: bool = True            # arrivals from Italy and abroad, and vacancy-filling immigrants
    risk_migration: bool = True         # flood risk enters migration and immigration decisions
    mig_base_within: float = 0.0025     # assumption: moves crossing model-region borders (needs ISTAT OD table)
    mig_base_italy: float = 0.0030      # out to other Italian regions (assumption, ISTAT OD to compute)
    mig_base_in_italy: float = 0.0040   # in from other regions; in - out = +1.0 vs data ER net internal +1.7/1000/q
    mig_base_abroad: float = 0.0015     # DATA: ISTAT out_foreign 1.48/1000/q (2019-22)
    mig_base_in_abroad: float = 0.0018  # DATA: in_foreign 3.29 minus returns of emigrants (~out_foreign)
    natural_decrease: float = 0.0028    # DATA: deaths - births 2.80/1000/q; closes the population balance
    mig_pmax: float = 0.05              # ceiling on any quarterly move probability
    mig_beta: float = 4.8               # sensitivity (Julia prior: 4.8); the tipping-map axis
    mig_wage_weight: float = 1.0        # on log expected-income gap
    mig_job_weight: float = 5.0         # on unemployment-rate gap (job prospects); outside options at u_star
    mig_risk_weight: float = 2.0
    employed_attachment: float = 0.5    # employed households' moving prob multiplier
    italy_income_ratio: float = 1.0     # outside expected income relative to ER at t=0 (fixed in real terms)
    abroad_income_ratio: float = 1.0    # Julia: foreign wage 2.2 vs 2.0; set 1.0 so base rates hold at t=0
    return_prob: float = 0.05           # per quarter (Julia: 0.3 per period); scaled by g(dU of returning)
    risk_prior: float = 0.02            # baseline perceived risk everywhere
    risk_decay: float = 0.05            # per quarter, back to prior
    risk_jump_hit: float = 0.5          # perceived-risk jump for directly flooded households
    risk_jump_region: float = 0.1       # jump for other households of a flooded region

    # ---------------------------------------------------------------- firms
    credit_quarters: float = 4.0        # overdraft line in quarters of (smoothed) wage bill
    collateral_share: float = 0.5       # plus this share of the capital stock's value
    max_idle_quarters: int = 8          # exit if no sales for this long
    cash_buffer: float = 2.0            # quarters of wage bill kept; excess paid out
    payout: float = 0.9                 # dividend share of positive after-tax profit
    interest: float = 0.01              # quarterly rate on overdrafts (cheap 'bank')
    entry_rate: float = 0.0003          # base entrants per alive firm per quarter
    entry_replacement: float = 1.0      # entrants per exit of the previous quarter (at normal conditions)
    entry_responds: bool = True         # entry depends on local demand, labour availability and risk
    entry_demand_elasticity: float = 2.0
    entry_labour_elasticity: float = 1.0
    entry_risk_weight: float = 5.0
    firm_relocation: bool = True
    firm_move_pmax: float = 0.01        # max quarterly prob of relocating
    firm_move_beta: float = 4.0
    firm_move_theta: float = 1.0
    firm_demand_weight: float = 2.0
    firm_risk_weight: float = 3.0
    firm_move_capital_loss: float = 0.2
    firm_risk_jump: float = 0.6
    firm_risk_decay: float = 0.04

    # ---------------------------------------------------------------- government
    tax_wage: float = 0.2               # Julia: 0.1
    tax_profit: float = 0.25            # Julia: 0.3
    benefit_ratio: float = 0.5          # unemployment benefit / regional wage (Julia: 0.4)
    gov_scale: float = 1.0              # real government spending relative to the initial balanced budget
    aid_share: float = 0.5              # share of flood damage reimbursed
    aid_lag: int = 2                    # quarters before aid starts
    aid_duration: int = 4               # quarters over which aid is paid

    # ---------------------------------------------------------------- flood
    # shocks: list of (calendar quarter 'YYYYQn', region name or "exposed", intensity)
    floods: list = field(default_factory=list)
    zone_share_firms: tuple = (0.105, 0.095, 0.0, 0.0)   # DATA: share of region's employees in flooded firms
    zone_share_households: tuple = (0.10, 0.10, 0.0, 0.0)  # assumption (to replace with census-section overlay)
    capital_damage: float = 0.3         # share of capital destroyed for a hit firm (intensity 1)
    inventory_damage: float = 0.5
    downtime_quarters: int = 2
    downtime_capacity: float = 0.5      # capacity during downtime
    household_wealth_damage: float = 0.2
    entrant_zone_avoidance: float = 0.5 # entrants avoid the flood zone in proportion to regional risk
    damage_concentration: float = 4.0   # hit firm's damage share ~ Beta with mean capital_damage*intensity and
                                        # a+b = this (lower = more dispersed; 0 = everyone gets the mean)

    # ---------------------------------------------------------------- direct flood failures
    fail_insolvency: bool = True        # exit at the flood if net worth (cash + capital + inventories) after
                                        # losses is below zero and aid due + part of the unused credit line
                                        # cannot cover the gap
    insolvency_credit_cover: float = 0.25   # share of unused credit line a bank would lend to cover the gap
    fail_giveup: bool = True            # owner closes: prob = giveup_base * damage share * size and age factors
    giveup_base: float = 0.18           # 3y exits of ALL exposed-area firms: +1.16 pp (s.e. 0.08) vs target +1.06
                                        # (Clo et al. 2024: hazard 7.3% higher in hit municipalities, NOTES §4)
    giveup_size_elasticity: float = 0.5 # prob ~ (employees / median employees)^-elasticity: higher for micro firms
    giveup_young_mult: float = 2.0      # multiplier for firms younger than young_years
    young_years: float = 5.0
    size_class_shares: tuple = (0.696, 0.249, 0.047, 0.008)  # DATA: AIDA 2022 micro/small/medium/large;
                                        # model firms are assigned to classes by size rank
    firm_age_mean_years: float = 17.8   # DATA: AIDA mean firm age 2022 (initial ages ~ exponential)

    # ---------------------------------------------------------------- measurement / checks
    new_firm_since: str = "2023Q2"      # 'new firms' = born at or after this quarter (concentration output)
    debug_balance: bool = False         # check the stock-flow identity inside every step (slower)

    seed: int = 0

    # ---------------------------------------------------------------- helpers
    @property
    def n_regions(self) -> int:
        return len(self.regions)

    @property
    def exposed(self) -> list:
        return [i for i, r in enumerate(self.regions) if r.startswith("exposed")]

    def per_region(self, vals) -> list:
        """Per-region values; a tuple of the wrong length (e.g. the 4-region defaults used with
        another region set) is mapped to: its first value for exposed regions, 0 elsewhere."""
        vals = list(vals)
        if len(vals) == self.n_regions:
            return vals
        return [vals[0] if r.startswith("exposed") else 0.0 for r in self.regions]

    def quarter_index(self, label: str) -> int:
        """'2023Q2' -> index t (counted from the start of burn-in)."""
        y, q = label.split("Q")
        return self.burn_in + (int(y) - self.start_year) * 4 + int(q) - 1

    def label(self, t: int) -> str:
        c = t - self.burn_in
        return f"{self.start_year + c // 4}Q{c % 4 + 1}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_data(cls, derived_dir: str | pathlib.Path, **overrides) -> "Params":
        """Set data-disciplined parameters from DATA_DIR/derived/*.json (4-region setup)."""
        d = pathlib.Path(derived_dir)
        p = cls()
        regs = overrides.get("regions", p.regions)
        fm_path, pm_path = d / "firm_moments.json", d / "population_moments.json"
        if fm_path.exists() and tuple(regs) == REGIONS4:
            fm = json.loads(fm_path.read_text(encoding="utf-8"))
            cells = fm["by_cell"]
            n = {k: v["n_firms"] for k, v in cells.items()}
            tot = sum(n.values())
            p.region_firm_share = tuple((n[f"{r}|capital"] + n[f"{r}|consumption"]) / tot for r in regs)
            p.capital_firm_share = sum(n[f"{r}|capital"] for r in regs) / tot
            p.firm_size_sigma = sum(cells[k]["employees"]["lognormal"]["sigma"] * n[k] for k in n) / tot
            ps = fm.get("productivity_size", {})
            p.prod_sigma_data = ps.get("sd_log_productivity_within_nace2", p.prod_sigma_data)
            p.prod_size_elasticity = ps.get("elasticity_within_nace2", p.prod_size_elasticity)
            sa = fm.get("size_age")
            if sa:
                p.size_class_shares = tuple(sa["size_class_shares"][c] for c in ("micro", "small", "medium", "large"))
                p.firm_age_mean_years = sa["age_mean_years"]
            z = fm["flood_exposure"]["flooded_employee_share_by_region"]
            p.zone_share_firms = tuple(z[r] if r.startswith("exposed") else 0.0 for r in regs)
        if pm_path.exists() and tuple(regs) == REGIONS4:
            pm = json.loads(pm_path.read_text(encoding="utf-8"))
            pop = pm["population_2023Q1"]
            tot = sum(pop[r] for r in regs)
            p.region_pop_share = tuple(pop[r] / tot for r in regs)
        for k, v in overrides.items():
            setattr(p, k, v)
        return p


SCENARIOS = {
    "baseline": [],
    "flood_2023": [("2023Q2", "exposed", 1.0)],
    "floods_2023_2024": [("2023Q2", "exposed", 1.0), ("2024Q3", "exposed", 0.6)],
}

# decomposition of the feedback loop (model/experiments.py)
_ALL_MIG_OFF = dict(mig_within=False, mig_italy=False, mig_abroad=False, return_migration=False,
                    immigration=False, risk_migration=False, cross_region_hire_prob=0.0, immig_hire_prob=0.0)
_FIRM_LOC_OFF = dict(firm_relocation=False, entry_responds=False)
_FAIL_OFF = dict(fail_insolvency=False, fail_giveup=False)
CHANNEL_SETS = {
    "direct_nofail": {**_ALL_MIG_OFF, **_FIRM_LOC_OFF, **_FAIL_OFF},  # (a0) damage + local multiplier only
    "direct": {**_ALL_MIG_OFF, **_FIRM_LOC_OFF},   # (a) + immediate failures (insolvency, owner give-up)
    "migration": dict(_FIRM_LOC_OFF),              # (b) + households move
    "full": {},                                    # (c) + firm exit/entry/relocation responses
}
