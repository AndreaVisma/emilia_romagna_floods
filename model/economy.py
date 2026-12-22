"""Agent-based model of floods, migration and firm reallocation in Emilia-Romagna.

The headline mechanism is the feedback loop between flood damage to firms and migration:

  damage -> lower output, exits, relocation -> layoffs, lower local income -> out-migration
  out-migration -> lower local demand and labour supply -> more exits, less entry -> ...

Space: N regions inside Emilia-Romagna (default 4: exposed/rest x rural/urban), plus two
outside locations, the rest of Italy and abroad. Households move along three channels:
between ER regions, to and from the rest of Italy, and abroad (emigration with return,
immigration). Every channel responds to expected income and perceived flood risk, and
can be switched off in Params (see CHANNEL_SETS) to decompose the loop.

One step = one quarter. Agent state lives in NumPy arrays. Order of events in `step()`:

  1. floods hit firms/households in the flood zone of the flooded regions
  2. perceived risk decays toward the prior
  3. households migrate (3 channels), emigrants return, newcomers arrive, natural decrease
  4. firms relocate; firms enter (responding to local demand, labour and risk)
  5. production planning and investment demand
  6. labour market: firing, then hiring (local unemployed, else other ER regions, else immigrants)
  7. capital-good production and the capital market (rationing)
  8. consumption-good production
  9. prices: Sylos-Labini leader pricing on unit variable cost
 10. incomes, household consumption, consumption-goods markets (local + national)
 11. firm accounts, dividends, taxes; government budget, benefits, reconstruction aid
 12. regional wages respond to unemployment
 13. exit of insolvent / idle firms
 14. record outputs

See model/NOTES.md for design choices and the calibration map.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .params import Params

CAP, CON = 0, 1  # firm kinds


def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def move_rate(base, pmax, beta, dU):
    """Quarterly move probability: equals `base` at dU = 0, rises logistically toward
    `pmax` as dU grows and falls toward 0 as dU becomes negative."""
    if base <= 0:
        return np.zeros_like(np.asarray(dU, float))
    c = max(pmax / base - 1.0, 0.0)
    return base * (1 + c) / (1 + c * np.exp(-beta * np.asarray(dU, float)))


class Model:
    def __init__(self, p: Params):
        self.p = p
        self.rng = np.random.default_rng(p.seed)
        self.t = 0
        R = p.n_regions
        self.ITALY, self.ABROAD = R, R + 1
        self.region_index = {r: i for i, r in enumerate(p.regions)}
        self.flood_schedule = {}
        for label, region, intensity in p.floods:
            targets = p.exposed if region == "exposed" else [self.region_index[region]]
            for r in targets:
                self.flood_schedule.setdefault(p.quarter_index(label), []).append((r, float(intensity)))
        self.user_cost = p.delta_k if p.user_cost is None else p.user_cost
        self._init_households(R)
        self._init_firms(R)
        self.wage = np.full(R, p.w0)
        self.price_k = self._uvc_k() * (1 + p.markup_k)
        self.price_c = self._uvc_c() * (1 + p.markup_c)
        self.gov_spending = 0.0
        self.gov_debt = 0.0
        self.exports = 0.0
        self.dividend_pool = np.zeros(R)
        self.tightness = np.ones(R)   # smoothed local demand/supply ratio (1 = balanced)
        self.f_dexp = self.f_demand.copy()
        self.fill_k = 1.0
        self.last_exits = np.zeros(R)
        self.local_demand = np.zeros(R)
        self._init_flows()
        # outside options, fixed in real terms at their t=0 level
        self.inc0 = float(np.average(self._expected_income(), weights=self.pop0))
        self.pc0 = self.price_c
        # stock-flow bookkeeping (ported from the Julia balance test): money enters or leaves
        # the ER economy only through these channels; see check_balance()
        self.acct = dict(net_exports=0.0, interest_to_bank=0.0, entry_capital=0.0,
                         exit_writeoff=0.0, flood_wealth_destroyed=0.0,
                         wealth_in=0.0, wealth_out=0.0)
        self.net_financial_wealth0 = self.net_financial_wealth()
        self.records = []

    # ------------------------------------------------------------------ accounting
    def _inside(self):
        return self.h_region < self.p.n_regions

    def net_financial_wealth(self) -> float:
        """Residents' deposits + dividends declared but not yet paid + firms' net cash
        - government debt."""
        return (self.h_wealth[self._inside()].sum() + self.dividend_pool.sum()
                + self.f_A[self.f_alive].sum() - self.gov_debt)

    def check_balance(self) -> float:
        """Residual of the stock-flow identity (should be ~0):
        change in net financial wealth = net exports - interest paid to the bank
        + capital injected by entrants - net worth written off at exit
        - household wealth destroyed by floods + wealth brought in - wealth taken out
        by people crossing the ER border."""
        a = self.acct
        expected = (a["net_exports"] - a["interest_to_bank"] + a["entry_capital"]
                    - a["exit_writeoff"] - a["flood_wealth_destroyed"]
                    + a["wealth_in"] - a["wealth_out"])
        return self.net_financial_wealth() - self.net_financial_wealth0 - expected

    def _init_flows(self):
        """Start the flows paid with a one-quarter lag (dividends, government spending,
        exports) at their approximate steady-state values."""
        p, R = self.p, self.p.n_regions
        L = self._labour()
        cap = self.f_alive & (self.f_kind == CAP)
        con = self.f_alive & (self.f_kind == CON)
        y_k = (L * self.f_gamma)[cap].sum()
        y_c = (L * self.f_gamma)[con].sum()
        wages = L[self.f_alive].sum() * p.w0
        raw = p.h * p.p_raw * y_k
        profit = self.price_c * y_c + self.price_k * y_k - wages - raw - self.price_k * p.delta_k * self.f_K[self.f_alive].sum()
        profit = max(profit, 0.0)
        u, pop, emp = self._unemployment()
        # autonomous demand fixed in real terms: exports pay for the initial raw-material
        # imports (Julia: exogenous foreign demand); government spending balances the initial
        # budget. Taxes and benefits then act as automatic stabilisers.
        self.x_real = raw / self.price_c
        self.g_real = p.gov_scale * max(0.0, p.tax_wage * wages + p.tax_profit * profit
                                        - p.benefit_ratio * p.w0 * (pop - emp).sum()) / self.price_c
        share = np.bincount(self.f_region[self.f_alive], weights=L[self.f_alive], minlength=R)
        self.dividend_pool = (1 - p.tax_profit) * profit * share / max(share.sum(), 1)

    # ------------------------------------------------------------------ init
    def _init_households(self, R):
        p, rng = self.p, self.rng
        n = p.n_households
        n_pool = int(p.outside_pool * n)
        share = np.asarray(p.region_pop_share, float)
        share = share / share.sum()
        self.h_region = np.concatenate([rng.choice(R, size=n, p=share),
                                        np.full(n_pool, self.ITALY), np.full(n_pool, self.ABROAD)])
        N = self.h_region.size
        self.h_native = np.zeros(N, bool)      # lived in ER at t=0 (eligible to 'return')
        self.h_native[:n] = True
        self.h_last = np.where(self.h_native, self.h_region, -1)   # last ER region of residence
        self.h_employer = np.full(N, -1)
        self.h_wealth = np.full(N, p.w_init_wealth * p.w0)
        self.h_risk = np.full(N, p.risk_prior)
        zone = np.r_[np.asarray(p.per_region(p.zone_share_households), float), 0.0, 0.0]
        self.h_zone = rng.random(N) < zone[self.h_region]
        self.h_aid_rem = np.zeros(N)
        self.h_aid_start = np.zeros(N, int)
        self.pop0 = np.bincount(self.h_region[:n], minlength=R).astype(float)

    def _init_firms(self, R):
        p, rng = self.p, self.rng
        M = p.max_firms
        self.f_alive = np.zeros(M, bool)
        self.f_kind = np.zeros(M, int)
        self.f_region = np.zeros(M, int)
        self.f_gamma = np.ones(M)
        self.f_K = np.zeros(M)
        self.f_inv = np.zeros(M)
        self.f_demand = np.zeros(M)
        self.f_A = np.zeros(M)            # net worth / cash (negative = overdraft)
        self.f_down = np.zeros(M, int)    # remaining downtime quarters
        self.f_idle = np.zeros(M, int)
        self.f_risk = np.full(M, p.risk_prior)
        self.f_zone = np.zeros(M, bool)
        self.f_aid_rem = np.zeros(M)
        self.f_aid_start = np.zeros(M, int)
        self.f_born = np.zeros(M, int)
        self.f_uid = np.full(M, -1)       # unique id (slots are reused by entrants)
        self.f_gap = np.zeros(M)          # flood-destroyed capital not yet rebuilt (units)
        self.next_uid = 0
        self.exit_log = {}                # uid -> (t, reason)
        self.cohort = None
        self.f_wb = np.zeros(M)           # smoothed wage bill (credit line)

        n = p.n_firms
        fshare = np.asarray(p.region_firm_share, float)
        fshare = fshare / fshare.sum()
        idx = np.arange(n)
        self.f_alive[idx] = True
        self.f_region[idx] = rng.choice(R, size=n, p=fshare)
        self.f_kind[idx] = np.where(rng.random(n) < p.capital_firm_share, CAP, CON)
        zone = np.asarray(p.per_region(p.zone_share_firms), float)
        self.f_zone[idx] = rng.random(n) < zone[self.f_region[idx]]

        sig = min(p.firm_size_sigma, p.firm_size_sigma_cap)
        size = np.exp(rng.normal(0, sig, n))
        # productivity rises with size (AIDA within-sector elasticity), plus idiosyncratic noise
        self.f_gamma[idx] = np.exp(rng.normal(0, p.prod_sigma, n)) * (size / np.exp(sig ** 2 / 2)) ** p.prod_size_elasticity
        inside = self.h_region < R
        workers_by_region = np.bincount(self.h_region[inside], minlength=R) * (1 - p.u_star)
        target = np.zeros(n)
        # L_k / L_c in steady state: capital output replaces depreciation of both sectors
        cap_ratio = p.delta_k * p.k / (1 - p.delta_k * p.k_K)
        for r in range(R):
            for kind, sh in ((CAP, cap_ratio / (1 + cap_ratio)), (CON, 1 / (1 + cap_ratio))):
                m = (self.f_region[idx] == r) & (self.f_kind[idx] == kind)
                if m.any():
                    target[m] = size[m] / size[m].sum() * workers_by_region[r] * sh
        target = np.maximum(1, np.round(target)).astype(int)
        for r in range(R):
            pool = self.rng.permutation(np.where(self.h_region == r)[0])
            pos = 0
            for i in idx[self.f_region[idx] == r]:
                take = pool[pos:pos + target[i]]
                self.h_employer[take] = i
                pos += len(take)
        L = self._labour()
        q = L * self.f_gamma
        self.f_K[idx] = np.where(self.f_kind[idx] == CON, p.k, p.k_K) * L[idx]
        self.f_uid[idx] = idx
        # fixed size-class thresholds (in model workers): initial employment quantiles matching
        # the AIDA shares of micro and small firms; medium + large are pooled
        cum = np.cumsum(p.size_class_shares)[:2]
        self.size_cuts = np.quantile(L[idx], cum) + 1e-9
        self.new_firm_t = p.quarter_index(p.new_firm_since)
        self.next_uid = n
        # ages from AIDA (exponential with the AIDA mean), measured at the calendar start
        age_q = np.round(rng.exponential(p.firm_age_mean_years * 4, n)).astype(int)
        self.f_born[idx] = p.burn_in - age_q
        self.f_demand[idx] = q[idx]
        self.f_inv[idx] = p.inv_target * q[idx]
        self.f_A[idx] = p.cash_buffer * p.w0 * np.maximum(L[idx], 1)
        self.f_wb[idx] = p.w0 * L[idx]

    # ------------------------------------------------------------------ helpers
    def _labour(self):
        e = self.h_employer
        return np.bincount(e[e >= 0], minlength=self.p.max_firms)

    def _leader(self, kind):
        alive = np.where(self.f_alive & (self.f_kind == kind))[0]
        if alive.size == 0:
            return None
        g = self.f_gamma[alive]
        cut = np.quantile(g, self.p.leader_quantile)
        return alive[np.argmin(np.abs(g - cut))]

    def _uvc_k(self):
        """Unit variable cost of the capital-good leader: (w + h p_raw + k_K P_k uc) / gamma.
        P_k appears on both sides; solved in closed form given the markup."""
        p = self.p
        i = self._leader(CAP)
        w = self.wage[self.f_region[i]] if i is not None and hasattr(self, "wage") else p.w0
        g = self.f_gamma[i] if i is not None else 1.0
        own = p.k_K * self.user_cost * (1 + p.markup_k) / g
        return (w + p.h * p.p_raw) / g / max(1 - own, 0.1)

    def _uvc_c(self):
        i = self._leader(CON)
        w = self.wage[self.f_region[i]] if i is not None and hasattr(self, "wage") else self.p.w0
        g = self.f_gamma[i] if i is not None else 1.0
        pk = self.price_k if hasattr(self, "price_k") else (self.p.w0 + self.p.h * self.p.p_raw) * (1 + self.p.markup_k)
        return (w + self.p.k * pk * self.user_cost) / g

    def _unemployment(self):
        R = self.p.n_regions
        ins = self._inside()
        pop = np.bincount(self.h_region[ins], minlength=R)
        emp = np.bincount(self.h_region[self.h_employer >= 0], minlength=R)
        return np.where(pop > 0, 1 - emp / np.maximum(pop, 1), 0.0), pop, emp

    def _regional_risk(self):
        R = self.p.n_regions
        ins = self._inside()
        s = np.bincount(self.h_region[ins], weights=self.h_risk[ins], minlength=R)
        n = np.bincount(self.h_region[ins], minlength=R)
        return np.where(n > 0, s / np.maximum(n, 1), self.p.risk_prior)

    def _fire_all(self, firms_mask):
        hit = firms_mask[np.maximum(self.h_employer, 0)] & (self.h_employer >= 0)
        self.h_employer[hit] = -1

    def _expected_income(self):
        p = self.p
        u, _, _ = self._unemployment()
        return self.wage * ((1 - u) * (1 - p.tax_wage) + u * p.benefit_ratio)

    def _outside_income(self, ratio):
        return ratio * self.inc0 * self.price_c / self.pc0

    # ------------------------------------------------------------------ step parts
    def _floods(self, ev):
        p, rng = self.p, self.rng
        for r, inten in self.flood_schedule.get(self.t, []):
            f = self.f_alive & (self.f_region == r) & self.f_zone
            idx = np.where(f)[0]
            # heterogeneous damage: share of capital lost ~ Beta(mean = capital_damage * intensity)
            mean = min(0.95, p.capital_damage * inten)
            if p.damage_concentration > 0:
                a_, b_ = mean * p.damage_concentration, (1 - mean) * p.damage_concentration
                d = rng.beta(a_, b_, idx.size)
            else:
                d = np.full(idx.size, mean)
            d_inv = np.minimum(1.0, d * p.inventory_damage / max(p.capital_damage, 1e-9))
            Pk, Pc = self.price_k, self.price_c
            p_inv = np.where(self.f_kind[idx] == CAP, Pk, Pc)
            nw_before = self.f_A[idx] + self.f_K[idx] * Pk + self.f_inv[idx] * p_inv
            k_lost = self.f_K[idx] * d
            i_lost = self.f_inv[idx] * d_inv
            self.f_K[idx] -= k_lost
            self.f_inv[idx] -= i_lost
            self.f_gap[idx] += k_lost
            self.f_down[idx] = max(1, math.ceil(p.downtime_quarters * inten))
            self.f_risk[idx] += min(1.0, p.firm_risk_jump * inten) * (1 - self.f_risk[idx])
            dmg = k_lost * Pk + i_lost * p_inv
            aid_due = p.aid_share * dmg
            self.f_aid_rem[idx] += aid_due
            self.f_aid_start[idx] = self.t + p.aid_lag
            ev["damage"][r] += dmg.sum()
            ev["firms_hit"][r] += idx.size
            # direct failures at the time of the flood
            dead = np.zeros(self.p.max_firms, bool)
            if p.fail_insolvency:
                # balance-sheet insolvency: net worth after losses < 0 and the gap is not covered
                # by aid due plus the part of the unused credit line a bank would lend
                nw_after = nw_before - dmg
                unused = np.maximum(self._credit_limit(Pk)[idx] + self.f_A[idx], 0)
                bust = nw_after + aid_due + p.insolvency_credit_cover * unused < 0
                dead[idx[bust]] = True
                self._kill(dead, ev, "insolvency")
            if p.fail_giveup:
                live = idx[self.f_alive[idx]]
                dl = d[self.f_alive[idx]]
                L = self._labour()[live]
                med = max(np.median(self._labour()[self.f_alive]), 1)
                size_f = (np.maximum(L, 1) / med) ** (-p.giveup_size_elasticity)
                young = (self.t - self.f_born[live]) / 4 < p.young_years
                prob = np.clip(p.giveup_base * dl * size_f * np.where(young, p.giveup_young_mult, 1.0), 0, 1)
                quit_ = np.zeros(self.p.max_firms, bool)
                quit_[live[rng.random(live.size) < prob]] = True
                self._kill(quit_, ev, "giveup")
            # households in the flood zone
            h_in = self.h_region == r
            hz = h_in & self.h_zone
            w_lost = np.maximum(self.h_wealth[hz], 0) * min(1.0, p.household_wealth_damage * inten)
            self.h_wealth[hz] -= w_lost
            self.acct["flood_wealth_destroyed"] += w_lost.sum()
            self.h_aid_rem[hz] += p.aid_share * w_lost
            self.h_aid_start[hz] = self.t + p.aid_lag
            self.h_risk[hz] += min(1.0, p.risk_jump_hit * inten) * (1 - self.h_risk[hz])
            ho = h_in & ~self.h_zone
            self.h_risk[ho] += min(1.0, p.risk_jump_region * inten) * (1 - self.h_risk[ho])
            ev["damage"][r] += w_lost.sum()

    def _decay_risk(self):
        p = self.p
        self.h_risk += p.risk_decay * (p.risk_prior - self.h_risk)
        self.f_risk += p.firm_risk_decay * (p.risk_prior - self.f_risk)

    def _leave(self, who, where, ev, key):
        """Residents `who` leave ER for `where` (ITALY / ABROAD)."""
        if who.size == 0:
            return
        np.add.at(ev[key], self.h_region[who], 1)
        self.acct["wealth_out"] += self.h_wealth[who].sum()
        self.h_last[who] = self.h_region[who]
        self.h_region[who] = where
        self.h_employer[who] = -1
        self.h_zone[who] = False
        self.h_aid_rem[who] = 0.0          # aid is forfeited when leaving

    def _arrive(self, who, r, reg_risk):
        """Agents `who` (outside ER) settle in region r as unemployed residents."""
        if who.size == 0:
            return
        self.acct["wealth_in"] += self.h_wealth[who].sum()
        self.h_region[who] = r
        self.h_last[who] = r
        self.h_employer[who] = -1
        self.h_zone[who] = False
        self.h_risk[who] = reg_risk[r]

    def _migration(self, ev):
        """Three channels: within ER, rest of Italy, abroad; plus returns, arrivals and
        natural decrease. Each move probability = move_rate(base, pmax, beta, dU)."""
        p, R, rng = self.p, self.p.n_regions, self.rng
        ins = np.where(self._inside())[0]
        r = self.h_region[ins]
        inc = self._expected_income()
        reg_risk = self._regional_risk()
        rw = p.mig_risk_weight if p.risk_migration else 0.0
        ww, beta = p.mig_wage_weight, p.mig_beta
        att = np.where(self.h_employer[ins] >= 0, p.employed_attachment, 1.0)
        att = att / att.mean()             # base rates are population averages
        excess_risk = self.h_risk[ins] - p.risk_prior
        # job prospects: unemployment gap to the destination (outside options at u_star)
        u_reg, _, _ = self._unemployment()
        jw = p.mig_job_weight
        job_out = jw * (u_reg[r] - p.u_star)

        probs = np.zeros((3, ins.size))
        dest = r.copy()
        if p.mig_within and R > 1:
            # destination: another ER region drawn in proportion to its initial population (gravity)
            for s in range(R):
                m = r == s
                w = self.pop0.copy()
                w[s] = 0
                if m.any() and w.sum() > 0:
                    dest[m] = rng.choice(R, size=m.sum(), p=w / w.sum())
            dU = (ww * np.log(inc[dest] / inc[r]) + jw * (u_reg[r] - u_reg[dest])
                  + rw * (self.h_risk[ins] - reg_risk[dest]))
            probs[0] = move_rate(p.mig_base_within, p.mig_pmax, beta, dU) * att
        if p.mig_italy:
            dU = ww * np.log(self._outside_income(p.italy_income_ratio) / inc[r]) + job_out + rw * excess_risk
            probs[1] = move_rate(p.mig_base_italy, p.mig_pmax, beta, dU) * att
        if p.mig_abroad:
            dU = ww * np.log(self._outside_income(p.abroad_income_ratio) / inc[r]) + job_out + rw * excess_risk
            probs[2] = move_rate(p.mig_base_abroad, p.mig_pmax, beta, dU) * att
        cum = np.cumsum(probs, axis=0)
        u = rng.random(ins.size)
        ch = np.where(u < cum[0], 0, np.where(u < cum[1], 1, np.where(u < cum[2], 2, -1)))
        # channel 1: within ER
        mv = ch == 0
        if mv.any():
            who, d = ins[mv], dest[mv]
            np.add.at(ev["out_within"], r[mv], 1)
            np.add.at(ev["in_within"], d, 1)
            self.h_region[who] = d
            self.h_last[who] = d
            self.h_employer[who] = -1
            self.h_zone[who] = False
            self.h_risk[who] = reg_risk[d]
        # channels 2 and 3: leaving ER
        self._leave(ins[ch == 1], self.ITALY, ev, "out_italy")
        self._leave(ins[ch == 2], self.ABROAD, ev, "out_abroad")
        # natural decrease (deaths/retirement net of births): agent slots are recycled into
        # the pool of potential immigrants abroad; not counted as migration
        if p.natural_decrease > 0:
            ins = np.where(self._inside())[0]
            gone = ins[rng.random(ins.size) < p.natural_decrease]
            np.add.at(ev["natural"], self.h_region[gone], 1)
            self._leave(gone, self.ABROAD, ev, "natural_dummy")
            self.h_native[gone] = False
            ev["natural_dummy"][:] = 0
        # returns of ER emigrants living abroad, to their last ER region
        if p.return_migration:
            em = np.where((self.h_region == self.ABROAD) & self.h_native & (self.h_last >= 0))[0]
            if em.size:
                last = self.h_last[em]
                dU = (ww * np.log(inc[last] / self._outside_income(p.abroad_income_ratio))
                      + jw * (p.u_star - u_reg[last]) - rw * (reg_risk[last] - p.risk_prior))
                back = em[rng.random(em.size) < move_rate(p.return_prob, min(1.0, 3 * p.return_prob), beta, dU)]
                for s in range(R):
                    w = back[self.h_last[back] == s]
                    ev["returns"][s] += w.size
                    self._arrive(w, s, reg_risk)
        # arrivals from the rest of Italy and from abroad (catchment = initial population)
        if p.immigration:
            for src, base, ratio, key in ((self.ITALY, p.mig_base_in_italy, p.italy_income_ratio, "in_italy"),
                                          (self.ABROAD, p.mig_base_in_abroad, p.abroad_income_ratio, "in_abroad")):
                pool = np.where((self.h_region == src) & ~(self.h_native & (src == self.ABROAD)))[0]
                pool = rng.permutation(pool)
                pos = 0
                for s in range(R):
                    dU = (ww * np.log(inc[s] / self._outside_income(ratio)) + jw * (p.u_star - u_reg[s])
                          - rw * (reg_risk[s] - p.risk_prior))
                    lam = float(move_rate(base, p.mig_pmax, beta, dU)) * self.pop0[s]
                    k = min(rng.poisson(lam), pool.size - pos)
                    who = pool[pos:pos + k]
                    pos += k
                    ev[key][s] += who.size
                    self._arrive(who, s, reg_risk)

    def _firm_moves_and_entry(self, ev):
        p, R, rng = self.p, self.p.n_regions, self.rng
        alive = np.where(self.f_alive)[0]
        nf = np.bincount(self.f_region[alive], minlength=R).astype(float)
        if p.firm_relocation and R >= 2 and alive.size:
            r = self.f_region[alive]
            dest = r.copy()
            for s in range(R):
                m = r == s
                w = nf.copy()
                w[s] = 0
                if m.any() and w.sum() > 0:
                    dest[m] = rng.choice(R, size=m.sum(), p=w / w.sum())
            dV = (p.firm_demand_weight * np.log(self.tightness[dest] / self.tightness[r])
                  * (self.f_kind[alive] == CON)
                  + np.log(self.wage[r] / self.wage[dest])
                  + p.firm_risk_weight * (self.f_risk[alive] - p.risk_prior))
            prob = p.firm_move_pmax * logistic(p.firm_move_beta * (dV - p.firm_move_theta))
            sel = rng.random(alive.size) < prob
            mv = alive[sel]
            if mv.size:
                mask = np.zeros(p.max_firms, bool)
                mask[mv] = True
                self._fire_all(mask)
                np.add.at(ev["firm_out"], self.f_region[mv], 1)
                np.add.at(ev["firm_in"], dest[sel], 1)
                np.add.at(ev["zone_moves"], self.f_region[mv], self.f_zone[mv].astype(int))
                self.f_region[mv] = dest[sel]
                self.f_zone[mv] = False
                self.f_K[mv] *= 1 - p.firm_move_capital_loss
        # entry
        regional_risk = self._regional_risk()
        u, _, _ = self._unemployment()
        for r in range(R):
            n_r = int((self.f_alive & (self.f_region == r)).sum())
            lam = p.entry_replacement * self.last_exits[r] + p.entry_rate * max(n_r, 1)
            if p.entry_responds:
                # more entry where local demand is high relative to local supply and where
                # workers are available; less where perceived flood risk is high
                rel_tight = self.tightness[r] / self.tightness.mean()
                rel_lab = np.clip((u[r] + 0.01) / (u.mean() + 0.01), 0.25, 4.0)
                lam *= (rel_tight ** p.entry_demand_elasticity * rel_lab ** p.entry_labour_elasticity
                        * math.exp(-p.entry_risk_weight * (regional_risk[r] - p.risk_prior)))
            for _ in range(rng.poisson(lam)):
                free = np.where(~self.f_alive)[0]
                if free.size == 0:
                    return
                i = free[0]
                self.f_alive[i] = True
                self.f_kind[i] = CAP if rng.random() < p.capital_firm_share else CON
                self.f_region[i] = r
                self.f_gamma[i] = math.exp(rng.normal(0, p.prod_sigma))
                L0 = 2
                self.f_K[i] = (p.k if self.f_kind[i] == CON else p.k_K) * L0
                self.f_gap[i] = 0.0
                self.f_uid[i] = self.next_uid
                self.next_uid += 1
                self.f_inv[i] = 0.0
                self.f_demand[i] = L0 * self.f_gamma[i]
                self.f_dexp[i] = self.f_demand[i]
                self.f_A[i] = p.cash_buffer * self.wage[r] * L0
                self.acct["entry_capital"] += self.f_A[i]
                self.f_wb[i] = self.wage[r] * L0
                self.f_down[i] = 0
                self.f_idle[i] = 0
                self.f_risk[i] = p.risk_prior
                zs = p.per_region(p.zone_share_firms)[r]
                zone_p = zs * (1 - p.entrant_zone_avoidance * min(1.0, (regional_risk[r] - p.risk_prior) * 10))
                self.f_zone[i] = rng.random() < max(zone_p, 0.0)
                self.f_aid_rem[i] = 0.0
                self.f_born[i] = self.t
                ev["entries"][r] += 1

    def _labour_market(self, L_star, ev):
        p, rng = self.p, self.rng
        L = self._labour()
        excess = np.where(self.f_alive, np.ceil(p.fire_share * np.maximum(L - L_star, 0)), 0).astype(int)
        if excess.any():
            emp = np.where(self.h_employer >= 0)[0]
            order = emp[np.lexsort((rng.random(emp.size), self.h_employer[emp]))]
            firms_sorted = self.h_employer[order]
            starts = np.searchsorted(firms_sorted, np.arange(p.max_firms))
            fire = [order[starts[i]:starts[i] + excess[i]] for i in np.where(excess > 0)[0]]
            if fire:
                self.h_employer[np.concatenate(fire)] = -1
        L = self._labour()
        vac = np.where(self.f_alive, np.maximum(L_star - L, 0), 0).astype(int)
        R = p.n_regions
        pools = [list(rng.permutation(np.where((self.h_employer < 0) & (self.h_region == r))[0]))
                 for r in range(R)]
        imm_pool = list(rng.permutation(np.where((self.h_region == self.ABROAD) & ~self.h_native)[0]))
        reg_risk = self._regional_risk() if p.immig_hire_prob > 0 else None
        for i in rng.permutation(np.where(vac > 0)[0]):
            r = self.f_region[i]
            need = vac[i]
            take = pools[r][:need]
            del pools[r][:need]
            need -= len(take)
            if need > 0 and R > 1 and rng.random() < p.cross_region_hire_prob:
                others = [s for s in range(R) if s != r and pools[s]]
                if others:
                    s = others[rng.integers(len(others))]
                    extra = pools[s][:need]
                    del pools[s][:need]
                    if extra:
                        ex = np.asarray(extra)
                        np.add.at(ev["out_within"], self.h_region[ex], 1)
                        ev["in_within"][r] += ex.size
                        self.h_region[ex] = r
                        self.h_last[ex] = r
                        self.h_risk[ex] = self.p.risk_prior
                        self.h_zone[ex] = False
                        take = take + extra
                        need -= len(extra)
            # Julia: when no one is unemployed, firms hire migrants from abroad
            if need > 0 and imm_pool and p.immig_hire_prob > 0:
                pr = p.immig_hire_prob * (math.exp(-p.mig_risk_weight * (reg_risk[r] - p.risk_prior))
                                          if p.risk_migration else 1.0)
                if rng.random() < pr:
                    extra = imm_pool[:need]
                    del imm_pool[:need]
                    ex = np.asarray(extra)
                    self._arrive(ex, r, reg_risk)
                    ev["imm_hired"][r] += ex.size
                    take = take + extra
            if take:
                self.h_employer[np.asarray(take)] = i
        ev["vacancies_unfilled"] += np.bincount(
            self.f_region, weights=np.maximum(L_star - self._labour(), 0) * self.f_alive, minlength=R)

    # ------------------------------------------------------------------ main step
    EV_KEYS = ["out_within", "in_within", "out_italy", "in_italy", "out_abroad", "in_abroad",
               "returns", "imm_hired", "natural", "natural_dummy", "firm_out", "firm_in",
               "entries", "exits", "zone_exits", "zone_moves", "damage", "firms_hit",
               "vacancies_unfilled", "exits_credit", "exits_idle", "exits_insolvency",
               "exits_giveup", "capital_orders", "rebuild_orders", "unfinanced_orders"]

    def step(self):
        p, R = self.p, self.p.n_regions
        ev = {k: np.zeros(R) for k in self.EV_KEYS}
        self._floods(ev)
        self._decay_risk()
        self._migration(ev)
        self._firm_moves_and_entry(ev)

        alive = self.f_alive
        g_eff = self.f_gamma * np.where(self.f_down > 0, p.downtime_capacity, 1.0)
        cap = alive & (self.f_kind == CAP)
        con = alive & (self.f_kind == CON)
        kreq = self._kreq()
        depreciation = np.where(alive, self.f_K * p.delta_k * self.price_k, 0.0)
        self.f_K = np.where(alive, self.f_K * (1 - p.delta_k), 0.0)
        self.f_gap = np.where(alive, self.f_gap * (1 - p.delta_k), 0.0)
        L_now = self._labour()
        q_star = np.where(alive, np.maximum(0, (1 + p.inv_target) * self.f_dexp - self.f_inv), 0)
        L_plan = np.minimum(q_star / g_eff, L_now * (1 + p.max_growth) + 2)
        L_inv = np.minimum(L_plan, L_now * (1 + p.invest_growth) + 1)
        k_gap = np.maximum(kreq * L_inv - self.f_K, 0)
        k_norm = np.maximum(p.invest_adjust * k_gap,
                            np.minimum(k_gap, p.delta_k / (1 - p.delta_k) * self.f_K))
        # reconstruction: flood-damaged capital is rebuilt faster (rebuild_adjust per quarter)
        k_rebuild = np.minimum(p.rebuild_adjust * self.f_gap, np.maximum(kreq * L_plan - self.f_K, 0))
        k_want = np.where(alive, np.maximum(k_norm, k_rebuild), 0.0)
        if p.finance_investment:
            # orders must be financed from cash + unused credit line (aid arrives as cash),
            # keeping one quarter of wages; a firm that cannot finance stays smaller
            headroom = self.f_A + self._credit_limit(self.price_k) - self.wage[self.f_region] * L_now
            k_need = np.minimum(k_want, np.maximum(headroom, 0) / self.price_k)
        else:
            k_need = k_want
        rebuild_part = np.minimum(k_need, k_rebuild)
        ev["capital_orders"] += np.bincount(self.f_region, weights=k_need, minlength=R)
        ev["rebuild_orders"] += np.bincount(self.f_region, weights=rebuild_part, minlength=R)
        ev["unfinanced_orders"] += np.bincount(self.f_region, weights=k_want - k_need, minlength=R)
        L_star = np.where(alive, np.minimum(L_plan, (self.f_K + k_need * self.fill_k) / kreq), 0)
        L_star = np.ceil(L_star).astype(int)
        self._labour_market(L_star, ev)
        L = self._labour()
        # capital goods
        # capital firms produce with their installed capital plus this quarter's (in-house) order
        q_k = np.where(cap, np.minimum(L, (self.f_K + k_need) / p.k_K) * g_eff, 0.0)
        raw_cost = p.h * p.p_raw * q_k
        self.price_k = self._uvc_k() * (1 + p.markup_k)
        supply_k = q_k + np.where(cap, self.f_inv, 0)
        D_k, S_k = k_need.sum(), supply_k.sum()
        # capital-good firms' own orders are served first (in-house production of their
        # machinery), so a shortage cannot feed on itself; consumption firms share the rest
        D_kk = k_need[cap].sum()
        fill_kk = min(1.0, S_k / D_kk) if D_kk > 0 else 1.0
        S_rest = max(S_k - D_kk * fill_kk, 0.0)
        D_kc = D_k - D_kk
        fill_kc = min(1.0, S_rest / D_kc) if D_kc > 0 else 1.0
        fill_k = min(1.0, S_k / D_k) if D_k > 0 else 1.0
        self.fill_k = fill_kc
        sold_k = supply_k * (min(1.0, D_k / S_k) if S_k > 0 else 0.0)
        got_k = k_need * np.where(cap, fill_kk, fill_kc)
        self.f_K += got_k
        self.f_gap = np.maximum(self.f_gap - np.minimum(got_k, rebuild_part * np.where(cap, fill_kk, fill_kc)), 0)
        notional_k = supply_k * (D_k / S_k if S_k > 0 else 0.0)
        # consumption goods
        q_c = np.where(con, np.minimum(L, self.f_K / p.k) * g_eff, 0.0)
        self.price_c = self._uvc_c() * (1 + p.markup_c)
        Pc, Pk = self.price_c, self.price_k
        # incomes and consumption (residents only)
        ins = np.where(self._inside())[0]
        hr = self.h_region[ins]
        employed = self.h_employer[ins] >= 0
        w_h = self.wage[hr]
        gross_wage = np.where(employed, w_h, 0.0)
        benefit = np.where(employed, 0.0, p.benefit_ratio * w_h)
        pop = np.bincount(hr, minlength=R)
        div_h = (self.dividend_pool / np.maximum(pop, 1))[hr]
        aid_all = self._pay_aid(self.h_aid_rem, self.h_aid_start)
        aid_h = aid_all[ins]
        y = gross_wage * (1 - p.tax_wage) + benefit + div_h + aid_h
        W = self.h_wealth[ins]
        c_nom = np.minimum(Pc * p.rho1 + p.rho2 * y + p.rho3 * W, np.maximum(W + y, 0))
        local_dem = np.bincount(hr, weights=c_nom * p.local_share, minlength=R) / Pc
        self.local_demand = local_dem
        self.gov_spending, self.exports = self.g_real * Pc, self.x_real * Pc
        nat_dem = ((c_nom * (1 - p.local_share)).sum() + self.gov_spending + self.exports) / Pc
        supply_c = q_c + np.where(con, self.f_inv, 0)
        sold_c = np.zeros(p.max_firms)
        notional_c = np.zeros(p.max_firms)
        fill_local = np.zeros(R)
        for r in range(R):
            m = con & (self.f_region == r)
            S = supply_c[m].sum()
            ratio = local_dem[r] / S if S > 0 else 0.0
            sold_c[m] = supply_c[m] * min(1.0, ratio)
            notional_c[m] = supply_c[m] * ratio
            fill_local[r] = min(1.0, S / local_dem[r]) if local_dem[r] > 0 else 1.0
            self.tightness[r] = 0.8 * self.tightness[r] + 0.2 * max(min(ratio / p.local_share, 3.0), 0.05)
        sold_local = sold_c.copy()            # local-market sales (for concentration measures)
        rest = supply_c - sold_c
        S_n = rest.sum()
        ratio_n = nat_dem / S_n if S_n > 0 else 0.0
        sold_c += rest * min(1.0, ratio_n)
        notional_c += rest * ratio_n
        fill_nat = min(1.0, S_n / nat_dem) if nat_dem > 0 else 1.0
        spent = c_nom * (p.local_share * fill_local[hr] + (1 - p.local_share) * fill_nat)
        self.h_wealth[ins] += y - spent
        gov_bought = self.gov_spending * fill_nat
        exports_bought = self.exports * fill_nat
        # firm accounts
        sold = sold_k + sold_c
        price = np.where(self.f_kind == CAP, Pk, Pc)
        revenue = sold * price
        wage_bill = L * self.wage[self.f_region]
        inv_spend = got_k * Pk
        interest = p.interest * np.maximum(-self.f_A, 0)
        profit = revenue - wage_bill - raw_cost - depreciation - interest
        tax_pi = p.tax_profit * np.maximum(profit, 0)
        aid_f = self._pay_aid(self.f_aid_rem, self.f_aid_start)
        self.f_A += np.where(alive, revenue - wage_bill - raw_cost - inv_spend - interest - tax_pi + aid_f, 0)
        buffer = p.cash_buffer * np.maximum(wage_bill, self.wage[self.f_region])
        div = np.where(alive & (profit > 0), p.payout * np.maximum(self.f_A - buffer, 0), 0.0)
        self.f_A -= div
        self.dividend_pool = np.bincount(self.f_region, weights=div, minlength=R)
        q = q_k + q_c
        self.f_inv = np.where(alive, self.f_inv + q - sold, 0)
        self.f_demand = np.where(alive, notional_k + notional_c, 0)
        lam = p.demand_smoothing
        self.f_dexp = np.where(alive, lam * self.f_dexp + (1 - lam) * self.f_demand, 0)
        self.f_idle = np.where(alive & (sold <= 1e-9), self.f_idle + 1, 0)
        self.f_down = np.maximum(self.f_down - 1, 0)
        # government
        revenue_g = p.tax_wage * gross_wage.sum() + tax_pi.sum()
        outlays = benefit.sum() + aid_h.sum() + aid_f.sum() + gov_bought
        self.gov_debt += outlays - revenue_g
        self.acct["net_exports"] += exports_bought - raw_cost.sum()
        self.acct["interest_to_bank"] += interest[alive].sum()
        # wages
        u, _, _ = self._unemployment()
        self.wage *= 1 + np.clip(p.phi_w * (p.u_star - u), -p.max_wage_change, p.max_wage_change)
        # exit
        self.f_wb = np.where(alive, 0.75 * self.f_wb + 0.25 * wage_bill, 0.0)
        limit = self._credit_limit(Pk)
        self._kill(alive & (self.f_A < -limit), ev, "credit")
        self._kill(self.f_alive & (self.f_idle >= p.max_idle_quarters), ev, "idle")
        self.last_exits = ev["exits"].copy()
        self._cohort_track()
        if p.debug_balance:
            res = self.check_balance()
            if abs(res) > 1e-8 * max(abs(self.net_financial_wealth0), 1.0):
                raise AssertionError(f"stock-flow residual {res:.3e} at t={self.t}")
        self._record(ev, q_c, q_k, sold, revenue, u, sold_local, sold_c - sold_local, sold_k)
        self.t += 1

    def _kreq(self):
        return np.where(self.f_kind == CAP, self.p.k_K, self.p.k)

    def _credit_limit(self, Pk):
        """Overdraft line: credit_quarters x smoothed wage bill + collateral share of capital."""
        p = self.p
        return (p.credit_quarters * np.maximum(self.f_wb, self.wage[self.f_region])
                + p.collateral_share * self.f_K * Pk)

    def _kill(self, dead, ev, reason):
        if not dead.any():
            return
        self._fire_all(dead)
        np.add.at(ev["exits"], self.f_region[dead], 1)
        np.add.at(ev["zone_exits"], self.f_region[dead], self.f_zone[dead].astype(int))
        if f"exits_{reason}" in ev:
            np.add.at(ev[f"exits_{reason}"], self.f_region[dead], 1)
        for u in self.f_uid[dead]:
            self.exit_log[int(u)] = (self.t, reason)
        self.acct["exit_writeoff"] += self.f_A[dead].sum()
        self.f_alive[dead] = False
        self.f_K[dead] = 0
        self.f_inv[dead] = 0
        self.f_gap[dead] = 0
        self.f_aid_rem[dead] = 0

    # cohort of firms alive just before the 2023 flood, followed for 3 years (exit moments, see model/moments.py)
    COHORT_START, COHORT_END = "2023Q1", "2026Q1"

    def _cohort_track(self):
        p = self.p
        if self.t == p.quarter_index(self.COHORT_START):
            a = np.where(self.f_alive)[0]
            L = self._labour()[a]
            # size classes by rank, matching AIDA shares of micro/small/medium/large firms
            cuts = np.cumsum(p.size_class_shares)[:-1]
            rank = (np.argsort(np.argsort(L + 1e-6 * self.rng.random(a.size))) + 0.5) / a.size
            cls = np.searchsorted(cuts, rank)
            age_y = (self.t - self.f_born[a]) / 4
            self.cohort = pd.DataFrame({
                "uid": self.f_uid[a], "region": [p.regions[r] for r in self.f_region[a]],
                "hit": self.f_zone[a], "employees": L,
                "size_class": np.array(["micro", "small", "medium", "large"])[cls],
                "young": age_y < p.young_years, "age_years": age_y})
        if self.t == p.quarter_index(self.COHORT_END) and self.cohort is not None:
            out = [self.exit_log.get(int(u)) for u in self.cohort.uid]
            self.cohort["exited"] = [o is not None for o in out]
            self.cohort["exit_reason"] = [o[1] if o else "" for o in out]

    def _pay_aid(self, rem, start):
        """Pay reconstruction aid in equal parts over aid_duration quarters after the lag."""
        due = (rem > 0) & (self.t >= start)
        remaining_q = np.maximum(1, start + self.p.aid_duration - self.t)
        pay = np.where(due, rem / remaining_q, 0.0)
        rem -= pay
        return pay

    @staticmethod
    def _concentration(x):
        """HHI, top-5 share and top-10% share of a vector of firm sales (NaN if no sales)."""
        x = x[x > 0]
        tot = x.sum()
        if x.size == 0 or tot <= 0:
            return np.nan, np.nan, np.nan
        sh = np.sort(x / tot)[::-1]
        return float((sh ** 2).sum()), float(sh[:5].sum()), float(sh[:max(1, int(np.ceil(0.1 * sh.size)))].sum())

    def _record(self, ev, q_c, q_k, sold, revenue, u, sold_local, sold_nat_c, sold_k):
        p, R = self.p, self.p.n_regions
        # national markets (same value on every region row)
        alive = self.f_alive
        nat_c = self._concentration(np.where(alive & (self.f_kind == CON), sold_nat_c, 0))
        nat_k = self._concentration(np.where(alive & (self.f_kind == CAP), sold_k, 0))
        L_all = self._labour()
        size_cls = np.searchsorted(self.size_cuts, L_all, side="right")   # 0 micro, 1 small, 2 medium+
        new_firm = self.f_born >= self.new_firm_t
        L = self._labour()
        ins = self._inside()
        pop = np.bincount(self.h_region[ins], minlength=R)
        risk = self._regional_risk()
        for r, name in enumerate(p.regions):
            fr = self.f_alive & (self.f_region == r)
            zone = fr & self.f_zone
            rec = {
                "t": self.t, "quarter": p.label(self.t), "region": name,
                "area": "exposed" if r in p.exposed else "rest",
                "population": int(pop[r]),
                "employed": int(((self.h_employer >= 0) & (self.h_region == r)).sum()),
                "unemployment": float(u[r]),
                "wage": float(self.wage[r]),
                "firms": int(fr.sum()),
                "firms_capital": int((fr & (self.f_kind == CAP)).sum()),
                "firms_consumption": int((fr & (self.f_kind == CON)).sum()),
                "output_c": float(q_c[fr].sum()), "output_k": float(q_k[fr].sum()),
                "output": float(q_c[fr].sum() + q_k[fr].sum()),
                "sales_real": float(sold[fr].sum()),
                "revenue": float(revenue[fr].sum()),
                "local_demand": float(self.local_demand[r]),
                "employment_in_firms": int(L[fr].sum()),
                "zone_firms": int(zone.sum()), "zone_employment": int(L[zone].sum()),
                "capital": float(self.f_K[fr].sum()), "damage_gap": float(self.f_gap[fr].sum()),
                "firms_micro": int((fr & (size_cls == 0)).sum()),
                "firms_small": int((fr & (size_cls == 1)).sum()),
                "firms_medium_plus": int((fr & (size_cls == 2)).sum()),
                **dict(zip(("hhi_local", "top5_local", "top10pct_local"),
                           self._concentration(np.where(fr & (self.f_kind == CON), sold_local, 0)))),
                "hhi_nat_c": nat_c[0], "top5_nat_c": nat_c[1], "top10pct_nat_c": nat_c[2],
                "hhi_nat_k": nat_k[0], "top5_nat_k": nat_k[1], "top10pct_nat_k": nat_k[2],
                "sales_share_new_firms": (float(revenue[fr & new_firm].sum() / revenue[fr].sum())
                                          if revenue[fr].sum() > 0 else np.nan),
                "perceived_risk": float(risk[r]),
                "tightness": float(self.tightness[r]),
                "mean_productivity": float(self.f_gamma[fr].mean()) if fr.any() else np.nan,
                "price_c": float(self.price_c), "price_k": float(self.price_k),
                "gov_debt": float(self.gov_debt),
            }
            for k in self.EV_KEYS:
                if k != "natural_dummy":
                    rec[k] = float(ev[k][r])
            rec["hh_moves_out"] = rec["out_within"] + rec["out_italy"] + rec["out_abroad"]
            rec["hh_moves_in"] = (rec["in_within"] + rec["in_italy"] + rec["in_abroad"]
                                  + rec["returns"] + rec["imm_hired"])
            rec["firm_moves_out"], rec["firm_moves_in"] = rec.pop("firm_out"), rec.pop("firm_in")
            self.records.append(rec)

    # ------------------------------------------------------------------ run
    def run(self) -> pd.DataFrame:
        for _ in range(self.p.burn_in + self.p.horizon):
            self.step()
        df = pd.DataFrame(self.records)
        df["phase"] = np.where(df.t < self.p.burn_in, "burn_in", "calendar")
        return df


def run(p: Params) -> pd.DataFrame:
    return Model(p).run()
