# Model notes

*2026-12-18. The model runs, is stable without floods and is stock-flow consistent. It is **not calibrated**: parameters come from data where marked DATA and are set by hand otherwise. The numbers below describe how the mechanism behaves, not estimates.*

## 0. Headline mechanism: the migration ↔ firm-damage feedback loop

```
flood ─▶ capital/inventory damage, downtime ─▶ lower output, exits, relocations
   ▲                                                         │
   │                                                         ▼
fewer entrants, more exits ◀─ lower local demand ◀─ layoffs, lower local income
and labour shortages          and labour supply      and higher perceived risk
   ▲                                                         │
   └──────────────────── out-migration (3 channels) ◀────────┘
```

The model is built so that each link of the loop is explicit, can be switched off, and can be matched to data:

| Link | In the model | Switch(es) | Data that discipline it |
|---|---|---|---|
| Damage → firm output | Hit firms (consumption *and* capital-good producers) lose a firm-specific share of capital (Beta draw) and inventories and run at reduced capacity for some quarters | `capital_damage`, `damage_concentration`, `inventory_damage`, `downtime_*` | AIDA 2022–23 (existing extract): employment and revenue DiD of flooded vs other firms (−0.7 pp and −1.9 pp) |
| Damage → rebuilding | Destroyed capital is a "damage gap", rebuilt at `rebuild_adjust` per quarter, but only as far as cash + unused credit line (+ aid, paid as cash) allow; unfinanced firms stay smaller. Rebuild orders are demand for capital goods. | `rebuild_adjust`, `finance_investment`, `aid_*` | Movimprese/ASIA local units (public, see §6) |
| Damage → closure | (i) at the flood: balance-sheet insolvency, and owner give-up (probability rising with damage, higher for micro and young firms); (ii) later: credit line exhausted, or no sales | `fail_insolvency`, `fail_giveup`, `giveup_*`, `credit_quarters` | **Clò, David & Segoni (2024, JEEM): exit hazard 7.3% higher (about +0.4 pp per year on slightly below 6%) for all firms in hit municipalities, largest for micro/young firms** (target for `giveup_base`, §4) |
| Damage → relocation | Firms move on risk, wage and demand gaps | `firm_relocation` | ASIA local units by municipality (AIDA office history is no longer obtainable) |
| Layoffs/income → out-migration | Three channels, each a logistic in income, job prospects and risk | `mig_within`, `mig_italy`, `mig_abroad`, `risk_migration`, `mig_beta` | ISTAT monthly balance by municipality: internal vs foreign flows, DiD exposed vs rest |
| Out-migration → local demand | Households buy `local_share` of consumption in their own region, so emigrants take their demand with them | `local_share` | ISTAT population × AIDA local-sector sales (to build) |
| Out-migration → labour supply | Vacancies are filled from local unemployed first, then other ER regions, then immigrants | `cross_region_hire_prob`, `immig_hire_prob`, `immigration` | ISTAT foreign inflows; AIDA employment growth of surviving firms |
| Local demand/labour → entry and exit | Entrants replace exits only where local demand and labour are available and risk is low; unsold output drives exits | `entry_responds` | AIDA entry counts by region (incorporation year), pre/post |
| Repeated floods | Same flood zone hit again, with risk perception carried over | scenario `floods_2023_2024` | 2024 EMSR762 footprint; AIDA/ISTAT 2024–25 (pending) |

## 1. Structure

**Space.** There are four ER regions plus two outside locations:

| Region | Municipalities | Residents 2023Q1 |
|---|---|---|
| `exposed_rural` | 14 exposed municipalities under 50k (Lugo, Conselice, Cervia, Bagnacavallo, Budrio, …) | 207k |
| `exposed_urban` | Ravenna, Forlì, Imola, Faenza | 401k |
| `rest_rural` | 303 others under 50k | 2.34M |
| `rest_urban` | Bologna, Modena, Parma, Reggio Emilia, Rimini, Ferrara, Piacenza, Cesena, Carpi | 1.49M |
| rest of Italy, abroad | pools of non-resident agents | — |

- "Exposed" means at least 1% of the municipality's area lay in the May 2023 flood extent.
- "Urban" means at least 50,000 residents (ISTAT P2). This is a population threshold, not Eurostat DEGURBA, which is not shipped with the boundaries.
- Any other region set works too (`Params.regions`). Names starting with `exposed` form the flooded area.

**Time.** One step is one quarter: 120 burn-in quarters, then 2019Q1–2034Q4.

**Agents.**
- 6,000 resident households/workers (one agent ≈ 740 residents) and 3,000 + 3,000 agents in the outside pools.
- About 500 firms: capital-good and consumption-good firms.
- A government, and overdraft credit in place of a bank.

**Migration.** Each resident draws at most one move per quarter. The probability of each channel is

`rate = base × g(dU)`, where `g(0) = 1`, `g` rises logistically to `mig_pmax/base`, and the sensitivity is `mig_beta`.

The utility gain is

`dU = w_inc·log(income_dest / income_origin) + w_job·(u_origin − u_dest) + w_risk·(own risk − destination risk)`.

- Base rates are population averages; employed households are less likely to move (`employed_attachment`). The outside options (rest of Italy, abroad) are fixed in real terms at the t=0 ER level, with unemployment at `u_star` and risk at the prior.
- Inflows are of three kinds:
  - arrivals from Italy and from abroad, at base rate × the region's initial population × `g(attractiveness)`;
  - returns of ER emigrants living abroad (`return_prob`);
  - immigrants hired directly into vacancies when no local unemployed are left (as in the Julia model).
- `natural_decrease` removes agents at the ISTAT deaths-minus-births rate, so base inflows and outflows balance as in the data.

## 2. Design choices (and departures from the draft)

| Element | Choice | Why |
|---|---|---|
| Migration (draft Eq. 1) | Logistic around a data base rate (§1), three channels plus returns and arrivals | The draft's `1/exp(...)` was a typo (the Julia code had the logistic). Anchoring at base rates keeps baseline flows at ISTAT levels whatever `mig_beta` is, so `mig_beta` measures only the *response*. Without the job-prospects term, rising unemployment barely moved anyone and the baseline drifted. |
| Unit variable cost (draft Eqs. 5, 7) | `UVC_k = (w + h p_raw)/γ`, `UVC_c = (w + k P_k uc)/γ` with `uc = delta_k` | The draft multiplied total inputs, not unit inputs. `user_cost=1.0` reproduces the literal draft. |
| Price leader | Firm at the 0.9 productivity quantile | With a few hundred firms the single best firm is an outlier. |
| Productivity–size | `γ ∝ size^0.026 × lognormal(0.12)` | AIDA within-NACE-2 elasticity of revenue per worker to size. With a common leader price, bigger firms earn higher margins: the size–markup gradient of the Julia sheets, now from data. The sheets implied an elasticity of about 0.06, so the data say the gradient is weak. |
| Capital | Stock with depreciation; partial adjustment of the gap; replacement always ordered | A flow (as in Julia) or full-gap orders gave accelerator collapses. |
| Labour demand | Consumption firms hire only workers they can equip | Prevents labour hoarding without capital. |
| Autonomous demand | Fixed real government spending and real exports | Exports are the Julia model's exogenous foreign demand. Fixing them anchors the economy; taxes and benefits act as automatic stabilisers. |
| Finance | Cash buffer; dividends paid out of the excess; overdraft up to 4 quarters of wages + 50% of capital | Simple stand-in for a bank. |
| Entry | Replaces last quarter's exits, × (relative local demand)^2 × (relative labour availability)^1 × exp(−5·risk) | Closes the loop: depopulation lowers local demand, and labour shortage and risk deter entrants. With `entry_responds=False`, exits are replaced one for one. |
| Flood | Damage, downtime, aid and risk perception as separate levers; fixed flood zone, so repeat floods hit the same agents | Matches repeated flooding of the same plots in 2023 and 2024. |
| Capital in capital-good firms | `q_k = min(L, (K + own order)/k_K)·γ`, `k_K = 4`; their unit cost includes `k_K·P_k·uc` (solved in closed form); their own orders are served first and usable in the same quarter (in-house machinery) | Floods now destroy capacity in both sectors. Without priority, rationing capital firms in the capital they need to produce capital made shortages self-reinforcing and the baseline shrank by 20%. Raw materials are imported and never bind. |
| Rebuild finance | Orders (normal + reconstruction) ≤ (cash + unused credit line − one quarter of wages)/P_k | Damaged firms with weak balance sheets rebuild slowly and keep lower capacity and fewer workers; aid relaxes the constraint when paid. Rarely binds without floods. |
| Heterogeneous damage | Damage share ~ Beta(mean = `capital_damage`×intensity, a+b = `damage_concentration` = 4); inventory loss proportional | Water depth per firm is not available from the EMS delineation products; dispersion is a parameter until a depth layer is used. |
| Immediate failures | Insolvency: net worth (cash + K·P_k + inventories) after losses + aid due + 25% of unused credit < 0. Give-up: P = `giveup_base` × damage share × (L/median L)^−0.5 × (2 if younger than 5 years). | Two separately switchable channels. Insolvency is rare: firms hold most of their net worth in capital, so only already-indebted, heavily hit firms fail at once. Give-up is the main immediate channel. |
| Firm size and age | Initial ages ~ exponential with the AIDA mean (17.8 years); size classes assigned by rank to match AIDA shares (70% micro, 25% small, 5% medium, 1% large) | Needed for the Clò et al. gradient. |
| Stock-flow consistency | `check_balance()` computes the residual of the identity (it includes wealth carried across the ER border by migrants). The tests call it after every quarter of full runs; in normal runs it is off, and `debug_balance=True` makes `step()` check it every quarter and stop on a residual above 1e-8 of initial net wealth | Ported from the Julia balance test. Residuals are ~1e-9 in the tests. |
| Market power | **Not modelled.** Prices follow the leader with a fixed markup, so concentration changes the structure of markets, not prices or margins | The concentration outputs (§3a) are measurement only. A markup that rises with local HHI would be the natural extension. |

## 3. Decomposition and tipping map (uncalibrated)

Commands:

```powershell
python -m model.experiments decompose --seeds 16 --workers 6
```

```powershell
python -m model.experiments tipping --seeds 8 --workers 6
```

Outputs: `outputs/decompose/` (with `exits_by_size.csv`) and `outputs/tipping/`.

**Decomposition.** Each case is compared with a no-flood baseline that has the same switches and seeds. The table gives exposed-area losses in % of that baseline, for repeated floods (2023 + 2024), with 16 seeds:

| Case | Output 23Q2–24Q1 | Output 2024–26 | Output 2030–34 | Population 2024–26 | Population 2030–34 | Firms 2030–34 |
|---|---|---|---|---|---|---|
| (a0) direct damage, no immediate failures | 3.3 | 1.5 | 0.5 | −0.1 | 0.3 | −3.8 |
| (a) + immediate failures (insolvency, give-up) | 3.3 | 1.5 | 0.5 | −0.1 | 0.5 | −0.8 |
| (b) + migration | 4.7 | 3.8 | 2.8 | 6.3 | 3.2 | −1.5 |
| (c) + firm exit/entry/relocation responses | 4.5 | 4.0 | 4.2 | 6.5 | 4.8 | 5.1 |
| immediate failures (a − a0) | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 3.0 |
| indirect via migration (b − a) | 1.4 | 2.3 | 2.3 | 6.4 | 2.7 | −0.7 |
| indirect via firm location (c − b) | −0.2 | 0.3 | 1.4 | 0.2 | 1.6 | 6.7 |

For the single 2023 flood, the full-model output loss is 4.5% → 2.3% → 2.7% over the same windows; direct damage alone gives 3.3% → 0.3% → 0.4%.

What changed with this round (capital in capital-good firms, financed rebuilding, immediate failures):
1. The first-year direct loss is a little larger: 3.3% (was 3.1%).
2. Immediate failures matter for the **number of firms, not for output**. Failing firms are mostly micro firms, and in (a0)/(a) the survivors and one-for-one entrants take over their demand. Failures only cost output once entry stops replacing them, in (c).
3. The loop is unchanged in shape:
   - direct damage fades within two years;
   - migration turns it into a lasting population and output loss;
   - the firm-side response makes the late loss larger than the 2024–26 loss: 4.2% vs 4.0% for two floods (2.7% vs 2.3% for one).
4. Indirect losses are about 8 times the remaining direct loss in 2030–34.

**Firm exits, cohort alive in 2023Q1 and followed to 2026Q1** (`exits_by_size.csv`, single flood, full model). Exit rate of hit firms minus non-hit firms:

| Group | Model, 16 seeds | Model, 8-seed run (`outputs/default`) | Target |
|---|---|---|---|
| All firms | +4.4 pp | +6.6 pp | none (see correction below) |
| Micro | +5.1 pp | | largest effect |
| Small | +5.6 pp | | |
| Young (< 5 years) | +6.6 pp | | larger |
| Older | +4.1 pp | | |

- **Correction (2026-12-22).** This table was first compared with "+7.3 pp" from Clò et al. That was a misreading: their 7.3% is a relative increase in the hazard, averaged over all firms in hit municipalities. The hit minus non-hit gap has no published counterpart. The like-for-like comparison is in §4.
- With only about 7 hit firms per run, the gap is very noisy. With 270 seeds it is +10.8 pp (s.e. 0.9), not the +7.2 pp of the original 30-seed calibration.
- In the cases with no migration, (a0)/(a), the gaps are larger: +6.8 pp (a0) and +11.7 pp (a). The gradient is clear there: micro +15.9 pp, small +5.7 pp, medium and large 0. In the full model, migration and entry responses also raise exits among non-hit firms of the exposed area, which narrows the hit vs non-hit gap.
- Balance-sheet insolvency at the moment of the flood is rare: about 1 firm in 30 runs. Firms hold most of their net worth in capital, so damage cuts equity without making it negative. Give-up and later credit exhaustion do the work.

**Tipping map** (`fig_tipping_floods_2023_2024.png`; footprint 0.5–6 × the 2023 flooded share × `mig_beta` 0–19.2; 8 seeds per cell). The picture is unchanged:
- `mig_beta = 0`: output losses partly fade (end/early 0.5–0.8), and the population barely moves (≤ 2.5%).
- Any positive sensitivity: population and output losses lock in at similar sizes (e.g. 2× footprint: about 7–9% at the end), and they scale roughly linearly with the footprint.
- Deepening (end/early above 1.2) appears only at small footprints and is noisy.
- There is still **no sharp threshold**, because the model has no restoring force after people leave (see §6).

**Against data.** Default run, single flood, 8 seeds (`outputs/default/moments.csv`):

| Moment | Model | Data |
|---|---|---|
| DiD employment, exposed vs rest area | −1.2% | **−1.1%** (close) |
| 3-year exits, exposed vs rest area, all firms (270 seeds, §4) | +1.2 pp | **+1.1 pp** (close) |
| DiD employment, flooded vs other firms | −18.8% | −0.7% (AIDA survivors only, a lower bound on harm, but still far apart) |
| DiD net internal migration, per 1000 per quarter | −11.2 | +0.2 |
| DiD net foreign migration, per 1000 per quarter | −4.2 | −0.4 |

Damage per hit firm and the migration response are both too strong at the defaults. These are the first targets for calibration.

## 3a. Market structure (secondary result; measurement only)

The model records, per region and quarter (`model/concentration.py` describes each column):
- firm counts by size class (micro / small / medium+) and by kind;
- HHI, top-5 and top-10% sales shares in each region's local consumption market and in the national consumption and capital markets;
- the sales share of firms born since 2023Q2.

`decompose` and `run` write `concentration.csv` (changes vs the no-flood baseline, by window) and `fig_concentration.png`. Market power is not modelled (§2), so none of this feeds back into prices.

**Scale.** At the default size the exposed area has about 50 consumption firms; the exposed rural region has about 11. Its local HHI is too jumpy to read. `--scale 4` multiplies firms and households by 4, about 200 firms in the exposed area. Cost: about 5 s per run instead of about 1 s (about 5×). The decomposition with 16 seeds took 5.5 min on 6 workers, and the default run with 16 seeds about 2 min.

**Results** (`outputs/decompose`, scale 4, 16 seeds). Changes vs the no-flood baseline in the exposed area. Baseline levels: local HHI 0.023, top-10% share 0.32, about 214 micro, 64 small and 10 medium+ firms.

| Measure, 2030–34 | (a0) direct | (a) + failures | (b) + migration | (c) full |
|---|---|---|---|---|
| Local HHI, single flood | −0.0003 | −0.0004 | +0.0002 | **+0.0008** (+3.5%) |
| Local HHI, repeated floods | −0.0004 | −0.0003 | +0.0004 | **+0.0011** (+5%) |
| Micro firms, repeated | +2.8% | +0.5% | +0.3% | **−8.1%** |
| Small firms, repeated | −2.0% | 0.0% | −2.5% | −3.9% |
| Medium+ firms, repeated | +1.9% | −2.0% | −9.0% | −5.7% |
| Top-10% local share, repeated | +0.003 | +0.002 | +0.003 | −0.001 |
| Sales share of firms born since 2023Q2, repeated | +0.003 | +0.003 | +0.005 | −0.005 |

What it shows:
1. In the first year all cases show the same small rise in local HHI (+0.0006). That is damage and downtime shifting sales to unhit competitors.
2. With **direct damage only**, with or without immediate failures, concentration returns to or below baseline within 2 years. Failing micro firms are replaced one for one by entrants, and the new-firm sales share rises.
3. Concentration **persists and grows only when entry responds** to local demand, labour and risk (c). Then:
   - the number of micro firms falls by 6% (single) to 8% (repeated);
   - fewer firms are born, so the new-firm share is below baseline;
   - local HHI ends 3.5–5% above baseline.
4. "Floods select out small firms and concentrate local markets" holds in this weak sense: **through missing entry, not through immediate failures**. And it is a matter of **fewer firms**, not of the leaders growing: the top-10% share does not rise, and medium+ firms also fall (−5 to −9%, noisy with about 10 firms). The size of the effect is small.
5. The national consumption and capital markets do not move (HHI changes of order 1e-6).

**Scale and exits (corrected 2026-12-22).** The hit-minus-non-hit exit gap is about the same at scale 1 (+10.8 pp, s.e. 0.9) and scale 4 (+12.1 pp, s.e. 0.9). The +7.2 pp reported earlier for scale 1 was small-sample noise. `giveup_base` does not need a different value at scale 4 (§4).

## 4. Calibration map

**Set from data** (`Params.from_data()` reads `DATA_DIR/derived/*.json`):

| Parameter | Value | Source |
|---|---|---|
| `region_pop_share` | .047/.090/.527/.336 | ISTAT residents 2023Q1 |
| `region_firm_share` | .037/.094/.484/.394 | AIDA firms with staff and revenue, 2022 |
| `capital_firm_share` | 0.274 | AIDA share in NACE 25–30, 33, 41–43 |
| `firm_size_sigma` | 1.26 (capped at 0.8) | sd log employees, AIDA 2022 |
| `prod_size_elasticity` | 0.026 | within-NACE-2 elasticity, AIDA 2022 |
| `zone_share_firms` | 0.105 / 0.095 | share of employees in flooded firms, exposed rural / urban |
| `size_class_shares`, `firm_age_mean_years` | .696/.249/.047/.008; 17.8 | AIDA 2022 size classes; mean firm age |
| `giveup_base` | 0.18 | 3-year exits of all firms, exposed vs rest area, relative to the no-flood run: +1.16 pp (s.e. 0.08), target +1.06 pp (Clò, David & Segoni 2024). See below |
| `mig_base_abroad`, `mig_base_in_abroad` | 0.0015, 0.0018 | ISTAT out_foreign 1.48 and in_foreign 3.29 per 1000 per quarter, minus returns |
| `natural_decrease` | 0.0028 | ISTAT deaths − births, 2.80 per 1000 per quarter |

**Exit target (corrected 2026-12-22).** Clò et al. find that firms in hit municipalities face a 7.3% higher hazard of exit: slightly below 6% per year for the controls and about 40 basis points more for the treated. Over three years this is about +1.06 pp, averaged over flooded and non-flooded firms. Our earlier target (+7.3 pp for flooded firms) was wrong. The model analogue (`did_exit_3y_exposed`) is the exit rate of all exposed-area firms minus the rest, minus the same gap in the no-flood run with the same seed. Single 2023 flood, standard errors in brackets:

| `giveup_base` | Exposed vs rest, 270 seeds, scale 1 | Same, 60 seeds, scale 4 | Flooded firms vs own no-flood run, scale 1 |
|---|---|---|---|
| 0 | +0.63 pp (0.06) | +0.63 pp (0.07) | +5.9 pp (0.7) |
| 0.09 | +0.93 pp (0.08) | | +9.2 pp (0.8) |
| **0.18** | **+1.16 pp (0.08)** | **+1.20 pp (0.09)** | **+11.6 pp (0.8)** |
| 0.27 | +1.46 pp (0.09) | +1.48 pp (0.09) | +14.4 pp (0.9) |
| 0.36 | +1.73 pp (0.10) | | +17.4 pp (1.0) |

- The best fit is about 0.14, and 0.18 is within about 1.5 standard errors, so the value stays and earlier runs remain valid.
- The effect comes almost entirely from flooded firms. Their neighbours exit no more than without the flood (+0.07 pp, s.e. 0.04), so the model has almost no short-run spillover to non-flooded firms.
- **Open problem: turnover is too low.** Without a flood, 3 to 4% of model firms exit in three years, against about 17% implied by Clò's hazard. We match the effect in percentage points, which is what determines the firms lost. In relative terms the model's effect is about +35%, not +7.3%. Both can only be matched once baseline turnover is calibrated.

**Priors from the Julia model:**
- `mig_beta` 4.8
- `return_prob` 0.3 per period, read as 0.05 per quarter
- `inv_target` 0.1, `rho2` 0.8, `phi_w` 0.05
- vacancy-filling immigrants
- tax and benefit rates kept close to Julia's (0.2/0.25/0.5 vs 0.1/0.3/0.4)

**Assumptions to replace:**
- `mig_base_within`, `mig_base_italy`, `mig_base_in_italy`: these need the ISTAT origin–destination table of residence transfers.
- `zone_share_households`: needs a census-section overlay.
- All damage, risk, aid and entry elasticities.

**Moments for the method of simulated moments.** `model/moments.py` computes the model side; `outputs/default/moments.csv` puts model and data side by side.
- `did_employment_zone`, `did_employment_region`: AIDA
- `did_exit_3y_exposed`: Clò et al., about +1.06 pp for all firms of the exposed area (cohort alive in 2023Q1, followed to 2026Q1; needs the no-flood runs). `exit_3y_hit_minus_not_hit` is only a diagnostic
- `did_net_internal_per1000`, `did_net_foreign_per1000`: ISTAT, by area
- To add: baseline channel rates by region (the ISTAT pre-period means are already in `population_moments.json` → `by_region`), and revenue DiD.

## 5. Old (Julia) → new (Python): kept, changed, dropped

Source: `AndreaVisma/Natural-disasters-migration` (Julia/Agents.jl, Dec 2024–Jan 2025), mainly `model_with_growth.jl`, plus `sample_ER_calibration_model.jl`.

| Julia | Status | Python |
|---|---|---|
| Logistic migration to GlobalNorth (β 4.8, θ 1.5) on the wage gap | **Changed** | Three channels (within ER, rest of Italy, abroad), each logistic around an ISTAT base rate, on income, job prospects and flood risk; β = 4.8 kept as the prior |
| `return_probability` 0.3 | **Kept** | `return_prob` 0.05/quarter, scaled by attractiveness of the origin region |
| Firms hire migrants from GlobalSouth when no one is unemployed; 5 new migrants per period | **Kept / changed** | Vacancy-filling immigrants (`immig_hire_prob`), plus arrivals from Italy and abroad that respond to income, jobs and risk |
| Foreign wage growing at a fixed rate | **Changed** | Outside incomes fixed in real terms at the t=0 ER level; relative growth can be added |
| Exogenous foreign demand (2000) | **Kept** | Fixed real exports = initial raw-material imports |
| Government workers 5% of population | **Dropped** | Fixed real government purchases of consumption goods instead |
| Wages indexed to inflation, dampened by unemployment | **Changed** | Regional Phillips curve on the unemployment gap (φ = 0.05 kept), ±2% per quarter cap |
| Leader pricing on `w/γ` (best firm) | **Changed** | Leader at the 0.9 quantile; unit costs include raw materials and the capital user cost |
| Capital as a flow; depreciation unused | **Changed** | Capital stock, depreciation, partial-adjustment investment |
| Capital firms without raw materials | **Changed** | Raw materials `h·p_raw`, imported |
| No wealth consumption (ρ3) | **Changed** | `rho3·W` |
| Consumption market only clears when demand < supply; rationing without min(·,1) | **Fixed** | Both cases clear with proportional rationing |
| Demand split by fixed market shares | **Changed** | Supply-proportional allocation; local + national markets |
| Size classes from `firm_sizes.xlsx` with productivity and markup rising in size | **Changed** | Lognormal sizes (AIDA σ) with productivity ∝ size^0.026 (AIDA); margins rise with size through the common price |
| Bank agent (unused) | **Changed** | Overdraft credit line with interest paid out of the system |
| Owners vs workers | **Dropped** | Dividends are paid to the residents of the firm's region |
| `sample_ER_calibration_model.jl`: flood on a grid square, `closure_prob_flood` 0.5, `migration_prob_flood` 0.5, reopening rising with home population | **Kept in spirit** | Flood zone with damage-driven closure, risk-driven migration, and entry rising with local demand and labour: the same loop, now with prices, wages and accounts |
| `testing_initialisation_func.jl` balance check | **Kept, extended** | `check_balance()` after every quarter in the tests; optional in runs (`debug_balance`) |
| Plots (regional movement, origin shares, employment, Lorenz) | **Partly** | `model/plots.py` (by-region panels, flows) and the decomposition and tipping figures; origin-share and Lorenz plots not yet ported |
| Agents.jl `random_agent` loops | **Changed** | Vectorised NumPy: about 2 s per 184-quarter run with 4 regions |

## 6. Data situation and next steps

**AIDA can probably not be re-downloaded.** Andrea lost access through the licence holder. Do not plan on new AIDA data: no inactive firms, no 2024–25 accounts, no registered-office history. The existing extract (2014–2023, survivors only) stays usable for initial conditions and the 2023 survivor DiD. Exit, entry and relocation targets have to come from public sources:

| Source | What | Use as target for |
|---|---|---|
| ISTAT **ASIA – Unità locali** (local units and their employees by municipality and ATECO, annual) | local units and employment per municipality, 2019–2023 and later releases | change in local units and employees, exposed vs rest area: firm-count and employment DiD by region, sector and size class |
| Unioncamere–InfoCamere **Movimprese** (quarterly registrations, cessations and stock of firms by province and sector) | Ravenna, Forlì-Cesena and Bologna vs the other ER provinces, quarterly from 2019 | exit and entry rates around 2023Q2 and 2024Q3: the entry/exit link of the loop at quarterly frequency |
| **Published estimates** | Clò, David & Segoni (2024): exit hazard 7.3% higher for all firms in hit municipalities (about +1.1 pp over 3 years), largest in micro/young firms; Gentili (2026): small municipal population effects; Bank of Italy regional economy reports and Emilia-Romagna damage and reconstruction (aid) reports | exit gradient (done), migration response, aid amounts and timing (`aid_share`, `aid_lag`) |
| ISTAT demographic balances (already downloaded) and **residence transfers by origin–destination** | internal vs foreign flows by municipality | migration channel base rates and post-flood responses |

**Next steps**
1. Build ASIA-UL and Movimprese moments, as `data/build_public_firm_moments.py`.
2. ISTAT origin–destination residence transfers, to replace the three assumed base rates.
3. **Restoring forces**: housing costs falling after depopulation, agglomeration, local reconstruction spending. Without them, persistence is built in and a tipping point cannot be claimed.
4. Calibration by method of simulated moments on the targets above. The first targets are damage per hit firm and the migration response, both too strong now.
5. Larger model firm counts or many seeds for the exit moments: there are only about 7 hit firms per run.
6. Water depth per firm (a depth layer, if one becomes available) to drive heterogeneous damage.
7. EMSR664 footprint (manual download; Cesena is missing); ISTAT 2014–18.
8. Supply-chain channel (Leo); agriculture.
9. Baseline drift: the population falls by about 8% over the 184-quarter run without floods. Losses are measured against a baseline with the same seeds, so they are not biased, but the base rates should be rebalanced once the ISTAT origin–destination data are in.
10. Environment: shapely 2.0.4 with numpy 2.x breaks `union_all` (worked around); upgrade shapely to ≥ 2.0.6.
