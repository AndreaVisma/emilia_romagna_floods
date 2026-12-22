# Handoff: Emilia-Romagna floods, migration and economic reorganisation

*Review written 2026-12-18. Authors on the draft: Andrea Vismara, Leonardo Ialongo.*

- **GitHub repo:** https://github.com/AndreaVisma/emilia_romagna_floods (remote is set as `origin`; the remote is empty. Locally there is one commit `9615088 Initial commit` with only `README.md`. The three scripts are staged but not committed.)
- **Draft text:** `disasters__migrations__economic_reallocation-1.pdf` (7 pages, in Downloads; not in the repo yet; the LaTeX source was not found)
- **Original ABM repo (the real project repo):** https://github.com/AndreaVisma/Natural-disasters-migration (Julia / Agents.jl, Dec 2024 – Jan 2025; see §2.4)
- **Local data:** `C:\Data\economic\emilia_romagna\` (about 270 MB, outside the repo, must **not** be committed: AIDA data is licensed)

---

## 1. Verdict in short

**Worth reopening, with a different scope.** The **data** you have is the strongest part: a georeferenced firm census of Emilia-Romagna linked to the May 2023 flood extent. The **model** is only a sketch. There is no code, and the draft model has no disaster in it. The draft also has a few equation errors and a spatial setup that doesn't fit the case.

Suggested path: reopen it as **"empirics first, ABM second"**:

1. A firm-level event study of the 2023 floods (employment, revenue, exit, relocation), once the data is updated to 2024–2025. This is feasible as a side project and publishable on its own.
2. A small spatial ABM (flooded area vs rest of the region/Italy) with an explicit flood shock and the firm–worker relocation feedback loop. Calibrate it on the estimates from step 1 and use it for counterfactual policy runs (reconstruction aid, insurance, relocation subsidies).

**Literature check done (§7.1).** The 2023 floods have been studied, but only for short-run municipal activity and housing, input–output losses, and multi-site exposure. Nobody tracks firm exit and relocation together with population movement. Clò et al. (2024) is a close precedent for step 1 (Italian firms, many hydrogeological events, staggered DiD). Taberna et al. (2022) is a close precedent for step 2 (an evolutionary ABM in which firms and households move between a coastal and an inland region). The defensible novelty is the **link** between observed firm and population adjustment and a calibrated model of their feedback, plus the 2023 → 2024 repeat-flood comparison. A firm-only event study of 2023 on its own would be incremental.

Rough effort: about 2–3 months part-time to get an empirical result, and about 4–6 more for the ABM, calibration and writing. This assumes the AIDA update and the dead-firm download can be done quickly.

---

## 2. What exists

### 2.1 Draft paper (PDF, 7 pp.)
| Section | State |
|---|---|
| Abstract, Motivation | Written. Clear feedback-loop story: firm flight ↔ depopulation after repeated disasters |
| 2.1 Disasters & consequences | 2 papers (Coronese et al. 2019; Di Pietro 2018) |
| 2.2 Migration decisions | **Empty** |
| 2.3 Case studies | Kauai/Iniki (Coffman & Noy 2012), Alento (Salvia et al. 2019) |
| 3 Model | Agents, eqs (1)–(8): migration probability, production planning, Leontief production, Sylos-Labini leader pricing, capital and consumption goods markets, consumption function. Step (vi) taxes/wages/benefits is only a heading |
| 4 Conclusion | Placeholder; mentions "nominal growth", which seems left over from another model |
| 5 Data & calibration | "To be filled" |
| Open TODOs in red | "a historical case to choose"; "How long is a period in the model?" |

### 2.2 Code (`data/`, staged, not committed)
| File | What it does |
|---|---|
| `reformat_data.py` | Splits AIDA export `df_matching.csv` (wide, 76 cols) into `firm_characteristics.pkl` (24 static cols) and a long panel `firms_panel.pkl` (firm × year, 2014–2023: assets, employees, intangible, revenue, tangible). Year = 2023 − column suffix. |
| `calculate_new_exposures.py` | Spatial join of firm points to flood polygons (`unione.gpkg`) using 3 definitions: HQ, operational unit (OU), and the best available location. Writes `flooding_measures.pkl` (`is_hq_flooded`, `is_ou_flooded`, `is_ou_available`). |
| `plot_trends.py` | Plotly trends of mean, median and IQR by year, split by `check_within_ispra` (flooded vs not). Descriptive only. |

There is no ABM code in this repo. The original model is in a separate repo (§2.4).

All paths are hard-coded to `C:\Data\...`. There is no `requirements.txt` and no config.

### 2.3 Data (profiled for this review)
| File | Content |
|---|---|
| `df_matching.csv` / `firm_characteristics.pkl` | **166,093 firms** (AIDA / Bureau van Dijk), Emilia-Romagna. HQ lat/lng, geocoded trading address (Nominatim/Google, 81.5k firms), commune, NACE Rev. 2, ISPRA flood-zone flag, distance to the ISPRA zone. Top sectors: real estate (68), wholesale (46), construction (41), retail (47), food services (56). |
| `firms_panel.pkl` | 1.66M rows = 166k firms × 10 years (2014–2023). Non-missing revenue grows from 67k (2014) to 162k (2023). |
| `unione.gpkg` | 1,838 flood polygons, EPSG:4326. Fields look like Copernicus EMS rapid mapping ("5-Flood", "Riverine flood", photo-interpretation). Bbox covers Romagna (Forlì–Faenza–Ravenna–Lugo). |
| `flooding_measures.pkl` | HQ flooded: **1,370** firms (0.8%). OU flooded: 635 of 81.5k with an OU. ISPRA flag: 1,333. |

Sum of employees among flooded-HQ firms: about 13.8k (2021), 14.6k (2022), 13.9k (2023).

### 2.4 Original ABM (Natural-disasters-migration, Julia)
About 30 commits, 4 Dec 2024 – 13 Jan 2025, all by Andrea. The model evolved in three stages:
| File | Stage | What it has |
|---|---|---|
| `model_0.jl`, `sample_ER_calibration_model.jl` | Dec 4–10 | Toy model. People and firms on a 200×200 grid, with a **flood on a grid square** (t=100, 15 periods). Firm closure prob 0.5 in the flood vs 0.06 outside; migration prob 0.5 in the flood. **Firm reopening probability rises with home population.** This is the firm–people feedback loop in its first form. Last commit: "now it works, but collapses". |
| `steady_state_model.jl` (was `model_1_econ_dynamics.jl`) | Dec 10–19 | Adds the economy: wages, prices, government, hiring of migrants from GlobalSouth, plus a stock-flow **balance test at initialisation**. Reaches a steady state. **The flood was dropped here.** |
| `model_with_growth.jl` | Dec 19 – Jan 13 | The model described in the draft: Leontief, Sylos-Labini leader pricing, capital and consumption markets with rationing, inflation-indexed wages dampened by unemployment, foreign wage growth, logistic migration (**the code has the correct logistic; Eq. 1 in the draft is a typo**), return migration 0.3, exogenous foreign demand, 5% government workers. |

Firm size classes in `data/*.xlsx` are hand-set ("kinda custom values"), with productivity and markup rising with size. They are not taken from AIDA.

Known problems in `model_with_growth.jl`:
- Consumption goods only clear when demand < supply (otherwise firms' demand and household spending are not updated).
- Capital-market rationing is recomputed without the min(·,1) cap.
- Capital is bought fresh each period, so it is a flow rather than a stock, and depreciation is unused.
- Capital firms use no raw materials, although the draft's Eq. 3 has them.
- Consumption out of wealth (ρ3) is missing.
- Demand is split among firms by fixed market shares.
- The model is slow: hiring uses `random_agent` with a filter inside a loop.
- No flood, no firm relocation.

**Compared with the Python rebuild (`model/`, in progress in the floods-abm session):**
| | Julia original | Python rebuild |
|---|---|---|
| Space | Home + GlobalNorth + GlobalSouth | 2 regions (exposed / rest of ER), extensible to N |
| Flood | Only in the toy model | Damages capital, inventories and household wealth; downtime; risk perception; repeated floods |
| Firm dynamics | Toy: close/reopen; econ model: none | Exit, entry (demand- and risk-dependent), relocation choice |
| Migration | Logistic on wage gap to North + return | Logistic on expected-income and risk gap between regions; no abroad flows yet |
| Finance | Gov taxes and benefits; bank unused | Credit line, cash buffer, dividends, reconstruction aid |
| Data | Hand-set size classes | AIDA moments, ISTAT population, EMS footprint |
| Strong points to carry over | Balance test, abroad migration and return, foreign demand, size–markup gradient, plotting | — |

The ABM session has been told to port those strong points and to document old → new in `model/NOTES.md`.

**Decisions (2026-12-18, Andrea):**
- **Python** going forward. The Julia repo stays as reference.
- **Core of the paper: the feedback loop between migration and firms' flood damages.** Floods can set off indirect spirals: damage → firm losses, exits and moves → fewer jobs → out-migration → lower local demand and labour → more exits. Migration covers three channels: **rural ↔ urban** within the region, out of the region to the rest of Italy, and **abroad** (emigration with return, immigration filling vacancies). The model must separate direct damage from the indirect losses due to the loop (channel switches: direct only / + migration / + firm relocation), compare single and repeated floods, and map when the region recovers vs tips into a persistent spiral.

---

## 3. Main problems found

### 3.1 Data / identification
1. **Survivorship bias (critical).** Every firm is present in the 2023 export, and coverage falls the further back you go. This looks like a download of firms *active in 2023*. Firms that closed or moved out of the region after the flood are therefore **not in the data**. Exit and relocation are the main outcomes of the paper, so the AIDA query has to be redone to include inactive, liquidated and ceased firms (status + status date), and ideally to track changes of registered address over time.
2. **Only one post-flood year.** The flood was in May 2023 and the panel ends in 2023. AIDA should now have 2024 accounts fully and 2025 partially. Re-download.
3. **Small treated group if exposure is only point-in-polygon.** About 1.4k firms out of 166k is enough for an event study, but thin by sector. Consider continuous or ring exposure (distance to flood extent, share of the municipality flooded) and a municipality-level design for population.
4. **Exposure layer.** Check which EMS activations make up `unione.gpkg` (May 2023 had several events: EMSR659 early May, EMSR664 mid-May). Record that in the repo. Also consider the regional flood maps, which are more complete than rapid mapping.
5. **Many micro firms.** Median employees is 0–1, so results will be driven by the size distribution. Use weights or size bins.
6. `incorporation_year` is stored as an Excel date serial (e.g. 36821), and the panel's `year` column is a float. Minor, but fix them in the pipeline.
7. **No migration data yet.** The people side needs ISTAT municipal demographic balances (registrations and cancellations by municipality, internal vs foreign, annual), and possibly OMI housing prices. These are free and easy to get.

### 3.2 Model (draft §3)
1. **There is no disaster in the model.** No shock destroys capital or inventories, lowers productivity, raises operating costs or changes perceived risk. The mechanism in the title is not modelled.
2. **Firms never relocate.** Only workers migrate. Firm flight, which is half of the feedback loop, is missing: there is no firm location choice, exit or entry.
3. **Spatial setup doesn't fit the case.** The draft uses Home / Global North / Global South. For Emilia-Romagna, the relevant moves are flooded towns → other ER/Italian municipalities (and possibly back). A 2-region setup (exposed vs unexposed) or an N-municipality setup is both simpler and calibratable.
4. **Eq. (1) is not a probability.** π = 1/exp(β(w_diff − θ)) is not bounded by 1. It should be a logistic, π = 1/(1+exp(−β(w_diff − θ))). The sign also needs checking: the probability should rise with the wage gap. The utility should also include risk/damage, not only wages.
5. **Eqs. (5)/(7) unit cost is wrong.** L·w/γ is a total cost, not a unit cost. With Q = min(L, R/h)·γ, the unit variable cost is (w + h·p_raw)/γ for capital goods and (w + k·P^k)/γ for consumption goods. Eq. (4) R* = hQ*/γ is consistent with that.
6. **Missing blocks:** wage setting, firm entry/exit and bankruptcy, credit (the bank "doesn't do anything"), government reconstruction aid and insurance, housing. The policy conclusion in the abstract needs at least aid/insurance.
7. **Undefined time step.** Quarterly is the natural choice with annual balance-sheet calibration targets.

### 3.3 Literature
The literature review is thin. Section 2.2 on migration decisions is empty, and the review misses the core empirical papers on disasters and the spatial reallocation of people and firms. **The verified list from the deep search is in §7.1; use that one.** My initial list of directions, before the search:
- Long-run local effects and out-migration after disasters: county-level US studies (e.g. Boustan, Kahn, Rhode & Yanguas on a century of US disasters); Hornbeck & Naidu on the 1927 Mississippi flood; Deryugina, Kawano & Levitt on Katrina.
- Flooding and city/economic activity location: Kocornik-Mina et al., "Flooded cities".
- Firm-level flood impacts in Europe: Leiter, Oberhofer & Raschky (European floods); Noth & Rehbein (German 2013 floods); Italian evidence on the 2012 Emilia earthquake.
- Post-disaster policy and spatial sorting.
- Disaster/climate ABMs: Dosi–Lamperti–Roventini "Dystopian Schumpeter meeting Keynes" family; Hallegatte's ARIO model; Coronese et al. reviews.
- Any Bank of Italy / regional work on the 2023 floods. **This decides novelty.**

---

## 4. What makes this promising

- **Unusual data:** 166k georeferenced firms with HQ and plant addresses, already linked to a flood footprint. Most European disaster papers only have municipality-level data.
- **Clean, recent shock:** a large, spatially sharp flood in a rich, dense industrial region, with unaffected neighbouring areas as controls.
- **Policy relevance:** repeated floods (2023, Sept 2024) make the "repeated disasters → depopulation/deindustrialisation" question concrete. The Sept 2024 floods also give a second shock to test the repeated-exposure mechanism.
- **Team fit:** the ABM backbone (Leontief, leader pricing, rationing) is the Dosi/K+S family, which is well accepted. Leo's background in firm-level production-network reconstruction would add a supply-chain propagation channel (flooded suppliers → unflooded customers) that most flood papers lack. This is a natural extension, not a requirement.

## 5. Risks

- **Scooping:** check first (§7).
- **Data access:** the AIDA re-download with inactive firms depends on CSH/university licence limits.
- **ABM scope creep:** the draft has too many blocks for a side project. Keep the ABM stylised and fit it to 3–5 empirical moments.
- **Weak effect:** with point exposure and micro firms, effects on firm exit and relocation may be small or noisy. If so, the paper turns into "resilience" rather than "flight", which is still a result.

---

## 6. Proposed plan

**Phase 0: setup (1 week)**
- Commit the scripts plus this file; add `.gitignore` (`.idea/`, data files, `*.pkl`, `*.gpkg`), `requirements.txt`, and a `config.py` with `DATA_DIR`.
- Put the draft's LaTeX source in `paper/`.
- Run the literature check (§7) and decide go/no-go together with Leo.

**Phase 1: data (2–4 weeks)**
- Redo the AIDA query: ER firms incl. inactive/ceased, 2014–2025, with status and status date, registered-office history if available, and NACE.
- Add ISTAT municipal demographic balances for 2014–2025, the 2023 EMS polygons (documented) and the Sept 2024 polygons.
- Build exposure measures: in-polygon (HQ / OU), distance bands, municipal flooded share.

**Phase 2: empirical event study (4–6 weeks)**
- Firm level: staggered DiD / event study (e.g. Callaway–Sant'Anna or a stacked design) on employment, revenue, tangible assets, exit, and relocation out of the municipality/region. Matched controls by sector × size × municipality type.
- Municipality level: population, net internal migration, firm counts.
- Heterogeneity by sector, size, HQ vs plant flooded.
- Output: the 3–5 moments the ABM must reproduce.

**Phase 3: ABM (6–10 weeks)**
- Python (Mesa or plain NumPy). Two regions to start. Agents: households (with location choice on wage + unemployment + flood-risk perception), capital and consumption firms (with location/exit choice on expected demand, costs and damage), government (taxes, benefits, **reconstruction aid**), optional bank (credit constraints for rebuilding).
- Flood shock: destroys a share of capital and inventories for exposed firms, cuts production for k periods, and updates households' risk perception.
- Fix the equation issues in §3.2. Quarterly time step.
- Calibrate with method of simulated moments to the Phase 2 moments; run scenarios: no aid / aid / relocation subsidies / repeated floods (2023 + 2024).

**Phase 4: paper**
- Rewrite §2 around the literature from §7 and §3 around the new model; fill §5.

---

## 7. Suggested Undermind deep search

Worth running now: it decides novelty and fills §2. Suggested query:

> Empirical and modelling studies on how floods or other natural disasters affect the relocation, exit and performance of firms, and the out-migration or depopulation of affected areas, especially feedback loops between firm flight and population decline. Include firm-level studies of European floods (particularly the 2023 Emilia-Romagna floods in Italy), studies of long-run local economic effects of disasters, and agent-based models of disaster impacts with labour mobility or firm relocation.

**Launched 2026-12-18** in Undermind ("Andrea's workspace"): [Floods firm relocation and depopulation feedback (Emilia-Romagna 2023 novelty check)](https://app.undermind.ai/projects/19ffa4a5-7793-421f-b023-e7f0b4052da1?path=/Floods%20firm%20relocation%20and%20depopulation%20feedback%20%28Emilia-Romagna%202023%20novelty%20check%29). It covers four areas: (1) economic studies of the 2023 Emilia-Romagna floods, (2) firm-level studies of disasters, (3) long-run effects on population and the local economy, (4) disaster ABMs with labour mobility or firm relocation.

A narrower second search, if needed: *"economic impact of the May 2023 Emilia-Romagna floods on firms, employment and population"*.

### 7.1 Results (2026-12-18)

The search returned 162 papers; the report is in the Undermind link above. What matters for this project, using the search's cite keys:

**Already done on Emilia-Romagna 2023**
| Paper | What it does | Overlap with us |
|---|---|---|
| Gentili 2026, SSRN [Gen26] doi:10.2139/ssrn.6217438 | Municipal nightlights, hiring, traffic and housing after May 2023 | Finds a sharp drop, then a rebound with **no detectable effect afterwards**. A strong prior against persistent decline; we need to show where firm-level exit or moves differ from this. |
| Di Noia et al. 2025, JEBO [Noi25] doi:10.1016/j.jebo.2025.106896 | High-resolution georeferenced interregional IO model with plant locations and water depth | Covers the **supply-chain propagation** angle at sector/IO level. A firm-network channel (Leo) must be pitched as firm-level and behavioural, not another loss estimate. |
| "Climate risks and firms: a new methodology for assessing physical risks" (no author/year listed; looks like a Bank of Italy-style working paper) [Cli00] | Exposure of Italian firms across all establishments, applied to Romagna 2023 | Same idea as our HQ vs operational-unit exposure in `calculate_new_exposures.py`. Cite it; our exposure step is not new by itself. |

**Closest firm-level empirics**
- Clò, David & Segoni 2024, JEEM [Clo24] doi:10.1016/j.jeem.2024.102942. Hundreds of Italian hydrogeological events, staggered DiD. Firms in hit municipalities, flooded or not, have a **7.3% higher hazard of exit** (relative: about +0.4 pp per year on slightly below 6%); survivors lose 4.9% revenue and 2.2% employment over three years; effects are largest for micro, young and low-tech firms. This is the benchmark our estimates will be compared to, and a useful calibration target.
- Fatica, Kátay & Rancan 2026, J. Financial Stability [Fat26] doi:10.1016/j.jfs.2026.101566. EU manufacturing, 2007–2018: assets 2% lower after one year and 5% lower after seven. **Repeated floods have milder effects** (adaptation or selection), which matters for our 2023 vs 2024 test.
- Errichiello, Mandel & Sapio 2026, Eurasian Business Review [Err26] doi:10.1007/s40821-025-00332-8. Business continuity and workforce after the 2013 Sardinia flood. An Italian single-event precedent; worth reading closely.
- Indaco, Ortega & Taşpınar 2019, JEG [Ind19] doi:10.1093/jeg/lbaa020. Hurricane Sandy, NYC: employment −4%, wages −2%, plus **closures and relocation to other neighbourhoods**. The design template for separating exit from relocation.
- Chang & Zheng 2025, JEEM [Cha25] doi:10.1016/j.jeem.2025.103276. Satellite flood extents and geocoded Chinese firms: persistent losses inside the flood extent, while **firms 8–12 km away expand** in the long run. Supports the distance-band design proposed in §6.

**Population and long-run effects**
- Boustan et al. 2020, JUE [Bou20b] doi:10.1016/J.JUE.2020.103257. Severe US disasters → +1.5 pp net out-migration over a decade. Floods in the full sample are associated with *in*-migration, turning negative after 1980.
- Peña & Sanso-Navarro 2025, Applied Economics [Pen25] doi:10.1080/00036846.2024.2448611. Spanish municipalities, 1877–2011: lasting depopulation **only after floods with casualties**. The 2023 floods killed 17 people, so it's borderline: test heterogeneity by severity.
- Jia, Ma & Xie 2022, NBER w30250 [Jia22] doi:10.3386/w30250. Perceived flood risk lowers long-run firm entry, employment and population, but realised floods have little same-year effect except on GDP. Its spatial-equilibrium model with firm entry and household location is the main non-ABM competitor; it is calibrated by indirect inference.
- Kocornik-Mina et al. 2020, AEJ Applied [Koc20] doi:10.1257/app.20170066. "Flooded cities": cities rarely relocate after floods. A classic to cite.

**Models**
- Taberna et al. 2022, Ecological Economics [Tab22b] doi:10.1016/j.ecolecon.2022.107588 (Lamperti group). Evolutionary ABM in which **firms and households migrate** between coastal and inland regions; early floods drive adaptation, while late escalation causes lock-in and a downturn. Closest to our model. Ours differs by being calibrated to a real event with firm and population data. Consider building on their structure, and possibly contacting the authors.
- Akkerman, Storm & Filatova 2026, Ecological Economics [Akk26] doi:10.1016/j.ecolecon.2026.109037. Multi-regional ABM: damage concentrated on productive clusters leads to persistent depression. Gives us a firm-heterogeneity channel.
- de Koning & Filatova 2020, ERL [Kon20d] doi:10.1088/1748-9326/ab6668. Housing-market ABM: repeated floods trap households and drive climate gentrification. A housing or mobility-constraint channel if we need one.
- Husby & Koks 2017, Natural Hazards [Hus17] doi:10.1007/s11069-017-2763-0 and Taberna et al. 2020 review of flood ABMs [Tab20b]: background for the model section.

**What this changes in the plan**
1. Phase 2 must include **population and firm outcomes jointly** (ISTAT municipal flows + AIDA with exits) and test **timing**: do job losses precede out-migration, and does out-migration then depress local firms? That is the gap.
2. Use **distance bands and destinations** (Cha25, Ind19), and separate exit, relocation and survivor performance.
3. **Repeat flood 2023 → 2024** is a clear selling point, but read smaller second-round effects carefully (Fat26: adaptation vs selection).
4. Expect the average municipal effect to be small (Gen26). Frame the paper around heterogeneity (micro/young firms, severity) and the medium term, not average collapse.
5. In the ABM section, position against Tab22b and Jia22: same mechanisms, but disciplined by firm-level and population moments from a European event, with reconstruction aid as a policy lever.

---

## 8. Open questions for Andrea & Leo
1. Is the case definitely Emilia-Romagna 2023? The repo name says so; the draft still says "a historical case to choose".
2. Does any earlier ABM code exist anywhere?
3. Can AIDA be re-queried with inactive firms and 2024–2025 data under the current licence?
4. Target outlet and authorship split (empirical paper + ABM paper, or one combined paper)?
5. Time budget per person per week.

---

## 9. Status: ABM rebuild and data (2026-12-18)

The Python rebuild is organised around **the feedback loop between migration and firms' flood damage**. Details are in `model/NOTES.md`; nothing is committed.

**Model (`model/`)**
- Four ER regions: exposed/rest × rural/urban (urban = 50k+ residents), plus the rest of Italy and abroad.
- Migration has three channels, each responding to income, job prospects and flood risk:
  - within ER (rural ↔ urban, exposed ↔ rest);
  - to and from the rest of Italy;
  - abroad: emigration with return, and immigration (including immigrants hired into vacancies, as in the Julia model).
- Firms: damage, exit, relocation, and entry that depends on local demand, labour availability and risk. Local demand stays local (`local_share`).
- Every channel has a one-line switch in `Params`.
- Ported from Julia: stock-flow balance test (every quarter, ~1e-9), exogenous export demand, return migration, vacancy-filling immigrants, priors (β 4.8, inventory target 0.1, propensity to consume 0.8, wage response 0.05), and the size–productivity link, now from AIDA (elasticity 0.026, weaker than the old sheets). The old → new table is in NOTES §5.
- Tests: 13 passing.

**Data**
- ISTAT monthly municipal balance 2019–25, split into internal vs foreign flows by region.
- ISTAT boundaries; Copernicus EMSR659 and EMSR762.
- AIDA initial conditions and moments, including flooded employment shares by region and the productivity–size link.

**First results** (uncalibrated; `outputs/decompose`, `outputs/tipping`)
- Direct damage alone fades within about two years.
- Migration turns the same damage into a lasting population and output loss.
- The firm-side response (exit, less entry) makes it **deepen**: for 2023 + 2024, the exposed-area output loss is 6.4% in 2030–34 vs 0.6% from direct damage alone.
- The footprint × migration-sensitivity map shows hysteresis whenever migration responds, but **no sharp threshold**. The model lacks restoring forces (housing costs, agglomeration), and those must be added before claiming a tipping point.
- The defaults overstate migration: net internal DiD −8.9 vs +0.2 per 1000 in ISTAT. (The comparison of exits with Clò et al. first reported here used a wrong target; see `model/NOTES.md` §4.)

**Update, second round (same day)**
- Capital-good firms now hold capital, so floods cut their capacity too.
- Rebuilding is financed from cash, the unused credit line and aid; firms that can't finance it stay smaller. Rebuild orders show up as demand for capital goods.
- Two immediate failure channels, each switchable: balance-sheet insolvency, and owner give-up that rises with damage and is higher for micro and young firms.
- Damage varies by firm (Beta draw).
- Calibration (corrected 2026-12-22): 3-year exits of all exposed-area firms rise by +1.2 pp, against +1.1 pp implied by Clò et al. The earlier target of +7.3 pp for flooded firms was a misreading. The exposed vs rest employment DiD now matches the data (−1.2% vs −1.1%).
- Immediate failures change the firm count, not output. In the full model, indirect losses are about 8 times the remaining direct loss by 2030–34.
- 18 tests pass.

**Update, third round: market structure (measurement only)**
- The model now records firm counts by size class, local and national HHI and top shares, and the sales share of post-flood entrants. `--scale 4` gives smoother concentration measures at about 5× run time.
- Result: local concentration rises persistently only when entry responds to local conditions. Repeated floods give local HHI +5% and micro firms −8% by 2030–34; with direct damage only, concentration fades back. Concentration comes from fewer firms, not bigger leaders.
- Market power is not modelled.
- 21 tests pass.

**Pending**
- **AIDA cannot be re-downloaded** (licence access lost). Use public targets instead: ISTAT ASIA local units by municipality, Movimprese registrations and cessations by province, and published estimates (model/NOTES §6).
- ISTAT origin–destination transfers.
- Restoring forces.
- Calibration by method of simulated moments.
- EMSR664 footprint; ISTAT 2014–18.
- Leo's supply-chain channel.

**Decision taken:** stay in Python.

---

## 10. Plausibility of the first model results (2026-12-18)

Based on `outputs/decompose` and `outputs/tipping` (tipping grid: 4 seeds per cell, uncalibrated).

**Useful takeaways**
1. **Direct damage alone recovers within about two years** (loss of 0.6% by 2030–34). This matches Gentili (2026) and the literature: physical damage plus aid does not by itself create persistent decline. Any persistence comes from *behaviour*.
2. **Persistence comes from two behavioural rules:** households leaving because of risk, and *entry deterred by risk*. Even with migration sensitivity at 0 (β=0), the tipping grid shows lasting output losses (1–12%, rising with flood size) with no population loss. These come from firms not being replaced. Both rules have invented parameters (`risk_jump_*`, `mig_risk_weight`, `entry_risk_weight`), and these are exactly what the data must pin down.
3. **No tipping point: losses grow roughly in proportion to flood size.** The model is currently a linear amplifier, not a spiral. That's informative: a true threshold needs increasing returns (agglomeration, firms' fixed costs or minimum local market, migration networks/peer effects, public-service thresholds), and the model has none yet.
4. **Output loss ≈ population loss.** The exposed area *shrinks*; it does not get *poorer per head*. For the paper, report per-capita and region-wide/Italy-wide outcomes too. Some moves may be efficient adaptation rather than loss.

**Not plausible yet**
- **Migration response is far too large and has the wrong sign** (−8.9 vs +0.2 per 1,000 per quarter in ISTAT). Missing counterforces: a reconstruction boom (local construction demand from aid), cheaper housing after outflows, place attachment, and the fact that displaced people often don't deregister (so ISTAT records moves late or not at all).
- **Persistence is partly mechanical:** nothing pulls leavers back, and entry replaces past exits instead of responding to idle workers and unmet demand.
- **Noise:** the exposed area has about 800 household agents and 65 firms. Beyond β≈2.4 the tipping grid is non-monotonic, i.e. noise. Use more agents in the exposed area and ≥10 seeds.

**Is it still promising?** Yes, with a reframing: from "floods cause spirals" to **"when does a flood start a spiral, and how far from that threshold is Emilia-Romagna?"** The likely answer for 2023 is "below the threshold, because of aid, wealth and a strong regional economy". That is a finding *if* the model has a real threshold to measure distance from. Repeated floods under climate projections then become the policy question: how many, how large, and how much aid before the region tips. The risk: if after calibration the loop is negligible and no threshold exists in a plausible range, the paper becomes a resilience case study, which is less novel.

**Suggested next model step:** (1) add counterforces (reconstruction demand, housing, return pull) and one source of increasing returns (migration peer effects fit the migration focus best); (2) calibrate migration to ISTAT; (3) re-run decomposition and tipping with more agents and ≥10 seeds, reporting per-capita outcomes.

---

## 11. Update 2026-12-18: AIDA access and capital damage

**AIDA probably can't be re-downloaded.** The licence came through a researcher Andrea is no longer associated with. Consequences:
- The plan items "AIDA re-download with inactive firms and 2024–25 accounts" (§3.1, §6 Phase 1, §8 Q3, `model/NOTES.md` §5) are on hold.
- **To check:** whether the existing extract may still be used for a publication under the original licence terms.
- **Alternatives for exits, entry and employment after 2023** (to verify availability):
  - ISTAT local units (ASIA-UL) by municipality and sector: establishments and employees per year;
  - Unioncamere–InfoCamere Movimprese: firm registrations and cessations by province and quarter;
  - regional labour-flow data (hires and separations by municipality);
  - the Bank of Italy's annual report on the Emilia-Romagna economy;
  - published estimates as external moments (Clò et al. 2024: exit hazard 7.3% higher for all firms in hit municipalities, about +0.4 pp per year).
  - Ask Leo whether CSH has Orbis (it includes Italian firms), and check the WU library.
- This favours the framing as a **general model of a semi-closed regional economy, with ER as a calibrated case**: calibration can use aggregate public data and published estimates rather than new firm microdata.

**Capital damage and production (checked in `model/economy.py`):**
- *Consumption-good firms:* yes, lost capital cuts capacity. Output = min(workers, capital/k) × productivity, and they lay off workers they can no longer equip. Capital is rebuilt slowly: 15% of the gap per quarter, limited by how much capital the capital-goods firms can supply.
- *Capital-good firms:* **fixed later on 2026-12-18.** They now hold capital (`k_K = 4` per worker), so floods cut their capacity too. (Before the fix they had no capital stock, so a flood only meant downtime and lost inventories.)
- *Rebuild financing and immediate failures:* **added later on 2026-12-18.** Rebuilding is capped by cash and unused credit, and there are switches for insolvency, owner give-up (checked against Clò et al., see `model/NOTES.md` §4) and Beta-distributed damage. Note: `check_balance()` runs in the tests, not inside every model step.
