# Calibration options for the floods ABM

*2026-12-21. For Andrea (and Leo). This is a decision memo: nothing in `model/` was changed. The screening numbers in §1.2 come from a Morris run on the model as it stood on 2026-12-21; the script and raw results are in the session notes folder, not in the repo.*

**Short version.** With one event, about six flood-response moments that we can actually use, and noisy model moments, no method will give point estimates of the behavioural parameters that drive the loop. The data identify the *steady state* well, the *size of the migration response* moderately, and the *firm-exit response* only if we change the model's scale. They do not separate risk perception from risk aversion, and they say nothing about restoring forces, which are not in the model yet. I recommend a **two-stage history-matching design**: fix what data fix, rule out parameter regions that contradict the 2023 moments, and make the rest of the parameters the axes of the threshold map, with Emilia-Romagna shown as the region of that map that survives the data (Strategy E, built on B and D). A formal Bayesian posterior (Strategy C) can come later if referees want one, and it reuses the same runs.

---

## 0. What the model and data look like from a calibration point of view

| Fact | Consequence |
|---|---|
| One run ≈ 1.4 s on its own. Under load, 12 workers on this machine gave ≈ 1.6 runs/s, about 5,700 runs/hour. | Compute is not what limits us. A 30,000-run design takes about 5 hours. Emulators are a matter of convenience and statistical efficiency, not necessity. |
| The flood run's pre-2023 quarters are identical to the no-flood baseline with the same seed (common random numbers up to the flood). | All DiD and steady-state moments can come from the **flood run alone**. A baseline run is needed only for loss outputs (the map), not for the fit. |
| Noise per single seed at the defaults (20 seeds): net-internal DiD SD 3.7 per 1,000 (mean −11.4); hit-minus-non-hit 3-year exit gap **SD 11.7 pp** (mean +6.8 pp); output loss 2030–34 SD 2.7 pp (mean 3.0 pp). | The exit gap is close to unusable at the current scale: an SE of 1.5 pp needs about 60 seeds per parameter point. This is because there are about 7 hit firms per run, and scaling up the agents matters more than adding seeds (§4.2). |
| Flood-response data: one event (May 2023), plus a second flood (Sept 2024) with data still coming in. | We have a handful of moments. Point identification of more than about 5 flood parameters is not realistic. |
| Several moments are measured differently in model and data (AIDA survivors only; ISTAT registry lags; "internal" in ISTAT includes moves within an area). | The model analogues must replicate the data's selection *before* any fit, and the remaining mismatch needs an explicit model-discrepancy term (§4.4). |

---

## 1. Parameter triage

### 1.1 Three bins

**(F) Fix from data or the literature. Do not estimate.**

| Parameter(s) | Value / source | Status |
|---|---|---|
| `region_pop_share`, `region_firm_share`, `capital_firm_share`, `firm_size_sigma`, `prod_size_elasticity`, `size_class_shares`, `firm_age_mean_years`, `zone_share_firms` | ISTAT 2023Q1, AIDA 2022 | done (`Params.from_data`) |
| `mig_base_abroad`, `mig_base_in_abroad`, `natural_decrease` | ISTAT monthly balances 2019–22 | done |
| `mig_base_within`, `mig_base_italy`, `mig_base_in_italy` | ISTAT origin–destination residence transfers (*Trasferimenti di residenza*), by region pair | **obtainable**; matters a lot (§1.2) |
| `zone_share_households` | ISTAT 2021 census-section population × EMSR659 polygons | **obtainable**; matters little for fit moments (§1.2) |
| `aid_share`, `aid_lag`, `aid_duration` | Commissario / Regione reconstruction reports, Bank of Italy regional report | obtainable; better treated as a **policy lever** with the observed value as the reference point |
| `capital_damage` (mean) | official damage assessments for productive activities ÷ capital of exposed firms (AIDA `tangible`) | obtainable, rough; at least use it as a prior range |
| `tax_*`, `benefit_ratio`, `delta_k`, `markup_*`, `rho1–3`, `inv_target`, `interest` | national accounts, standard ABM values, Julia priors | fix and leave; not loop parameters |
| `u_star` | ISTAT LFS provincial unemployment 2019–22 (ER ≈ 5–6%) | obtainable |

**(E) Estimate: identified by available or obtainable moments.**

| Parameter(s) | Identified by | Strength |
|---|---|---|
| `mig_beta` with `mig_job_weight` (with `mig_wage_weight` = 1 as the normalisation) | stage 1: steady-state unemployment and net internal rates by region, plus their response to the 2020 shock; stage 2: ISTAT migration DiD 2023–25 | moderate (§4.1: needs the normalisation) |
| `employed_attachment` | gross out-migration rates of employed vs unemployed (LFS or literature) | weak; could also be fixed |
| `phi_w` | regional wage–unemployment curve (Bank of Italy, ISTAT) | fix from literature, or estimate in stage 1 |
| **combined** risk shift: `risk_jump_region × mig_risk_weight` (one index, see §4.1) | ISTAT net internal and net foreign DiD, exposed vs rest, 2023Q2–2025 | strong on the *product*, nothing on the split |
| `capital_damage`, `damage_concentration`, `downtime_capacity` | AIDA survivor employment and revenue DiD (−0.7 pp, −1.9 pp); Clò et al. survivor revenue (−4.9%) and employment (−2.2%) | moderate, once the model's survivor analogue is built |
| `giveup_base` (with the size and age gradient) | Clò et al. 7.3% higher hazard for all firms in hit municipalities (about +1.1 pp over 3 years), plus its size and age split | yes with paired no-flood runs and ≥ 60 seeds (`model/NOTES.md` §4) |
| `entry_demand_elasticity` | Movimprese registrations DiD by province; ASIA-UL local units | weak to moderate |

**(S) Scenario or map axes: not identified with any data we can get.**

| Parameter(s) | Why it can't be estimated | Treatment |
|---|---|---|
| split of the risk index into `risk_jump_region` vs `mig_risk_weight`; `risk_jump_hit` | only their product enters the migration moments; `risk_jump_hit` barely moves anything because hit households are a small share | report results over the product; fix `mig_risk_weight` = 1 by normalisation |
| `risk_decay` | needs several years of post-flood data; 2025 gives one point | scenario: fast (0.1) / central / slow (0.02); revisit once 2024–25 ISTAT data are in |
| `entry_risk_weight`, `firm_risk_weight`, `firm_risk_jump`, `entrant_zone_avoidance` | no data on how risk shapes firms' location or entry choices; Jia, Ma & Xie (2022) is the only quantitative guide, and it covers the US | **threshold-map axis** ("firm-side risk aversion") |
| restoring forces and increasing returns (housing costs, peer effects, agglomeration): not yet in the model | the 2023 event is far from any threshold, so it carries no information on how strong they are | **threshold-map axes**; this is the point of Strategy E |
| flood footprint, frequency, intensity | exogenous | map axes (already used in `experiments.tipping`) |

### 1.2 Global sensitivity: Morris screening (done, cheap)

Elementary effects (Campolongo et al. 2007 design): 22 parameters over the ranges in the script, r = 12 trajectories, 4 levels, 276 design points × 3 seeds (common random numbers across points) × flood + baseline runs, i.e. 1,696 runs in 18 min. The table shows **μ\* divided by the seed-noise SD of a 3-seed mean**. Values below about 2 are within the noise floor (pure noise gives μ\*/σ ≈ 1–1.7 here); ≥ 4 is a clear effect.

| Parameter | Net internal migration DiD | Net foreign migration DiD | Employment DiD exposed vs rest | Employment DiD zone | Exit gap hit−not | Output loss 2030–34 | Population loss 2030–34 | Steady-state net internal migration, exposed | Steady-state unemployment |
|---|---|---|---|---|---|---|---|---|---|
| `risk_jump_region` | **13.2** | **21.8** | **4.6** | 0.4 | 0.1 | **3.6** | **4.1** | 0 | 0 |
| `mig_job_weight` | **9.9** | **12.4** | **4.5** | 2.4 | 2.1 | 2.1 | 2.0 | 2.7 | **11.3** |
| `mig_base_within` | **7.7** | **7.5** | 2.4 | 2.4 | 2.1 | 1.8 | 1.7 | **4.1** | **4.1** |
| `mig_risk_weight` | **7.0** | **10.5** | 2.6 | 0.2 | 0.1 | 1.4 | 1.5 | 0 | 0 |
| `mig_beta` | **6.9** | **13.7** | 3.2 | 3.2 | 1.9 | 2.5 | 2.1 | 2.5 | **13.4** |
| `mig_wage_weight` | **5.9** | **12.8** | 2.3 | 1.8 | 2.7 | 1.3 | 1.3 | 3.1 | 2.9 |
| `phi_w` | **5.3** | **9.9** | 2.4 | 1.9 | 1.3 | 1.4 | 1.2 | **3.9** | 2.2 |
| `entry_demand_elasticity` | **4.0** | **8.8** | 2.7 | 2.6 | 1.7 | 1.6 | 1.3 | 2.0 | 2.5 |
| `employed_attachment` | 3.5 | **6.9** | 2.7 | 2.6 | 1.6 | 1.0 | 1.3 | 2.1 | 3.6 |
| `local_share` | 2.4 | 4.4 | 2.2 | 2.6 | 1.7 | 1.0 | 1.2 | 2.8 | 1.8 |
| `capital_damage` | 1.9 | 3.2 | 2.8 | 2.9 | 2.1 | 1.4 | 1.3 | 0 | 0 |
| `risk_decay` | 1.8 | 3.3 | 0.8 | 0.3 | 0.1 | 1.6 | 2.0 | 0 | 0 |
| `damage_concentration` | 1.4 | 6.2 | 1.1 | 1.3 | 1.6 | 1.9 | 1.9 | 0 | 0 |
| `aid_share` | 1.3 | 2.2 | 0.7 | 0.4 | 0.7 | 0.9 | 1.0 | 0 | 0 |
| `rebuild_adjust` | 1.1 | 1.7 | 0.9 | 1.4 | 0.2 | 0.8 | 0.8 | 0 | 0 |
| `risk_jump_hit` | 1.0 | 1.3 | 0.2 | 0.1 | 0.1 | 0.7 | 0.7 | 0 | 0 |
| `giveup_base` | 1.0 | 2.7 | 0.8 | 0.5 | 0.9 | 0.5 | 0.5 | 0 | 0 |
| `entry_risk_weight` | 0.5 | 1.0 | 0.3 | 0.0 | 0.0 | 1.0 | 1.0 | 0 | 0 |
| `firm_risk_weight` | 0.8 | 0.7 | 0.2 | 0.1 | 0.0 | 1.2 | 1.0 | 0 | 0 |
| `zone_hh_scale` (× `zone_share_households`) | 0.6 | 1.9 | 0.1 | 0.0 | 0.0 | 1.3 | 1.2 | 0 | 0 |
| `downtime_capacity`, `firm_risk_jump` | ≤ 2.3 | | | | | ≤ 1.2 | | 0 | 0 |

Ranges: `mig_beta` 0–12, `mig_wage_weight` 0.25–2, `mig_job_weight` 1–10, `mig_risk_weight` 0–4, `risk_jump_hit` 0.1–0.8, `risk_jump_region` 0–0.3, `risk_decay` 0.02–0.15, `employed_attachment` 0.25–1, `mig_base_within` 0.001–0.005, `zone_hh_scale` 0.5–2, `capital_damage` 0.1–0.5, `damage_concentration` 1–10, `downtime_capacity` 0.2–0.9, `rebuild_adjust` 0.2–0.9, `aid_share` 0–0.8, `giveup_base` 0.05–0.35, `entry_demand_elasticity` 0.5–3, `entry_risk_weight` 0–10, `firm_risk_weight` 0–6, `firm_risk_jump` 0.2–1, `local_share` 0.3–0.8, `phi_w` 0.02–0.1. All runs use the single 2023 flood and `Params.from_data()` for everything else.

**What the screening says**

1. **The migration moments are informative, but about a bundle.** Seven parameters move the migration DiD clearly. The risk index (`risk_jump_region`, `mig_risk_weight`) dominates, and its two parts push in the same direction (μ = −28 and −15 per 1,000 over the range). Steady-state moments pin `mig_beta`, `mig_job_weight` and `mig_base_within` (unemployment: 11–13σ), but not the risk parameters. That is the case for a **two-stage** design: stage 1 fixes the migration "engine", and stage 2 attributes the post-flood response to the risk index.
2. **`risk_jump_hit` and `zone_share_households` hardly matter.** The household side of the loop runs through the *region-wide* perceived-risk jump, not through directly flooded households. We can fix them from the census overlay and stop worrying about them. The paper should say plainly that the migration channel in this model is a perceived-risk effect on everyone in the exposed area.
3. **The firm-side flood parameters are below the noise floor at 3 seeds** (`capital_damage`, `giveup_base`, `aid_share`, `rebuild_adjust`: all ≤ 3σ on every moment, including the exit gap they are meant to drive). This is a noise problem, not proof of irrelevance: the mean effect of `capital_damage` on the exit gap is +14 pp over its range, but the per-seed SD is 11.7 pp. **Raise the scale before calibrating these.**
4. **Long-run losses (the map's outcome) are driven by the risk index and the migration engine**, with `entry_risk_weight` and `firm_risk_weight` at about 1σ: only modest within these ranges at this noise level. Their μ is positive (more risk aversion → more persistent loss), consistent with NOTES §10, but a cleaner Sobol run is needed before calling them minor.
5. **Steady-state firm moments (entry and exit rates) barely respond to anything** we varied. Matching Movimprese birth and death rates will discipline `entry_rate`, `max_idle_quarters` and `credit_quarters`, which were not in this screen; those should be added to stage 1.

**Next step for sensitivity.** Run Sobol indices (Saltelli 2002) on a GP emulator trained on the first history-matching wave (§3, D) rather than on the raw model: it costs nothing extra and also gives the interaction terms (e.g. risk index × `entry_risk_weight`), which matter for a threshold story. A direct Sobol run on the ~10 retained parameters needs N(k+2) ≈ 1,000 × 12 = 12k points × seeds: possible (a few hours at scale 1), but wasteful compared with the emulator.

---

## 2. Target moments

Loop links: **D→Y** damage → firm output; **D→X** damage → closure; **Y→M** layoffs and income → migration; **R→M** perceived risk → migration; **M→Y** migration → local demand and labour; **Y→E** demand and labour → entry, exit and relocation; **SS** steady state.

### 2.1 Pre-flood steady-state moments (stage 1)

| # | Moment | Source | Availability | Link | Note |
|---|---|---|---|---|---|
| S1 | Net internal migration per 1,000 per quarter, by model region, 2019Q1–2023Q1 | ISTAT monthly balances | **have** (`population_moments.json → by_region`) | SS, Y→M | already computed; not yet in `moments.py` |
| S2 | Gross in and out internal rates, split within-ER vs rest of Italy, by region | ISTAT residence transfers origin–destination | obtainable | SS | fixes the three assumed base rates |
| S3 | Foreign in/out rates by region | ISTAT | **have** | SS | |
| S4 | Population drift ≈ 0 over 2019–22, net of natural balance | ISTAT | **have** | SS | the model now drifts −3% over 2019–34 (−8% over the full run) |
| S5 | Unemployment rate by province (exposed vs rest), 2019–22 | ISTAT LFS | obtainable | SS, Y→M | `mig_beta`/`mig_job_weight` load strongly on it |
| S6 | Firm birth and death rates per quarter, by province | Movimprese | obtainable | SS, Y→E | pins `entry_rate`, `max_idle_quarters`, `credit_quarters` |
| S7 | Local units and employees per municipality, by size class | ISTAT ASIA-UL | obtainable | SS | checks the size distribution and the region shares |
| S8 | Firm size distribution, productivity–size elasticity | AIDA 2022 | **have** | SS | already used as inputs: use as checks only |
| S9 | Response of migration rates to the 2020 COVID quarter | ISTAT | **have** | Y→M | a second, unrelated shock that helps separate the migration engine from flood risk; the model needs a matching demand shock, so optional |
| S10 | Per-capita income gap, exposed vs rest provinces | ISTAT territorial accounts | obtainable | SS, Y→M | |

### 2.2 Flood-response moments (stage 2)

| # | Moment | Data value | Source | Availability | Link | Note |
|---|---|---|---|---|---|---|
| F1 | DiD net internal migration, exposed − rest, 2023Q2–Q4 vs 2019–23Q1 (per 1,000/q) | **+0.2** | ISTAT | **have** | R→M, Y→M | the model gives −11; first thing to fix |
| F2 | same for 2024 and 2025 windows | in `population_moments.json` | ISTAT | **have** | R→M, persistence | gives a time profile → weak information on `risk_decay` |
| F3 | DiD net foreign migration | **−0.4** | ISTAT | **have** | R→M | |
| F4 | DiD employment, exposed vs rest area, 2023 vs 2022 | **−1.1%** | AIDA (survivors) | **have** (licence to check) | D→Y, M→Y | model analogue must use survivors |
| F5 | DiD employment, flooded vs other firms | **−0.7 pp** | AIDA (survivors) | **have** | D→Y | **the model analogue is currently not comparable**: `zone_employment` includes firms that exit. Condition on survival to end-2023 |
| F6 | DiD revenue, flooded vs other | **−1.9 pp** | AIDA (survivors) | **have** | D→Y | not yet in `moments.py` |
| F7 | 3-year exit rate, all firms, exposed − rest, relative to no flood | **+1.1 pp** (hazard 7.3% higher) | Clò, David & Segoni 2024 | published | D→X | Italian floods in general, not ER 2023: an external moment with a wider band |
| F8 | exit gap by size class and by age | micro and young largest | Clò et al. 2024 | published | D→X | qualitative or ordinal check |
| F9 | survivors' 3-year revenue and employment loss | −4.9%, −2.2% | Clò et al. 2024 | published | D→Y | |
| F10 | firm cessations and registrations, Ravenna/Forlì-Cesena/Bologna vs other ER provinces, quarterly from 2023Q2 | — | Movimprese | obtainable | D→X, Y→E | **the only post-flood exit and entry data for ER itself**; provinces are coarser than the exposed area, so build model province weights |
| F11 | local units and employees, exposed vs rest municipalities, 2023 and 2024 | — | ISTAT ASIA-UL | obtainable (2023 release likely available now; 2024 later) | Y→E, relocation | |
| F12 | hires and separations by municipality or employment centre | — | Regione ER labour-market observatory (SILER / Agenzia Lavoro) | to check | Y→M | would measure the layoff link directly |
| F13 | municipal activity: short drop, quick rebound, no housing-price effect | qualitative | Gentili 2026 | published | validation | out-of-sample shape check |
| F14 | repeated flood (2024) has a smaller effect than the first | qualitative | Fatica, Kátay & Rancan 2026 | published | validation | use for the 2024 flood |
| F15 | +1.5 pp net out-migration over a decade after severe US disasters | | Boustan et al. 2020 | published | plausibility bound | upper bound for long-run population loss, not a target |

**Fit set vs hold-out set (proposed):** fit on S1–S6 (stage 1) and F1, F3, F4–F7, F10 (stage 2). Hold out F2 (2024–25), F8, F9, F11, F13, F14 and the 2024 flood. §4.5 explains.

---

## 3. Strategies

### A. Joint method of simulated moments / indirect inference (all estimable parameters at once)

Minimise (m̂ − m(θ))′ W (m̂ − m(θ)) over θ, with simulated moments averaged over S seeds under common random numbers (McFadden 1989; Gourieroux, Monfort & Renault 1993; Smith 1993 for indirect inference with an auxiliary model; Grazzini & Richiardi 2015 for ABMs). Optimise with a noise-tolerant method (Nelder–Mead on a CRN-smoothed objective, or Bayesian optimisation; Gutmann & Corander 2016). Standard errors come from the sandwich formula with a (1 + 1/S) simulation correction. An indirect-inference variant would use an auxiliary event-study regression run on both model and data (e.g. quarterly municipal net migration on post × exposed, with leads and lags) and match its coefficients.

### B. Two-stage MSM: steady state first, then flood response

Stage 1: estimate the migration engine (base rates, `mig_beta`, `mig_job_weight`, `phi_w`, `employed_attachment`) and firm turnover (`entry_rate`, `max_idle_quarters`, `credit_quarters`) on S1–S6 with no flood. Stage 2: hold those fixed and estimate the flood block (risk index, `capital_damage`, `damage_concentration`, `giveup_base`, `entry_demand_elasticity`) on F1–F10. Stage-2 SEs need a correction for first-stage estimation error (Murphy–Topel type, or a bootstrap across stage-1 draws).

### C. Bayesian, likelihood-free, with surrogates

Draw a design (Latin hypercube or Sobol sequence) of 2–5k points × 5–10 seeds. Fit emulators per moment: GP with a heteroscedastic nugget from the seed variance (Kennedy & O'Hagan 2001; quantile emulation for stochastic ABMs, Fadikar et al. 2017), or XGBoost as in Lamperti, Roventini & Sani (2018), who report speedups of about 500× and 3,750× over the original ABMs. Then do ABC-SMC or MCMC on the emulator (Beaumont, Zhang & Balding 2002; Sisson, Fan & Beaumont 2018), synthetic likelihood (Wood 2010), or neural posterior estimation (Papamakarios & Murray 2016; Cranmer, Brehmer & Louppe 2020; Dyer et al. 2024 for economic ABMs). Platt (2020) compares methods on economic ABMs: Bayesian estimation is generally more reliable than simulated-minimum-distance criteria, whose objective surfaces have flat regions and local minima. This is not universal; in the INET housing model, 11 of 19 parameters were recovered reasonably well. Grazzini, Richiardi & Tsionas (2017) and Delli Gatti & Grazzini (2020) set out Bayesian estimation for macro ABMs.

### D. History matching with emulators

Iterative waves (Vernon, Goldstein & Bower 2010; Andrianakis et al. 2015 tutorial; McCulloch et al. 2022 for ABMs; O'Gara et al. 2024 for a policy ABM). For each moment, implausibility is I(θ) = |m̂ − E[m(θ)]| / √(Var_obs + Var_ensemble(θ) + Var_discrepancy + Var_emulator(θ)). Each wave keeps the "not ruled out yet" (NROY) region where max I (or the second-highest) < 3, resamples inside it, refits the emulators and adds moments. The output is a **set** of parameter values consistent with the data, given explicit measurement and model-discrepancy variances. McCulloch et al. (2022) recommend running history matching first and then ABC inside the NROY space, so D flows naturally into C.

### E. "Calibrate what you can, map the rest" (built on B + D)

1. Fix bin F from data.
2. History-match the estimable bin E (two stages as in B) under each value of the unidentified bin-S parameters.
3. The threshold map's axes are the bin-S parameters (firm-side risk aversion, restoring-force strength) and flood size and frequency. ER 2023 is the **set of cells** where the stage-2 NROY region is non-empty, and the risk index and migration engine are integrated over that region.
4. The headline is the *distance* from that region to the spiral or persistent-loss boundary: e.g. "for all parameterisations consistent with 2023 data, a spiral requires ≥ k floods of the 2023 size within T years, or aid below x%".

This turns the identification gap into the paper's result instead of hiding it in an assumed value.

### Comparison

| | A. Joint MSM | B. Two-stage MSM | C. Bayesian + surrogate | D. History matching | E. Calibrate + map |
|---|---|---|---|---|---|
| Output | point θ̂ + SEs | point θ̂ + SEs (two-step) | posterior p(θ \| data) | NROY set | NROY set on each cell of the map |
| Handles non-identification | badly: flat objective, SEs explode or the optimiser wanders | better: separates the engine from the response | honestly (the posterior = prior in unidentified directions), but the result depends on the prior | honestly: unidentified directions remain in the NROY set | by design: unidentified parameters become axes |
| Handles noise | needs large S; noisy objective breaks gradient methods | same | the emulator averages noise; seed variance becomes part of the likelihood | seed variance enters I(θ) explicitly | same as D |
| Model discrepancy | not handled (W absorbs it implicitly) | not handled | possible (Kennedy & O'Hagan) but rarely done | **explicit** term | explicit |
| Few moments (≈ 6–8 flood) | overfits: as many parameters as moments | ok for ~4–5 parameters in stage 2 | ok, but the posterior will be wide | well suited | well suited |
| Compute (scale 1, ≈ 5,700 runs/h) | 1,000 objective evaluations × 30 seeds ≈ 30k runs ≈ 5–6 h per start; multiple starts → 1–2 days | stage 1 + stage 2 ≈ 1.5× A | 3k points × 10 seeds ≈ 30k runs ≈ 5–6 h; inference on the emulator free | 3–4 waves × 400 points × 10 seeds ≈ 16k runs ≈ 3 h | D × number of cells in the map's bin-S axes (e.g. 5×5 cells → reuse one wide design, then targeted waves: ≈ 1 day) |
| At scale 4 (needed for exit moments) | ×4 runtime, ÷4 seeds needed for exits | same | same | same | same |
| Implementation effort | low | low–medium | medium–high (emulator validation, SMC tuning) | medium (GP + implausibility, ~200 lines) | medium (D + the map loop) |
| What the paper can claim | "estimated parameters θ̂ ± SE"; tempting, but overclaims for the risk block | "the migration engine is estimated from pre-flood data; the flood response from 2023" | "posterior credible intervals; posterior predictive tipping probability" | "these parameterisations are consistent with ER data; these are ruled out" | "ER 2023 sits in region R of the threshold map; tipping requires X" |
| Referees' likely objection | "how do you identify 10 parameters from 6 moments?" | "same, for stage 2" | "priors drive the answer on unidentified parameters" | "no posterior, no point estimate" | "the map axes are assumptions"; answer: yes, deliberately, and shown in full |

Two cross-cutting choices apply whatever strategy is picked:
- **Two stages** (B) should be used in C, D and E as well: the steady-state block is well identified and cheap, and fixing it first removes most of the parameters that the flood moments would otherwise confound.
- **Common random numbers** across parameter points: same seeds 0…S−1 everywhere. This smooths the objective surface and lets the emulator see parameter effects rather than seed differences.

---

## 4. Identification concerns

### 4.1 What is not identified, and why

| Problem | Mechanism in the code | Consequence | Fix |
|---|---|---|---|
| **Risk perception vs risk aversion** | dU contains `mig_risk_weight × (own risk − dest risk)`, and risk = prior + jump decaying at `risk_decay`. Only `mig_risk_weight × risk_jump_region` enters the post-flood moments (the Morris signs agree: both lower F1 strongly). | a ridge in the objective | normalise `mig_risk_weight` = 1 and estimate the jump: an "effective risk shock" |
| **Scale of the migration logistic** | g depends on `mig_beta × dU`, and dU is a weighted sum. Multiplying `mig_beta` by c and dividing all weights by c leaves behaviour unchanged (up to the ceiling `mig_pmax`). | one weight is redundant | `mig_wage_weight` = 1 (already the default), estimate `mig_beta` and the other weights relative to it |
| **Income vs job channel** | both move with local demand after the flood | can't be separated with flood moments | separate them in stage 1 using cross-region levels and the 2020 shock (S5, S9, S10), or import an elasticity of internal migration to unemployment from Italian studies |
| **Firm risk aversion** (`entry_risk_weight`, `firm_risk_*`) | its effect builds up over years (fewer entrants) | 2023–25 data are too short; ASIA-UL 2024 helps only partly | map axis |
| **Restoring forces** | not in the model yet; when added, their strength matters only near the threshold, and ER 2023 isn't near it | not identified from 2023 by construction | map axis: the reason for Strategy E |
| **Exposure for households** | `zone_share_households` and `risk_jump_hit` barely move the moments | they are *not* identified, but they also don't matter | fix from the census overlay |
| **AIDA licence** | F4–F6 come from the AIDA extract | if it can't be used in the paper, the employment block rests on Clò et al. and ASIA-UL | check the licence early: it decides whether F4–F6 stay in the fit set |

A practical check of local identification before any fit: at a candidate θ, compute the Jacobian ∂m/∂θ by CRN finite differences (with 30 seeds) and look at its singular values. Near-zero singular values show the unidentified combinations directly. This costs ~2(k+1) × 30 runs ≈ 700 runs.

### 4.2 Noise

| Lever | Effect | Recommendation |
|---|---|---|
| Common random numbers | removes seed-to-seed differences from comparisons across θ; the objective becomes smooth in θ for a given seed set | always; already used for baselines in `experiments.py` |
| Number of seeds S | SE of a moment ∝ σ/√S; MSM variance inflates by (1 + 1/S) | S = 20–30 for migration moments; for the exit gap, S ≈ 60 at scale 1 |
| Scale up agents (`--scale`) | about 7 hit firms per run at scale 1; at scale 4, ≈ 28 → exit-gap SD roughly halves; runtime roughly ×4 | **scale 4 for any fit that includes F7/F8**. Noise per CPU-second is about the same as with more seeds, but scaling also reduces small-number artefacts (lumpy entry, the 0.9-quantile price leader) that seeds do not average out |
| Oversample the exposed area | the exposed area has about 800 household agents and 65 firms | worth considering: weight agents so the exposed area gets, say, 4× the agents per resident; cheaper than a global scale-up, but changes the code (later, by the session working on `model/`) |
| Seed variance in the criterion | | in D and C, use the seed variance at θ (not a constant) in the implausibility or likelihood |

### 4.3 Measurement consistency (before fitting)

1. **Survivor selection.** AIDA has only firms alive in 2023, so the AIDA DiD is conditional on survival. Model analogue: employment and revenue change for firms alive at the end of 2023, flooded vs not. Today's `did_employment_zone` includes exits, which is one reason for the −18% vs −0.7% gap.
2. **ISTAT "internal" moves include moves within an area**; the model has no moves within an area. The DiD mostly removes this, but levels (S1) need the OD table to strip moves within an area.
3. **Registry lag.** Displaced households often do not deregister, so F1 is a lower bound on actual moves. Put this in the discrepancy variance, not in the fit.
4. **Clò et al. is external** (many Italian events, not ER 2023): give F7 a wider band (e.g. ±0.5 pp) than its published SE. (Corrected 2026-12-22: the target was first misread as +7.3 pp for flooded firms.)
5. **Provinces vs exposed area** for Movimprese: the model must report firms by province, or by a province-weighted mix of model regions.

### 4.4 Model discrepancy

The model has no housing market, no reconstruction boom and no place attachment, so part of the gap in F1 (−11 vs +0.2) is structural, not parametric. In history matching this is the Var_discrepancy term. Set it so that the stage-1 moments can all be matched (e.g. 10–20% of the data moment's scale), and report how the NROY set and the map change when it doubles. If F1 cannot be matched with *any* risk index ≥ 0, that is a finding: the model needs the counterforces before the migration block can be calibrated (NOTES §10 already suspects this).

### 4.5 Validation on moments left out of the fit

| Hold-out | Why it is a real test |
|---|---|
| ISTAT 2024 and 2025 migration DiD (F2) | the time profile is not fitted; tests `risk_decay` and persistence |
| The Sept 2024 flood | out of sample: same zone, second event; compare with the "milder second flood" pattern of Fatica et al. 2026 (F14) |
| Clò et al. size and age gradient (F8) and survivor losses (F9) | only the aggregate exit gap is fitted |
| ASIA-UL local units 2023–24 (F11) | firm counts and relocation are not fitted |
| Gentili 2026 shape (F13) | quick rebound in activity, no housing effect |
| Boustan et al. 2020 (F15) | decade-scale out-migration bound |

Report each as a posterior or NROY predictive interval against the data point: coverage, not fit.

---

## 5. Recommendation and first step

**Recommendation: Strategy E, implemented as two-stage history matching (B + D), with C as an optional add-on.**

Why:
- It is honest about what one flood can identify, and it fits the paper's framing: a general model with ER as a calibrated *region* of the threshold map, not a calibrated point.
- History matching uses few moments well, handles model discrepancy explicitly (we need that: F1 is off by 11 per 1,000 for structural reasons), and its waves give the emulators that Sobol and Bayesian inference need, so nothing is wasted if a referee asks for a posterior.
- Compute is cheap: the whole plan costs less than a day of the machine.
- MSM (A/B) stays useful as a quick sanity check in stage 1, where identification is good.

**One-week first step (no data downloads required for days 1–3):**

| Day | Task | Output |
|---|---|---|
| 1 | Add measurement-consistent moments in a new `calibration/` module (not in `model/` while the other session edits it): survivor-conditional AIDA DiD (F5, F6), ISTAT 2024 and 2025 windows (F2), steady-state moments S1, S3, S4, and the exit gap by size and age. Read all from a single flood run per seed. | `calibration/moments.py`, model and data side by side |
| 1–2 | **Noise study:** at the defaults, 30 seeds at scale 1, 2 and 4; SD of every moment, run time. Choose (scale, S) per moment. | table: SD × scale; decision on scale |
| 2 | Start the downloads that unblock stage 1: ISTAT OD transfers, Movimprese by province 2019–2025, LFS provincial unemployment. Check the AIDA licence terms. | raw files; licence answer |
| 3 | **Stage 1, wave 1 (history matching):** ~8 steady-state parameters (`mig_beta`, `mig_job_weight`, `mig_base_*`, `employed_attachment`, `phi_w`, `entry_rate`, `max_idle_quarters`), 300-point LHS × 10 seeds, no flood needed for the fit (run the flood anyway for later reuse). Fit GP emulators (scikit-learn, heteroscedastic nugget). | NROY fraction; which parameters are pinned |
| 4 | **Stage 2, wave 1:** inside stage-1 NROY, vary the effective risk shock, `capital_damage`, `damage_concentration`, `giveup_base`, `entry_demand_elasticity`, plus the two map axes (`entry_risk_weight`, `firm_risk_weight`) at 3 values each; 400 points × 10 seeds at scale 2–4. Implausibility on F1, F3, F4–F7. | first answer to "can F1 be matched at all?" |
| 5 | Emulator-based Sobol indices on stage-2 outputs and on 2030–34 losses; local-identification check (Jacobian SVD) at 3 NROY points; write-up. | a 2-page note: what is identified, what becomes a map axis, what the next waves are |

Expected compute: ≈ 3k + 4k × (2–4) runs → 5–8 hours of machine time over the week.

**Decision needed from Andrea:** (1) accept E as the framing for the calibration section; (2) agree to scale ≥ 2 (runs 2–4× slower) for flood-response fits; (3) who checks the AIDA licence. Item (3) decides whether F4–F6 stay in the fit set.

---

## References (checked in Undermind; DOIs as returned)

Methods
- Andrianakis, I. et al. (2015). Bayesian history matching of complex infectious disease models using emulation: a tutorial and a case study on HIV in Uganda. *PLoS Comput. Biol.* doi:10.1371/journal.pcbi.1003968
- Beaumont, M. A., Zhang, W. & Balding, D. J. (2002). Approximate Bayesian computation in population genetics. *Genetics* 162. PMC1462356
- Campolongo, F., Cariboni, J. & Saltelli, A. (2007). An effective screening design for sensitivity analysis of large models. *Environ. Model. Softw.* doi:10.1016/j.envsoft.2006.10.004
- Cranmer, K., Brehmer, J. & Louppe, G. (2020). The frontier of simulation-based inference. *PNAS*. doi:10.1073/pnas.1912789117
- Delli Gatti, D. & Grazzini, J. (2020). Rising to the challenge: Bayesian estimation and forecasting techniques for macroeconomic agent based models. *JEBO*. doi:10.1016/j.jebo.2020.07.023
- Dyer, J., Cannon, P., Farmer, J. D. & Wolf, S. (2024). Black-box Bayesian inference for agent-based models. *JEDC*. doi:10.1016/j.jedc.2024.104827
- Fadikar, A. et al. (2017). Calibrating a stochastic, agent-based model using quantile-based emulation. *SIAM/ASA J. Uncertain. Quantif.* doi:10.1137/17M1161233
- Fagiolo, G., Guerini, M., Lamperti, F., Moneta, A. & Roventini, A. (2019). Validation of agent-based models in economics and finance. In *Computer Simulation Validation*, Springer. doi:10.1007/978-3-319-70766-2_31
- Gourieroux, C., Monfort, A. & Renault, E. (1993). Indirect inference. *J. Appl. Econometrics* 8, S85–S118. *(not matched in Undermind; standard reference, DOI not checked)*
- Grazzini, J. & Richiardi, M. (2015). Estimation of ergodic agent-based models by simulated minimum distance. *JEDC*. doi:10.1016/j.jedc.2014.10.006
- Grazzini, J., Richiardi, M. & Tsionas, M. (2017). Bayesian estimation of agent-based models. *JEDC*. doi:10.1016/j.jedc.2017.01.014
- Gutmann, M. U. & Corander, J. (2016). Bayesian optimization for likelihood-free inference of simulator-based statistical models. *JMLR*. arXiv:1501.03291
- Kennedy, M. C. & O'Hagan, A. (2001). Bayesian calibration of computer models. *JRSS B*. doi:10.1111/1467-9868.00294
- Lamperti, F., Roventini, A. & Sani, A. (2018). Agent-based model calibration using machine learning surrogates. *JEDC*. doi:10.1016/j.jedc.2018.03.011
- Lux, T. & Zwinkels, R. C. J. (2018). Empirical validation of agent-based models. *Handbook of Computational Economics* 4. doi:10.1016/bs.hescom.2018.02.003
- McCulloch, J. et al. (2022). Calibrating agent-based models using uncertainty quantification methods. *JASSS*. doi:10.18564/jasss.4791
- McFadden, D. (1989). A method of simulated moments for estimation of discrete response models without numerical integration. *Econometrica*. doi:10.2307/1913621
- Morris, M. D. (1991). Factorial sampling plans for preliminary computational experiments. *Technometrics*. doi:10.2307/1269043
- O'Gara, D. et al. (2024). Improving policy-oriented agent-based modeling with history matching: a case study. *Epidemics*. doi:10.1016/j.epidem.2025.100845
- Papamakarios, G. & Murray, I. (2016). Fast ε-free inference of simulation models with Bayesian conditional density estimation. NeurIPS. arXiv:1605.06376
- Platt, D. (2020). A comparison of economic agent-based model calibration methods. *JEDC* 113 (working-paper version: doi:10.2139/ssrn.3335397)
- Saltelli, A. (2002). Making best use of model evaluations to compute sensitivity indices. *Comput. Phys. Commun.* doi:10.1016/S0010-4655(02)00280-1
- Sisson, S. A., Fan, Y. & Beaumont, M. (eds.) (2018). *Handbook of Approximate Bayesian Computation*. CRC. doi:10.1201/9781315117195
- Smith, A. A. (1993). Estimating nonlinear time-series models using simulated vector autoregressions. *J. Appl. Econometrics*. doi:10.1002/jae.3950080506
- ten Broeke, G., van Voorn, G. & Ligtenberg, A. (2016). Which sensitivity analysis method should I use for my agent-based model? *JASSS*. doi:10.18564/jasss.2857
- Vernon, I., Goldstein, M. & Bower, R. G. (2010). Galaxy formation: a Bayesian uncertainty analysis. *Bayesian Analysis*. doi:10.1214/10-BA524
- Wood, S. N. (2010). Statistical inference for noisy nonlinear ecological dynamic systems. *Nature*. doi:10.1038/nature09319

Empirical moments and related models (see also `handoff.md` §7.1)
- Boustan, L. P., Kahn, M. E., Rhode, P. W. & Yanguas, M. L. (2020). The effect of natural disasters on economic activity in US counties: a century of data. *JUE*. doi:10.1016/j.jue.2020.103257
- Clò, S., David, F. & Segoni, S. (2024). The impact of hydrogeological events on firms: evidence from Italy. *JEEM*. doi:10.1016/j.jeem.2024.102942
- Fatica, S., Kátay, G. & Rancan, M. (2026). *J. Financial Stability*. doi:10.1016/j.jfs.2026.101566
- Gentili (2026). SSRN. doi:10.2139/ssrn.6217438
- Jia, R., Ma, X. & Xie, V. W. (2022). Expecting floods: firm entry, employment, and aggregate implications. NBER w30250. doi:10.3386/w30250
- Taberna, A., Filatova, T., Roventini, A. & Lamperti, F. (2022). Coping with increasing tides: evolving agglomeration dynamics and technological change under exacerbating hazards. *Ecol. Econ.* doi:10.1016/j.ecolecon.2022.107588
