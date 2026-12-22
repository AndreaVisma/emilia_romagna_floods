# emilia_romagna_floods

Natural disasters, migration and economic reallocation: an agent-based model of the 2023 (and 2024) Emilia-Romagna floods, calibrated on firm-level (AIDA) and population (ISTAT) data. See `handoff.md` for the project status and `model/NOTES.md` for the model design.

## Layout

```
config.py                       paths (DATA_DIR, override with env var ER_FLOODS_DATA_DIR)
data/
  reformat_data.py              AIDA export -> firm_characteristics.pkl + firms_panel.pkl
  calculate_new_exposures.py    firms x 2023 flood extent -> flooding_measures.pkl
  plot_trends.py                descriptive trends, flooded vs not
  download_public_data.py       ISTAT demography + boundaries, Copernicus EMS (public, no login)
  build_regions.py              municipalities -> 4 model regions (exposed/rest x rural/urban); firms -> region
  build_firm_moments.py         AIDA initial conditions + moments  -> derived/firm_moments.json
  build_population_moments.py   ISTAT quarterly migration moments -> derived/population_moments.json
model/
  params.py                     parameters, scenarios, Params.from_data()
  economy.py                    the ABM (NumPy arrays, one step = one quarter)
  moments.py                    model analogues of the data moments
  run.py                        run scenarios -> outputs/<name>/
  experiments.py                feedback-loop decomposition and tipping map
  concentration.py              market-structure measures (HHI, top shares, size classes)
  plots.py                      diagnostic plots and summary table
  NOTES.md                      design choices, calibration map, what is missing
tests/test_model.py             smoke tests (stability, flood response, stock-flow balance)
```

Data live outside the repo in `DATA_DIR` (default `C:\Data\economic\emilia_romagna`). **AIDA data are licensed and must never be committed**; `.gitignore` excludes data and outputs.

## How to run

```powershell
python -m pip install -r requirements.txt
```

Build the data (needs the AIDA files in `DATA_DIR`; the download step fetches about 600 MB):

```powershell
python data/download_public_data.py
python -I data/build_regions.py
python -I data/build_firm_moments.py
python -I data/build_population_moments.py
```

Run the model (4 ER regions plus the rest of Italy and abroad): three scenarios (baseline, May 2023 flood, 2023 + Sept 2024 floods) × 8 seeds, parameters set from the data moments:

```powershell
python -m model.run --seeds 8 --name default
```

Without data, or with parameter overrides:

```powershell
python -m model.run --no-data --seeds 4 --name nodata
python -m model.run --scenarios flood_2023 --set aid_share=0.0 --name no_aid
```

Outputs go to `outputs/<name>/`: `timeseries.parquet` (tidy: scenario, seed, quarter, region, variables), `summary.csv`, `moments.csv` (model vs data), `params.json` and `fig_*.png`.

Feedback-loop experiments: (a) direct damage only, (b) + migration, (c) + firm exit/entry/relocation, and the map of flood footprint × migration sensitivity:

```powershell
python -m model.experiments decompose --seeds 12 --workers 6
```

```powershell
python -m model.experiments tipping --seeds 8 --workers 6
```

Both `run` and `experiments` accept `--scale N` (N × firms and households; about 5× run time at N = 4) and write market-structure outputs (`concentration.csv`, `fig_concentration.png`; see `model/NOTES.md` §3a). `--set debug_balance=True` checks the stock-flow identity inside every step.

Each channel has a switch in `model/params.py` (`mig_within`, `mig_italy`, `mig_abroad`, `return_migration`, `immigration`, `risk_migration`, `firm_relocation`, `entry_responds`); `CHANNEL_SETS` bundles them.

Tests (about 1 min):

```powershell
python -m pytest tests -q
```
