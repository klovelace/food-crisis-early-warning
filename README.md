# Open Food-Crisis Early Warning (East Africa) on Databricks

Forecasts which areas of Somalia, Ethiopia, Kenya and South Sudan will move into food crisis (IPC Phase 3+) 3–6 months ahead, using only open data. The forecasts are checked against FEWS NET's own past projections.

> Status: Day 9, dashboard and Genie. See [PLAN.md](PLAN.md) for the two-week plan.

## Layout

```
src/hapi_client.py            HDX HAPI v2 client (standard library only; shared by laptop and notebooks)
src/ingest_local.py           fallback: pull data on your laptop -> landing/
notebooks/00_setup.py         catalog, bronze/silver/gold schemas, landing + checkpoint Volumes
notebooks/01_connectivity_test.py   can Free Edition reach HAPI? decides the ingestion route
notebooks/02_ingest_hapi.py   in-Databricks ingestion (only if 01 says reachable)
notebooks/03_bronze_autoloader.py   Auto Loader: landing -> bronze Delta tables, coverage check
src/fewsnet_snapshot.py       FEWS NET Data Warehouse snapshot (public API) -> landing/fewsnet/
src/rainfall_snapshot.py      full CHIRPS rainfall history per district from HDX -> landing/rainfall_hdx/
src/ndvi_snapshot.py          MODIS vegetation (NDVI) history per district from HDX -> landing/ndvi_hdx/
src/ew_models.py              shared modelling helpers (rolling-origin onset backtest, thresholds, scores)
src/admin1_boundaries.py      simplified admin-1 polygons from OCHA COD (HDX) -> data/admin1_boundaries.csv
src/build_dashboard.py        AI/BI dashboard as code -> dashboards/early_warning.lvdash.json
pipelines/silver_pipeline.py  Lakeflow Declarative Pipeline: bronze -> silver (admin-1 x period), with data-quality rules
notebooks/04_silver_checks.py unmatched names, table sizes, label coverage
pipelines/gold_pipeline.py    silver -> gold: features + labels (no leakage) and the FEWS NET benchmark
notebooks/05_gold_checks.py   leakage tests, label balance, feature completeness, baselines
notebooks/06_models.py        rolling-origin backtest (2019-2025), logreg + gradient boosting, MLflow, vs FEWS NET
notebooks/07_onset_models.py  onset models, NDVI test, hybrid forecast, Unity Catalog registration, risk scores
notebooks/08_backtest_case_studies.py  watchlist skill, lead time per onset vs FEWS NET, case studies
notebooks/09_dashboard_views.py  documented gold.dash_* views for the AI/BI dashboard and Genie
notebooks/10_deploy_dashboard.py push dashboards/early_warning.lvdash.json to the workspace and publish
notebooks/11_create_job.py    monthly refresh Job as code (6 serverless tasks, 25th of each month)
data/admin1_centroids.csv     admin-1 centroids from OCHA COD boundaries (point-map fallback)
data/admin1_boundaries.csv    admin-1 polygons (WKT, ~1 km simplified) from OCHA COD boundaries (choropleth map)
docs/DASHBOARD.md             dashboard layout, Genie space instructions, monthly Job
landing/                      local raw files (git-ignored)
```

## Day 1 steps

1. Get a HAPI app identifier:
   `python src/ingest_local.py --make-id "early-warning-portfolio" <your email>`
2. In Databricks: create a **Git folder** from this repo (or import the files), then run `00_setup`.
   - If it reports falling back to `workspace`, set the `catalog` widget to `workspace` in the other notebooks.
3. Run `01_connectivity_test` with your app identifier as a notebook parameter named `hapi_app_id` (View > Side panel > Parameters > Add parameter).
   - **REACHABLE:** run `02_ingest_hapi`.
   - **BLOCKED:** on your laptop, run `$env:HAPI_APP_ID="<id>"` then `python src/ingest_local.py`, and upload `landing/*` to `/Volumes/<catalog>/bronze/landing/`.
4. Snapshot FEWS NET (public API, 2011 onward): `python src/fewsnet_snapshot.py`, then upload `landing/fewsnet/*.csv` to `/Volumes/<catalog>/bronze/landing/fewsnet/`.
5. Run `03_bronze_autoloader`. Check the IPC coverage table at the bottom.

## Day 3: silver pipeline

Labels come from FEWS NET's history (2011 onward). HAPI's IPC data only starts in 2021, so it serves as a second check. An admin-1 area counts as **Phase 3+** when at least 20% of its FEWS NET units are classified Phase 3 or worse. Kenya is used from 2016, when FEWS NET switched from old provinces to counties.

1. In the Git folder, pull the latest.
   - Rainfall history: HAPI only serves recent rainfall, so run `python src/rainfall_snapshot.py` (HDX CHIRPS, 2010 onward), upload `landing/rainfall_hdx/*.csv` to `/Volumes/<catalog>/bronze/landing/rainfall_hdx/`, and re-run `03_bronze_autoloader`.
2. **Jobs & Pipelines → Create → ETL pipeline** (Lakeflow Declarative Pipeline):
   - Name: `silver_early_warning`, serverless.
   - Source code: `pipelines/silver_pipeline.py` (add existing file).
   - Default catalog: your catalog; default schema: `silver`.
   - Settings → Configuration: add `catalog` = your catalog name.
3. Click **Start**. The pipeline graph shows each table and its data-quality results.
4. Run `notebooks/04_silver_checks`. If table 1 lists unmatched FEWS NET names, add them to `NAME_OVERRIDES` in the pipeline file, push, pull, and start the pipeline again.

## Day 4–5: gold features and labels

`pipelines/gold_pipeline.py` runs in the same pipeline as silver and writes to the `gold` schema:

- `gold.features_admin1_month`: one row per admin-1 × issue month (2011 onward).
  - Features use only data dated at or before the issue month: the current FEWS NET status and its 12-month history, CHIRPS rainfall anomalies (1, 3, 6 and 12-month windows), ACLED conflict (3-month level and change vs. the prior year), WFP staple-price changes, and season.
  - Labels `y_3m` / `y_6m` come from FEWS NET's next *Current Situation* analysis dated on or after t+3 / t+6. `y_*_onset` keeps only areas not in Phase 3+ at issue time.
- `gold.fewsnet_benchmark`: FEWS NET's own projection for each label month, using only reports published by the issue month.

Steps:
1. Pull. Pipeline **Settings → Source code → add** `pipelines/gold_pipeline.py`, then **Save**, then **Run pipeline**.
2. Run `notebooks/05_gold_checks`. All leakage tests must print PASS. Then note the baselines: persistence (about 83% accuracy at 3 months locally) and FEWS NET's projections.

## Day 6: models (MLflow)

Run `notebooks/06_models` (Run all, about 5–10 minutes on serverless).
- **Rolling origin:** each test year 2019–2025 is predicted by a model trained only on labels known before that year began.
- **Models:** logistic regression, gradient boosting, and gradient boosting trained only on areas not yet in Phase 3+ (the onset case). The decision threshold is picked on the last training year, never on the test year.
- **MLflow:** results are logged to the experiment `/Users/<you>/early-warning-experiments` (open it under **Experiments**).
- **Output:** the notebook shows a head-to-head table against persistence and FEWS NET on the same rows, and saves `gold.backtest_predictions` for Day 8.

## Day 7: onset models, NDVI, registration

1. `python src/ndvi_snapshot.py`, then upload `landing/ndvi_hdx/*.csv` to `/Volumes/<catalog>/bronze/landing/ndvi_hdx/`.
2. Pull, run `03_bronze_autoloader` (creates `bronze.ndvi_hdx`), then run the pipeline (adds `silver.ndvi_admin1_month` and the NDVI features in gold).
3. Run `notebooks/07_onset_models`. It:
   - backtests onset models with and without NDVI (MLflow);
   - compares against FEWS NET at FEWS NET's own onset precision;
   - scores the hybrid forecast (persistence + onset alerts);
   - registers `gold.onset_model_3m` / `_6m` in Unity Catalog;
   - writes `gold.risk_scores` and `gold.backtest_onset`.

## Day 8: backtest vs FEWS NET

Run `notebooks/08_backtest_case_studies`. It covers:
- **Watchlist skill:** top 10% and 20% riskiest areas each month vs. chance and vs. FEWS NET. It also scores the model on FEWS NET's own rows, allowed the same number of flags.
- **Lead time:** for every real onset, how many months ahead the model watchlisted it and FEWS NET projected it.
- **Case studies:** Kenya 2021–22, Ethiopia 2021–22, Somalia 2021–23.

It writes `gold.backtest_events` for the dashboard.

## Day 9: dashboard, Genie, Job

Run `notebooks/09_dashboard_views`, then follow [docs/DASHBOARD.md](docs/DASHBOARD.md) to build:
- a 2-page AI/BI dashboard ("Outlook now" map and "Track record");
- a Genie space with instructions and sample questions;
- the monthly `early_warning_monthly` Job.

## Data and attribution

All via [HDX HAPI](https://hapi.humdata.org):
- IPC food security
- WFP market prices
- WFP CHIRPS rainfall (UCSB Climate Hazards Center); full history from HDX subnational rainfall files
- WFP MODIS vegetation (NDVI), from HDX subnational NDVI files
- ACLED-derived conflict events (attribution required)
- COD administrative boundaries (OCHA; admin-1 centroids in `data/`)

The benchmark is the FEWS NET Data Warehouse snapshot.

This project complements FEWS NET's field-based analysis; it does not replace it.
