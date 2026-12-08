# Open Food-Crisis Early Warning on Databricks

Forecasts which areas of 23 FEWS NET countries (East, Central, West and Southern Africa, Afghanistan, Yemen, Haiti and Guatemala; 410 admin-1 areas) will move into food crisis (IPC Phase 3+) 3–6 months ahead, using only open data, and checks every forecast against FEWS NET's own past projections. A personal portfolio project built end to end on Databricks Free Edition.

![Outlook now: watchlist map and top-risk areas](docs/dashboard_outlook.png)

## What it does

- **Lakehouse:** open data (CHIRPS rainfall, MODIS NDVI, ACLED conflict, WFP prices, IPC, FEWS NET) lands in a Unity Catalog Volume, flows through Auto Loader (bronze) and a Lakeflow declarative pipeline with data-quality rules (silver, gold), into leakage-tested features and labels.
- **Models:** onset models (will an area *not* in Phase 3+ be in it at the next FEWS NET analysis?) trained with a rolling-origin backtest, 2019–2025, every run in MLflow; the best model per horizon is registered in Unity Catalog.
- **Outputs:** a monthly top-10% **watchlist**, an AI/BI dashboard, a Genie space for plain-English questions, and a scheduled Job that refreshes everything on the 25th of each month.

## Results (out of sample, forecasts issued 2019–2025)

| Question | Answer |
|---|---|
| Does the model beat "no change" on every area? | **No.** Persistence wins on all rows (accuracy .865 vs .836 at 3 months): most areas stay in the phase they are in. The useful question is *onset*. |
| Can it rank where onsets will happen? | Onset PR-AUC **0.35** at 3 months and **0.33** at 6 months, about **3× the base rate** (0.11–0.12). Adding vegetation (NDVI) or the extra conflict and displacement signals below moves it by less than .01 (.345 to .350 at 3 months), while crisis in bordering areas (`src/admin1_neighbours.py`, .335) and El Niño / La Niña (`src/climate_indices.py`, .310) made it worse: honest null results. ENSO has had only a handful of events since 2015, so the model mostly learns which years were bad. |
| How often is the watchlist right? | Of areas on the top-10% watchlist, **38.2%** moved into Phase 3+ within 3 months (**3.4× chance**) and **36.5%** within 6 months (**3.0×**). |
| Does it work in a country it has never seen? | **Mostly.** With each country held out of training, PR-AUC drops from .35 to .29 and watchlist precision from 38% to 32%, still 2.5× the base rate ([notebook 13](notebooks/13_country_holdout.py)). |

### Fair head-to-head with FEWS NET ([notebook 12](notebooks/12_fair_backtest.py))

Same rows, same 3-month horizon, and each month the model may flag only as many areas as FEWS NET flagged (959 flags over 36 issue months, 7,949 onset-eligible rows, 828 onsets). 95% intervals from a block bootstrap over issue months.

| Scored against | Who | Precision | Recall | False alarms per hit |
|---|---|---|---|---|
| FEWS NET's own later analyses | FEWS NET projection | **.589** | **.682** | 0.70 |
| | Model, same budget | .341 | .395 | 1.93 |
| | difference (model − FEWS NET) | −.30 to −.18 | −.35 to −.22 | |
| | Both lists together (2× budget) | .427 | .774 | 1.34 |
| Independent IPC analyses (2021+, 1,233 shared rows, 103 onsets) | FEWS NET projection | .290 | .388 | 2.45 |
| | Model, same budget | .290 | .388 | 2.45 |
| | difference (model − FEWS NET) | −.05 to +.06 | −.06 to +.08 | |

- **On equal terms FEWS NET is clearly better** when graded on its own analyses, and the gap widened as the model went from four countries to 23 (precision .42 → .34). Reading both lists catches 77% of onsets instead of 68%, for twice the flags.
- **Against independent IPC analyses the two are level:** both catch the same 40 of 103 onsets with the same 138 flags (precision .29), and both 95% intervals include zero. With 23 countries the IPC sample is about four times larger than before (1,233 rows), and the tie held. Part of FEWS NET's edge may come from being graded on its own classifications.
- **Six months ahead there is nothing to compare with:** FEWS NET had no projection on file reaching *t + 6* in this benchmark. Earlier "model-only" counts (80 of 247 onsets) compared the model's 3–9-month watchlist with FEWS NET's 4-month projections; that is not a like-for-like test and is no longer quoted.

### Does it work in a country it has never seen? ([notebook 13](notebooks/13_country_holdout.py))

The 23 countries are split into 5 folds, mixed by region; each fold is left out of training in turn and predicted from the others (same rolling origin, same model). A second test leaves out a whole region at a time. Both are compared with the pooled model on identical rows.

| 3 months ahead (15,658 area-months, 1,768 onsets, base rate .113) | PR-AUC | Watchlist precision |
|---|---|---|
| Pooled (every country's past in training) | .350 | .382 |
| Country held out | .285 | .319 |
| Whole region held out | .293 | .321 |

- **Most of the skill transfers.** Not having a country's own history costs about a sixth of the PR-AUC; the held-out model is still 2.5× the base rate. The 6-month results are similar (.333 → .269).
- **Some countries need their own history:** Nigeria drops from .34 to .15 (base rate .04), Afghanistan from .22 to .18. Others hold up or improve slightly (Sudan .44 → .49, Ethiopia .31 → .31, Guatemala .42 → .46).
- **Region hold-out scores about the same as country hold-out** (.293 vs .285). Each region fold trains six separate models, so the two are not strictly comparable; read both as "most skill transfers", not as a ranking.

### What the conflict and displacement features added (four-country stage)

- **Name matching:** FEWS NET names were already fully matched. HDX HAPI files all former-SNNPR zones under one region code; the pipeline now re-assigns them to Central, South, South West Ethiopia and Sidama by zone name. It also revealed that **HAPI's ACLED series has zero events for every former-SNNPR zone, 2015–2026**, a source gap that only ACLED's own API could fill.
- **New signals:** IOM DTM displacement (via HAPI), violence against civilians, fatality escalation. **No gain:** PR-AUC .388 → .389 at 3 months and .383 → .365 at 6 months; the Tigray, Afar and Amhara onsets of 2020–22 were still missed (1 of 6 and 2 of 8 watchlisted, unchanged). With 23 countries the expanded features edge ahead at 3 months (.350 vs .345 for base + NDVI), so the registered 3-month model now uses them; the 6-month model stays base + NDVI. Both choices are within noise.

### Case studies

- **Kenya 2021 drought:** with four countries, the arid counties (Turkana, Mandera, Marsabit, Wajir, Garissa) were all on the watchlist 6–9 months ahead. With 23 countries competing for the same top-10% list, **Mandera** was still watchlisted 6–9 months ahead of three of its four 2021–22 onsets, but **Turkana dropped off** the list. A single global watchlist is harsher on countries whose risk is moderate by Sahel or Afghan standards.
- **Ethiopia 2021–22:** the conflict-driven onsets in Tigray, Afar and Amhara were **missed**. Rainfall, vegetation and lagged conflict counts do not see a war's sudden shocks to access and markets.

![Track record: fair head-to-head with FEWS NET (same rows, same alert budget, 3 months ahead), the gap with 95% intervals, who caught each onset, watchlist hit rate](docs/dashboard_track_record.png)

*Dashboard page 2 shows the notebook 12 comparison: FEWS NET is ahead when scored on its own later analyses, and level with the model when scored on independent IPC analyses.*

### Limits

- **Admin-1 only:** one label per region hides district-level crises; Phase 3+ means at least 20% of FEWS NET units in the region.
- **Labels are FEWS NET's own analyses:** the model learns to anticipate FEWS NET, not ground truth.
- **Conflict and access shocks** are poorly captured (see Ethiopia); adding displacement and conflict-escalation features did not change that, and HAPI's ACLED series is empty for the former SNNPR zones.
- **Burkina Faso:** its 2025 reform replaced 13 regions with 17, and FEWS NET still uses the old ones, so old regions are mapped to the new region holding their old capital (approximate). After the HDX and HAPI files were mapped from the old codes, the model watchlisted 3 of Burkina Faso's 17 onsets (it had none before). The four regions carved out in 2025 (Sirba, Soum, Tapoa, Sourou) and Mali's ten 2023 regions have no rainfall or conflict history of their own; they have 8–12 labelled months each.
- **Three old FEWS NET regions are left unmatched** because they were later split (Chad's Mayo-Kebbi and B.E.T. in 2011, Mauritania's Nouakchott to 2018).
- **Snapshots:** the FEWS NET, rainfall and NDVI histories are pulled by `notebooks/02b_snapshot_sources` (`src/*_snapshot.py`), only for files not already in the Volume.

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Open data"]
        HAPI["HDX HAPI<br/>IPC, WFP prices, ACLED"]
        HDX["HDX files<br/>CHIRPS rainfall, MODIS NDVI"]
        FN["FEWS NET<br/>Data Warehouse"]
        COD["OCHA COD<br/>admin-1 boundaries"]
    end
    subgraph Lakehouse["Databricks (Unity Catalog: early_warning)"]
        VOL[("Volume<br/>landing/")]
        BR["bronze<br/>Auto Loader"]
        SG["silver to gold<br/>Lakeflow pipeline<br/>+ data-quality rules"]
        CHK{{"leakage tests"}}
        ML["onset models<br/>MLflow + UC registry"]
        OUT["gold.risk_scores<br/>gold.backtest_*"]
        VIEWS["gold.dash_* views"]
    end
    subgraph Use["Outputs"]
        DASH["AI/BI dashboard"]
        GENIE["Genie space"]
    end
    HAPI --> VOL
    HDX --> VOL
    FN --> VOL
    VOL --> BR --> SG --> CHK --> ML --> OUT --> VIEWS
    COD --> VIEWS
    VIEWS --> DASH
    VIEWS --> GENIE
    JOB(["Monthly Job, 25th"]) -.-> BR
```

| Databricks feature | Where |
|---|---|
| Unity Catalog (catalog, schemas, Volume, model registry, column comments) | `00_setup`, `07_onset_models`, `09_dashboard_views` |
| Auto Loader | `03_bronze_autoloader` |
| Lakeflow declarative pipeline with expectations | `pipelines/silver_pipeline.py`, `pipelines/gold_pipeline.py` |
| MLflow tracking, Unity Catalog models | `06_models`, `07_onset_models` |
| Fair head-to-head backtest (matched budget, bootstrap, IPC labels) | `12_fair_backtest` |
| AI/BI dashboard, as code | `src/build_dashboard.py`, `10_deploy_dashboard` |
| Genie space with trusted SQL | `docs/DASHBOARD.md` section 2 |
| Jobs (serverless, scheduled), as code | `11_create_job` |

<p>
<img src="docs/genie_answer.png" alt="Genie answering: model-only onsets by country" width="49%">
<img src="docs/job_graph.png" alt="Monthly Job run: five tasks succeeded in 7 minutes" width="49%">
</p>

## Reproduce it

The steps below follow the build order (Day 1 to Day 9).

### Layout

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
notebooks/12_fair_backtest.py  fair head-to-head vs FEWS NET, independent IPC check, expansion ablation
data/admin1_centroids.csv     admin-1 centroids from OCHA COD boundaries (point-map fallback)
data/admin1_boundaries.csv    admin-1 polygons (WKT, ~1 km simplified) from OCHA COD boundaries (choropleth map)
docs/DASHBOARD.md             dashboard layout, Genie space instructions, monthly Job
landing/                      local raw files (git-ignored)
```

### Day 1 steps

1. Get a HAPI app identifier:
   `python src/ingest_local.py --make-id "early-warning-portfolio" <your email>`
2. In Databricks: create a **Git folder** from this repo (or import the files), then run `00_setup`.
   - If it reports falling back to `workspace`, set the `catalog` widget to `workspace` in the other notebooks.
3. Run `01_connectivity_test` with your app identifier as a notebook parameter named `hapi_app_id` (View > Side panel > Parameters > Add parameter).
   - **REACHABLE:** run `02_ingest_hapi`.
   - **BLOCKED:** on your laptop, run `$env:HAPI_APP_ID="<id>"` then `python src/ingest_local.py`, and upload `landing/*` to `/Volumes/<catalog>/bronze/landing/`.
4. Snapshot FEWS NET (public API, 2011 onward): `python src/fewsnet_snapshot.py`, then upload `landing/fewsnet/*.csv` to `/Volumes/<catalog>/bronze/landing/fewsnet/`.
5. Run `03_bronze_autoloader`. Check the IPC coverage table at the bottom.

### Day 3: silver pipeline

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

### Day 4–5: gold features and labels

`pipelines/gold_pipeline.py` runs in the same pipeline as silver and writes to the `gold` schema:

- `gold.features_admin1_month`: one row per admin-1 × issue month (2011 onward).
  - Features use only data dated at or before the issue month: the current FEWS NET status and its 12-month history, CHIRPS rainfall anomalies (1, 3, 6 and 12-month windows), ACLED conflict (3-month level and change vs. the prior year), WFP staple-price changes, and season.
  - Labels `y_3m` / `y_6m` come from FEWS NET's next *Current Situation* analysis dated on or after t+3 / t+6. `y_*_onset` keeps only areas not in Phase 3+ at issue time.
- `gold.fewsnet_benchmark`: FEWS NET's own projection for each label month, using only reports published by the issue month.

Steps:
1. Pull. Pipeline **Settings → Source code → add** `pipelines/gold_pipeline.py`, then **Save**, then **Run pipeline**.
2. Run `notebooks/05_gold_checks`. All leakage tests must print PASS. Then note the baselines: persistence (about 83% accuracy at 3 months locally) and FEWS NET's projections.

### Day 6: models (MLflow)

Run `notebooks/06_models` (Run all, about 5–10 minutes on serverless).
- **Rolling origin:** each test year 2019–2025 is predicted by a model trained only on labels known before that year began.
- **Models:** logistic regression, gradient boosting, and gradient boosting trained only on areas not yet in Phase 3+ (the onset case). The decision threshold is picked on the last training year, never on the test year.
- **MLflow:** results are logged to the experiment `/Users/<you>/early-warning-experiments` (open it under **Experiments**).
- **Output:** the notebook shows a head-to-head table against persistence and FEWS NET on the same rows, and saves `gold.backtest_predictions` for Day 8.

### Day 7: onset models, NDVI, registration

1. `python src/ndvi_snapshot.py`, then upload `landing/ndvi_hdx/*.csv` to `/Volumes/<catalog>/bronze/landing/ndvi_hdx/`.
2. Pull, run `03_bronze_autoloader` (creates `bronze.ndvi_hdx`), then run the pipeline (adds `silver.ndvi_admin1_month` and the NDVI features in gold).
3. Run `notebooks/07_onset_models`. It:
   - backtests onset models with and without NDVI (MLflow);
   - compares against FEWS NET at FEWS NET's own onset precision;
   - scores the hybrid forecast (persistence + onset alerts);
   - registers `gold.onset_model_3m` / `_6m` in Unity Catalog;
   - writes `gold.risk_scores` and `gold.backtest_onset`.

### Day 8: backtest vs FEWS NET

Run `notebooks/08_backtest_case_studies`. It covers:
- **Watchlist skill:** top 10% and 20% riskiest areas each month vs. chance and vs. FEWS NET. It also scores the model on FEWS NET's own rows, allowed the same number of flags.
- **Lead time:** for every real onset, how many months ahead the model watchlisted it and FEWS NET projected it.
- **Case studies:** Kenya 2021–22, Ethiopia 2021–22, Somalia 2021–23.

It writes `gold.backtest_events` for the dashboard.

### Day 9: dashboard, Genie, Job

Run `notebooks/09_dashboard_views`, then:
- `notebooks/10_deploy_dashboard` deploys the 2-page AI/BI dashboard from `dashboards/early_warning.lvdash.json` ("Outlook now" and "Track record");
- `notebooks/11_create_job` creates the monthly `early_warning_monthly` Job (pass the pipeline ID from its URL);
- the Genie space is set up by hand: tables, instructions and six trusted SQL queries are in [docs/DASHBOARD.md](docs/DASHBOARD.md).

## Data and attribution

All via [HDX HAPI](https://hapi.humdata.org):
- IPC food security
- WFP market prices
- WFP CHIRPS rainfall (UCSB Climate Hazards Center); full history from HDX subnational rainfall files
- WFP MODIS vegetation (NDVI), from HDX subnational NDVI files
- ACLED-derived conflict events (attribution required)
- COD administrative boundaries (OCHA; admin-1 centroids and simplified polygons in `data/`)

The benchmark is the FEWS NET Data Warehouse snapshot.

This project complements FEWS NET's field-based analysis; it does not replace it.
