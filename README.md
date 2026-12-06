# Open Food-Crisis Early Warning (East Africa) on Databricks

Forecasts which areas of Somalia, Ethiopia, Kenya and South Sudan will move into food crisis (IPC Phase 3+) 3–6 months ahead, using only open data. The forecasts are checked against FEWS NET's own past projections.

> Status: Day 3, silver pipeline. See [PLAN.md](PLAN.md) for the two-week plan.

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
pipelines/silver_pipeline.py  Lakeflow Declarative Pipeline: bronze -> silver (admin-1 x period), with data-quality rules
notebooks/04_silver_checks.py unmatched names, table sizes, label coverage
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

## Data and attribution

All via [HDX HAPI](https://hapi.humdata.org):
- IPC food security
- WFP market prices
- WFP CHIRPS rainfall (UCSB Climate Hazards Center)
- ACLED-derived conflict events (attribution required)
- COD administrative boundaries

The benchmark is the FEWS NET Data Warehouse snapshot.

This project complements FEWS NET's field-based analysis; it does not replace it.
