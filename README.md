# Open Food-Crisis Early Warning (East Africa) on Databricks

Forecasts which areas of Somalia, Ethiopia, Kenya and South Sudan will move into food crisis (IPC Phase 3+) 3–6 months ahead, using only open data. The forecasts are checked against FEWS NET's own past projections.

> Status: Day 1, ingestion. See [PLAN.md](PLAN.md) for the two-week plan.

## Layout

```
src/hapi_client.py            HDX HAPI v2 client (standard library only; shared by laptop and notebooks)
src/ingest_local.py           fallback: pull data on your laptop -> landing/
notebooks/00_setup.py         catalog, bronze/silver/gold schemas, landing + checkpoint Volumes
notebooks/01_connectivity_test.py   can Free Edition reach HAPI? decides the ingestion route
notebooks/02_ingest_hapi.py   in-Databricks ingestion (only if 01 says reachable)
notebooks/03_bronze_autoloader.py   Auto Loader: landing -> bronze Delta tables, coverage check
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

## Data and attribution

All via [HDX HAPI](https://hapi.humdata.org):
- IPC food security
- WFP market prices
- WFP CHIRPS rainfall (UCSB Climate Hazards Center)
- ACLED-derived conflict events (attribution required)
- COD administrative boundaries

The benchmark is the FEWS NET Data Warehouse snapshot.

This project complements FEWS NET's field-based analysis; it does not replace it.
