# Open Food-Crisis Early Warning on Databricks: Two-Week Plan

**Goal:** a public, reproducible Databricks project that flags which East African areas are likely to move into food crisis (IPC Phase 3+) in the next 3–6 months. It's built entirely from open data and tested against FEWS NET's own past projections.

**Framing:** an open complement to FEWS NET for when coverage gaps appear. It doesn't replace FEWS NET's field analysts; it shows analysts where to look first.

**Scope (keep it fixed):** Somalia, Ethiopia, Kenya and South Sudan. Admin-1 (province or region), monthly, 2015 to the present.

---

## Do this first (Day 0, about 30 minutes)

1. **Snapshot FEWS NET data while it's still online.** From the FEWS NET Data Warehouse (fdw.fews.net), export for the 4 countries:
   - IPC-compatible phase classifications (current and projected), every period available;
   - any market price series.

   Save everything to `data/raw/fewsnet/`.
2. **Create a Databricks Free Edition account** (free, no cloud account needed).
3. **Register an HDX HAPI app identifier** (free; it's just a name and email, which you enter yourself).
4. **Register for ACLED** (free for non-commercial use; read the license terms).

## Data sources

| Layer | Source | Access | Cadence |
|---|---|---|---|
| Target: IPC phase by area | HDX HAPI, food-security endpoint (IPC) | API | Irregular, 1–3 analyses a year |
| Benchmark: FEWS NET projections | FEWS NET Data Warehouse snapshot | Download (Day 0) | About 3 a year |
| Rainfall (CHIRPS, WFP aggregation) | HDX HAPI, climate/rainfall | API, admin-2, every 10 days | Every 2 weeks |
| Food prices | HDX HAPI, food prices (WFP VAM) | API | Monthly |
| Conflict events | HDX HAPI, conflict events (ACLED-derived) | API | Monthly |
| Crop/vegetation stress (stretch) | EU JRC ASAP hotspots | Download | Monthly |
| Boundaries | HDX Common Operational Datasets (admin p-codes) | Download | Static |

HDX HAPI puts most of these behind one API keyed by the same admin codes, so ingestion and joining are much simpler.

## Known constraint: Databricks Free Edition

- Free Edition only allows outbound internet to a short, undocumented list of trusted sites, and HDX may not be on it.
- **Day 1 tests this.** If calling the API from Databricks fails, use the fallback: a small local Python script (`ingest_local.py`) pulls the APIs to CSV or Parquet, and you upload the files to a Unity Catalog Volume. This is still a legitimate design; describe it as "landing zone + Auto Loader."
- Other limits: serverless compute only, one 2X-Small SQL warehouse, 5 concurrent job tasks, and Python/SQL only (no R).

## Architecture (raw → clean → modeled layers)

```
Volume /landing  ──Auto Loader──▶  bronze.*  (raw, as received, with load timestamp)
                                    │  Lakeflow Declarative Pipeline + data-quality rules
                                    ▼
                                   silver.*  (cleaned; p-codes standardized; monthly by admin-1)
                                    │  feature notebooks
                                    ▼
                                   gold.features_admin1_month  ──▶ MLflow model ──▶ gold.risk_scores
                                   gold.backtest_results                          │
                                                                                  ▼
                                                     AI/BI dashboard (risk map) + Genie space
```

- **Unity Catalog:** a catalog `early_warning` with schemas `bronze`, `silver` and `gold`, table comments, and tags on columns that came from a licensed source (ACLED).
- **Data quality** (rules written into the pipeline):
  - every admin code exists in the boundary table;
  - prices are greater than 0 and within 5× the series median;
  - rainfall dates are in sequence with no gaps over 1 dekad (10-day period);
  - every IPC phase is between 1 and 5.

## Model

- **Unit:** admin-1 × month.
- **Main target:** whether the area is in IPC Phase 3+ at the next IPC or FEWS NET classification, 3 and 6 months ahead.
- **Features:**
  - rainfall anomaly against a 2001–2020 baseline: cumulative over the season, and the last 3 months;
  - staple price change month on month and year on year, and a price-spike flag (WFP ALPS-style);
  - conflict events and fatalities, last 3 and 6 months;
  - the area's last observed phase;
  - lean-season month;
  - country fixed effects.
- **Models logged in MLflow:**
  1. a "nothing changes" baseline (last phase carried forward);
  2. logistic regression;
  3. LightGBM.
- **Validation:** rolling-origin, training only on data before each cutoff year (no leakage from the future).
- **Metrics:**
  - recall on transitions into Phase 3+ (the cases that matter);
  - precision;
  - Brier score;
  - comparison against the baseline and against FEWS NET's own projections (from the snapshot).
- **Backup target if IPC data is too sparse** (decide by Day 4): predict staple-food price spikes 3 months ahead. The price data is dense and monthly, and spikes are a known leading indicator.

## Day-by-day (10 working days)

| Day | Work | Done when |
|---|---|---|
| 1 | Set up the workspace and Unity Catalog; test HDX access from a notebook; build the local ingestion fallback if needed. Load boundaries. | Boundaries in `silver.admin_boundaries`; ingestion route chosen |
| 2 | Bronze: land IPC, rainfall, prices, conflict and the FEWS NET snapshot through Auto Loader. | 5 bronze tables with row counts logged |
| 3 | Silver pipeline: standardize admin codes, fill dates out to monthly, expand IPC periods into monthly rows; add the data-quality rules. | Pipeline runs green; rule results visible |
| 4 | Explore the data: coverage by country and year, number of IPC transitions, missing values. **Decide on the target** (IPC vs. the price-spike backup). | Exploration notebook and a short write-up of what you decided and why |
| 5 | Build the gold feature table: rainfall anomalies, price features, conflict windows, labels with no future data leaking in. | `gold.features_admin1_month` with tests on leakage-sensitive joins |
| 6 | Models: baseline plus logistic regression, rolling-origin validation, all logged in MLflow. | Runs comparable in the MLflow UI |
| 7 | LightGBM and feature importance; register the best model; write `gold.risk_scores`. | Registered model; scores table |
| 8 | Backtest against FEWS NET projections: where did the open model agree, disagree, miss or catch something earlier? | `gold.backtest_results` and 3 case studies (e.g., Somalia 2022) |
| 9 | AI/BI dashboard (risk map, trend lines, how the model compares to FEWS NET) and a Genie space with sample questions; schedule the pipeline as a Job. | Dashboard shareable; Job scheduled |
| 10 | Package it: GitHub repo (notebooks exported as source, pipeline definition, README with architecture diagram), dashboard screenshots, a 2-minute walkthrough video, a LinkedIn post. | Public repo and post drafted |

**Buffer:** days 11–14 are slack for data problems. If you're ahead, add the JRC ASAP vegetation stress data, Databricks Asset Bundles for deployment, or a simple Databricks App.

## Risks

| Risk | Fallback |
|---|---|
| HDX blocked from Free Edition | Local ingestion script, upload to a Volume, then Auto Loader |
| IPC labels too sparse to model | Price-spike target (dense, monthly) |
| Admin boundaries changed over time (Ethiopia, South Sudan) | Work at admin-1 and use a crosswalk table; record the choice |
| FEWS NET data goes offline before you snapshot it | Benchmark against the baseline only; note it in the README |
| ACLED license limits | Use HDX's aggregated conflict counts and attribute ACLED |
