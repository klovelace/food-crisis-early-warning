# Day 9: dashboard, Genie space, scheduled Job

Run `notebooks/09_dashboard_views` first. It creates the documented `gold.dash_*` views used below.

## 1. AI/BI dashboard: "East Africa food-crisis early warning (open data)"

**Dashboards → Create dashboard.** Name it `East Africa food-crisis early warning`.

### Data tab: add 4 datasets
In each case, choose **Add data source** and pick the view:

| Dataset name | Source |
|---|---|
| `risk_map` | `early_warning.gold.dash_risk_map` |
| `area_history` | `early_warning.gold.dash_area_history` |
| `skill` | `early_warning.gold.dash_watchlist_skill` |
| `onsets` | `early_warning.gold.dash_onset_events` |

### Page 1: "Outlook now"
| Widget | Type | Settings |
|---|---|---|
| Areas in Phase 3+ now | Counter | `risk_map`, value = SUM(`in_phase3plus_now`) |
| Onset alerts (6 months) | Counter | `risk_map`, value = COUNT where `outlook` = `onset alert (6 months)` (add a filter on the widget) |
| Map | **Point map** | `risk_map`: latitude, longitude; color = `outlook`; size = `onset_risk_6m`; tooltip = `area`, `onset_risk_6m`, `rain_3m_anomaly_pct`, `vegetation_anomaly_pct` |
| Top-risk areas | Table | `risk_map`, filter `watchlist_rank_6m` ≤ 15, sort ascending; columns: `watchlist_rank_6m`, `country`, `area`, `onset_risk_6m`, `onset_risk_3m`, `rain_3m_anomaly_pct`, `vegetation_anomaly_pct` |
| Text box | Text | "Probability that an area *not yet* in IPC Phase 3+ will be at FEWS NET's next analysis. Open data only (CHIRPS, MODIS NDVI, ACLED, WFP prices). It complements FEWS NET and does not replace it." |

Global filter: **country** (applies to `risk_map`, `area_history`, `onsets`).

### Page 2: "Track record 2019–2025"
| Widget | Type | Settings |
|---|---|---|
| Watchlist hit rate | Table or bar | `skill`: `watchlist` × `hit_rate`, split by `horizon_months` |
| Who warned first | Stacked bar | `onsets`: x = `country`, y = COUNT, color = `who_warned` |
| Lead time | Histogram / bar | `onsets`: x = `model_lead_months`, y = COUNT (filter `who_warned` ≠ `neither`) |
| Area drill-down | Line | `area_history`: x = `month`; y = `share_units_phase3plus` and `onset_risk_6m` (same 0–1 scale); filter = `area` |
| Onset list | Table | `onsets`: `country`, `area`, `onset_month`, `who_warned`, `model_lead_months`, `fewsnet_lead_months` |

Page filter: **area**, applied to `area_history`. Default it to `Turkana` for the Kenya 2021 story.

Then **Publish** and **Share → Anyone in my account**. Take screenshots of both pages for the README.

## 2. Genie space: "Ask the early-warning data"

**Genie → New.** Add the tables:
- `gold.dash_risk_map`
- `gold.dash_area_history`
- `gold.dash_watchlist_skill`
- `gold.dash_onset_events`
- `gold.backtest_onset`

**General instructions** (paste):
> This space holds an open-data food-crisis early-warning model for Somalia (SOM), Ethiopia (ETH), Kenya (KEN) and South Sudan (SSD), at admin-1 level and by month.
>
> **Definitions**
> - "Onset" means an area not in IPC Phase 3+ that is in Phase 3+ at the next FEWS NET analysis.
> - "Phase 3+" means at least 20% of FEWS NET units in the area are classified Phase 3 or worse.
> - Risk columns are probabilities (0–1).
> - The watchlist is the top 10% of areas by 6-month onset risk each month.
>
> **Rules**
> - Backtest results are out of sample, 2019–2025.
> - Always mention that the model complements FEWS NET and does not replace it.
> - Use country names, not codes, in answers.

**Sample questions:**
1. Which 10 areas have the highest 6-month onset risk right now?
2. How many onsets did the model catch that FEWS NET never projected, by country?
3. What was the median lead time for the model vs FEWS NET in Kenya?
4. Show Turkana's onset risk and Phase 3+ share by month in 2020–2022.
5. What share of watchlisted areas really moved into Phase 3+ at 3 vs 6 months?
6. Which areas are dry (rainfall under 80% of average) but not yet in Phase 3+?

Test each question once. When an answer is right, save its SQL as a **trusted query**.

## 3. Scheduled Job (monthly refresh)

**Jobs & Pipelines → Create → Job**, named `early_warning_monthly`. Add these tasks in order, each depending on the one before:

| # | Task | Type | Source |
|---|---|---|---|
| 1 | `ingest_hapi` | Notebook | `notebooks/02_ingest_hapi` (parameter `hapi_app_id`) |
| 2 | `bronze` | Notebook | `notebooks/03_bronze_autoloader` |
| 3 | `silver_gold` | Pipeline | `silver_early_warning` |
| 4 | `gold_checks` | Notebook | `notebooks/05_gold_checks` (fails the job if a leakage test fails) |
| 5 | `score` | Notebook | `notebooks/07_onset_models` |
| 6 | `views` | Notebook | `notebooks/09_dashboard_views` |

- Compute: serverless.
- Schedule: monthly, on the 25th (CHIRPS and NDVI for the month are out by then).
- Notifications: email on failure.

**Known limit:** the FEWS NET, rainfall and NDVI snapshots are still refreshed from a laptop (`src/*_snapshot.py`, then upload). Moving them into task 1 is a buffer-day item.
