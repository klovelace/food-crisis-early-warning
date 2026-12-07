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
| In Phase 3+ now | Counter | `risk_map`, value = SUM(`in_phase3plus_now`) |
| Watchlist: 3 months | Counter | `risk_map`, value = SUM(`on_watchlist_3m`) |
| Watchlist: 6 months | Counter | `risk_map`, value = SUM(`on_watchlist_6m`) |
| Map | **Choropleth** | `risk_map`: geometry = `geometry`; color = `outlook` (colors below); tooltip = `area`, `onset_risk_3m`, `onset_risk_6m`, `rain_3m_anomaly_pct`, `vegetation_anomaly_pct`. If spatial SQL is unavailable (`geometry` is null), use a **Point map** on latitude/longitude with the same color and no size. |
| Top-risk areas | Table | `risk_map`, filter `watchlist_rank_6m` ≤ 15, sort ascending; columns: `watchlist_rank_6m`, `country`, `area`, `outlook`, `onset_risk_6m`, `onset_risk_3m`, `rain_3m_anomaly_pct`, `vegetation_anomaly_pct` (narrow the rank column so all fit) |
| Text box | Text | "Watchlist = the 10% of areas not yet in IPC Phase 3+ with the highest model risk of being in Phase 3+ at FEWS NET's analysis about 3 or 6 months out. In the 2019–2025 backtest, about 4 in 10 watchlisted areas really moved into Phase 3+ (3× chance). Open data only (CHIRPS, MODIS NDVI, ACLED, WFP prices). It complements FEWS NET and does not replace it." |

**Outlook colors** (set per value in the widget's color settings). Watchlist colors are purple on purpose, so they are never read as an IPC phase:

| `outlook` | Color |
|---|---|
| 1 In Phase 3+ now | `#E67800` (IPC Phase 3 orange) |
| 2 Watchlist: 3 months | `#6A3D9A` (dark purple) |
| 3 Watchlist: 6 months | `#B9A3D6` (light purple) |
| 4 Not on watchlist | `#E0E0E0` (light grey) |

An area on both lists shows as "3 months", the nearer and more certain warning.

Global filter: **country** (applies to `risk_map`, `area_history`, `onsets`), titled "Country".

### Page 2: "Track record 2019–2025"
| Widget | Type | Settings |
|---|---|---|
| Who warned first, by country | **Bar, horizontal, 100% stacked** | `onsets`: y = `country`, x = COUNT, color = `first_warning` (colors below; sort by value so 1 → 6 runs left to right) |
| When both warned: who was earlier | Bar | `onsets`, filter `who_warned` = `both`: x = `head_start_months` (−9 to 9), y = COUNT, color = `first_warning`. Title note: "right of 0 = model warned earlier" |
| Lead-time matrix | **Heatmap** | `onsets`: x = `fewsnet_lead_or_0`, y = `model_lead_or_0`, color = COUNT. Subtitle: "Months of warning before each onset; 0 = never warned. Above the diagonal = model earlier." |
| Watchlist hit rate | Bar, horizontal | `skill`: y = `watchlist`, x = `hit_rate` (format %, axis title "Hit rate"), color = `horizon_months` |
| Area drill-down | Line | `area_history`: x = `month`; y = `share_units_phase3plus` and `onset_risk_6m` (same 0–1 scale, axis title "Share / probability"); filter = `area` |
| Onset list | Table | `onsets`: `country`, `area`, `onset_month`, `first_warning`, `model_lead_months`, `fewsnet_lead_months` |

**Who-warned colors** (diverging: model side blue, FEWS NET side orange):

| `first_warning` | Color |
|---|---|
| 1 Model only | `#08519C` |
| 2 Both, model first | `#6BAED6` |
| 3 Both, same month | `#BDBDBD` |
| 4 Both, FEWS NET first | `#FDAE6B` |
| 5 FEWS NET only | `#D94801` |
| 6 Neither | `#525252` |

Page filter: **area**, applied to `area_history` only (filters act on whole datasets, so applying it to `onsets` would shrink the country charts to one area). Keep the tile to a single row. Default it to `Turkana` for the Kenya 2021 story.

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
