# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 09 · Dashboard and Genie views
# MAGIC Curated, documented views in `gold` for the AI/BI dashboard and the Genie space. Column comments matter:
# MAGIC Genie reads them to understand the data. See `docs/DASHBOARD.md` for building the dashboard, the Genie space,
# MAGIC and the scheduled Job.
# MAGIC
# MAGIC | View | Grain | Dashboard use |
# MAGIC |---|---|---|
# MAGIC | `gold.admin1_centroids` (table) | admin-1 | map coordinates (COD boundaries, OCHA) |
# MAGIC | `gold.admin1_boundaries` (table) | admin-1 | simplified polygons for the choropleth (COD boundaries, OCHA) |
# MAGIC | `gold.dash_risk_map` | admin-1, latest month | map + "top risk now" table |
# MAGIC | `gold.dash_area_shapes` | admin-1 | polygons (GEOMETRY) for map layers |
# MAGIC | `gold.dash_area_history` | admin-1 × month (2019+) | risk vs. what happened, per area |
# MAGIC | `gold.dash_watchlist_skill` | horizon × watchlist size | headline skill tiles |
# MAGIC | `gold.dash_onset_events` | onset event | lead-time table and "model only" catches |

# COMMAND ----------

import os
import sys

import pandas as pd

sys.path.append(os.path.abspath("../src"))
from countries import REGION, sql_case

dbutils.widgets.text("catalog", "early_warning", "Catalog name")
catalog = dbutils.widgets.get("catalog")
spark.sql(f"USE CATALOG {catalog}")

COUNTRY_NAME = sql_case("{col}")              # names from src/countries.py
REGION_NAME = sql_case("{col}", REGION)
WATCHLIST_SHARE = 0.10   # same definition as notebook 08: top 10% of areas not yet in Phase 3+

cent = pd.read_csv(os.path.abspath("../data/admin1_centroids.csv"))
(spark.createDataFrame(cent).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.admin1_centroids"))
spark.sql("COMMENT ON TABLE gold.admin1_centroids IS "
          "'Admin-1 centroids (lat/lon) and area from OCHA COD administrative boundaries; for maps'")
print(f"gold.admin1_centroids: {len(cent)} areas")

# simplified admin-1 polygons (OCHA COD, built by src/admin1_boundaries.py) for the choropleth map
shapes = pd.read_csv(os.path.abspath("../data/admin1_boundaries.csv"))
(spark.createDataFrame(shapes).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.admin1_boundaries"))
spark.sql("COMMENT ON TABLE gold.admin1_boundaries IS "
          "'Admin-1 polygons (WKT, WGS84, simplified ~1 km) from OCHA COD administrative boundaries; for maps'")
try:
    spark.sql("SELECT st_geomfromwkt('POINT (0 0)', 4326)").collect()
    GEOM = "st_geomfromwkt(b.geometry_wkt, 4326)"
except Exception as e:   # spatial SQL not available on this compute: keep the point map
    print("spatial SQL unavailable, map falls back to centroids:", str(e)[:120])
    GEOM = "CAST(NULL AS STRING)"
print(f"gold.admin1_boundaries: {len(shapes)} areas; geometry via {GEOM.split('(')[0]}")

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW gold.dash_risk_map (
  country COMMENT 'Country name',
  country_code COMMENT 'ISO3 country code',
  region COMMENT 'Region: East Africa, Central Africa, West Africa and Sahel, Southern Africa, Central America and Caribbean, Asia and Middle East',
  admin1_code COMMENT 'Admin-1 p-code (OCHA COD)',
  area COMMENT 'Admin-1 area name (region, state or county)',
  issue_month COMMENT 'Month the forecast was issued (latest month with data)',
  latitude COMMENT 'Area centroid latitude',
  longitude COMMENT 'Area centroid longitude',
  in_phase3plus_now COMMENT '1 if FEWS NET currently classifies the area in IPC Phase 3+ (at least 20% of units), else 0',
  onset_risk_3m COMMENT 'Model probability that an area not yet in Phase 3+ will be in Phase 3+ at the next FEWS NET analysis about 3 months out; null if already in Phase 3+',
  onset_risk_6m COMMENT 'Same as onset_risk_3m but about 6 months out',
  watchlist_rank_3m COMMENT 'Rank by 3-month onset risk among areas not yet in Phase 3+ (1 = highest risk)',
  watchlist_rank_6m COMMENT 'Rank by 6-month onset risk among areas not yet in Phase 3+ (1 = highest risk)',
  on_watchlist_3m COMMENT '1 if in the top 10% of areas not yet in Phase 3+ by 3-month onset risk (the backtested watchlist)',
  on_watchlist_6m COMMENT '1 if in the top 10% of areas not yet in Phase 3+ by 6-month onset risk',
  outlook COMMENT 'Map category: 1 In Phase 3+ now; 2 Watchlist: 3 months (top 10% by 3-month risk); 3 Watchlist: 6 months (top 10% by 6-month risk, not on the 3-month list); 4 Not on watchlist',
  rain_3m_anomaly_pct COMMENT 'Rainfall over the last 3 months as % of the long-term average (100 = normal, <80 = dry)',
  vegetation_anomaly_pct COMMENT 'NDVI vegetation as % of the long-term average (100 = normal)',
  conflict_events_3m_log COMMENT 'log(1 + conflict events in the last 3 months), ACLED via HDX HAPI'
) COMMENT 'Latest forecast per admin-1 area with map shapes and the top-10% watchlist. Open-data model; complements FEWS NET.'
AS WITH ranked AS (
  SELECT r.*,
         CASE WHEN onset_risk_3m IS NOT NULL THEN row_number() OVER (ORDER BY onset_risk_3m DESC NULLS LAST) END AS rk3,
         CASE WHEN onset_risk_6m IS NOT NULL THEN row_number() OVER (ORDER BY onset_risk_6m DESC NULLS LAST) END AS rk6,
         count(onset_risk_3m) OVER () AS n3, count(onset_risk_6m) OVER () AS n6
  FROM gold.risk_scores r
), flagged AS (
  SELECT *, CAST(rk3 / n3 <= {WATCHLIST_SHARE} AS INT) AS w3, CAST(rk6 / n6 <= {WATCHLIST_SHARE} AS INT) AS w6
  FROM ranked
)
SELECT {COUNTRY_NAME.format(col='r.location_code')}, r.location_code, {REGION_NAME.format(col='r.location_code')}, r.admin1_code, r.admin1_name, r.month,
       c.center_lat, c.center_lon,
       CAST(r.cur_phase3plus AS INT), r.onset_risk_3m, r.onset_risk_6m, r.rk3, r.rk6,
       coalesce(r.w3, 0), coalesce(r.w6, 0),
       CASE WHEN r.cur_phase3plus = 1 THEN '1 In Phase 3+ now'
            WHEN r.w3 = 1 THEN '2 Watchlist: 3 months'
            WHEN r.w6 = 1 THEN '3 Watchlist: 6 months'
            ELSE '4 Not on watchlist' END,
       r.rain_3m_anom, r.ndvi_anom, r.conflict_events_3m_log
FROM flagged r
LEFT JOIN gold.admin1_centroids c USING (admin1_code)
""")

# polygons in their own view: with a GEOMETRY column in dash_risk_map, every dashboard widget on it failed
spark.sql(f"""
CREATE OR REPLACE VIEW gold.dash_area_shapes (
  admin1_code COMMENT 'Admin-1 p-code (OCHA COD); joins to dash_risk_map',
  area COMMENT 'Admin-1 area name',
  geometry COMMENT 'Area polygon (GEOMETRY, WGS84, simplified ~1 km) from OCHA COD boundaries'
) COMMENT 'Admin-1 polygons for map layers (OCHA COD boundaries)'
AS SELECT b.admin1_code, b.admin1_name, {GEOM} FROM gold.admin1_boundaries b
""")

spark.sql(f"""
CREATE OR REPLACE VIEW gold.dash_area_history (
  country COMMENT 'Country name',
  admin1_code COMMENT 'Admin-1 p-code',
  area COMMENT 'Admin-1 area name',
  month COMMENT 'Issue month',
  share_units_phase3plus COMMENT 'What happened: share of FEWS NET units in the area classified IPC Phase 3+ at the latest analysis (0-1)',
  in_phase3plus COMMENT 'What happened: 1 if the area was in Phase 3+ (share >= 0.2)',
  onset_risk_6m COMMENT 'Out-of-sample model risk (backtest) that the area moves into Phase 3+ about 6 months later; null when already in Phase 3+',
  onset_risk_3m COMMENT 'Out-of-sample model risk about 3 months later',
  fewsnet_projected_phase3plus_6m COMMENT 'FEWS NET projection, published by this month, for the label month about 6 months out (1/0; null = no projection)',
  rain_3m_anomaly_pct COMMENT 'Rainfall last 3 months, % of average',
  vegetation_anomaly_pct COMMENT 'NDVI, % of average',
  conflict_events_3m_log COMMENT 'log(1 + conflict events, last 3 months)'
) COMMENT 'Per area and month (2019 onward): what happened vs. what the out-of-sample model and FEWS NET said'
AS SELECT {COUNTRY_NAME.format(col='f.location_code')}, f.admin1_code, f.admin1_name, f.month, f.cur_share_phase3plus,
          CAST(f.cur_phase3plus AS INT), b6.prob, b3.prob, b6.bench_phase3plus,
          f.rain_3m_anom, f.ndvi_anom, f.conflict_events_3m_log
FROM gold.features_admin1_month f
LEFT JOIN (SELECT * FROM gold.backtest_onset WHERE horizon_months = 6) b6 USING (admin1_code, month)
LEFT JOIN (SELECT * FROM gold.backtest_onset WHERE horizon_months = 3) b3 USING (admin1_code, month)
WHERE f.month >= '2019-01-01'
""")

spark.sql("""
CREATE OR REPLACE VIEW gold.dash_watchlist_skill (
  horizon_months COMMENT 'Forecast horizon (3 or 6 months)',
  watchlist COMMENT 'Top 10% or top 20% riskiest areas each month (among areas not yet in Phase 3+), or chance',
  flagged COMMENT 'Area-months on the watchlist, 2019-2025',
  hit_rate COMMENT 'Share of watchlisted areas that really moved into Phase 3+ (precision)',
  onsets_caught COMMENT 'Share of all onsets that were on the watchlist (recall)',
  lift_vs_chance COMMENT 'hit_rate divided by the base onset rate'
) COMMENT 'Headline backtest skill of the monthly watchlist, out of sample 2019-2025'
AS WITH r AS (
  -- same cut as notebook 08: rank within month (ties broken by order), as a share of that month's eligible areas
  SELECT horizon_months, y,
         row_number() OVER (PARTITION BY horizon_months, month ORDER BY prob DESC)
           / count(*) OVER (PARTITION BY horizon_months, month) AS pr
  FROM gold.backtest_onset
), base AS (SELECT horizon_months, avg(y) AS rate, sum(y) AS onsets FROM r GROUP BY horizon_months)
SELECT r.horizon_months, w.name, count_if(r.pr <= w.cut), avg(CASE WHEN r.pr <= w.cut THEN y END),
       sum(CASE WHEN r.pr <= w.cut THEN y ELSE 0 END) / max(b.onsets),
       avg(CASE WHEN r.pr <= w.cut THEN y END) / max(b.rate)
FROM r CROSS JOIN (SELECT 'top 10%' AS name, 0.10 AS cut UNION ALL SELECT 'top 20%', 0.20
                   UNION ALL SELECT 'chance (everyone)', 1.01) w
JOIN base b USING (horizon_months)
GROUP BY r.horizon_months, w.name
""")

spark.sql(f"""
CREATE OR REPLACE VIEW gold.dash_onset_events (
  country COMMENT 'Country name',
  admin1_code COMMENT 'Admin-1 p-code',
  area COMMENT 'Admin-1 area name',
  onset_month COMMENT 'FEWS NET analysis month at which the area was first found in Phase 3+ (onset)',
  model_lead_months COMMENT 'How many months before the onset the model first put the area on its top-10% watchlist (null = never)',
  fewsnet_lead_months COMMENT 'How many months before the onset FEWS NET first projected Phase 3+ (null = never)',
  model_lead_or_0 COMMENT 'model_lead_months with 0 meaning the model never warned (for heatmaps)',
  fewsnet_lead_or_0 COMMENT 'fewsnet_lead_months with 0 meaning FEWS NET never warned (for heatmaps)',
  head_start_months COMMENT 'Model lead minus FEWS NET lead, counting "never warned" as 0 months; positive = model warned earlier; null when neither warned',
  fewsnet_had_projection COMMENT '1 if FEWS NET had any projection covering this onset month',
  who_warned COMMENT 'model only, FEWS NET only, both, or neither',
  first_warning COMMENT 'Who warned first: 1 Model only; 2 Both, model first; 3 Both, same month; 4 Both, FEWS NET first; 5 FEWS NET only; 6 Neither',
  max_model_risk COMMENT 'Highest model onset probability before the onset'
) COMMENT 'Every real onset into IPC Phase 3+ 2019-2025 and who warned first: open model vs FEWS NET'
AS SELECT {COUNTRY_NAME.format(col='location_code')}, admin1_code, admin1_name, label_month,
          model_lead_months, fewsnet_lead_months,
          coalesce(model_lead_months, 0), coalesce(fewsnet_lead_months, 0),
          CASE WHEN coalesce(model_lead_months, fewsnet_lead_months) IS NOT NULL
               THEN coalesce(model_lead_months, 0) - coalesce(fewsnet_lead_months, 0) END,
          CAST(fewsnet_rows IS NOT NULL AS INT),
          CASE WHEN model_lead_months IS NOT NULL AND fewsnet_lead_months IS NULL THEN 'model only'
               WHEN model_lead_months IS NULL AND fewsnet_lead_months IS NOT NULL THEN 'FEWS NET only'
               WHEN model_lead_months IS NOT NULL THEN 'both' ELSE 'neither' END,
          CASE WHEN model_lead_months IS NOT NULL AND fewsnet_lead_months IS NULL THEN '1 Model only'
               WHEN model_lead_months > fewsnet_lead_months THEN '2 Both, model first'
               WHEN model_lead_months = fewsnet_lead_months THEN '3 Both, same month'
               WHEN model_lead_months < fewsnet_lead_months THEN '4 Both, FEWS NET first'
               WHEN fewsnet_lead_months IS NOT NULL THEN '5 FEWS NET only'
               ELSE '6 Neither' END,
          max_prob
FROM gold.backtest_events
""")

# COMMAND ----------

# MAGIC %md ### Quick check

# COMMAND ----------

for v in ["dash_risk_map", "dash_area_history", "dash_watchlist_skill", "dash_onset_events"]:
    print(f"gold.{v}: {spark.table(f'gold.{v}').count():,} rows")
display(spark.sql("SELECT * FROM gold.dash_watchlist_skill ORDER BY horizon_months, watchlist"))
display(spark.sql("SELECT who_warned, count(*) AS onsets FROM gold.dash_onset_events GROUP BY ALL ORDER BY 2 DESC"))
display(spark.sql("SELECT outlook, count(*) AS areas FROM gold.dash_risk_map GROUP BY ALL ORDER BY 1"))
display(spark.sql("""SELECT country, area, outlook, round(onset_risk_3m, 2) AS risk_3m, round(onset_risk_6m, 2) AS risk_6m,
                            watchlist_rank_3m, watchlist_rank_6m
                     FROM gold.dash_risk_map WHERE watchlist_rank_6m <= 10 OR watchlist_rank_3m <= 10
                     ORDER BY watchlist_rank_6m"""))
display(spark.sql("SELECT first_warning, count(*) AS onsets FROM gold.dash_onset_events GROUP BY ALL ORDER BY 1"))
missing = spark.sql("SELECT area FROM gold.dash_risk_map WHERE latitude IS NULL").toPandas()
print("areas without map coordinates:", list(missing.area) or "none")
no_shape = spark.sql("SELECT r.area FROM gold.dash_risk_map r LEFT JOIN gold.dash_area_shapes s USING (admin1_code) "
                     "WHERE s.geometry IS NULL").toPandas()
print("areas without a map shape:", list(no_shape.area) or "none")