# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 05 · Gold checks (run after the pipeline)
# MAGIC 1. **Leakage tests**: these must all pass before any modelling
# MAGIC 2. Label balance and onsets by country (training window 2015 onward)
# MAGIC 3. Feature completeness
# MAGIC 4. Baselines to beat: persistence, and FEWS NET's own projections

# COMMAND ----------

from pyspark.sql import functions as F

dbutils.widgets.text("catalog", "early_warning", "Catalog name")
catalog = dbutils.widgets.get("catalog")
spark.sql(f"USE CATALOG {catalog}")
f = spark.table("gold.features_admin1_month")
b = spark.table("gold.fewsnet_benchmark")

# COMMAND ----------

# MAGIC %md ### 1 · Leakage tests

# COMMAND ----------

tests = {
    "label analysis dated after issue month (3m)": f.where("label_month_3m <= month").count(),
    "label analysis dated after issue month (6m)": f.where("label_month_6m <= month").count(),
    "one row per area × month": f.groupBy("admin1_code", "month").count().where("count > 1").count(),
    "current state never newer than issue month": f.where("months_since_analysis < 0").count(),
    "benchmark uses only reports published by issue month": b.where("bench_reporting_month > month").count(),
    "benchmark label matches features label":
        b.where("horizon_months = 3").alias("b")
         .join(f.alias("f"), ["admin1_code", "month"])
         .where("b.y <> f.y_3m OR b.label_month <> f.label_month_3m").count(),
}
for name, bad in tests.items():
    print(("PASS" if bad == 0 else "FAIL"), f"{name}: {bad} bad rows")
assert all(v == 0 for v in tests.values()), "Leakage test failed: fix before modelling"

# COMMAND ----------

# MAGIC %md ### 2 · Labels and onsets (2015 onward)

# COMMAND ----------

display(spark.sql("""
SELECT location_code,
       count(y_3m) AS labeled_rows_3m, round(avg(y_3m), 2) AS pos_rate_3m,
       sum(y_3m_onset) AS onset_rows_3m, sum(y_6m_onset) AS onset_rows_6m
FROM gold.features_admin1_month WHERE month >= '2015-01-01'
GROUP BY ALL ORDER BY 1
"""))

# COMMAND ----------

# MAGIC %md ### 3 · Feature completeness (share non-null, labeled rows 2015 onward)

# COMMAND ----------

feats = ["cur_phase3plus", "cur_share_phase3plus", "cur_phase3plus_share_12m", "rain_1m_anom", "rain_3m_anom",
         "rain_6m_anom_mean", "rain_12m_anom_min3m", "conflict_events_3m_log", "conflict_events_3m_vs_prior12m",
         "price_yoy", "price_mom_3m_mean"]
lab = f.where("month >= '2015-01-01' AND y_3m IS NOT NULL")
display(lab.groupBy("location_code")
        .agg(*[F.round(F.avg(F.col(c).isNotNull().cast("int")), 2).alias(c) for c in feats],
             F.round(F.avg("has_price_data"), 2).alias("has_price_data"),
             F.round(F.avg("conflict_is_national"), 2).alias("conflict_is_national"))
        .orderBy("location_code"))

# COMMAND ----------

# MAGIC %md ### 4 · Baselines to beat (2015 onward)
# MAGIC - **Persistence:** "the next analysis = today's status".
# MAGIC - **FEWS NET:** its own near/medium-term projection, using only reports published by the issue month.
# MAGIC   FEWS NET projects about 8 months past its analysis, so at 6 months it rarely covers the label month.
# MAGIC   That gap is where an open model can add something.
# MAGIC - `same_rows` compares persistence on exactly the rows FEWS NET covered (the fair head-to-head).

# COMMAND ----------

display(spark.sql("""
WITH f AS (
  SELECT h.horizon_months, location_code, admin1_code, month, cur_phase3plus,
         CASE h.horizon_months WHEN 3 THEN y_3m ELSE y_6m END AS y
  FROM gold.features_admin1_month CROSS JOIN (SELECT explode(array(3, 6)) AS horizon_months) h
  WHERE month >= '2015-01-01'
),
j AS (
  SELECT f.*, b.bench_phase3plus FROM f LEFT JOIN gold.fewsnet_benchmark b
    USING (admin1_code, month, horizon_months)
  WHERE f.y IS NOT NULL AND f.cur_phase3plus IS NOT NULL
),
scored AS (
  SELECT horizon_months, 'persistence (all rows)' AS baseline, cur_phase3plus AS pred, y FROM j
  UNION ALL
  SELECT horizon_months, 'persistence (same rows as FEWS NET)', cur_phase3plus, y FROM j WHERE bench_phase3plus IS NOT NULL
  UNION ALL
  SELECT horizon_months, 'FEWS NET projection', bench_phase3plus, y FROM j WHERE bench_phase3plus IS NOT NULL
  UNION ALL
  SELECT horizon_months, 'persistence: onset rows only', cur_phase3plus, y FROM j WHERE cur_phase3plus = 0
  UNION ALL
  SELECT horizon_months, 'FEWS NET: onset rows only', bench_phase3plus, y FROM j
   WHERE cur_phase3plus = 0 AND bench_phase3plus IS NOT NULL
)
SELECT horizon_months, baseline, count(*) AS n, sum(y) AS positives,
       round(avg(CAST(pred = y AS INT)), 3) AS accuracy,
       round(sum(pred * y) / nullif(sum(y), 0), 3) AS recall_phase3plus,
       round(sum(pred * y) / nullif(sum(pred), 0), 3) AS precision_phase3plus
FROM scored GROUP BY ALL ORDER BY horizon_months, baseline
"""))
