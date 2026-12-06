# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 04 · Silver checks (run after the silver pipeline)
# MAGIC 1. Unmatched FEWS NET names (should be empty; otherwise add to `NAME_OVERRIDES` in `pipelines/silver_pipeline.py`)
# MAGIC 2. Row counts and date ranges for every silver table
# MAGIC 3. Label coverage: area-periods and transitions into Phase 3+ by country and year

# COMMAND ----------

dbutils.widgets.text("catalog", "early_warning", "Catalog name")
catalog = dbutils.widgets.get("catalog")
spark.sql(f"USE CATALOG {catalog}")

# COMMAND ----------

# MAGIC %md ### 1 · Unmatched FEWS NET admin-1 names

# COMMAND ----------

display(spark.sql("SELECT * FROM silver.fewsnet_unmatched ORDER BY location_code, rows DESC"))
display(spark.sql("SELECT location_code, admin1_code, admin1_name, admin1_norm FROM silver.admin1 ORDER BY 1, 3"))

# COMMAND ----------

# MAGIC %md ### 2 · Silver table sizes

# COMMAND ----------

checks = {
    "fewsnet_admin1": "period_start", "ipc_admin1": "period_start",
    "rainfall_admin1_month": "month", "prices_admin1_month": "month", "conflict_admin1_month": "month",
}
rows = []
for t, d in checks.items():
    r = spark.sql(f"""SELECT count(*) n, count(DISTINCT admin1_code) areas, min({d}) first, max({d}) last
                     FROM silver.{t}""").first()
    rows.append((t, r.n, r.areas, str(r.first), str(r.last)))
display(spark.createDataFrame(rows, "table string, rows long, admin1_areas long, first string, last string"))

# COMMAND ----------

# MAGIC %md ### 3 · Label coverage (FEWS NET current situation)

# COMMAND ----------

display(spark.sql("""
WITH cur AS (
  SELECT location_code, admin1_code, period_start, phase3plus,
         lag(phase3plus) OVER (PARTITION BY admin1_code ORDER BY period_start) AS prev
  FROM silver.fewsnet_admin1 WHERE scenario = 'current'
)
SELECT location_code, year(period_start) AS yr,
       count(*) AS area_periods,
       round(avg(CAST(phase3plus AS INT)), 2) AS share_phase3plus,
       sum(CASE WHEN prev = false AND phase3plus THEN 1 ELSE 0 END) AS transitions_into_3plus
FROM cur GROUP BY ALL ORDER BY location_code, yr
"""))
