# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 03 · Bronze: Auto Loader from the landing Volume into Delta tables
# MAGIC One bronze table per dataset, stored as received, plus `_source_file` and `_loaded_at`.
# MAGIC Uses `availableNow`, so it processes any new files and stops. Rerun safely: files already loaded are skipped.
# MAGIC
# MAGIC Day 3 moves the bronze → silver logic into a Lakeflow Declarative Pipeline; this notebook gets data in today.

# COMMAND ----------

from pyspark.sql import functions as F

dbutils.widgets.text("catalog", "early_warning")
catalog = dbutils.widgets.get("catalog")
spark.sql(f"USE CATALOG {catalog}")
landing = f"/Volumes/{catalog}/bronze/landing"
ckpt = f"/Volumes/{catalog}/bronze/checkpoints"

JSON_DATASETS = ["ipc", "food_prices", "rainfall", "conflict", "admin1", "admin2"]

def load_json(ds: str):
    stream = (
        spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "json")
        .option("cloudFiles.schemaLocation", f"{ckpt}/{ds}/schema")
        .option("cloudFiles.inferColumnTypes", "true")
        .load(f"{landing}/{ds}")
        .withColumn("_source_file", F.col("_metadata.file_path"))
        .withColumn("_loaded_at", F.current_timestamp())
    )
    q = (
        stream.writeStream
        .option("checkpointLocation", f"{ckpt}/{ds}/checkpoint")
        .option("mergeSchema", "true")
        .trigger(availableNow=True)
        .toTable(f"bronze.{ds}")
    )
    q.awaitTermination()

for ds in JSON_DATASETS:
    load_json(ds)
    print(f"bronze.{ds}: {spark.table(f'bronze.{ds}').count():,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ### FEWS NET snapshot (Day 0 download)
# MAGIC Put the CSV exports from the FEWS NET Data Warehouse in `landing/fewsnet/`. Loaded as raw text columns; Day 3 cleans them up.

# COMMAND ----------

fews_files = dbutils.fs.ls(f"{landing}/fewsnet")
if fews_files:
    (spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "csv")
        .option("header", "true")
        .option("cloudFiles.schemaLocation", f"{ckpt}/fewsnet/schema")
        .load(f"{landing}/fewsnet")
        .withColumn("_source_file", F.col("_metadata.file_path"))
        .withColumn("_loaded_at", F.current_timestamp())
        .writeStream.option("checkpointLocation", f"{ckpt}/fewsnet/checkpoint")
        .trigger(availableNow=True).toTable("bronze.fewsnet_raw")
    ).awaitTermination()
    print(f"bronze.fewsnet_raw: {spark.table('bronze.fewsnet_raw').count():,} rows")
else:
    print("No FEWS NET files yet - skipping.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Rainfall history (HDX, 2010 onward)
# MAGIC HAPI only serves recent rainfall, so the full district history comes from `src/rainfall_snapshot.py`.
# MAGIC Put its CSVs in `landing/rainfall_hdx/`.

# COMMAND ----------

try:
    rain_files = dbutils.fs.ls(f"{landing}/rainfall_hdx")
except Exception:
    rain_files = []
if rain_files:
    (spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "csv")
        .option("header", "true")
        .option("cloudFiles.schemaLocation", f"{ckpt}/rainfall_hdx/schema")
        .load(f"{landing}/rainfall_hdx")
        .withColumn("_source_file", F.col("_metadata.file_path"))
        .withColumn("_loaded_at", F.current_timestamp())
        .writeStream.option("checkpointLocation", f"{ckpt}/rainfall_hdx/checkpoint")
        .trigger(availableNow=True).toTable("bronze.rainfall_hdx")
    ).awaitTermination()
    spark.sql("COMMENT ON TABLE bronze.rainfall_hdx IS "
              "'WFP CHIRPS rainfall indicators per admin-2 dekad, from HDX (CC BY; UCSB Climate Hazards Center)'")
    print(f"bronze.rainfall_hdx: {spark.table('bronze.rainfall_hdx').count():,} rows")
else:
    print("No rainfall_hdx files yet - skipping.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Quick look: coverage by country and year
# MAGIC This is the first sign of whether IPC data is too sparse (the Day 4 decision).

# COMMAND ----------

display(spark.sql("""
  SELECT location_code, year(reference_period_start) AS yr, ipc_type,
         count(*) AS rows, count(DISTINCT admin1_code) AS admin1_areas
  FROM bronze.ipc
  GROUP BY ALL ORDER BY location_code, yr, ipc_type
"""))

# COMMAND ----------

for ds in JSON_DATASETS:
    spark.sql(f"COMMENT ON TABLE bronze.{ds} IS 'HDX HAPI v2 {ds}, raw. Loaded by Auto Loader from landing/{ds}.'")
spark.sql("ALTER TABLE bronze.conflict SET TAGS ('license' = 'ACLED via HDX HAPI - attribution required')")
