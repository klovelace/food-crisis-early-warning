# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 00 · Setup: catalog, schemas, landing Volume
# MAGIC Creates the Unity Catalog structure for the project:
# MAGIC `<catalog>.bronze / silver / gold`, plus a Volume `bronze.landing` for raw files.
# MAGIC
# MAGIC Free Edition may not let you create a new catalog. If so, this falls back to the built-in `workspace` catalog.

# COMMAND ----------

dbutils.widgets.text("catalog", "early_warning", "Catalog name")
catalog = dbutils.widgets.get("catalog")

try:
    spark.sql(f"CREATE CATALOG IF NOT EXISTS {catalog} COMMENT 'Open food-crisis early warning (East Africa)'")
except Exception as e:
    print(f"Could not create catalog '{catalog}' ({type(e).__name__}); using 'workspace' instead.")
    catalog = "workspace"

spark.sql(f"USE CATALOG {catalog}")
for schema, comment in [
    ("bronze", "Raw data as received from sources, plus load metadata"),
    ("silver", "Cleaned, standardized, admin-1 x month"),
    ("gold", "Features, model scores, backtests"),
]:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {schema} COMMENT '{comment}'")

spark.sql("CREATE VOLUME IF NOT EXISTS bronze.landing COMMENT 'Raw files: HAPI JSONL, FEWS NET snapshot'")
spark.sql("CREATE VOLUME IF NOT EXISTS bronze.checkpoints COMMENT 'Auto Loader schemas and checkpoints'")

landing = f"/Volumes/{catalog}/bronze/landing"
for sub in ["ipc", "food_prices", "rainfall", "conflict", "admin1", "admin2", "fewsnet"]:
    dbutils.fs.mkdirs(f"{landing}/{sub}")

print(f"Ready. Catalog: {catalog}\nLanding: {landing}")
display(spark.sql("SHOW SCHEMAS"))
