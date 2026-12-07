# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 02 · Ingest HDX HAPI → landing Volume (only if 01 says REACHABLE)
# MAGIC Writes `landing/<dataset>/<ISO3>.jsonl`, exactly like `src/ingest_local.py`, so everything downstream is the same either way.

# COMMAND ----------

import sys, os, json
from datetime import datetime, timezone
sys.path.append(os.path.abspath("../src"))
from hapi_client import COUNTRIES, DATASETS, fetch

dbutils.widgets.text("catalog", "early_warning", "Catalog name")
dbutils.widgets.text("hapi_app_id", "", "HAPI app identifier")
dbutils.widgets.text("datasets", "all", "Datasets (comma-separated, or all)")
catalog = dbutils.widgets.get("catalog")
want = dbutils.widgets.get("datasets").strip()
datasets = list(DATASETS) if want in ("", "all") else [d.strip() for d in want.split(",")]
assert set(datasets) <= set(DATASETS), f"unknown dataset in {datasets}; choose from {list(DATASETS)}"
app_id = dbutils.widgets.get("hapi_app_id").strip()
if not app_id:
    dbutils.notebook.exit(
        "No HAPI app identifier yet. Open View > Side panel > Parameters, click 'Add parameter', "
        "name it hapi_app_id (exactly), paste your identifier as its value, then click Run all again."
    )
landing = f"/Volumes/{catalog}/bronze/landing"

# COMMAND ----------

stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
summary = []
for ds in datasets:
    os.makedirs(f"{landing}/{ds}", exist_ok=True)
    for iso3 in COUNTRIES:
        path = f"{landing}/{ds}/{iso3}.jsonl"
        n = 0
        with open(path, "w", encoding="utf-8") as f:   # Volumes support normal file I/O
            for rec in fetch(ds, iso3, app_id):
                rec["_ingested_at"] = stamp
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
        summary.append((ds, iso3, n))
        print(f"{ds:12s} {iso3}: {n:,}")

display(spark.createDataFrame(summary, "dataset string, country string, rows long"))