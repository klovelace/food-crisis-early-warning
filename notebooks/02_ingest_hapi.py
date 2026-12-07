# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 02 · Ingest HDX HAPI → landing Volume (only if 01 says REACHABLE)
# MAGIC Writes `landing/<dataset>/<ISO3>.jsonl`, exactly like `src/ingest_local.py`, so everything downstream is the same either way.
# MAGIC Countries come from `src/countries.py`. By default only **missing** files are written: Auto Loader ignores files
# MAGIC overwritten in place, so set `overwrite` = yes only before rebuilding bronze from scratch.

# COMMAND ----------

import sys, os, json, shutil
from datetime import datetime, timezone
sys.path.append(os.path.abspath("../src"))
from hapi_client import COUNTRIES, DATASETS, fetch

dbutils.widgets.text("catalog", "early_warning", "Catalog name")
dbutils.widgets.text("hapi_app_id", "", "HAPI app identifier")
dbutils.widgets.text("datasets", "all", "Datasets (comma-separated, or all)")
dbutils.widgets.text("countries", "all", "ISO3 codes (comma-separated, or all)")
dbutils.widgets.dropdown("overwrite", "no", ["no", "yes"], "Overwrite existing files")
catalog = dbutils.widgets.get("catalog")
want = dbutils.widgets.get("datasets").strip()
datasets = list(DATASETS) if want in ("", "all") else [d.strip() for d in want.split(",")]
assert set(datasets) <= set(DATASETS), f"unknown dataset in {datasets}; choose from {list(DATASETS)}"
want_c = dbutils.widgets.get("countries").strip().upper()
countries = COUNTRIES if want_c in ("", "ALL") else [c.strip() for c in want_c.split(",")]
overwrite = dbutils.widgets.get("overwrite") == "yes"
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
    for iso3 in countries:
        path = f"{landing}/{ds}/{iso3}.jsonl"
        if os.path.exists(path) and not overwrite:
            continue
        n, tmp = 0, f"/tmp/{ds}_{iso3}.jsonl"
        # write locally first, then copy: a failed fetch never leaves a partial file in the landing Volume
        with open(tmp, "w", encoding="utf-8") as f:
            for rec in fetch(ds, iso3, app_id):
                rec["_ingested_at"] = stamp
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
        if n:   # HAPI has no rows for this country and dataset: write nothing
            shutil.copyfile(tmp, path)
        os.remove(tmp)
        summary.append((ds, iso3, n))
        print(f"{ds:12s} {iso3}: {n:,}")

display(spark.createDataFrame(summary, "dataset string, country string, rows long"))