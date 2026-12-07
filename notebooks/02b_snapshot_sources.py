# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 02b · Snapshot FEWS NET, CHIRPS rainfall and MODIS NDVI into the landing Volume
# MAGIC The same code as `src/fewsnet_snapshot.py`, `src/rainfall_snapshot.py` and `src/ndvi_snapshot.py`, run inside
# MAGIC Databricks so nothing has to be uploaded from a laptop. Countries come from `src/countries.py`.
# MAGIC
# MAGIC **Only missing files are written by default.** Auto Loader (notebook 03) loads each file once and ignores a file
# MAGIC that is overwritten in place, so refreshing an existing country needs a new file name, not an overwrite.

# COMMAND ----------

import os
import sys
import time

sys.path.append(os.path.abspath("../src"))
import fewsnet_snapshot
import ndvi_snapshot
import rainfall_snapshot
from countries import COUNTRIES

dbutils.widgets.text("catalog", "early_warning", "Catalog name")
dbutils.widgets.text("countries", "all", "ISO3 codes (comma-separated, or all)")
dbutils.widgets.dropdown("sources", "all", ["all", "fewsnet", "rainfall", "ndvi"], "Sources")
catalog = dbutils.widgets.get("catalog")
want = dbutils.widgets.get("countries").strip().upper()
pick = [(cc, v[0]) for cc, v in COUNTRIES.items() if want in ("", "ALL") or v[0] in want.split(",")]
src = dbutils.widgets.get("sources")
landing = f"/Volumes/{catalog}/bronze/landing"

JOBS = {
    "fewsnet": (lambda cc, iso3: fewsnet_snapshot.snapshot(cc, f"{landing}/fewsnet"),
                lambda cc, iso3: f"{landing}/fewsnet/fewsnet_ipc_{cc}.csv"),
    "rainfall": (lambda cc, iso3: rainfall_snapshot.snapshot(iso3, f"{landing}/rainfall_hdx"),
                 lambda cc, iso3: f"{landing}/rainfall_hdx/rainfall_{iso3}.csv"),
    "ndvi": (lambda cc, iso3: ndvi_snapshot.snapshot(iso3, f"{landing}/ndvi_hdx"),
             lambda cc, iso3: f"{landing}/ndvi_hdx/ndvi_{iso3}.csv"),
}
print(f"{len(pick)} countries:", ", ".join(i for _, i in pick))

# COMMAND ----------

summary = []
for name, (run, path) in JOBS.items():
    if src not in ("all", name):
        continue
    for cc, iso3 in pick:
        target = path(cc, iso3)
        if os.path.exists(target):
            summary.append((name, iso3, "exists", None, 0.0))
            continue
        t0 = time.time()
        try:
            n = run(cc, iso3)
            status = "written"
        except Exception as e:  # noqa: BLE001 - record and carry on with the other countries
            if os.path.exists(target):
                os.remove(target)   # never leave a half-written file for Auto Loader to pick up
            n, status = None, f"failed: {type(e).__name__}: {str(e)[:150]}"
        summary.append((name, iso3, status, n, round(time.time() - t0, 1)))
        print(f"{name:8s} {iso3}: {status} {n if n is not None else ''}")

display(spark.createDataFrame(summary, "source string, country string, status string, rows long, seconds double"))