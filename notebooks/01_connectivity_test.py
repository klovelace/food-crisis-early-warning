# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 01 · Can Databricks reach HDX HAPI?
# MAGIC Free Edition only allows outbound internet to a short list of trusted sites. This notebook decides the ingestion route:
# MAGIC - **Reachable** → run `02_ingest_hapi` here in Databricks.
# MAGIC - **Blocked** → run `src/ingest_local.py` on your laptop and upload `landing/` to the Volume.
# MAGIC
# MAGIC Store your HAPI app identifier as a secret if your workspace allows it; otherwise add it as a notebook parameter named `hapi_app_id` (View > Side panel > Parameters) (it isn't a password, but keep it out of Git).

# COMMAND ----------

import sys, os
sys.path.append(os.path.abspath("../src"))
from hapi_client import smoke_test

dbutils.widgets.text("hapi_app_id", "", "HAPI app identifier")
app_id = dbutils.widgets.get("hapi_app_id").strip()
if not app_id:
    dbutils.notebook.exit(
        "No HAPI app identifier yet. Open View > Side panel > Parameters, click 'Add parameter', "
        "name it hapi_app_id (exactly), paste your identifier as its value, then click Run all again."
    )

# COMMAND ----------

import socket
try:
    print("DNS:", socket.gethostbyname("hapi.humdata.org"))
except Exception as e:
    print("DNS lookup failed:", e)

ok, msg = smoke_test(app_id)
print(("REACHABLE  " if ok else "BLOCKED  ") + msg)
print("\nNext:", "run 02_ingest_hapi" if ok else "use src/ingest_local.py on your laptop, then upload landing/ to the Volume")
