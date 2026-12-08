# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 15 · Watchlist allocation: one global list or a share per country?
# MAGIC Notebook 14 showed that a single global top-10% list catches 77–91% of onsets in Zimbabwe and Haiti but 3–10%
# MAGIC in Chad, Nigeria, Madagascar and Ethiopia: countries with many areas and moderate risk rarely reach the top.
# MAGIC This notebook keeps the **same model, the same predictions and the same number of flags per month** and changes
# MAGIC only how the flags are shared out (rules in `src/watchlist.py`, fixed in advance, nothing tuned):
# MAGIC
# MAGIC | Rule | How the month's K flags are shared |
# MAGIC |---|---|
# MAGIC | `global` | top K risks anywhere (current dashboard rule) |
# MAGIC | `by_size` | each country gets K × its share of eligible areas, filled from its own ranking |
# MAGIC | `by_expected` | each country gets K × its share of expected onsets (sum of risk scores) |
# MAGIC | `half_and_half` | half of K by country size, the other half to the highest remaining risks anywhere |
# MAGIC
# MAGIC Predictions use the strictest information rule from notebook 14 (every input 1 month late), the README headline.
# MAGIC Differences against `global` get 95% intervals from a block bootstrap over issue months.
# MAGIC
# MAGIC Output: `gold.watchlist_allocation` and `gold.watchlist_allocation_by_country`.

# COMMAND ----------

import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.append(os.path.abspath("../src"))
import ew_models as ew
import watchlist as wl
from countries import NAME

dbutils.widgets.text("catalog", "early_warning", "Catalog name")
catalog = dbutils.widgets.get("catalog")
spark.sql(f"USE CATALOG {catalog}")

TEST_YEARS = list(range(2019, 2026))
FEATURES = {"base": ew.BASE_FEATURES, "base+ndvi": ew.BASE_FEATURES + ew.NDVI_FEATURES,
            "expanded": ew.BASE_FEATURES + ew.CONFLICT_FEATURES + ew.IDP_FEATURES}
SEASON = ["month_sin", "month_cos"]

df = spark.table("gold.features_admin1_month").where("month >= '2015-01-01' AND cur_phase3plus IS NOT NULL").toPandas()
for c in ["month", "label_month_3m", "label_month_6m"]:
    df[c] = pd.to_datetime(df[c])
num_cols = sorted(set(ew.BASE_FEATURES + ew.NDVI_FEATURES + ew.CONFLICT_FEATURES + ew.IDP_FEATURES + ["cur_phase3plus"]))
df[num_cols] = df[num_cols].astype("float64")

pooled = spark.table("gold.backtest_onset_all").toPandas()
pr = (pooled.groupby(["horizon_months", "feature_set", "model"])[["y", "prob"]]
            .apply(lambda g: average_precision_score(g.y, g.prob)).rename("ap").reset_index())
best = pr[pr.feature_set.isin(FEATURES)].sort_values("ap").groupby("horizon_months").tail(1).set_index("horizon_months")
print("best per horizon:", best[["feature_set", "model", "ap"]].to_dict("index"))

# COMMAND ----------

# MAGIC %md ### Predictions (every input 1 month late, as in notebook 14)

# COMMAND ----------

def lag_features(d: pd.DataFrame, cols: list[str], k: int) -> pd.DataFrame:
    old = d[["admin1_code", "month"] + cols].copy()
    old["month"] = old["month"] + pd.DateOffset(months=k)
    out = d.drop(columns=cols).merge(old, on=["admin1_code", "month"], how="left")
    if "months_since_analysis" in cols:
        out["months_since_analysis"] = out["months_since_analysis"] + k
    return out


preds = {}
for h in sorted(best.index):
    fs, kind = best.loc[h, "feature_set"], best.loc[h, "model"]
    feats = FEATURES[fs]
    d = lag_features(df, [f for f in feats if f not in SEASON], 1)
    p = ew.backtest_onset(d, kind, h, feats, TEST_YEARS, precision_target=0.5).reset_index(drop=True)
    preds[h] = p
    print(h, fs, kind, "AP", round(average_precision_score(p.y, p.prob), 3), "rows", len(p))

# COMMAND ----------

# MAGIC %md ### Compare the rules

# COMMAND ----------

rows, per_country = [], []
for h, p in preds.items():
    flags = {r: wl.allocate(p, r) for r in wl.RULES}
    for r, f in flags.items():
        row = {"horizon_months": h, "rule": r, "description": wl.RULES[r], **wl.summarize(p, f)}
        for stat in ["precision", "recall"]:
            lo, hi = wl.boot_diff(p, f, flags["global"], stat) if r != "global" else (0.0, 0.0)
            row[f"{stat}_diff_lo"], row[f"{stat}_diff_hi"] = lo, hi
        rows.append(row)
        per_country.append(wl.by_country(p, f).assign(horizon_months=h, rule=r))
alloc = pd.DataFrame(rows)
display(alloc.drop(columns="description").round(3))

# COMMAND ----------

# MAGIC %md ### Recall by country under each rule (3 months)

# COMMAND ----------

pc = pd.concat(per_country, ignore_index=True)
pc["country"] = pc.country_code.map(NAME).fillna(pc.country_code)
display(pc[pc.horizon_months == 3].pivot_table(index=["country_code", "onset_rows"], columns="rule", values="recall")
          .reset_index().sort_values("global").round(2))

# COMMAND ----------

# MAGIC %md ### Save

# COMMAND ----------

(spark.createDataFrame(alloc).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.watchlist_allocation"))
spark.sql("COMMENT ON TABLE gold.watchlist_allocation IS 'Notebook 15: watchlist allocation rules at equal monthly "
          "budget; precision, recall, onset episodes, per-country recall spread, bootstrap intervals vs global'")
(spark.createDataFrame(pc).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.watchlist_allocation_by_country"))
spark.sql("COMMENT ON TABLE gold.watchlist_allocation_by_country IS 'Notebook 15: alerts, hits, precision and recall "
          "per country under each watchlist allocation rule'")
