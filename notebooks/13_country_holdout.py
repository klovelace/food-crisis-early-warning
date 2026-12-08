# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 13 · Country hold-out: does the model work in a country it has never seen?
# MAGIC Notebooks 07, 08 and 12 test on future years, but every country's past is in training. Filling gaps means
# MAGIC forecasting where there is no history to learn from, so this notebook holds whole countries out.
# MAGIC
# MAGIC 1. **Rotating country folds.** The countries are split into 5 folds, mixed by region. Each fold is held out
# MAGIC    in turn: train on the other countries (rolling origin, as in 07), predict the held-out ones. Every country is
# MAGIC    held out exactly once.
# MAGIC 2. **Region hold-out (harder).** Hold out a whole region at a time, so no neighbour's history is in training.
# MAGIC 3. **Compare on identical rows** with the pooled model from notebook 07, which did see each country's earlier
# MAGIC    years: PR-AUC, lift over the base rate, and precision of a top-10% monthly watchlist.
# MAGIC
# MAGIC Model and features per horizon: the best pooled configuration from 07 (`gold.backtest_onset_all`).
# MAGIC Output: `gold.holdout_backtest` (per country) and `gold.backtest_onset_holdout` (predictions).

# COMMAND ----------

import os
import sys

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.append(os.path.abspath("../src"))
import ew_models as ew
from countries import NAME, REGION

dbutils.widgets.text("catalog", "early_warning", "Catalog name")
catalog = dbutils.widgets.get("catalog")
spark.sql(f"USE CATALOG {catalog}")

TEST_YEARS = list(range(2019, 2026))
N_FOLDS = 5
SEED = 7
FEATURES = {"base": ew.BASE_FEATURES, "base+ndvi": ew.BASE_FEATURES + ew.NDVI_FEATURES,
            "expanded": ew.BASE_FEATURES + ew.CONFLICT_FEATURES + ew.IDP_FEATURES,
            "base+neighbours": ew.BASE_FEATURES + ew.NEIGHBOUR_FEATURES,
            "base+climate": ew.BASE_FEATURES + ew.CLIMATE_FEATURES}

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/early-warning-experiments")

df = spark.table("gold.features_admin1_month").where("month >= '2015-01-01' AND cur_phase3plus IS NOT NULL").toPandas()
for c in ["month", "label_month_3m", "label_month_6m"]:
    df[c] = pd.to_datetime(df[c])
num_cols = sorted(set(ew.BASE_FEATURES + ew.NDVI_FEATURES + ew.CONFLICT_FEATURES + ew.IDP_FEATURES + ["cur_phase3plus"]))
df[num_cols] = df[num_cols].astype("float64")
df = ew.add_neighbour_features(df, pd.read_csv(os.path.abspath("../data/admin1_neighbours.csv")))
df = ew.add_climate_features(df, pd.read_csv(os.path.abspath("../data/climate_indices.csv")), REGION)

pooled = spark.table("gold.backtest_onset_all").toPandas()
pooled["month"] = pd.to_datetime(pooled["month"])
pr = (pooled.groupby(["horizon_months", "feature_set", "model"])[["y", "prob"]]
            .apply(lambda g: average_precision_score(g.y, g.prob)).rename("pr_auc").reset_index())
best = pr.loc[pr.groupby("horizon_months").pr_auc.idxmax()].set_index("horizon_months")
print("pooled best per horizon:", best[["feature_set", "model"]].to_dict("index"))

countries = sorted(df.location_code.unique())
print(f"{len(countries)} countries with labels:", ", ".join(countries))

# COMMAND ----------

# MAGIC %md ### Folds: countries mixed by region, so each fold holds out a spread of places

# COMMAND ----------

rng = np.random.default_rng(SEED)
order = []
for reg in sorted({REGION.get(c, "Other") for c in countries}):
    members = [c for c in countries if REGION.get(c, "Other") == reg]
    order += list(rng.permutation(members))
FOLDS = {f"fold {i + 1}": [c for j, c in enumerate(order) if j % N_FOLDS == i] for i in range(N_FOLDS)}
REGIONS = {f"region: {r}": [c for c in countries if REGION.get(c, "Other") == r]
           for r in sorted({REGION.get(c, "Other") for c in countries})}
display(pd.DataFrame([{"split": k, "held_out": ", ".join(NAME.get(c, c) for c in v)}
                      for k, v in {**FOLDS, **REGIONS}.items()]))

# COMMAND ----------

# MAGIC %md ### Run the hold-outs

# COMMAND ----------

preds = []
for h in sorted(best.index):
    fs, kind = best.loc[h, "feature_set"], best.loc[h, "model"]
    for mode, splits in [("country folds", FOLDS), ("region hold-out", REGIONS)]:
        with mlflow.start_run(run_name=f"holdout_{mode.split()[0]}_{kind}_{fs}_h{h}"):
            mlflow.set_tags({"stage": "country_holdout", "mode": mode, "feature_set": fs, "model": kind})
            got = []
            for split, held in splits.items():
                p = ew.backtest_onset(df, kind, h, FEATURES[fs], TEST_YEARS, precision_target=0.5, holdout=held)
                got.append(p.assign(split=split, mode=mode, feature_set=fs))
            g = pd.concat(got, ignore_index=True)
            mlflow.log_metric("pr_auc_heldout", float(average_precision_score(g.y, g.prob)))
            preds.append(g)
hold = pd.concat(preds, ignore_index=True)
print(f"{len(hold):,} held-out predictions")

# COMMAND ----------

# MAGIC %md ### Compare with the pooled model on identical rows

# COMMAND ----------

def watch_precision(d, col):
    """Precision of a top-10% list ranked within each issue month (the same rule as the dashboard watchlist)."""
    r = d.groupby("month")[col].rank(ascending=False, pct=True, method="first") <= 0.10
    return d.loc[r, "y"].mean() if r.any() else np.nan


rows = []
for (h, mode), g in hold.groupby(["horizon_months", "mode"]):
    b = best.loc[h]
    ref = pooled[(pooled.horizon_months == h) & (pooled.feature_set == b.feature_set) & (pooled.model == b.model)]
    m = g.merge(ref[["admin1_code", "month", "prob"]].rename(columns={"prob": "prob_pooled"}),
                on=["admin1_code", "month"], how="inner")
    groups = [("ALL", m)] + list(m.groupby("location_code"))
    for c, d in groups:
        if d.y.sum() == 0 or d.y.sum() == len(d):
            continue
        base = d.y.mean()
        rows.append({
            "horizon_months": h, "mode": mode, "country_code": c,
            "country": "All countries" if c == "ALL" else NAME.get(c, c),
            "region": "" if c == "ALL" else REGION.get(c, ""),
            "area_months": len(d), "onsets": int(d.y.sum()), "base_rate": base,
            "pr_auc_heldout": average_precision_score(d.y, d.prob),
            "pr_auc_pooled": average_precision_score(d.y, d.prob_pooled),
            "watch_prec_heldout": watch_precision(d, "prob"),
            "watch_prec_pooled": watch_precision(d, "prob_pooled"),
        })
res = pd.DataFrame(rows)
res["lift_heldout"] = res.pr_auc_heldout / res.base_rate
res["lift_pooled"] = res.pr_auc_pooled / res.base_rate
res["pr_auc_lost"] = res.pr_auc_pooled - res.pr_auc_heldout
display(res[res.country_code == "ALL"].round(3))
display(res[res.country_code != "ALL"].sort_values(["horizon_months", "mode", "lift_heldout"]).round(3))

# COMMAND ----------

# MAGIC %md ### Save

# COMMAND ----------

(spark.createDataFrame(res).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.holdout_backtest"))
spark.sql("COMMENT ON TABLE gold.holdout_backtest IS 'Notebook 13: onset skill in countries held out of training "
          "(rotating country folds and whole regions) vs the pooled model on identical rows, 2019-2025'")
keep = ["location_code", "admin1_code", "admin1_name", "month", "label_month", "y", "prob", "horizon_months",
        "model", "feature_set", "mode", "split", "test_year"]
(spark.createDataFrame(hold[keep]).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.backtest_onset_holdout"))
print("saved gold.holdout_backtest and gold.backtest_onset_holdout")