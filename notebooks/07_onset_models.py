# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 07 · Onset models, NDVI test, hybrid forecast, registration, risk scores
# MAGIC
# MAGIC Day 6 showed two things: persistence is hard to beat on all rows, and the real early-warning question is
# MAGIC **onset**: will an area that is *not* in Phase 3+ today be in Phase 3+ at the next analysis 3 or 6 months out?
# MAGIC
# MAGIC 1. **Onset models** (logistic regression, shallow gradient boosting) × **feature sets** (base vs. base + NDVI),
# MAGIC    rolling-origin backtest 2019–2025, every run in MLflow.
# MAGIC 2. **Fair comparison with FEWS NET:** recall when the model must be as precise as FEWS NET was on onsets.
# MAGIC 3. **Hybrid forecast:** persistence for areas already in crisis + onset alerts for the rest; must beat persistence.
# MAGIC 4. **Register** the best model per horizon in Unity Catalog and write `gold.risk_scores` (latest month)
# MAGIC    and `gold.backtest_onset` (out-of-sample history for Day 8).
# MAGIC
# MAGIC Prerequisite: NDVI loaded (`src/ndvi_snapshot.py` → upload → `03_bronze_autoloader` → pipeline).

# COMMAND ----------

import os
import sys

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature

sys.path.append(os.path.abspath("../src"))
import ew_models as ew
from countries import REGION

dbutils.widgets.text("catalog", "early_warning", "Catalog name")
catalog = dbutils.widgets.get("catalog")
spark.sql(f"USE CATALOG {catalog}")

HORIZONS = [3, 6]
TEST_YEARS = list(range(2019, 2026))
TRAIN_START = "2015-01-01"
FEATURE_SETS = {"base": ew.BASE_FEATURES, "base+ndvi": ew.BASE_FEATURES + ew.NDVI_FEATURES,
                # expansion: civilian targeting, fatality escalation and displacement (aimed at conflict-driven onsets)
                "expanded": ew.BASE_FEATURES + ew.CONFLICT_FEATURES + ew.IDP_FEATURES,
                # crisis in bordering areas (src/admin1_neighbours.py)
                "base+neighbours": ew.BASE_FEATURES + ew.NEIGHBOUR_FEATURES,
                # El Nino / La Nina, overall and per region (src/climate_indices.py)
                "base+climate": ew.BASE_FEATURES + ew.CLIMATE_FEATURES}
MODELS = ["logreg", "hgb"]

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/early-warning-experiments")

# COMMAND ----------

# MAGIC %md ### Data

# COMMAND ----------

df = spark.table("gold.features_admin1_month").where(
    f"month >= '{TRAIN_START}' AND cur_phase3plus IS NOT NULL").toPandas()
bench = spark.table("gold.fewsnet_benchmark").select(
    "admin1_code", "month", "horizon_months", "bench_phase3plus").toPandas()
for c in ["month", "label_month_3m", "label_month_6m"]:
    df[c] = pd.to_datetime(df[c])
bench["month"] = pd.to_datetime(bench["month"])
num_cols = sorted(set(ew.BASE_FEATURES + ew.NDVI_FEATURES + ew.CONFLICT_FEATURES + ew.IDP_FEATURES
                     + ["cur_phase3plus"]))
df[num_cols] = df[num_cols].astype("float64")
df = ew.add_neighbour_features(df, pd.read_csv(os.path.abspath("../data/admin1_neighbours.csv")))
df = ew.add_climate_features(df, pd.read_csv(os.path.abspath("../data/climate_indices.csv")), REGION)
print(f"ONI coverage {df.oni.notna().mean():.0%}")
print(f"neighbour features: {df.nb_frac_phase3plus.notna().mean():.0%} of area-months")
ndvi_cov = df["ndvi_anom"].notna().mean()
print(f"{len(df):,} area-months; NDVI coverage {ndvi_cov:.0%}; displacement coverage {df.has_idp_data.mean():.0%}; "
      f"civilian-targeting coverage {df.conflict_civilian_3m_log.notna().mean():.0%}")
assert ndvi_cov > 0.5, "NDVI missing: run src/ndvi_snapshot.py, upload, 03_bronze_autoloader, then the pipeline"

# FEWS NET's own onset precision at 3 months (same backtest years) = the bar for the matched-precision comparison
fn = df[df.month.dt.year.isin(TEST_YEARS) & (df.cur_phase3plus == 0) & df.y_3m.notna()].merge(
    bench[bench.horizon_months == 3], on=["admin1_code", "month"]).dropna(subset=["bench_phase3plus"])
FN = ew.scores(fn.y_3m.astype(int), fn.bench_phase3plus.astype(int))
P_TARGET = round(FN["precision"], 3)
print(f"FEWS NET onset (3m, {FN['n']:,} rows): recall {FN['recall']:.3f}, precision {FN['precision']:.3f}")

# COMMAND ----------

# MAGIC %md ### 1 · Backtest grid (MLflow)

# COMMAND ----------

results, preds = [], {}
for h in HORIZONS:
    for fs_name, feats in FEATURE_SETS.items():
        for kind in MODELS:
            with mlflow.start_run(run_name=f"onset_{kind}_{fs_name}_h{h}"):
                mlflow.set_tags({"stage": "day7_onset", "feature_set": fs_name, "model": kind})
                mlflow.log_params({"horizon_months": h, "n_features": len(feats), "test_years": "2019-2025",
                                   "precision_target": P_TARGET})
                p = ew.backtest_onset(df, kind, h, feats, TEST_YEARS, P_TARGET)
                preds[(h, fs_name, kind)] = p
                r = {"horizon": h, "feature_set": fs_name, "model": kind,
                     "onset_rate": p.y.mean(),
                     "pr_auc": ew.scores(p.y, p.pred_f1, p.prob)["pr_auc"],
                     "recall_at_fewsnet_precision_curve": ew.recall_at_precision(p.y, p.prob, P_TARGET)}
                for t in ["f1", "acc", "prec"]:
                    s = ew.scores(p.y, p[f"pred_{t}"])
                    r[f"recall_{t}"], r[f"precision_{t}"] = s["recall"], s["precision"]
                hy = ew.hybrid_scores(df, p, h, "pred_acc", TEST_YEARS)
                r.update({"hybrid_accuracy": hy["accuracy"], "hybrid_recall": hy["recall"],
                          "hybrid_precision": hy["precision"]})
                mlflow.log_metrics({k: float(v) for k, v in r.items()
                                    if isinstance(v, (int, float, np.floating)) and v == v and k != "horizon"})
                results.append(r)

res = pd.DataFrame(results).round(3)
display(res.sort_values(["horizon", "pr_auc"], ascending=[True, False]))

# COMMAND ----------

# MAGIC %md ### 2 · Does NDVI help? (same model, with vs. without)

# COMMAND ----------

wide = res.pivot_table(index=["horizon", "model"], columns="feature_set", values=["pr_auc", "recall_prec"])
wide.columns = [f"{a}__{b}" for a, b in wide.columns]
wide["pr_auc_gain_from_ndvi"] = wide["pr_auc__base+ndvi"] - wide["pr_auc__base"]
wide["pr_auc_gain_from_expansion"] = wide["pr_auc__expanded"] - wide["pr_auc__base"]
display(wide.reset_index().round(3))

# COMMAND ----------

# MAGIC %md ### 3 · Head-to-head (best model per horizon)
# MAGIC - **Onsets, matched precision:** threshold chosen on the training window to reach FEWS NET's onset precision.
# MAGIC - **All rows:** hybrid (persistence + onset alerts) vs. persistence alone.

# COMMAND ----------

best = res.loc[res.groupby("horizon").pr_auc.idxmax(), ["horizon", "feature_set", "model"]].values.tolist()
rows = []
for h, fs_name, kind in best:
    p = preds[(h, fs_name, kind)].merge(bench[bench.horizon_months == h], on=["admin1_code", "month"], how="left")
    tag = f"{kind} ({fs_name})"
    rows.append({"horizon": h, "subset": "onset, all rows", "who": tag, **ew.scores(p.y, p.pred_prec, p.prob)})
    fr = p.dropna(subset=["bench_phase3plus"])
    if len(fr):
        rows.append({"horizon": h, "subset": "onset, FEWS NET rows", "who": tag, **ew.scores(fr.y, fr.pred_prec, fr.prob)})
        rows.append({"horizon": h, "subset": "onset, FEWS NET rows", "who": "FEWS NET",
                     **ew.scores(fr.y, fr.bench_phase3plus.astype(int))})
    allrows = df[df[f"y_{h}m"].notna() & df.month.dt.year.isin(TEST_YEARS)]
    rows.append({"horizon": h, "subset": "all rows", "who": "persistence",
                 **ew.scores(allrows[f"y_{h}m"].astype(int), allrows.cur_phase3plus.astype(int))})
    rows.append({"horizon": h, "subset": "all rows", "who": f"hybrid: persistence + {tag}",
                 **ew.hybrid_scores(df, p, h, "pred_acc", TEST_YEARS)})
display(pd.DataFrame(rows).round(3))

# COMMAND ----------

# MAGIC %md ### 4 · Onset skill by country (best model, lift = PR-AUC ÷ onset rate)

# COMMAND ----------

bc = []
for h, fs_name, kind in best:
    for c, g in preds[(h, fs_name, kind)].groupby("location_code"):
        s = ew.scores(g.y, g.pred_prec, g.prob)
        bc.append({"horizon": h, "country": c, **s, "onset_rate": g.y.mean(),
                   "lift": s.get("pr_auc", np.nan) / g.y.mean() if g.y.mean() else np.nan})
display(pd.DataFrame(bc).round(3))

# COMMAND ----------

# MAGIC %md ### 5 · Register the best model per horizon (Unity Catalog) and score the latest month

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")
latest_month = df.month.max()
score_rows = []
for h, fs_name, kind in best:
    feats = FEATURE_SETS[fs_name]
    X = feats + ew.CATEGORICAL
    train = df[df[f"y_{h}m"].notna() & (df.cur_phase3plus == 0)]
    bt = preds[(h, fs_name, kind)]
    thr = float(bt[bt.test_year == bt.test_year.max()].thr_prec.iloc[0])   # most recent val-chosen threshold
    model = ew.make_model(kind, feats).fit(train[X], train[f"y_{h}m"].astype(int))
    name = f"{catalog}.gold.onset_model_{h}m"
    with mlflow.start_run(run_name=f"final_onset_{kind}_{fs_name}_h{h}"):
        mlflow.set_tags({"stage": "day7_final", "feature_set": fs_name, "model": kind})
        mlflow.log_params({"horizon_months": h, "alert_threshold": thr, "precision_target": P_TARGET,
                           "trained_through_label_month": str(train[f"label_month_{h}m"].max().date())})
        sample = train[X].head(50)
        info = mlflow.sklearn.log_model(model, artifact_path="model", input_example=sample,
                                        signature=infer_signature(sample, model.predict_proba(sample)[:, 1]),
                                        registered_model_name=name)
    print(f"registered {name} (threshold {thr:.3f})")
    cur = df[df.month == latest_month].copy()
    cur[f"onset_risk_{h}m"] = np.where(cur.cur_phase3plus == 0, model.predict_proba(cur[X])[:, 1], np.nan)
    cur[f"onset_alert_{h}m"] = np.where(cur.cur_phase3plus == 0, (cur[f"onset_risk_{h}m"] >= thr).astype(float), np.nan)
    score_rows.append(cur[["admin1_code", f"onset_risk_{h}m", f"onset_alert_{h}m"]])

risk = df[df.month == latest_month][["location_code", "admin1_code", "admin1_name", "month", "cur_phase3plus",
                                     "cur_share_phase3plus", "rain_3m_anom", "ndvi_anom", "conflict_events_3m_log"]]
for s in score_rows:
    risk = risk.merge(s, on="admin1_code", how="left")
risk["outlook_6m"] = np.select(
    [risk.cur_phase3plus == 1, risk.onset_alert_6m == 1, risk.onset_alert_3m == 1],
    ["already Phase 3+ (persistence)", "onset alert (6 months)", "onset alert (3 months)"], "no alert")
risk["month"] = risk.month.dt.date
(spark.createDataFrame(risk).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.risk_scores"))
spark.sql(f"COMMENT ON TABLE gold.risk_scores IS 'Latest-month onset risk per admin-1 ({latest_month:%Y-%m}); "
          f"models gold.onset_model_3m / _6m; alerts at FEWS NET-matched precision'")
display(risk.sort_values("onset_risk_6m", ascending=False))

# COMMAND ----------

# MAGIC %md ### 6 · Save the best models' out-of-sample history for Day 8

# COMMAND ----------

hist = pd.concat([preds[(h, fs, k)].assign(feature_set=fs) for h, fs, k in best], ignore_index=True)
hist = hist.merge(bench, on=["admin1_code", "month", "horizon_months"], how="left")
for c in ["month", "label_month"]:
    hist[c] = pd.to_datetime(hist[c]).dt.date
(spark.createDataFrame(hist).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.backtest_onset"))
print(f"gold.backtest_onset: {len(hist):,} rows")

# every model x feature set (for the fair head-to-head and the expansion ablation in notebook 12)
allp = pd.concat([p.assign(feature_set=fs) for (h, fs, k), p in preds.items()], ignore_index=True)
allp = allp.merge(bench, on=["admin1_code", "month", "horizon_months"], how="left")
for c in ["month", "label_month"]:
    allp[c] = pd.to_datetime(allp[c]).dt.date
(spark.createDataFrame(allp).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.backtest_onset_all"))
spark.sql("COMMENT ON TABLE gold.backtest_onset_all IS 'Out-of-sample onset predictions 2019-2025 for every model x "
          "feature set (notebook 07); input to the fair head-to-head in notebook 12'")
print(f"gold.backtest_onset_all: {len(allp):,} rows")