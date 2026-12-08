# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 16 · Does the model add anything to FEWS NET?
# MAGIC Notebook 12 asked "model *instead of* FEWS NET?" (FEWS NET wins). This asks "model *on top of* FEWS NET?".
# MAGIC Same rows: onset-eligible area-months with a FEWS NET projection covering *t* + 3, issued 2020–2025.
# MAGIC
# MAGIC | Score | What it is |
# MAGIC |---|---|
# MAGIC | FEWS NET flag | the projection's Phase 3+ call (0/1) |
# MAGIC | FEWS NET share | share of the area's units projected Phase 3+ (a ranking) |
# MAGIC | Model | the best 3-month model, every input 1 month late (README headline) |
# MAGIC | Stacked | logistic regression on [model risk, FEWS NET share, FEWS NET flag], refitted each year on earlier years only |
# MAGIC | FEWS NET first | FEWS NET's list first, the model ranks inside it and orders everything else |
# MAGIC
# MAGIC Also: does the model separate FEWS NET's hits from its false alarms, and find onsets among the areas FEWS NET
# MAGIC did *not* flag? FEWS NET is used as published (no lag), the model 1 month late, so every tie goes to FEWS NET.
# MAGIC Scored against FEWS NET's later analyses and, as a check, independent IPC analyses (2021+, small sample).
# MAGIC
# MAGIC Output: `gold.fewsnet_value`.

# COMMAND ----------

import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.append(os.path.abspath("../src"))
import ew_models as ew
import fewsnet_value as fv

dbutils.widgets.text("catalog", "early_warning", "Catalog name")
catalog = dbutils.widgets.get("catalog")
spark.sql(f"USE CATALOG {catalog}")

H = 3
TEST_YEARS = list(range(2019, 2026))
EVAL_YEARS = list(range(2020, 2026))   # 2019 is the stacker's first training year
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
fs, kind = best.loc[H, "feature_set"], best.loc[H, "model"]
print("model:", kind, fs)

bench = spark.table("gold.fewsnet_benchmark").where(f"horizon_months = {H}").select(
    "admin1_code", "month", "bench_phase3plus", "bench_share").toPandas()
bench["month"] = pd.to_datetime(bench["month"])

# COMMAND ----------

# MAGIC %md ### Model predictions (every input 1 month late) on rows with a FEWS NET projection

# COMMAND ----------

def lag_features(d: pd.DataFrame, cols: list[str], k: int) -> pd.DataFrame:
    old = d[["admin1_code", "month"] + cols].copy()
    old["month"] = old["month"] + pd.DateOffset(months=k)
    out = d.drop(columns=cols).merge(old, on=["admin1_code", "month"], how="left")
    if "months_since_analysis" in cols:
        out["months_since_analysis"] = out["months_since_analysis"] + k
    return out


feats = FEATURES[fs]
p = ew.backtest_onset(lag_features(df, [f for f in feats if f not in SEASON], 1), kind, H, feats, TEST_YEARS,
                      precision_target=0.5)
d = p.merge(bench, on=["admin1_code", "month"], how="inner").dropna(subset=["bench_phase3plus"]).reset_index(drop=True)
d["bench_phase3plus"] = d.bench_phase3plus.astype(float).astype(int)
d["s_fewsnet_flag"] = d.bench_phase3plus.astype(float)
d["s_fewsnet_share"] = fv.fewsnet_share_score(d)
d["s_model"] = d.prob
d["s_stacked"] = fv.stack_rolling(d, TEST_YEARS)
d["s_fewsnet_first"] = fv.fewsnet_first(d)
e = d[d.month.dt.year.isin(EVAL_YEARS)].dropna(subset=["s_stacked"]).reset_index(drop=True)
print(f"{len(e):,} rows, {int(e.y.sum())} onsets, {e.month.nunique()} issue months, "
      f"FEWS NET flags {int(e.bench_phase3plus.sum())}; stacked score missing on {int(e.s_stacked.isna().sum())} rows")

# COMMAND ----------

# MAGIC %md ### Scores (FEWS NET labels)

# COMMAND ----------

SCORES = {"FEWS NET flag": "s_fewsnet_flag", "FEWS NET share": "s_fewsnet_share", "Model": "s_model",
          "Stacked": "s_stacked", "FEWS NET first, model inside": "s_fewsnet_first"}


def score_table(e: pd.DataFrame, ycol: str, label: str) -> list[dict]:
    rows = []
    for s in SCORES.values():
        e[f"f_{s}"] = fv.top_k_flags(e, s)
    for name, s in SCORES.items():
        prec, rec = fv.pr_at(e[ycol], e[f"f_{s}"])
        r = {"labels": label, "score": name, "rows": len(e), "onsets": int(e[ycol].sum()), "base_rate": e[ycol].mean(),
             "ap": fv.ap(e[ycol], e[s]), "precision_at_fewsnet_budget": prec, "recall_at_fewsnet_budget": rec}
        if s != "s_fewsnet_share":
            r["ap_minus_fewsnet_share_lo"], r["ap_minus_fewsnet_share_hi"] = fv.boot_ap_diff(e, ycol, s, "s_fewsnet_share")
        if s in ("s_model", "s_stacked"):
            for stat in ["precision", "recall"]:
                r[f"{stat}_minus_fewsnet_lo"], r[f"{stat}_minus_fewsnet_hi"] = fv.boot_flag_diff(
                    e, ycol, f"f_{s}", "bench_phase3plus", stat)
        rows.append(r)
    return rows


res = score_table(e, "y", "FEWS NET")
display(pd.DataFrame(res).round(3))

# COMMAND ----------

# MAGIC %md ### Residual skill: inside FEWS NET's flags, and among the areas it did not flag

# COMMAND ----------

def residual(e: pd.DataFrame, ycol: str, label: str) -> list[dict]:
    rows = []
    for part, g in [("FEWS NET flagged", e[e.bench_phase3plus == 1]), ("FEWS NET not flagged", e[e.bench_phase3plus == 0])]:
        on = g.groupby("month").prob.rank(ascending=False, pct=True, method="first") <= 0.10
        prec, rec = fv.pr_at(g[ycol], on)
        rows.append({"labels": label, "score": f"Model within: {part}", "rows": len(g), "onsets": int(g[ycol].sum()),
                     "base_rate": g[ycol].mean(), "ap": fv.ap(g[ycol], g.prob),
                     "top10_precision": prec, "top10_recall": rec, "top10_flags": int(on.sum())})
    return rows


resid = residual(e, "y", "FEWS NET")
display(pd.DataFrame(resid).round(3))

# COMMAND ----------

# MAGIC %md ### Check against independent IPC analyses (2021+)

# COMMAND ----------

ipc = spark.table("silver.ipc_admin1").where("ipc_type = 'current'").select(
    "admin1_code", "period_start", "phase3plus").toPandas()
ipc["m"] = pd.to_datetime(ipc.period_start).dt.to_period("M").dt.to_timestamp()
ipc = ipc.sort_values("m")


def ipc_join(d, h):
    """IPC outcome after t+h and IPC state at t (latest analysis within the 6 months before t), as in notebook 12."""
    d = d.sort_values("month").copy()
    out = pd.merge_asof(d.assign(_t=d.month + pd.DateOffset(months=h)).sort_values("_t"),
                        ipc.rename(columns={"m": "_t", "phase3plus": "ipc_y"})[["admin1_code", "_t", "ipc_y"]],
                        on="_t", by="admin1_code", direction="forward", tolerance=pd.Timedelta(days=120))
    out = pd.merge_asof(out.sort_values("month"),
                        ipc.rename(columns={"m": "month", "phase3plus": "ipc_cur"})[["admin1_code", "month", "ipc_cur"]],
                        on="month", by="admin1_code", direction="backward", tolerance=pd.Timedelta(days=183))
    return out.drop(columns="_t")


j = ipc_join(e, H)
j = j[j.ipc_y.notna() & (j.ipc_cur == False)].reset_index(drop=True)  # noqa: E712
j["ipc_y"] = j.ipc_y.astype(int)
print(f"IPC rows {len(j):,}, onsets {int(j.ipc_y.sum())}")
res_ipc = score_table(j, "ipc_y", "IPC") if 0 < j.ipc_y.sum() < len(j) else []
resid_ipc = residual(j, "ipc_y", "IPC") if len(j) else []
display(pd.DataFrame(res_ipc + resid_ipc).round(3))

# COMMAND ----------

# MAGIC %md ### Save

# COMMAND ----------

out = pd.DataFrame(res + resid + res_ipc + resid_ipc)
(spark.createDataFrame(out).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.fewsnet_value"))
spark.sql("COMMENT ON TABLE gold.fewsnet_value IS 'Notebook 16: FEWS NET projection alone vs model vs stacked "
          "combination on identical rows (3 months, 2020-2025); AP, precision/recall at FEWS NET budget, bootstrap "
          "intervals; residual model skill inside and outside FEWS NET flags; FEWS NET and IPC labels'")
