# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 17 · Continuous target: predict the Phase 3+ share, not the 0/1 crossing
# MAGIC The onset label is "at least 20% of the area's FEWS NET units in Phase 3+ at the next analysis". An area that
# MAGIC goes from 0% to 19% counts the same as one that stays at 0%. An outside review suggested training on the share
# MAGIC itself: more information per row, less noise at the 20% line.
# MAGIC
# MAGIC Same rows, folds, features and tree settings as the onset classifier (best feature set per horizon, every input
# MAGIC 1 month late, as in the README headline). Three scores, all judged on the **same binary onset label**:
# MAGIC
# MAGIC | Score | What it is |
# MAGIC |---|---|
# MAGIC | Classifier | current model: P(onset) |
# MAGIC | Share regressor | predicted Phase 3+ share at the label month (`src/share_target.py`) |
# MAGIC | Blend | mean of the two percentile ranks |
# MAGIC
# MAGIC Reported: AP, watchlist precision and recall, onset episodes caught, block-bootstrap intervals vs the
# MAGIC classifier; and, for the regressor, how well it predicts the share itself.
# MAGIC
# MAGIC Output: `gold.share_target`.

# COMMAND ----------

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

sys.path.append(os.path.abspath("../src"))
import ew_models as ew
import fewsnet_value as fv
import share_target as st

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
num_cols = sorted(set(ew.BASE_FEATURES + ew.NDVI_FEATURES + ew.CONFLICT_FEATURES + ew.IDP_FEATURES
                      + ["cur_phase3plus", "y_3m_share", "y_6m_share"]))
df[num_cols] = df[num_cols].astype("float64")

pooled = spark.table("gold.backtest_onset_all").toPandas()
pr = (pooled.groupby(["horizon_months", "feature_set", "model"])[["y", "prob"]]
            .apply(lambda g: average_precision_score(g.y, g.prob)).rename("ap").reset_index())
best = pr[pr.feature_set.isin(FEATURES)].sort_values("ap").groupby("horizon_months").tail(1).set_index("horizon_months")
print("best per horizon:", best[["feature_set", "model", "ap"]].to_dict("index"))

# share is defined wherever the 0/1 label is
for h in (3, 6):
    lab = df[df[f"y_{h}m"].notna() & (df.cur_phase3plus == 0)]
    print(f"{h} months: {len(lab):,} eligible rows, share missing on {int(lab[f'y_{h}m_share'].isna().sum())}; "
          f"onsets {int(lab[f'y_{h}m'].sum())}, rows with 0 < share < 0.2: {int(lab[f'y_{h}m_share'].between(1e-9, 0.2, inclusive='left').sum())}")

# COMMAND ----------

# MAGIC %md ### Backtests (every input 1 month late)

# COMMAND ----------

def lag_features(d: pd.DataFrame, cols: list[str], k: int) -> pd.DataFrame:
    old = d[["admin1_code", "month"] + cols].copy()
    old["month"] = old["month"] + pd.DateOffset(months=k)
    out = d.drop(columns=cols).merge(old, on=["admin1_code", "month"], how="left")
    if "months_since_analysis" in cols:
        out["months_since_analysis"] = out["months_since_analysis"] + k
    return out


def watch(d: pd.DataFrame, s: str) -> pd.Series:
    return (d.groupby("month")[s].rank(ascending=False, pct=True, method="first") <= 0.10).astype(int)


SCORES = {"Classifier": "prob", "Share regressor": "pred_share", "Blend": "blend"}
rows = []
for h in sorted(best.index):
    fs, kind = best.loc[h, "feature_set"], best.loc[h, "model"]
    feats = FEATURES[fs]
    lagged = lag_features(df, [f for f in feats if f not in SEASON], 1)
    clf = ew.backtest_onset(lagged, kind, h, feats, TEST_YEARS, precision_target=0.5)
    reg = st.backtest_share(lagged, h, feats, TEST_YEARS)
    d = clf.merge(reg, on=["admin1_code", "month"], how="inner").reset_index(drop=True)
    if len(d) < len(clf):
        print(f"  {len(clf) - len(d)} classifier rows have no share label and are dropped from all three scores")
    d["blend"] = st.rank_mean(d.prob, d.pred_share)
    rho = spearmanr(d.share, d.pred_share).statistic
    mae, mae0 = (d.share - d.pred_share).abs().mean(), d.share.abs().mean()   # mae0: predict 0% everywhere
    print(f"{h} months ({kind}, {fs}): {len(d):,} rows; share Spearman {rho:.3f}, MAE {mae:.3f} (all-zero {mae0:.3f})")
    for name, s in SCORES.items():
        f = watch(d, s)
        prec, rec = fv.pr_at(d.y, f)
        ep = f[d.y == 1].groupby([d.loc[d.y == 1, "admin1_code"], d.loc[d.y == 1, "label_month"]]).max()
        r = {"horizon_months": h, "score": name, "model": kind, "feature_set": fs, "rows": len(d),
             "onset_rows": int(d.y.sum()), "base_rate": d.y.mean(), "ap": fv.ap(d.y, d[s]),
             "watch_precision": prec, "watch_recall": rec,
             "onset_episodes": len(ep), "episodes_caught": int(ep.sum()),
             "share_spearman": rho if s == "pred_share" else np.nan,
             "share_mae": mae if s == "pred_share" else np.nan}
        if s != "prob":
            r["ap_minus_classifier_lo"], r["ap_minus_classifier_hi"] = fv.boot_ap_diff(d, "y", s, "prob")
        rows.append(r)
res = pd.DataFrame(rows)
display(res.round(3))

# COMMAND ----------

# MAGIC %md ### Save

# COMMAND ----------

(spark.createDataFrame(res).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.share_target"))
spark.sql("COMMENT ON TABLE gold.share_target IS 'Notebook 17: onset classifier vs Phase 3+ share regressor vs rank "
          "blend, same rows and folds, every input 1 month late; AP, watchlist precision/recall, episodes, bootstrap "
          "intervals vs classifier'")
