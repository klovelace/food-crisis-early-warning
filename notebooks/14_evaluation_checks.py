# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 14 · Evaluation checks: publication lag, per-country skill, episodes
# MAGIC An outside review asked whether the backtest is honest about what was known when. This notebook re-runs the
# MAGIC best model per horizon (from 07) under stricter information rules, on the same rows and onsets:
# MAGIC
# MAGIC 1. **Publication lag.** The FEWS NET current-situation features take each analysis from the first month of its
# MAGIC    period; the source has no publication dates, and FEWS NET posts analyses some weeks later. So: delay the
# MAGIC    FEWS NET state features by 1 and 2 months, and (strictest) delay *every* feature by 1 month (rainfall,
# MAGIC    conflict and prices are also published after the month ends). Which areas count as "not yet in crisis" and
# MAGIC    the onset labels stay the same, so only the information changes.
# MAGIC 2. **Per-country skill.** Average precision (scikit-learn `average_precision_score`, reported as PR-AUC
# MAGIC    elsewhere) per country, its spread, and how many countries beat their own base rate.
# MAGIC 3. **Watchlist recall and episodes.** The top-10% monthly watchlist's precision *and* recall, and how many
# MAGIC    distinct onsets (area × analysis month) it caught at least once, since one onset spans several issue months.
# MAGIC
# MAGIC Output: `gold.eval_checks` (one row per variant) and `gold.eval_by_country`.

# COMMAND ----------

import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.append(os.path.abspath("../src"))
import ew_models as ew
from countries import NAME

dbutils.widgets.text("catalog", "early_warning", "Catalog name")
catalog = dbutils.widgets.get("catalog")
spark.sql(f"USE CATALOG {catalog}")

TEST_YEARS = list(range(2019, 2026))
FEATURES = {"base": ew.BASE_FEATURES, "base+ndvi": ew.BASE_FEATURES + ew.NDVI_FEATURES,
            "expanded": ew.BASE_FEATURES + ew.CONFLICT_FEATURES + ew.IDP_FEATURES}
# FEWS NET-derived features (the area's own known situation)
STATE = ["cur_share_phase3plus", "cur_max_phase", "cur_mean_phase", "months_since_analysis",
         "cur_phase3plus_share_12m", "cur_share_change_12m"]
SEASON = ["month_sin", "month_cos"]   # calendar, known in advance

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

# MAGIC %md ### Helpers

# COMMAND ----------

def lag_features(d: pd.DataFrame, cols: list[str], k: int) -> pd.DataFrame:
    """Replace cols with their value k months earlier for the same area (what was public at issue time if
    publication takes k months). Rows, eligibility (cur_phase3plus) and labels are untouched."""
    if k == 0 or not cols:
        return d
    old = d[["admin1_code", "month"] + cols].copy()
    old["month"] = old["month"] + pd.DateOffset(months=k)
    out = d.drop(columns=cols).merge(old, on=["admin1_code", "month"], how="left")
    if "months_since_analysis" in cols:
        out["months_since_analysis"] = out["months_since_analysis"] + k
    return out


def watchlist(d: pd.DataFrame) -> pd.Series:
    """Top 10% of eligible areas by risk within each issue month (the dashboard rule)."""
    return d.groupby("month")["prob"].rank(ascending=False, pct=True, method="first") <= 0.10


def summarize(p: pd.DataFrame) -> dict:
    on = watchlist(p)
    ep = p[p.y == 1].assign(on=on[p.y == 1]).groupby(["admin1_code", "label_month"]).on.any()
    by_c = []
    for c, g in p.groupby("location_code"):
        if 0 < g.y.sum() < len(g):
            by_c.append((average_precision_score(g.y, g.prob), g.y.mean()))
    aps = np.array([a for a, _ in by_c])
    return {"rows": len(p), "onset_rows": int(p.y.sum()), "base_rate": p.y.mean(),
            "ap_pooled": average_precision_score(p.y, p.prob),
            "ap_country_mean": aps.mean(), "ap_country_median": np.median(aps),
            "ap_country_q1": np.quantile(aps, 0.25), "ap_country_q3": np.quantile(aps, 0.75),
            "countries_scored": len(aps), "countries_above_base": int(sum(a > b for a, b in by_c)),
            "watch_precision": p.loc[on, "y"].mean(), "watch_recall": p.loc[on, "y"].sum() / p.y.sum(),
            "onset_episodes": len(ep), "episodes_caught": int(ep.sum()), "episode_recall": ep.mean()}

# COMMAND ----------

# MAGIC %md ### Run the variants (same rows, same onsets; only the information differs)

# COMMAND ----------

rows, preds = [], {}
for h in sorted(best.index):
    fs, kind = best.loc[h, "feature_set"], best.loc[h, "model"]
    feats = FEATURES[fs]
    variants = {"as published so far (no lag)": [],
                "FEWS NET state 1 month late": [(STATE, 1)],
                "FEWS NET state 2 months late": [(STATE, 2)],
                "every feature 1 month late": [([f for f in feats if f not in SEASON], 1)]}
    for name, lags in variants.items():
        d = df
        for cols, k in lags:
            d = lag_features(d, cols, k)
        p = ew.backtest_onset(d, kind, h, feats, TEST_YEARS, precision_target=0.5)
        preds[(h, name)] = p
        rows.append({"horizon_months": h, "variant": name, "model": kind, "feature_set": fs, **summarize(p)})
        print(h, name, round(rows[-1]["ap_pooled"], 3))
checks = pd.DataFrame(rows)
display(checks.round(3))

# COMMAND ----------

# MAGIC %md ### Per country (no lag)

# COMMAND ----------

pc = []
for h in sorted(best.index):
    p = preds[(h, "as published so far (no lag)")]
    p = p.assign(on=watchlist(p))
    for c, g in p.groupby("location_code"):
        ep = g[g.y == 1].groupby(["admin1_code", "label_month"]).on.any()
        pc.append({"horizon_months": h, "country_code": c, "country": NAME.get(c, c), "rows": len(g),
                   "onset_rows": int(g.y.sum()), "base_rate": g.y.mean(),
                   "ap": average_precision_score(g.y, g.prob) if 0 < g.y.sum() < len(g) else np.nan,
                   "alert_rate": g.on.mean(),
                   "watch_precision": g.loc[g.on, "y"].mean() if g.on.any() else np.nan,
                   "watch_recall": g.loc[g.on, "y"].sum() / g.y.sum() if g.y.sum() else np.nan,
                   "onset_episodes": len(ep), "episodes_caught": int(ep.sum())})
by_country = pd.DataFrame(pc)
by_country["lift"] = by_country.ap / by_country.base_rate
display(by_country.sort_values(["horizon_months", "lift"]).round(3))

# COMMAND ----------

# MAGIC %md ### Save

# COMMAND ----------

(spark.createDataFrame(checks).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.eval_checks"))
spark.sql("COMMENT ON TABLE gold.eval_checks IS 'Notebook 14: best onset model per horizon under publication-lag "
          "variants; pooled and per-country average precision, watchlist precision/recall, onset episodes'")
(spark.createDataFrame(by_country).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.eval_by_country"))
spark.sql("COMMENT ON TABLE gold.eval_by_country IS 'Notebook 14: per-country skill of the best onset model "
          "(no lag), 2019-2025 backtest'")
