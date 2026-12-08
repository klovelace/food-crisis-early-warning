# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 18 · A model with no country identity
# MAGIC Every model so far one-hot encodes the country (`location_code`). That lets it learn "Somalia is risky" as a
# MAGIC constant, which helps on familiar countries, can crowd moderate-risk countries off a global watchlist, and is
# MAGIC useless for a country it has never seen. Here the same model is trained **without** the country code: only
# MAGIC rainfall, vegetation, conflict, prices, season and the area's own FEWS NET history.
# MAGIC
# MAGIC Compared on identical rows (best feature set per horizon, every input 1 month late, as in the README headline):
# MAGIC
# MAGIC 1. **Pooled** (every country's past in training): with vs without country identity.
# MAGIC 2. **Country held out** (the 5 region-mixed folds of notebook 13): with vs without. If the hold-out gap shrinks
# MAGIC    without identity, part of it came from leaning on country constants.
# MAGIC
# MAGIC Reported: AP (pooled and median per country), watchlist precision and recall, onset episodes, countries with
# MAGIC watchlist recall under 10%, block-bootstrap intervals for the AP difference.
# MAGIC
# MAGIC Output: `gold.no_country_identity` and `gold.no_country_identity_by_country`.

# COMMAND ----------

import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.append(os.path.abspath("../src"))
import ew_models as ew
import fewsnet_value as fv
from countries import NAME, REGION

dbutils.widgets.text("catalog", "early_warning", "Catalog name")
catalog = dbutils.widgets.get("catalog")
spark.sql(f"USE CATALOG {catalog}")

TEST_YEARS = list(range(2019, 2026))
N_FOLDS, FOLD_SEED = 5, 7          # same folds as notebook 13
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

countries = sorted(df.location_code.unique())
rng = np.random.default_rng(FOLD_SEED)
order = []
for reg in sorted({REGION.get(c, "Other") for c in countries}):
    members = [c for c in countries if REGION.get(c, "Other") == reg]
    order += list(rng.permutation(members))
FOLDS = {f"fold {i + 1}": [c for j, c in enumerate(order) if j % N_FOLDS == i] for i in range(N_FOLDS)}
display(pd.DataFrame([{"fold": k, "held_out": ", ".join(NAME.get(c, c) for c in v)} for k, v in FOLDS.items()]))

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


IDENTITY = {"with country": None, "no country": []}
preds = {}
for h in sorted(best.index):
    fs, kind = best.loc[h, "feature_set"], best.loc[h, "model"]
    feats = FEATURES[fs]
    lagged = lag_features(df, [f for f in feats if f not in SEASON], 1)
    for ident, cat in IDENTITY.items():
        preds[(h, "pooled", ident)] = ew.backtest_onset(lagged, kind, h, feats, TEST_YEARS, precision_target=0.5,
                                                        categorical=cat)
        preds[(h, "country held out", ident)] = pd.concat(
            [ew.backtest_onset(lagged, kind, h, feats, TEST_YEARS, precision_target=0.5, holdout=held,
                               categorical=cat) for held in FOLDS.values()], ignore_index=True)
        for mode in ("pooled", "country held out"):
            p = preds[(h, mode, ident)]
            print(h, mode, ident, len(p), round(average_precision_score(p.y, p.prob), 3))

# COMMAND ----------

# MAGIC %md ### Compare on identical rows

# COMMAND ----------

KEY = ["admin1_code", "month"]


def watch(d: pd.DataFrame, s: str) -> pd.Series:
    return (d.groupby("month")[s].rank(ascending=False, pct=True, method="first") <= 0.10).astype(int)


def summary(d: pd.DataFrame, s: str) -> dict:
    f = watch(d, s)
    prec, rec = fv.pr_at(d.y, f)
    ep = f[d.y == 1].groupby([d.loc[d.y == 1, "admin1_code"], d.loc[d.y == 1, "label_month"]]).max()
    per = []
    for c, g in d.assign(_f=f).groupby("location_code"):
        if 0 < g.y.sum() < len(g):
            per.append((fv.ap(g.y, g[s]), (g.y & g._f).sum() / g.y.sum() if g.y.sum() >= 10 else np.nan))
    aps = np.array([a for a, _ in per])
    recs = np.array([r for _, r in per if not np.isnan(r)])
    return {"ap": fv.ap(d.y, d[s]), "ap_country_median": float(np.median(aps)),
            "watch_precision": prec, "watch_recall": rec, "onset_episodes": len(ep), "episodes_caught": int(ep.sum()),
            "countries_recall_below_10pct": int((recs < 0.10).sum()), "countries_scored": len(recs)}


rows, by_c = [], []
for h in sorted(best.index):
    for mode in ("pooled", "country held out"):
        a = preds[(h, mode, "with country")][KEY + ["location_code", "label_month", "y", "prob"]]
        b = preds[(h, mode, "no country")][KEY + ["prob"]].rename(columns={"prob": "prob_noid"})
        d = a.merge(b, on=KEY, how="inner").reset_index(drop=True)
        lo, hi = fv.boot_ap_diff(d, "y", "prob_noid", "prob")
        d["w_id"], d["w_noid"] = watch(d, "prob"), watch(d, "prob_noid")
        for ident, s in [("with country", "prob"), ("no country", "prob_noid")]:
            r = {"horizon_months": h, "training": mode, "identity": ident, "feature_set": best.loc[h, "feature_set"],
                 "rows": len(d), "onset_rows": int(d.y.sum()), "base_rate": d.y.mean(), **summary(d, s)}
            if ident == "no country":
                r["ap_minus_with_country_lo"], r["ap_minus_with_country_hi"] = lo, hi
            rows.append(r)
        for c, g in d.groupby("location_code"):
            if 0 < g.y.sum() < len(g):
                by_c.append({"horizon_months": h, "training": mode, "country_code": c, "country": NAME.get(c, c),
                             "rows": len(g), "onset_rows": int(g.y.sum()),
                             "ap_with_country": fv.ap(g.y, g.prob), "ap_no_country": fv.ap(g.y, g.prob_noid),
                             "recall_with_country": (g.y & g.w_id).sum() / g.y.sum(),
                             "recall_no_country": (g.y & g.w_noid).sum() / g.y.sum()})
res, byc = pd.DataFrame(rows), pd.DataFrame(by_c)
display(res.round(3))
display(byc[(byc.horizon_months == 3) & (byc.training == "pooled")].sort_values("onset_rows", ascending=False).round(2))

# COMMAND ----------

# MAGIC %md ### Save

# COMMAND ----------

(spark.createDataFrame(res).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.no_country_identity"))
spark.sql("COMMENT ON TABLE gold.no_country_identity IS 'Notebook 18: onset model with vs without the country one-hot, "
          "pooled and country hold-out, every input 1 month late; AP, watchlist, episodes, bootstrap intervals'")
(spark.createDataFrame(byc).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.no_country_identity_by_country"))
spark.sql("COMMENT ON TABLE gold.no_country_identity_by_country IS 'Notebook 18: per-country AP and watchlist recall "
          "with vs without country identity'")
