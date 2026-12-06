# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 06 · Models: will this area be in IPC Phase 3+ in 3 / 6 months?
# MAGIC
# MAGIC **Validation:** rolling origin. For each test year 2019–2025 the model trains only on rows whose label was
# MAGIC already known before that year began (the training data is "purged" by the horizon), then predicts every
# MAGIC month of the test year. Results are pooled across years.
# MAGIC
# MAGIC **Models**
# MAGIC - `logreg`: logistic regression (imputed + scaled features, country dummies). Simple and explainable.
# MAGIC - `hgb`: histogram gradient boosting (handles missing values natively, e.g. prices).
# MAGIC - `hgb_onset`: gradient boosting trained only on areas *not* in Phase 3+ at issue time (the early-warning case).
# MAGIC
# MAGIC **Compared with:** persistence ("no change") and FEWS NET's own projection, on the same rows.
# MAGIC Every run is logged to MLflow; predictions go to `gold.backtest_predictions` for Day 8.

# COMMAND ----------

import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

dbutils.widgets.text("catalog", "early_warning", "Catalog name")
catalog = dbutils.widgets.get("catalog")
spark.sql(f"USE CATALOG {catalog}")

HORIZONS = [3, 6]
TEST_YEARS = list(range(2019, 2026))
TRAIN_START = "2015-01-01"
SEED = 42

NUMERIC = [
    "cur_phase3plus", "cur_share_phase3plus", "cur_max_phase", "cur_mean_phase", "months_since_analysis",
    "cur_phase3plus_share_12m", "cur_share_change_12m",
    "rain_1m_anom", "rain_3m_anom", "rain_3m_anom_lag3", "rain_6m_anom_mean", "rain_12m_anom_min3m",
    "conflict_events_3m_log", "conflict_fatalities_3m_log", "conflict_events_3m_vs_prior12m", "conflict_is_national",
    "price_yoy", "price_mom_3m_mean", "price_yoy_max_6m", "has_price_data",
    "month_sin", "month_cos",
]
CATEGORICAL = ["location_code"]

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/early-warning-experiments")  # must not clash with the Git folder name

# COMMAND ----------

# MAGIC %md ### Data

# COMMAND ----------

f = spark.table("gold.features_admin1_month").where(f"month >= '{TRAIN_START}' AND cur_phase3plus IS NOT NULL")
b = spark.table("gold.fewsnet_benchmark").select("admin1_code", "month", "horizon_months", "bench_phase3plus")
df = f.toPandas()
bench = b.toPandas()
for c in ["month", "label_month_3m", "label_month_6m"]:
    df[c] = pd.to_datetime(df[c])
bench["month"] = pd.to_datetime(bench["month"])
df[NUMERIC] = df[NUMERIC].astype("float64")
print(f"{len(df):,} area-months, {df.admin1_code.nunique()} areas, {df.month.min():%Y-%m} to {df.month.max():%Y-%m}")

# COMMAND ----------

# MAGIC %md ### Models and helpers

# COMMAND ----------

def make_model(kind: str):
    if kind == "logreg":
        pre = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                              ("sc", StandardScaler())]), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ])
        return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"))])
    # gradient boosting: missing values are handled natively; country one-hot encoded
    pre = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
                                         l2_regularization=1.0, class_weight="balanced", random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def best_threshold(y, p):
    """Threshold that maximizes F1 on validation data (chosen inside the training window only)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.nanargmax(f1[:-1])]) if len(thr) else 0.5


def scores(y, pred, prob=None):
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    tp = int((pred & y).sum())
    out = {"n": len(y), "positives": int(y.sum()), "accuracy": float((pred == y).mean()) if len(y) else np.nan,
           "recall": tp / y.sum() if y.sum() else np.nan, "precision": tp / pred.sum() if pred.sum() else np.nan}
    if prob is not None and 0 < y.sum() < len(y):
        out["pr_auc"] = float(average_precision_score(y, prob))
    return out


def fit_predict(kind, h, test_year):
    """Train on rows whose label was known before the test year; return test-year predictions."""
    y_col, lm_col = f"y_{h}m", f"label_month_{h}m"
    start = pd.Timestamp(f"{test_year}-01-01")
    lab = df[df[y_col].notna()]
    train = lab[lab[lm_col] < start]                       # purge: label observed before the test year
    test = lab[lab.month.dt.year == test_year]
    if kind == "hgb_onset":
        train, test = train[train.cur_phase3plus == 0], test[test.cur_phase3plus == 0]
    # threshold from a validation slice: the last 12 issue-months of the training window
    cut = train.month.max() - pd.DateOffset(months=12)
    fit_part, val = train[train.month <= cut], train[train.month > cut]
    m = make_model(kind).fit(fit_part[NUMERIC + CATEGORICAL], fit_part[y_col].astype(int))
    thr = (best_threshold(val[y_col].astype(int), m.predict_proba(val[NUMERIC + CATEGORICAL])[:, 1])
           if val[y_col].nunique() == 2 else 0.5)
    m = make_model(kind).fit(train[NUMERIC + CATEGORICAL], train[y_col].astype(int))
    prob = m.predict_proba(test[NUMERIC + CATEGORICAL])[:, 1]
    out = test[["location_code", "admin1_code", "month", "cur_phase3plus", y_col, lm_col]].rename(
        columns={y_col: "y", lm_col: "label_month"}).copy()
    out["prob"], out["pred"], out["threshold"] = prob, (prob >= thr).astype(int), thr
    out["model"], out["horizon_months"], out["test_year"] = kind, h, test_year
    return out, len(train)

# COMMAND ----------

# MAGIC %md ### Backtest (rolling origin) with MLflow tracking

# COMMAND ----------

all_preds = []
for h in HORIZONS:
    for kind in ["logreg", "hgb", "hgb_onset"]:
        with mlflow.start_run(run_name=f"{kind}_h{h}"):
            mlflow.log_params({"model": kind, "horizon_months": h, "test_years": f"{TEST_YEARS[0]}-{TEST_YEARS[-1]}",
                               "train_start": TRAIN_START, "n_features": len(NUMERIC) + len(CATEGORICAL),
                               "label": "FEWS NET admin-1 share of units in Phase 3+ >= 0.2"})
            fold = []
            for yr in TEST_YEARS:
                p, n_train = fit_predict(kind, h, yr)
                s = scores(p.y, p.pred, p.prob)
                mlflow.log_metrics({"fold_recall": np.nan_to_num(s["recall"]), "fold_precision": np.nan_to_num(s["precision"]),
                                    "fold_n_train": n_train}, step=yr)
                fold.append(p)
            p = pd.concat(fold)
            all_preds.append(p)
            s_all = scores(p.y, p.pred, p.prob)
            onset = p[p.cur_phase3plus == 0]
            s_on = scores(onset.y, onset.pred, onset.prob)
            mlflow.log_metrics({f"all_{k}": v for k, v in s_all.items() if v == v})
            mlflow.log_metrics({f"onset_{k}": v for k, v in s_on.items() if v == v})
            print(f"h={h} {kind:9s} all: rec {s_all['recall']:.3f} prec {s_all['precision']:.3f} | "
                  f"onset: rec {s_on['recall']:.3f} prec {s_on['precision']:.3f} pr_auc {s_on.get('pr_auc', np.nan):.3f}")

preds = pd.concat(all_preds, ignore_index=True)

# COMMAND ----------

# MAGIC %md ### Head-to-head: model vs persistence vs FEWS NET (same rows)

# COMMAND ----------

pp = preds.merge(bench, on=["admin1_code", "month", "horizon_months"], how="left")
rows = []
for (h, kind), g in pp.groupby(["horizon_months", "model"]):
    for subset, gg in {"all": g, "onset": g[g.cur_phase3plus == 0]}.items():
        if kind == "hgb_onset" and subset == "all":
            continue
        rows.append({"horizon": h, "subset": subset, "who": kind, **scores(gg.y, gg.pred, gg.prob)})
        if kind == "hgb":   # baselines once per horizon/subset, on the same rows
            rows.append({"horizon": h, "subset": subset, "who": "persistence", **scores(gg.y, gg.cur_phase3plus)})
            fb = gg[gg.bench_phase3plus.notna()]
            if len(fb):
                rows.append({"horizon": h, "subset": subset + " (FEWS NET rows)", "who": "FEWS NET",
                             **scores(fb.y, fb.bench_phase3plus.astype(int))})
                fm = pp[(pp.horizon_months == h) & (pp.model == ("hgb_onset" if subset == "onset" else "hgb"))
                        & pp.bench_phase3plus.notna()]
                if subset == "onset":
                    fm = fm[fm.cur_phase3plus == 0]
                rows.append({"horizon": h, "subset": subset + " (FEWS NET rows)",
                             "who": "hgb_onset" if subset == "onset" else "hgb", **scores(fm.y, fm.pred, fm.prob)})
summary = pd.DataFrame(rows).round(3).sort_values(["horizon", "subset", "who"])
display(summary)

# COMMAND ----------

# MAGIC %md ### By country (gradient boosting, onset rows)

# COMMAND ----------

by_c = []
for (h, c), g in pp[(pp.model == "hgb_onset")].groupby(["horizon_months", "location_code"]):
    by_c.append({"horizon": h, "country": c, **scores(g.y, g.pred, g.prob)})
display(pd.DataFrame(by_c).round(3))

# COMMAND ----------

# MAGIC %md ### Save predictions for Day 8 (backtest vs FEWS NET)

# COMMAND ----------

out = pp.copy()
for c in ["month", "label_month"]:
    out[c] = out[c].dt.date
(spark.createDataFrame(out)
 .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("gold.backtest_predictions"))
spark.sql("COMMENT ON TABLE gold.backtest_predictions IS "
          "'Rolling-origin out-of-sample predictions (2019-2025) per model and horizon, with persistence and FEWS NET benchmark'")
print(f"gold.backtest_predictions: {len(out):,} rows")
