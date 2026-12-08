"""Shared modelling helpers for the early-warning notebooks (pandas + scikit-learn only).

Validation is rolling origin: for each test year, train only on rows whose label month is before that year,
pick thresholds on the last 12 issue-months of the training window, then predict the test year.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_FEATURES = [
    "cur_share_phase3plus", "cur_max_phase", "cur_mean_phase", "months_since_analysis",
    "cur_phase3plus_share_12m", "cur_share_change_12m",
    "rain_1m_anom", "rain_3m_anom", "rain_3m_anom_lag3", "rain_6m_anom_mean", "rain_12m_anom_min3m",
    "conflict_events_3m_log", "conflict_fatalities_3m_log", "conflict_events_3m_vs_prior12m", "conflict_is_national",
    "price_yoy", "price_mom_3m_mean", "price_yoy_max_6m", "has_price_data",
    "month_sin", "month_cos",
]
NDVI_FEATURES = ["ndvi_anom", "ndvi_anom_3m_mean", "ndvi_anom_6m_min", "ndvi_anom_change_3m"]
# Expansion (aimed at conflict-driven onsets): violence against civilians, fatality escalation, displacement
CONFLICT_FEATURES = ["conflict_civilian_3m_log", "conflict_fatalities_3m_vs_prior12m", "conflict_fatalities_6m_max_log"]
IDP_FEATURES = ["idp_log", "idp_log_change_6m", "has_idp_data"]
# Neighbouring areas (data/admin1_neighbours.csv, across borders too): crises spread through markets, displacement
# and drought belts. All use the neighbours' own state at the issue month, so nothing comes from the future.
NEIGHBOUR_FEATURES = ["nb_frac_phase3plus", "nb_mean_share_phase3plus", "nb_max_share_phase3plus",
                      "nb_frac_phase3plus_change_6m"]
# Seasonal climate (data/climate_indices.csv, NOAA ONI): El Nino / La Nina drives rainfall months ahead, with
# opposite effects by region (El Nino dries Southern Africa and Central America, wets East Africa's short rains),
# so the index also enters once per region.
ENSO_REGIONS = {"East Africa": "east_africa", "Southern Africa": "southern_africa",
                "West Africa and Sahel": "sahel", "Central Africa": "central_africa",
                "Central America and Caribbean": "central_america", "Asia and Middle East": "asia"}
CLIMATE_FEATURES = ["oni", "oni_change_3m", "oni_6m_min", "oni_6m_max"] + [f"oni_{r}" for r in ENSO_REGIONS.values()]
CATEGORICAL = ["location_code"]
SEED = 42


def add_neighbour_features(df: pd.DataFrame, neighbours: pd.DataFrame) -> pd.DataFrame:
    """Add NEIGHBOUR_FEATURES to an area-month frame (needs admin1_code, month, cur_phase3plus,
    cur_share_phase3plus). neighbours: admin1_code, neighbour_code. Areas whose neighbours have no analysis that
    month get NaN (gradient boosting handles it; logistic regression imputes)."""
    state = df[["admin1_code", "month", "cur_phase3plus", "cur_share_phase3plus"]].rename(
        columns={"admin1_code": "neighbour_code"})
    nb = neighbours.merge(state, on="neighbour_code")
    agg = (nb.groupby(["admin1_code", "month"])
             .agg(nb_frac_phase3plus=("cur_phase3plus", "mean"),
                  nb_mean_share_phase3plus=("cur_share_phase3plus", "mean"),
                  nb_max_share_phase3plus=("cur_share_phase3plus", "max"))
             .reset_index())
    prior = agg[["admin1_code", "month", "nb_frac_phase3plus"]].rename(columns={"nb_frac_phase3plus": "_prior"})
    prior["month"] = prior["month"] + pd.DateOffset(months=6)
    agg = agg.merge(prior, on=["admin1_code", "month"], how="left")
    agg["nb_frac_phase3plus_change_6m"] = agg["nb_frac_phase3plus"] - agg.pop("_prior")
    out = df.drop(columns=[c for c in NEIGHBOUR_FEATURES if c in df.columns]).merge(
        agg, on=["admin1_code", "month"], how="left")
    out[NEIGHBOUR_FEATURES] = out[NEIGHBOUR_FEATURES].astype("float64")
    return out


def add_climate_features(df: pd.DataFrame, oni: pd.DataFrame, region: dict[str, str]) -> pd.DataFrame:
    """Add CLIMATE_FEATURES. oni: month (season's last month), oni. region: ISO3 -> region name.
    The issue month gets the season ending that month: the same timing as the monthly rainfall features."""
    o = oni.assign(month=pd.to_datetime(oni["month"])).sort_values("month").set_index("month")["oni"]
    c = pd.DataFrame({"oni": o, "oni_change_3m": o - o.shift(3),
                      "oni_6m_min": o.rolling(6).min(), "oni_6m_max": o.rolling(6).max()}).reset_index()
    out = df.drop(columns=[x for x in CLIMATE_FEATURES if x in df.columns]).merge(c, on="month", how="left")
    reg = out["location_code"].map(region)
    for name, short in ENSO_REGIONS.items():
        out[f"oni_{short}"] = np.where(reg == name, out["oni"], 0.0)
    out[CLIMATE_FEATURES] = out[CLIMATE_FEATURES].astype("float64")
    return out


def make_model(kind: str, numeric: list[str], categorical: list[str] | None = None) -> Pipeline:
    """categorical: one-hot columns (default CATEGORICAL, the country code); [] gives a model with no country identity."""
    cat = CATEGORICAL if categorical is None else categorical
    if kind == "logreg":
        pre = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True,
                                                    keep_empty_features=True)),
                              ("sc", StandardScaler())]), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ])
        return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced"))])
    if kind == "hgb":
        # deliberately shallow: ~900 onset examples, so strong regularization beats flexibility
        pre = ColumnTransformer([
            ("num", "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ])
        clf = HistGradientBoostingClassifier(learning_rate=0.04, max_iter=250, max_depth=3, max_leaf_nodes=8,
                                             min_samples_leaf=60, l2_regularization=3.0, class_weight="balanced",
                                             random_state=SEED)
        return Pipeline([("pre", pre), ("clf", clf)])
    raise ValueError(kind)


def thr_max_f1(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.nanargmax(f1[:-1])]) if len(thr) else 0.5


def thr_max_accuracy(y, p) -> float:
    """Threshold that maximizes accuracy, i.e. only alert when an onset is more likely than not after weighting."""
    cands = np.unique(np.quantile(p, np.linspace(0, 1, 201)))
    acc = [((p >= t).astype(int) == y).mean() for t in cands]
    return float(cands[int(np.argmax(acc))])


def thr_for_precision(y, p, target: float) -> float:
    """Lowest threshold whose validation precision reaches the target (falls back to the most precise one)."""
    prec, _, thr = precision_recall_curve(y, p)
    ok = np.where(prec[:-1] >= target)[0]
    return float(thr[ok[0]]) if len(ok) else float(thr[np.nanargmax(prec[:-1])]) if len(thr) else 0.5


def scores(y, pred, prob=None) -> dict:
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    tp = int((pred & y).sum())
    out = {"n": len(y), "positives": int(y.sum()),
           "accuracy": float((pred == y).mean()) if len(y) else np.nan,
           "recall": tp / y.sum() if y.sum() else np.nan,
           "precision": tp / pred.sum() if pred.sum() else np.nan,
           "alerts": int(pred.sum())}
    if prob is not None and 0 < y.sum() < len(y):
        out["pr_auc"] = float(average_precision_score(y, prob))
    return out


def recall_at_precision(y, prob, target: float) -> float:
    """Best recall on the pooled test predictions at precision >= target (descriptive operating-curve point)."""
    y = np.asarray(y, int)
    if not 0 < y.sum() < len(y):
        return np.nan
    prec, rec, _ = precision_recall_curve(y, prob)
    ok = prec >= target
    return float(rec[ok].max()) if ok.any() else 0.0


def backtest_onset(df: pd.DataFrame, kind: str, h: int, numeric: list[str], test_years: list[int],
                   precision_target: float, holdout: list[str] | None = None,
                   categorical: list[str] | None = None) -> pd.DataFrame:
    """Onset model: trained and evaluated on areas NOT in Phase 3+ at issue time.

    Returns out-of-sample predictions with three val-chosen thresholds per fold:
    f1 (balanced), acc (conservative, used by the hybrid), prec (matched to a precision target, e.g. FEWS NET's).

    holdout: ISO3 codes never seen in training. The model is trained on the other countries only and tested on
    these, so the score says how it would do in a country it has no history for (notebook 13).
    """
    y_col, lm_col = f"y_{h}m", f"label_month_{h}m"
    lab = df[df[y_col].notna() & (df.cur_phase3plus == 0)]
    cat = CATEGORICAL if categorical is None else categorical
    X = numeric + cat
    folds = []
    for yr in test_years:
        start = pd.Timestamp(f"{yr}-01-01")
        train, test = lab[lab[lm_col] < start], lab[lab.month.dt.year == yr]
        if holdout:
            train = train[~train.location_code.isin(holdout)]
            test = test[test.location_code.isin(holdout)]
        if test.empty:
            continue
        cut = train.month.max() - pd.DateOffset(months=12)
        fit_part, val = train[train.month <= cut], train[train.month > cut]
        m = make_model(kind, numeric, cat).fit(fit_part[X], fit_part[y_col].astype(int))
        yv = val[y_col].astype(int).to_numpy()
        pv = m.predict_proba(val[X])[:, 1]
        two = len(np.unique(yv)) == 2
        t_f1 = thr_max_f1(yv, pv) if two else 0.5
        t_acc = thr_max_accuracy(yv, pv) if two else 0.5
        t_prec = thr_for_precision(yv, pv, precision_target) if two else 0.5
        m = make_model(kind, numeric, cat).fit(train[X], train[y_col].astype(int))
        p = m.predict_proba(test[X])[:, 1]
        o = test[["location_code", "admin1_code", "admin1_name", "month", y_col, lm_col]].rename(
            columns={y_col: "y", lm_col: "label_month"}).copy()
        o["y"] = o["y"].astype(int)
        o["prob"] = p
        for name, t in [("f1", t_f1), ("acc", t_acc), ("prec", t_prec)]:
            o[f"thr_{name}"], o[f"pred_{name}"] = t, (p >= t).astype(int)
        o["test_year"], o["n_train"] = yr, len(train)
        folds.append(o)
    out = pd.concat(folds, ignore_index=True)
    out["model"], out["horizon_months"] = kind, h
    return out


def hybrid_scores(df: pd.DataFrame, onset_preds: pd.DataFrame, h: int, pred_col: str, test_years: list[int]) -> dict:
    """Persistence for areas already in Phase 3+, onset model for the rest; scored on all labeled rows."""
    y_col = f"y_{h}m"
    rows = df[df[y_col].notna() & df.month.dt.year.isin(test_years)][["admin1_code", "month", "cur_phase3plus", y_col]]
    rows = rows.merge(onset_preds[["admin1_code", "month", pred_col]], on=["admin1_code", "month"], how="left")
    pred = np.where(rows.cur_phase3plus == 1, 1, rows[pred_col].fillna(0)).astype(int)
    return scores(rows[y_col].astype(int), pred)
