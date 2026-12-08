"""Continuous target: predict the share of an area's FEWS NET units in Phase 3+ at the label month, instead of the
0/1 crossing of the 20% line. Same rows, folds and features as ew_models.backtest_onset, so the two compare directly.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ew_models import CATEGORICAL, SEED


def make_regressor(numeric: list[str]) -> Pipeline:
    """Same shallow, regularized trees as the onset classifier (ew_models.make_model 'hgb'), squared-error loss."""
    pre = ColumnTransformer([
        ("num", "passthrough", numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    reg = HistGradientBoostingRegressor(learning_rate=0.04, max_iter=250, max_depth=3, max_leaf_nodes=8,
                                        min_samples_leaf=60, l2_regularization=3.0, random_state=SEED)
    return Pipeline([("pre", pre), ("reg", reg)])


def backtest_share(df: pd.DataFrame, h: int, numeric: list[str], test_years: list[int]) -> pd.DataFrame:
    """Rolling origin on the onset-eligible rows (not in Phase 3+ at t, label present). Trains on y_{h}m_share,
    returns admin1_code, month, share (actual) and pred_share (out of sample)."""
    y_col, s_col, lm_col = f"y_{h}m", f"y_{h}m_share", f"label_month_{h}m"
    lab = df[df[y_col].notna() & df[s_col].notna() & (df.cur_phase3plus == 0)]
    X = numeric + CATEGORICAL
    folds = []
    for yr in test_years:
        start = pd.Timestamp(f"{yr}-01-01")
        train, test = lab[lab[lm_col] < start], lab[lab.month.dt.year == yr]
        if test.empty:
            continue
        m = make_regressor(numeric).fit(train[X], train[s_col].astype(float))
        o = test[["admin1_code", "month", s_col]].rename(columns={s_col: "share"}).copy()
        o["pred_share"] = np.clip(m.predict(test[X]), 0, 1)
        folds.append(o)
    return pd.concat(folds, ignore_index=True)


def rank_mean(*scores: pd.Series) -> pd.Series:
    """Average of percentile ranks (scale-free blend of two scores)."""
    return sum(s.rank(pct=True) for s in scores) / len(scores)
