"""Does the open model add anything to FEWS NET's own projection? Scores and combinations on identical rows.

Inputs per row (onset-eligible area-month with a FEWS NET projection covering the label month):
  y              onset label (0/1)
  prob           model risk (out of sample)
  bench_share    share of the area's FEWS NET units projected Phase 3+ (continuous)
  bench_phase3plus  FEWS NET's projected Phase 3+ flag (share >= 20%)
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

EPS = 1e-4


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def stack_features(d: pd.DataFrame) -> np.ndarray:
    return np.column_stack([_logit(d["prob"]), d["bench_share"].fillna(0).to_numpy(float),
                            d["bench_phase3plus"].to_numpy(float)])


def stack_rolling(d: pd.DataFrame, test_years: list[int]) -> pd.Series:
    """Out-of-sample stacked score: for test year Y, a logistic regression on [logit(model), FEWS NET share,
    FEWS NET flag] fitted on rows whose label month is before Y-01-01 (the earlier backtest years)."""
    out = pd.Series(np.nan, index=d.index)
    for yr in test_years:
        start = pd.Timestamp(f"{yr}-01-01")
        tr, te = d[d.label_month < start], d[d.month.dt.year == yr]
        if te.empty or tr.y.nunique() < 2:
            continue
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(stack_features(tr), tr.y.astype(int))
        out.loc[te.index] = lr.predict_proba(stack_features(te))[:, 1]
    return out


def fewsnet_first(d: pd.DataFrame) -> pd.Series:
    """FEWS NET's list first, the model ranks within it and fills the rest: flag + model risk (risk < 1)."""
    return d["bench_phase3plus"].astype(float) + d["prob"].clip(0, 0.999)


def fewsnet_share_score(d: pd.DataFrame) -> pd.Series:
    """FEWS NET alone as a ranking: projected share, ties broken by nothing (AP handles ties)."""
    return d["bench_share"].fillna(0).astype(float)


def top_k_flags(d: pd.DataFrame, score: str, k_col: str = "bench_phase3plus") -> pd.Series:
    """Per issue month, flag the top-K rows by score, K = number FEWS NET flagged that month."""
    r = d.groupby("month")[score].rank(ascending=False, method="first")
    k = d.groupby("month")[k_col].transform("sum")
    return (r <= k).astype(int)


def ap(y, s) -> float:
    y = np.asarray(y, int)
    return average_precision_score(y, s) if 0 < y.sum() < len(y) else np.nan


def pr_at(y, flag) -> tuple[float, float]:
    y, flag = np.asarray(y, int), np.asarray(flag, int)
    hits = (y & flag).sum()
    return (hits / flag.sum() if flag.sum() else np.nan, hits / y.sum() if y.sum() else np.nan)


def boot_ap_diff(d: pd.DataFrame, ycol: str, a: str, b: str, n_boot: int = 1000, seed: int = 0):
    """95% interval for AP(a) - AP(b), resampling whole issue months."""
    rng = np.random.default_rng(seed)
    d = d.reset_index(drop=True)
    codes = pd.factorize(d["month"])[0]
    idx = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
    y, sa, sb = d[ycol].to_numpy(int), d[a].to_numpy(float), d[b].to_numpy(float)
    out = []
    for _ in range(n_boot):
        t = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])
        out.append(ap(y[t], sa[t]) - ap(y[t], sb[t]))
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def boot_flag_diff(d: pd.DataFrame, ycol: str, a: str, b: str, stat: str, n_boot: int = 1000, seed: int = 0):
    """95% interval for precision or recall of flag a minus flag b, resampling whole issue months."""
    rng = np.random.default_rng(seed)
    d = d.reset_index(drop=True)
    codes = pd.factorize(d["month"])[0]
    idx = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
    y, fa, fb = d[ycol].to_numpy(int), d[a].to_numpy(int), d[b].to_numpy(int)
    i = 0 if stat == "precision" else 1
    out = []
    for _ in range(n_boot):
        t = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])
        out.append(pr_at(y[t], fa[t])[i] - pr_at(y[t], fb[t])[i])
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))
