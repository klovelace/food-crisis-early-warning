"""Watchlist allocation rules: how to spend a fixed monthly budget of flags across countries.

Every rule flags the same number of areas per issue month as the global top-10% list (K), so precision and recall
are compared at equal cost. Rules differ only in how the K flags are shared between countries.
"""
import numpy as np
import pandas as pd

RULES = {
    "global": "top 10% of all eligible areas by risk (current dashboard rule)",
    "by_size": "each country gets a share of K proportional to its number of eligible areas, filled by its own ranking",
    "by_expected": "each country gets a share of K proportional to its expected onsets (sum of risk scores)",
    "half_and_half": "half of K shared by country size, the other half to the highest remaining risks anywhere",
}


def apportion(weights: pd.Series, k: int) -> pd.Series:
    """Split k whole flags in proportion to weights (largest-remainder method). Sums to k exactly."""
    if k <= 0 or weights.sum() <= 0:
        return pd.Series(0, index=weights.index, dtype=int)
    raw = weights / weights.sum() * k
    base = np.floor(raw).astype(int)
    left = k - int(base.sum())
    if left:
        order = (raw - base).sort_values(ascending=False, kind="mergesort").index[:left]
        base.loc[order] += 1
    return base


def global_k(d: pd.DataFrame) -> pd.Series:
    """Budget K per issue month: the size of the current top-10% list."""
    pct = d.groupby("month")["prob"].rank(ascending=False, pct=True, method="first")
    return (pct <= 0.10).groupby(d["month"]).sum().astype(int)


def allocate(d: pd.DataFrame, rule: str) -> pd.Series:
    """Boolean flag per row of d (needs month, location_code, prob). Same K per month for every rule."""
    if rule not in RULES:
        raise ValueError(rule)
    budget = global_k(d)
    flag = pd.Series(False, index=d.index)
    for m, g in d.groupby("month"):
        k = int(budget[m])
        if rule == "global" or k == 0:
            flag.loc[g.nlargest(k, "prob").index] = True
            continue
        size = g.groupby("location_code").size()
        if rule == "by_size":
            quota, k_share = size, k
        elif rule == "by_expected":
            quota, k_share = g.groupby("location_code")["prob"].sum(), k
        else:  # half_and_half
            quota, k_share = size, k // 2
        q = apportion(quota, k_share).clip(upper=size)
        take = [g[g.location_code == c].nlargest(int(n), "prob").index for c, n in q.items() if n > 0]
        take = pd.Index(np.concatenate(take)) if take else pd.Index([])
        # Any slots left (half_and_half, or a quota capped at a country's size) go to the highest remaining risks.
        rest = g.drop(take).nlargest(k - len(take), "prob").index
        flag.loc[take.union(rest)] = True
    return flag


def summarize(d: pd.DataFrame, flag: pd.Series, min_onsets: int = 10) -> dict:
    """Precision, recall, onset episodes caught, and how evenly recall is spread across countries."""
    y = d["y"].astype(int)
    hits, alerts = int((y & flag).sum()), int(flag.sum())
    ep = flag[y == 1].groupby([d.loc[y == 1, "admin1_code"], d.loc[y == 1, "label_month"]]).any()
    rec_c = (pd.DataFrame({"c": d.location_code, "y": y, "hit": y & flag})
               .groupby("c").sum().query("y >= @min_onsets"))
    rec_c = rec_c.hit / rec_c.y
    return {"alerts": alerts, "hits": hits, "onset_rows": int(y.sum()),
            "precision": hits / alerts if alerts else np.nan, "recall": hits / y.sum(),
            "onset_episodes": len(ep), "episodes_caught": int(ep.sum()), "episode_recall": ep.mean(),
            "countries_scored": len(rec_c), "country_recall_median": rec_c.median(),
            "country_recall_min": rec_c.min(), "countries_recall_below_10pct": int((rec_c < 0.10).sum())}


def by_country(d: pd.DataFrame, flag: pd.Series) -> pd.DataFrame:
    y = d["y"].astype(int)
    t = (pd.DataFrame({"country_code": d.location_code, "rows": 1, "onset_rows": y, "alerts": flag.astype(int),
                       "hits": (y & flag).astype(int)})
           .groupby("country_code").sum().reset_index())
    t["precision"] = t.hits / t.alerts.where(t.alerts > 0)
    t["recall"] = t.hits / t.onset_rows.where(t.onset_rows > 0)
    return t


def boot_diff(d: pd.DataFrame, fa: pd.Series, fb: pd.Series, stat: str, n_boot: int = 1000, seed: int = 0):
    """95% interval for stat(a) - stat(b), resampling whole issue months."""
    rng = np.random.default_rng(seed)
    codes = pd.factorize(d["month"])[0]
    idx = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
    y, a, b = d["y"].to_numpy(int), fa.to_numpy(int), fb.to_numpy(int)

    def st(yy, ff):
        hits = (yy & ff).sum()
        return hits / ff.sum() if stat == "precision" else hits / yy.sum()

    out = []
    for _ in range(n_boot):
        take = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])
        out.append(st(y[take], a[take]) - st(y[take], b[take]))
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))
