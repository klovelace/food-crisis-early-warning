"""Small synthetic area-month frames shaped like gold.features_admin1_month and the backtest outputs."""
import numpy as np
import pandas as pd


def features(n_areas=30, start="2015-01-01", end="2025-12-01", seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for m in pd.date_range(start, end, freq="MS"):
        for i in range(n_areas):
            c = ["AAA", "BBB", "CCC"][i % 3]
            f1 = rng.normal()
            share = float(np.clip(0.08 + 0.08 * f1 + rng.normal(0, 0.08), 0, 1))
            rows.append({"admin1_code": f"{c}{i:02d}", "admin1_name": f"area {i}", "location_code": c, "month": m,
                         "f1": f1, "f2": rng.normal(), "cur_phase3plus": 0.0,
                         "y_3m": float(share >= 0.2), "y_3m_share": share,
                         "label_month_3m": m + pd.DateOffset(months=3)})
    return pd.DataFrame(rows)


def predictions(n_areas=40, start="2019-01-01", end="2025-12-01", seed=1) -> pd.DataFrame:
    """Out-of-sample style rows: y, model prob, FEWS NET share and flag, label month."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in pd.date_range(start, end, freq="MS"):
        for i in range(n_areas):
            risk = rng.beta(1, 8)
            share = float(np.clip(2 * risk + rng.normal(0, 0.15), 0, 1))
            rows.append({"month": m, "admin1_code": f"A{i:02d}", "location_code": ["AAA", "BBB"][i % 2],
                         "y": int(rng.random() < risk), "prob": float(np.clip(risk + rng.normal(0, 0.1), 0.001, 0.999)),
                         "bench_share": share, "bench_phase3plus": int(share >= 0.2),
                         "label_month": m + pd.DateOffset(months=3)})
    return pd.DataFrame(rows)
