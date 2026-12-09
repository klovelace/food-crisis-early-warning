import numpy as np
import pandas as pd

import share_target as st
from helpers import features


def test_backtest_share_predicts_in_range_for_test_years_only():
    p = st.backtest_share(features(), 3, ["f1", "f2"], [2021, 2022])
    assert set(p.month.dt.year) == {2021, 2022}
    assert p.pred_share.between(0, 1).all()


def test_backtest_share_has_no_label_leakage():
    df = features()
    base = st.backtest_share(df, 3, ["f1", "f2"], [2022])
    late = df.label_month_3m >= pd.Timestamp("2022-01-01")
    other_df = df.copy()
    other_df.loc[late, "y_3m_share"] = 1 - other_df.loc[late, "y_3m_share"]
    other = st.backtest_share(other_df, 3, ["f1", "f2"], [2022])
    np.testing.assert_allclose(base.pred_share.to_numpy(), other.pred_share.to_numpy())


def test_rank_mean_is_a_percentile():
    a, b = pd.Series([0.1, 0.5, 0.9]), pd.Series([3.0, 1.0, 2.0])
    r = st.rank_mean(a, b)
    assert r.between(0, 1).all() and r.iloc[2] > r.iloc[0]
