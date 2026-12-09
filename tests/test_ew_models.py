import numpy as np
import pandas as pd
import pytest

import ew_models as ew
from helpers import features

YEARS = [2021, 2022]


@pytest.mark.parametrize("kind", ["hgb", "logreg"])
def test_backtest_onset_shapes_and_columns(kind):
    df = features()
    p = ew.backtest_onset(df, kind, 3, ["f1", "f2"], YEARS, precision_target=0.5)
    assert set(p.month.dt.year) == set(YEARS)
    assert {"y", "prob", "label_month", "pred_f1", "pred_acc", "pred_prec"} <= set(p.columns)
    assert p.prob.between(0, 1).all()


def test_backtest_onset_has_no_label_leakage():
    """Changing labels that resolve on or after the test year's start must not change that year's predictions."""
    df = features()
    base = ew.backtest_onset(df, "hgb", 3, ["f1", "f2"], [2022], precision_target=0.5)
    late = df.label_month_3m >= pd.Timestamp("2022-01-01")
    flipped = df.copy()
    flipped.loc[late, "y_3m"] = 1 - flipped.loc[late, "y_3m"]
    other = ew.backtest_onset(flipped, "hgb", 3, ["f1", "f2"], [2022], precision_target=0.5)
    np.testing.assert_allclose(base.prob.to_numpy(), other.prob.to_numpy())


def test_holdout_country_never_in_training():
    df = features()
    p = ew.backtest_onset(df, "hgb", 3, ["f1"], YEARS, precision_target=0.5, holdout=["AAA"])
    assert set(p.location_code) == {"AAA"}
    assert (p.n_train == len(df[(df.location_code != "AAA") & (df.label_month_3m < "2021-01-01")])).any()


def test_no_country_identity_option():
    df = features()
    with_c = ew.backtest_onset(df, "hgb", 3, ["f1"], YEARS, precision_target=0.5)
    without = ew.backtest_onset(df, "hgb", 3, ["f1"], YEARS, precision_target=0.5, categorical=[])
    assert len(with_c) == len(without)
    assert "location_code" not in ew.make_model("hgb", ["f1"], []).named_steps["pre"].transformers[1][2]


def test_only_onset_eligible_rows_are_scored():
    df = features()
    df.loc[df.index % 5 == 0, "cur_phase3plus"] = 1.0
    p = ew.backtest_onset(df, "hgb", 3, ["f1"], YEARS, precision_target=0.5)
    in_crisis = df[df.cur_phase3plus == 1][["admin1_code", "month"]]
    assert p.merge(in_crisis, on=["admin1_code", "month"]).empty
