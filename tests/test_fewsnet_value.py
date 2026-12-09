import numpy as np

import fewsnet_value as fv
from helpers import predictions

YEARS = list(range(2019, 2026))


def test_top_k_matches_fewsnet_budget():
    d = predictions()
    f = fv.top_k_flags(d, "prob")
    assert (f.groupby(d.month).sum() == d.groupby("month").bench_phase3plus.sum()).all()


def test_fewsnet_first_ranks_flagged_rows_on_top():
    d = predictions()
    s = fv.fewsnet_first(d)
    assert s[d.bench_phase3plus == 1].min() > s[d.bench_phase3plus == 0].max()


def test_stack_rolling_uses_only_earlier_labels():
    d = predictions()
    base = fv.stack_rolling(d, YEARS)
    assert base[d.month.dt.year == 2019].isna().all()          # first year has nothing earlier to learn from
    flipped = d.copy()
    late = flipped.label_month >= "2023-01-01"
    flipped.loc[late, "y"] = 1 - flipped.loc[late, "y"]
    other = fv.stack_rolling(flipped, YEARS)
    keep = d.month.dt.year <= 2023
    np.testing.assert_allclose(base[keep].dropna(), other[keep].dropna())


def test_bootstrap_interval_is_ordered_and_contains_zero_for_identical_scores():
    d = predictions()
    lo, hi = fv.boot_ap_diff(d, "y", "prob", "prob", n_boot=50)
    assert lo == hi == 0
    lo, hi = fv.boot_ap_diff(d, "y", "prob", "bench_share", n_boot=50)
    assert lo <= hi
