import pandas as pd
import pytest

import watchlist as wl
from helpers import predictions


def test_apportion_sums_exactly_and_is_proportional():
    q = wl.apportion(pd.Series({"a": 40, "b": 60, "c": 3}), 12)
    assert q.sum() == 12
    assert q["b"] >= q["a"] >= q["c"]
    assert wl.apportion(pd.Series({"a": 1}), 0).sum() == 0


@pytest.mark.parametrize("rule", list(wl.RULES))
def test_every_rule_spends_the_same_monthly_budget(rule):
    d = predictions()
    k = wl.global_k(d)
    f = wl.allocate(d, rule)
    assert (f.groupby(d.month).sum() == k).all()


def test_global_rule_is_the_top_ten_percent():
    d = predictions()
    f = wl.allocate(d, "global")
    for _, g in d.assign(f=f).groupby("month"):
        flagged, rest = g[g.f].prob, g[~g.f].prob
        assert flagged.min() >= rest.max()


def test_unknown_rule_raises():
    with pytest.raises(ValueError):
        wl.allocate(predictions(n_areas=5), "nope")


def test_summarize_counts_are_consistent():
    d = predictions()
    s = wl.summarize(d, wl.allocate(d, "half_and_half"))
    assert s["hits"] <= s["alerts"] and s["hits"] <= s["onset_rows"]
    assert 0 <= s["episodes_caught"] <= s["onset_episodes"]
