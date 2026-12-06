# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 08 · Backtest vs FEWS NET: watchlist skill, lead time, case studies
# MAGIC
# MAGIC Humanitarian teams act on a **ranked watchlist**, not a yes/no threshold. So this notebook asks:
# MAGIC
# MAGIC 1. **Watchlist skill:** each month, of the top 10% / 20% riskiest areas (among those not yet in Phase 3+),
# MAGIC    how many really moved into Phase 3+? Compared with chance and with FEWS NET's own projections.
# MAGIC 2. **Lead time:** for every actual onset, how early did the model put the area on the watchlist, and how early
# MAGIC    did FEWS NET project Phase 3+?
# MAGIC 3. **Case studies:** Kenya 2021–22 drought, Ethiopia 2021–22, Somalia 2021–23.
# MAGIC
# MAGIC Input: `gold.backtest_onset` from notebook 07 (out-of-sample, 2019–2025). Output: `gold.backtest_events`.

# COMMAND ----------

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

dbutils.widgets.text("catalog", "early_warning", "Catalog name")
catalog = dbutils.widgets.get("catalog")
spark.sql(f"USE CATALOG {catalog}")

WATCHLIST_SHARES = [0.10, 0.20]

bt = spark.table("gold.backtest_onset").toPandas()
feat = spark.table("gold.features_admin1_month").select(
    "location_code", "admin1_code", "admin1_name", "month", "cur_phase3plus").toPandas()
for c in ["month", "label_month"]:
    bt[c] = pd.to_datetime(bt[c])
feat["month"] = pd.to_datetime(feat["month"])
print(f"{len(bt):,} out-of-sample onset-eligible area-months; horizons {sorted(bt.horizon_months.unique())}")

# rank within each issue month and horizon (all four countries on one list)
bt["rank_pct"] = bt.groupby(["horizon_months", "month"]).prob.rank(ascending=False, pct=True, method="first")
for s in WATCHLIST_SHARES:
    bt[f"watch_{int(s * 100)}"] = (bt.rank_pct <= s).astype(int)

# COMMAND ----------

# MAGIC %md ### 1 · Watchlist skill (precision = share of watchlisted areas that really moved into Phase 3+)

# COMMAND ----------

rows = []
for h, g in bt.groupby("horizon_months"):
    base = g.y.mean()
    rows.append({"horizon": h, "who": "chance (onset rate)", "flagged": len(g), "precision": base, "recall": np.nan,
                 "lift": 1.0})
    for s in WATCHLIST_SHARES:
        w = g[g[f"watch_{int(s * 100)}"] == 1]
        rows.append({"horizon": h, "who": f"model top {int(s * 100)}%", "flagged": len(w), "precision": w.y.mean(),
                     "recall": w.y.sum() / g.y.sum(), "lift": w.y.mean() / base})
    fb = g.dropna(subset=["bench_phase3plus"])
    if len(fb):
        fw = fb[fb.bench_phase3plus == 1]
        rows.append({"horizon": h, "who": "FEWS NET projection (its rows)", "flagged": len(fw),
                     "precision": fw.y.mean() if len(fw) else np.nan,
                     "recall": fw.y.sum() / fb.y.sum() if fb.y.sum() else np.nan,
                     "lift": (fw.y.mean() / fb.y.mean()) if len(fw) and fb.y.mean() else np.nan})
        # model on exactly the FEWS NET rows, flagging as many areas as FEWS NET did each month
        k = fb.groupby("month").bench_phase3plus.sum().rename("k")
        fb2 = fb.join(k, on="month")
        fb2["r"] = fb2.groupby("month").prob.rank(ascending=False, method="first")
        mw = fb2[fb2.r <= fb2.k]
        rows.append({"horizon": h, "who": "model, same rows + same number of flags as FEWS NET", "flagged": len(mw),
                     "precision": mw.y.mean() if len(mw) else np.nan,
                     "recall": mw.y.sum() / fb.y.sum() if fb.y.sum() else np.nan,
                     "lift": (mw.y.mean() / fb.y.mean()) if len(mw) and fb.y.mean() else np.nan})
display(pd.DataFrame(rows).round(3))

# COMMAND ----------

# MAGIC %md ### 2 · Lead time for every actual onset
# MAGIC An **onset event** is an area that was *not* in Phase 3+ and then was, at FEWS NET analysis month *L*.
# MAGIC For each event, the earliest issue month *t* (from either horizon) at which the area was on the model's top-10%
# MAGIC watchlist, or at which FEWS NET's projection said Phase 3+. Lead = months from *t* to *L*.

# COMMAND ----------

ev = bt[bt.y == 1]
def first_lead(flag_col):
    f = ev[ev[flag_col] == 1].assign(lead=lambda d: ((d.label_month.dt.year - d.month.dt.year) * 12
                                                     + d.label_month.dt.month - d.month.dt.month))
    return f.groupby(["admin1_code", "label_month"]).lead.max()

events = (ev.groupby(["location_code", "admin1_code", "admin1_name", "label_month"])
            .agg(max_prob=("prob", "max"), issue_months_seen=("month", "nunique")).reset_index())
events = events.join(first_lead("watch_10").rename("model_lead_months"), on=["admin1_code", "label_month"])
ev = ev.assign(fn_flag=(ev.bench_phase3plus == 1).astype(int))
events = events.join(first_lead("fn_flag").rename("fewsnet_lead_months"), on=["admin1_code", "label_month"])
fn_seen = ev.dropna(subset=["bench_phase3plus"]).groupby(["admin1_code", "label_month"]).size().rename("fewsnet_rows")
events = events.join(fn_seen, on=["admin1_code", "label_month"])

def summary(d):
    return pd.Series({
        "onset_events": len(d),
        "model_flagged_%": d.model_lead_months.notna().mean() * 100,
        "model_flagged_>=6m_ahead_%": (d.model_lead_months >= 6).mean() * 100,
        "fewsnet_had_projection_%": d.fewsnet_rows.notna().mean() * 100,
        "fewsnet_flagged_%": d.fewsnet_lead_months.notna().mean() * 100,
        "model_only_%": (d.model_lead_months.notna() & d.fewsnet_lead_months.isna()).mean() * 100,
        # among events both flagged: who warned first?
        "both_flagged_model_earlier_%": ((d.model_lead_months > d.fewsnet_lead_months).sum()
                                         / max((d.model_lead_months.notna() & d.fewsnet_lead_months.notna()).sum(), 1) * 100),
        "median_model_lead": d.model_lead_months.median(),
        "median_fewsnet_lead": d.fewsnet_lead_months.median(),
    })
display(pd.concat({"all": summary(events)}, axis=1).T.round(1))
display(events.groupby("location_code").apply(summary).round(1).reset_index())

# COMMAND ----------

# MAGIC %md ### 3 · Case studies

# COMMAND ----------

CASES = {
    "Kenya 2021–22 drought": ("KEN", "2021-01-01", "2023-03-01"),
    "Ethiopia 2021–22 (conflict + southern drought)": ("ETH", "2021-01-01", "2023-03-01"),
    "Somalia 2021–23 drought": ("SOM", "2021-01-01", "2023-09-01"),
}

for title, (cc, start, end) in CASES.items():
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    # what really happened: share of the country's areas in Phase 3+ at each FEWS NET analysis
    truth = (feat[(feat.location_code == cc) & feat.month.between(s, e)]
             .groupby("month").cur_phase3plus.mean())
    # what the model said: share of the country's still-not-in-crisis areas on the top-10% 6-month watchlist
    m6 = bt[(bt.location_code == cc) & (bt.horizon_months == 6) & bt.month.between(s, e)]
    watch = m6.groupby("month").watch_10.mean()
    risk = m6.groupby("month").prob.mean()

    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    ax[0].plot(truth.index, truth.values, color="#B4532A", lw=2)
    ax[0].set_ylabel("share of areas\nin Phase 3+")
    ax[0].set_ylim(0, 1)
    ax[0].set_title(title, loc="left", fontsize=11)
    ax[1].plot(risk.index, risk.values, color="#2A6FB4", lw=2, label="mean 6-month onset risk")
    ax[1].plot(watch.index, watch.values, color="#2A6FB4", lw=1.5, ls="--", label="share on top-10% watchlist")
    ax[1].set_ylabel("model, areas not\nyet in Phase 3+")
    ax[1].set_ylim(0, 1)
    ax[1].legend(frameon=False, fontsize=8, loc="upper left")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    display(fig)
    plt.close(fig)

    case_ev = events[(events.location_code == cc) & events.label_month.between(s, e)].sort_values("label_month")
    print(f"{title}: {len(case_ev)} onset events")
    display(case_ev[["admin1_name", "label_month", "max_prob", "model_lead_months", "fewsnet_lead_months"]].round(2))

# COMMAND ----------

# MAGIC %md ### Save event table for the dashboard (Day 9)

# COMMAND ----------

out = events.copy()
out["label_month"] = out.label_month.dt.date
(spark.createDataFrame(out).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.backtest_events"))
spark.sql("COMMENT ON TABLE gold.backtest_events IS 'Each actual onset into Phase 3+ (2019-2025): how many months "
          "ahead the open model watchlisted it (top 10%) vs FEWS NET projected it'")
print(f"gold.backtest_events: {len(out):,} onset events")
