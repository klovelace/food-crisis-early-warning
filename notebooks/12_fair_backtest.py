# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 12 · Fair head-to-head with FEWS NET, independent IPC check, and the expansion ablation
# MAGIC Notebook 08 asked "how good is the watchlist?". This notebook asks the harder question: **on equal terms, does
# MAGIC the open model add anything to FEWS NET?**
# MAGIC
# MAGIC 1. **Matched budget, same rows, same horizon.** Only rows where FEWS NET had a projection covering the label
# MAGIC    month. Each issue month the model may flag exactly as many areas as FEWS NET flagged. Same horizon for both,
# MAGIC    so neither gets a longer lead window. Reported: precision, recall, false alarms per hit, with 95% intervals
# MAGIC    from a block bootstrap over issue months.
# MAGIC 2. **Onset events under the matched budget:** who caught each real onset, on identical rows.
# MAGIC 3. **Independent labels:** the same comparison scored against IPC analyses (HDX HAPI, 2021+) instead of
# MAGIC    FEWS NET's own classifications.
# MAGIC 4. **Expansion ablation:** does adding civilian targeting, fatality escalation and displacement help, overall
# MAGIC    and on the conflict-driven onsets in Tigray, Afar and Amhara that the base model missed?
# MAGIC
# MAGIC Input: `gold.backtest_onset_all` (notebook 07, out of sample 2019–2025), `silver.ipc_admin1`.
# MAGIC Output: `gold.fair_backtest_summary`, `gold.fair_onset_events`, and the dashboard views
# MAGIC `gold.dash_fair_scores` and `gold.dash_fair_onsets` (page 2 of the dashboard).

# COMMAND ----------

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

dbutils.widgets.text("catalog", "early_warning", "Catalog name")
catalog = dbutils.widgets.get("catalog")
spark.sql(f"USE CATALOG {catalog}")

N_BOOT = 1000
RNG = np.random.default_rng(42)
CONFLICT_AREAS = {"ET01": "Tigray", "ET02": "Afar", "ET03": "Amhara"}

allp = spark.table("gold.backtest_onset_all").toPandas()
for c in ["month", "label_month"]:
    allp[c] = pd.to_datetime(allp[c])
allp["y"] = allp["y"].astype(int)

# best model per horizon = highest pooled PR-AUC (the one notebook 07 registers)
pr = (allp.groupby(["horizon_months", "feature_set", "model"])
          .apply(lambda g: average_precision_score(g.y, g.prob)).rename("pr_auc").reset_index())
best = pr.loc[pr.groupby("horizon_months").pr_auc.idxmax()]
display(pr.sort_values(["horizon_months", "pr_auc"], ascending=[True, False]).round(3))
print("best per horizon:", best[["horizon_months", "feature_set", "model"]].values.tolist())

def pick(h, fs=None, model=None):
    b = best[best.horizon_months == h].iloc[0]
    return allp[(allp.horizon_months == h) & (allp.feature_set == (fs or b.feature_set))
                & (allp.model == (model or b.model))].copy()

# COMMAND ----------

# MAGIC %md ### Helpers: matched budget, metrics, block bootstrap

# COMMAND ----------

def matched_flags(d, budget_col="bench_phase3plus"):
    """Within each issue month, flag the model's top-K areas, K = number FEWS NET flagged that month."""
    d = d.sort_values(["month", "prob"], ascending=[True, False]).copy()
    d["_rank"] = d.groupby("month").cumcount() + 1
    d["_k"] = d.groupby("month")[budget_col].transform("sum")
    d["model_flag"] = (d["_rank"] <= d["_k"]).astype(int)
    return d.drop(columns=["_rank", "_k"])


def metrics(y, flag):
    y, flag = np.asarray(y, int), np.asarray(flag, int)
    hits, alerts = int((y & flag).sum()), int(flag.sum())
    return {"rows": len(y), "onsets": int(y.sum()), "alerts": alerts, "hits": hits,
            "precision": hits / alerts if alerts else np.nan,
            "recall": hits / y.sum() if y.sum() else np.nan,
            "false_alarms_per_hit": (alerts - hits) / hits if hits else np.nan}


def boot_diff(d, ycol, a, b, stat):
    """95% interval for stat(a) - stat(b), resampling whole issue months (keeps within-month correlation)."""
    d = d.reset_index(drop=True)
    codes = pd.factorize(d["month"])[0]
    idx = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
    y, fa, fb = d[ycol].to_numpy(int), d[a].to_numpy(int), d[b].to_numpy(int)
    out = []
    for _ in range(N_BOOT):
        take = np.concatenate([idx[k] for k in RNG.integers(0, len(idx), len(idx))])
        out.append(metrics(y[take], fa[take])[stat] - metrics(y[take], fb[take])[stat])
    out = np.array(out, float)
    return np.nanpercentile(out, 2.5), np.nanpercentile(out, 97.5)

# COMMAND ----------

# MAGIC %md ### 1 · Matched budget vs FEWS NET (FEWS NET's outcome labels)

# COMMAND ----------

summary, rows = [], []
for h in sorted(allp.horizon_months.unique()):
    d = pick(h)
    d = d[d["bench_phase3plus"].notna()].copy()
    if d.empty:   # FEWS NET's projections reach about 4 months; a fair head-to-head only exists where it projected
        print(f"horizon {h}: FEWS NET had no projection on file covering t+{h}, so there is no like-for-like comparison")
        continue
    d["bench_phase3plus"] = d["bench_phase3plus"].astype(float).astype(int)
    d = matched_flags(d)
    print(f"horizon {h}: {len(d):,} rows with a FEWS NET projection, {d.month.nunique()} issue months")
    tag = "{} ({})".format(*best[best.horizon_months == h][["model", "feature_set"]].iloc[0])
    m_fn, m_mo = metrics(d.y, d.bench_phase3plus), metrics(d.y, d.model_flag)
    lo_p, hi_p = boot_diff(d, "y", "model_flag", "bench_phase3plus", "precision")
    lo_r, hi_r = boot_diff(d, "y", "model_flag", "bench_phase3plus", "recall")
    rows += [{"horizon": h, "who": "FEWS NET", **m_fn},
             {"horizon": h, "who": f"model {tag}, same budget", **m_mo,
              "precision_minus_fewsnet_95ci": f"[{lo_p:+.3f}, {hi_p:+.3f}]",
              "recall_minus_fewsnet_95ci": f"[{lo_r:+.3f}, {hi_r:+.3f}]"}]
    # union: what an analyst gets by reading both lists
    d["either"] = (d.model_flag | d.bench_phase3plus).astype(int)
    rows.append({"horizon": h, "who": "FEWS NET + model (union, 2x budget)", **metrics(d.y, d.either)})
    ci = {"precision_diff_lo": lo_p, "precision_diff_hi": hi_p, "recall_diff_lo": lo_r, "recall_diff_hi": hi_r}
    for who, col in [("fewsnet", "bench_phase3plus"), ("model_matched", "model_flag"), ("union", "either")]:
        m = metrics(d.y, d[col])
        summary.append({"label_source": "FEWS NET", "horizon": h, "who": who, **m,
                        **(ci if who == "model_matched" else {})})
display(pd.DataFrame(rows).round(3))

# COMMAND ----------

# MAGIC %md ### 2 · Onset events on identical rows, matched budget
# MAGIC An onset event = area × label month with y = 1. Both sides see exactly the same issue months for it.

# COMMAND ----------

ev_rows, ev_all = [], []
for h in sorted(allp.horizon_months.unique()):
    d = pick(h)
    d = d[d["bench_phase3plus"].notna()]
    if d.empty:
        print(f"horizon {h}: no FEWS NET projections on file, skipped")
        continue
    d = matched_flags(d.assign(bench_phase3plus=lambda x: x.bench_phase3plus.astype(float).astype(int)))
    ev = (d[d.y == 1].groupby(["location_code", "admin1_code", "admin1_name", "label_month"])
            .agg(fewsnet=("bench_phase3plus", "max"), model=("model_flag", "max")).reset_index())
    ev["who"] = np.select([(ev.model == 1) & (ev.fewsnet == 0), (ev.model == 1) & (ev.fewsnet == 1),
                           (ev.model == 0) & (ev.fewsnet == 1)], ["model only", "both", "FEWS NET only"], "neither")
    ev_all.append(ev.assign(horizon=h))
    t = ev.who.value_counts().rename("events").reset_index()
    t["horizon"], t["share"] = h, t.events / len(ev)
    ev_rows.append(t)
    by_c = ev.groupby(["location_code", "who"]).size().unstack(fill_value=0)
    print(f"horizon {h}: {len(ev)} onset events with a FEWS NET projection on file")
    display(by_c.reset_index())
display(pd.concat(ev_rows).round(3)) if ev_rows else print('no comparable horizons')

# COMMAND ----------

# MAGIC %md ### 3 · Independent labels: IPC analyses (HDX HAPI, 2021+)
# MAGIC Outcome = first IPC *current* analysis dated on or after *t + h* (within 4 months), Phase 3+ when at least
# MAGIC 20% of the population is in Phase 3+. Eligible rows: not in Phase 3+ per IPC at *t* either. Ethiopia has had
# MAGIC few public IPC analyses since 2021, so most rows are Somalia, Kenya and South Sudan.

# COMMAND ----------

ipc = spark.table("silver.ipc_admin1").where("ipc_type = 'current'").select(
    "admin1_code", "period_start", "phase3plus").toPandas()
ipc["m"] = pd.to_datetime(ipc.period_start).dt.to_period("M").dt.to_timestamp()
ipc = ipc.sort_values("m")


def ipc_join(d, h):
    """Attach IPC outcome after t+h and IPC state at t (latest analysis within the 6 months before t)."""
    d = d.sort_values("month").copy()
    out = pd.merge_asof(d.assign(_t=d.month + pd.DateOffset(months=h)).sort_values("_t"),
                        ipc.rename(columns={"m": "_t", "phase3plus": "ipc_y", "admin1_code": "admin1_code"})
                           [["admin1_code", "_t", "ipc_y"]],
                        on="_t", by="admin1_code", direction="forward", tolerance=pd.Timedelta(days=120))
    out = pd.merge_asof(out.sort_values("month"),
                        ipc.rename(columns={"m": "month", "phase3plus": "ipc_cur"})[["admin1_code", "month", "ipc_cur"]],
                        on="month", by="admin1_code", direction="backward", tolerance=pd.Timedelta(days=183))
    return out.drop(columns="_t")


ipc_rows, ipc_cov = [], []
for h in sorted(allp.horizon_months.unique()):
    p = pick(h)
    # model's own top-10% watchlist, ranked over all eligible areas that month (as in notebook 08)
    p["watch_10"] = (p.groupby("month").prob.rank(ascending=False, pct=True, method="first") <= 0.10).astype(int)
    j = ipc_join(p, h)
    j = j[j.ipc_y.notna() & (j.ipc_cur == False)].copy()  # noqa: E712 (pandas object column)
    j["ipc_y"] = j.ipc_y.astype(int)
    if j.empty:
        print(f"horizon {h}: no IPC-labelled rows")
        continue
    base = j.ipc_y.mean()
    agree = (j.y == j.ipc_y).mean()
    r = {"horizon": h, "rows": len(j), "ipc_onset_rate": base, "fewsnet_label_agrees_with_ipc": agree,
         "model_pr_auc_vs_ipc": average_precision_score(j.ipc_y, j.prob) if 0 < j.ipc_y.sum() < len(j) else np.nan}
    r["model_pr_auc_lift"] = r["model_pr_auc_vs_ipc"] / base if base else np.nan
    wl = metrics(j.ipc_y, j.watch_10)
    r.update({"watchlist_precision_vs_ipc": wl["precision"], "watchlist_lift_vs_ipc": wl["precision"] / base if base else np.nan,
              "watchlist_alerts": wl["alerts"]})
    f = j[j["bench_phase3plus"].notna()]
    f = matched_flags(f.assign(bench_phase3plus=lambda x: x.bench_phase3plus.astype(float).astype(int))) if len(f) else f
    if len(f):
        ipc_cov.append(f.assign(horizon=h))
        mf, mm = metrics(f.ipc_y, f.bench_phase3plus), metrics(f.ipc_y, f.model_flag)
        lo_p, hi_p = boot_diff(f, "ipc_y", "model_flag", "bench_phase3plus", "precision")
        lo_r, hi_r = boot_diff(f, "ipc_y", "model_flag", "bench_phase3plus", "recall")
        r.update({"precision_minus_fewsnet_95ci": f"[{lo_p:+.3f}, {hi_p:+.3f}]",
                  "recall_minus_fewsnet_95ci": f"[{lo_r:+.3f}, {hi_r:+.3f}]"})
        r.update({"same_rows_n": len(f), "fewsnet_precision_vs_ipc": mf["precision"], "fewsnet_recall_vs_ipc": mf["recall"],
                  "model_precision_vs_ipc_same_budget": mm["precision"], "model_recall_vs_ipc_same_budget": mm["recall"]})
        ci = {"precision_diff_lo": lo_p, "precision_diff_hi": hi_p, "recall_diff_lo": lo_r, "recall_diff_hi": hi_r}
        for who, m in [("fewsnet", mf), ("model_matched", mm)]:
            summary.append({"label_source": "IPC", "horizon": h, "who": who, **m,
                            **(ci if who == "model_matched" else {})})
    summary.append({"label_source": "IPC", "horizon": h, "who": "model_watchlist_top10", **wl})
    ipc_rows.append(r)
display(pd.DataFrame(ipc_rows).round(3))
# which countries and years the head-to-head IPC rows come from (IPC analyses are not a random sample of areas)
if ipc_cov:
    cov = pd.concat(ipc_cov)
    display(cov.groupby(["horizon", "location_code"])
               .agg(rows=("ipc_y", "size"), onsets=("ipc_y", "sum"), first=("month", "min"), last=("month", "max"),
                    fewsnet_flags=("bench_phase3plus", "sum"))
               .reset_index().sort_values(["horizon", "rows"], ascending=[True, False]))

# COMMAND ----------

# MAGIC %md ### 4 · Expansion ablation: base vs expanded features (same model type)

# COMMAND ----------

abl = []
for h in sorted(allp.horizon_months.unique()):
    kind = best[best.horizon_months == h].model.iloc[0]
    for fs in ["base", "expanded"]:
        p = pick(h, fs=fs, model=kind)
        p["watch_10"] = (p.groupby("month").prob.rank(ascending=False, pct=True, method="first") <= 0.10).astype(int)
        eth = p[p.location_code == "ETH"]
        conf = p[p.admin1_code.isin(CONFLICT_AREAS) & p.month.dt.year.between(2020, 2022)]
        conf_ev = conf[conf.y == 1].groupby(["admin1_code", "label_month"]).watch_10.max()
        abl.append({"horizon": h, "model": kind, "feature_set": fs,
                    "pr_auc": average_precision_score(p.y, p.prob),
                    "pr_auc_ethiopia": average_precision_score(eth.y, eth.prob) if 0 < eth.y.sum() < len(eth) else np.nan,
                    "watchlist_precision": metrics(p.y, p.watch_10)["precision"],
                    "watchlist_recall": metrics(p.y, p.watch_10)["recall"],
                    "conflict_onsets_2020_22": len(conf_ev), "conflict_onsets_watchlisted": int(conf_ev.sum())})
display(pd.DataFrame(abl).round(3))

# COMMAND ----------

# MAGIC %md ### Save the summary, the onset events and the dashboard views

# COMMAND ----------

out = pd.DataFrame(summary)
for c in ["precision_diff_lo", "precision_diff_hi", "recall_diff_lo", "recall_diff_hi"]:
    out[c] = out[c].astype(float) if c in out else np.nan
(spark.createDataFrame(out).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.fair_backtest_summary"))
spark.sql("COMMENT ON TABLE gold.fair_backtest_summary IS 'Fair head-to-head (notebook 12): model vs FEWS NET at a "
          "matched monthly alert budget on identical rows, scored against FEWS NET and IPC outcomes'")
display(out.round(3))

events = pd.concat(ev_all)[["horizon", "location_code", "admin1_code", "admin1_name", "label_month",
                            "fewsnet", "model", "who"]]
events[["fewsnet", "model"]] = events[["fewsnet", "model"]].astype(int)
(spark.createDataFrame(events).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("gold.fair_onset_events"))
spark.sql("COMMENT ON TABLE gold.fair_onset_events IS 'Onset events with a FEWS NET projection on file (notebook 12): "
          "who flagged each one at a matched monthly alert budget'")

import os, sys
sys.path.append(os.path.abspath("../src"))
from countries import sql_case
COUNTRY = sql_case("location_code")

spark.sql("""
CREATE OR REPLACE VIEW gold.dash_fair_scores (
  horizon_months COMMENT 'Forecast horizon in months',
  scored_against COMMENT 'Outcome labels: FEWS NET later analyses, or independent IPC analyses (2021+)',
  who COMMENT '1 FEWS NET; 2 Model at the same alert budget; 3 Both lists combined (twice the alerts)',
  metric COMMENT 'Precision (share of alerts that came true) or Recall (share of onsets alerted)',
  value COMMENT 'Metric value',
  gap_vs_fewsnet_lo COMMENT 'Model minus FEWS NET, lower end of the 95% block-bootstrap interval (model rows only)',
  gap_vs_fewsnet_hi COMMENT 'Model minus FEWS NET, upper end of the 95% interval (model rows only)',
  area_months COMMENT 'Rows compared (area x issue month, both sides see the same rows)',
  onsets COMMENT 'Onsets among those rows',
  alerts COMMENT 'Areas flagged',
  hits COMMENT 'Flagged areas that moved into Phase 3+'
) COMMENT 'Fair head-to-head (notebook 12): model vs FEWS NET at a matched monthly alert budget on identical rows'
AS SELECT horizon,
          CASE label_source WHEN 'IPC' THEN 'Independent IPC analyses' ELSE 'FEWS NET later analyses' END,
          CASE who WHEN 'fewsnet' THEN '1 FEWS NET' WHEN 'model_matched' THEN '2 Model, same budget'
                   ELSE '3 Both lists (2x alerts)' END,
          m.metric, CASE m.metric WHEN 'Precision' THEN precision ELSE recall END,
          CASE m.metric WHEN 'Precision' THEN precision_diff_lo ELSE recall_diff_lo END,
          CASE m.metric WHEN 'Precision' THEN precision_diff_hi ELSE recall_diff_hi END,
          rows, onsets, alerts, hits
FROM gold.fair_backtest_summary
CROSS JOIN (SELECT 'Precision' AS metric UNION ALL SELECT 'Recall') m
WHERE who IN ('fewsnet', 'model_matched', 'union')
""")

spark.sql(f"""
CREATE OR REPLACE VIEW gold.dash_fair_onsets (
  horizon_months COMMENT 'Forecast horizon in months',
  country COMMENT 'Country name',
  admin1_code COMMENT 'Admin-1 p-code',
  area COMMENT 'Admin-1 area name',
  onset_month COMMENT 'Month the area was found in Phase 3+ (onset)',
  caught_by COMMENT 'Who flagged it ahead, at the same alert budget on the same rows: 1 Model only; 2 Both; 3 FEWS NET only; 4 Neither'
) COMMENT 'Onsets with a FEWS NET projection on file, and who flagged each at a matched alert budget (notebook 12)'
AS SELECT horizon, {COUNTRY}, admin1_code, admin1_name, CAST(label_month AS DATE),
          CASE who WHEN 'model only' THEN '1 Model only' WHEN 'both' THEN '2 Both'
                   WHEN 'FEWS NET only' THEN '3 FEWS NET only' ELSE '4 Neither' END
FROM gold.fair_onset_events
""")
display(spark.sql("SELECT * FROM gold.dash_fair_scores ORDER BY scored_against, metric, who"))
display(spark.sql("SELECT country, caught_by, count(*) AS onsets FROM gold.dash_fair_onsets GROUP BY ALL ORDER BY 1, 2"))