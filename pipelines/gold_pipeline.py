# Databricks notebook source
# MAGIC %md
# MAGIC # Gold: model features, labels and the FEWS NET benchmark
# MAGIC Add this file to the **same** pipeline as `silver_pipeline` (Settings → Source code → add file).
# MAGIC Tables are written to the `gold` schema.
# MAGIC
# MAGIC **Unit of analysis:** admin-1 area × issue month *t*. A forecast issued at the end of month *t* may only use
# MAGIC data dated *t* or earlier.
# MAGIC
# MAGIC **Labels:** for horizon *h* (3 or 6 months), the label is FEWS NET's first *Current Situation* analysis dated
# MAGIC on or after *t + h* (within 4 months, because FEWS NET analyses come every 3–4 months). That analysis is
# MAGIC always dated after *t*, so it can't leak into the features.
# MAGIC
# MAGIC | Table | Grain | Use |
# MAGIC |---|---|---|
# MAGIC | `gold.features_admin1_month` | admin-1 × issue month | Model input + labels (`y_3m`, `y_6m`, onset versions) |
# MAGIC | `gold.fewsnet_benchmark` | admin-1 × issue month × horizon | What FEWS NET itself projected, using only reports published by *t* |

# COMMAND ----------

import dlt
from pyspark.sql import functions as F, Window as W

HORIZONS = [3, 6]
LABEL_WINDOW_MONTHS = 4      # how far past t+h we look for the next FEWS NET analysis
STATE_MAX_AGE_MONTHS = 6     # a "current situation" older than this is treated as unknown
SPINE_START = "2011-01-01"

# COMMAND ----------

def _table_exists(name):
    """spark.catalog.tableExists is blocked inside pipelines; resolving the schema (no data read) works."""
    try:
        spark.read.table(name).schema
        return True
    except Exception:
        return False


def _current():
    """FEWS NET current-situation classifications, one row per admin-1 × analysis month (latest report wins)."""
    c = dlt.read("fewsnet_admin1").where(F.col("scenario") == "current")
    w = W.partitionBy("admin1_code", "period_start").orderBy(F.col("reporting_date").desc())
    return (c.withColumn("_rn", F.row_number().over(w)).where("_rn = 1")
             .select("location_code", "admin1_code", "admin1_name",
                     F.trunc("period_start", "month").alias("analysis_month"),
                     "share_units_phase3plus", "max_phase", "mean_phase", "phase3plus"))


def _spine():
    """Every admin-1 area that FEWS NET classifies × every month from 2011 to the last month of rainfall data."""
    areas = _current().select("location_code", "admin1_code", "admin1_name").distinct()
    # built lazily (no .first()/.collect()), which pipelines require while they plan the graph
    months = (dlt.read("rainfall_admin1_month").agg(F.max("month").alias("_last"))
              .select(F.explode(F.sequence(F.lit(SPINE_START).cast("date"), "_last",
                                           F.expr("INTERVAL 1 MONTH"))).alias("month")))
    return areas.crossJoin(months)


def _labels():
    """admin-1 × issue month with y_3m / y_6m from the next FEWS NET analysis on or after t + h."""
    s = _spine()
    cur = _current().select("admin1_code", "analysis_month", "phase3plus", "share_units_phase3plus")
    for h in HORIZONS:
        c = cur.select(F.col("admin1_code").alias("_a"), F.col("analysis_month").alias(f"label_month_{h}m"),
                       F.col("phase3plus").alias(f"y_{h}m"),
                       F.col("share_units_phase3plus").alias(f"y_{h}m_share"))
        j = s.join(c, (s.admin1_code == c._a)
                   & (c[f"label_month_{h}m"] >= F.add_months(s.month, h))
                   & (c[f"label_month_{h}m"] < F.add_months(s.month, h + LABEL_WINDOW_MONTHS)), "left").drop("_a")
        w = W.partitionBy("admin1_code", "month").orderBy(F.col(f"label_month_{h}m").asc_nulls_last())
        s = j.withColumn("_rn", F.row_number().over(w)).where("_rn = 1").drop("_rn")
    return s


def _state(s):
    """Latest FEWS NET current situation at or before t (what an analyst would know at issue time)."""
    cur = _current().select(F.col("admin1_code").alias("_a"), "analysis_month",
                            F.col("phase3plus").cast("int").alias("cur_phase3plus"),
                            F.col("share_units_phase3plus").alias("cur_share_phase3plus"),
                            F.col("max_phase").alias("cur_max_phase"), F.col("mean_phase").alias("cur_mean_phase"))
    j = s.join(cur, (s.admin1_code == cur._a) & (cur.analysis_month <= s.month)
               & (cur.analysis_month > F.add_months(s.month, -STATE_MAX_AGE_MONTHS)), "left").drop("_a")
    w = W.partitionBy("admin1_code", "month").orderBy(F.col("analysis_month").desc_nulls_last())
    return (j.withColumn("_rn", F.row_number().over(w)).where("_rn = 1").drop("_rn")
             .withColumn("months_since_analysis", F.months_between("month", "analysis_month").cast("int"))
             .drop("analysis_month"))

# COMMAND ----------

@dlt.table(
    name="gold.features_admin1_month",
    comment="Model table: admin-1 × issue month. Features use data dated <= month; labels come from later FEWS NET analyses.",
)
@dlt.expect("label_after_issue_3m", "label_month_3m IS NULL OR label_month_3m > month")
@dlt.expect("label_after_issue_6m", "label_month_6m IS NULL OR label_month_6m > month")
@dlt.expect("one_row_per_area_month", "admin1_code IS NOT NULL AND month IS NOT NULL")
def features_admin1_month():
    s = _state(_labels())
    by_area = W.partitionBy("admin1_code").orderBy("month")
    last = lambda n: by_area.rowsBetween(-(n - 1), 0)          # the n months ending at t (inclusive)
    prior = lambda n, gap: by_area.rowsBetween(-(n + gap - 1), -gap)

    # --- FEWS NET history (persistence is the strongest baseline signal) ---
    s = (s.withColumn("cur_phase3plus_share_12m", F.avg("cur_phase3plus").over(last(12)))
          .withColumn("cur_share_change_12m",
                      F.col("cur_share_phase3plus") - F.lag("cur_share_phase3plus", 12).over(by_area)))

    # --- Rainfall (CHIRPS anomalies, % of long-term average; 100 = normal) ---
    r = dlt.read("rainfall_admin1_month").select("admin1_code", "month", "rainfall_anomaly_pct",
                                                 "rainfall_3m_anomaly_pct")
    s = (s.join(r, ["admin1_code", "month"], "left")
          .withColumnRenamed("rainfall_anomaly_pct", "rain_1m_anom")
          .withColumnRenamed("rainfall_3m_anomaly_pct", "rain_3m_anom")
          .withColumn("rain_3m_anom_lag3", F.lag("rain_3m_anom", 3).over(by_area))
          .withColumn("rain_6m_anom_mean", F.avg("rain_1m_anom").over(last(6)))
          .withColumn("rain_12m_anom_min3m", F.min("rain_3m_anom").over(last(12))))

    # --- Vegetation (MODIS NDVI anomaly, % of long-term average; 100 = normal) ---
    v = dlt.read("ndvi_admin1_month").select("admin1_code", "month", F.col("ndvi_anomaly_pct").alias("ndvi_anom"))
    s = (s.join(v, ["admin1_code", "month"], "left")
          .withColumn("ndvi_anom_3m_mean", F.avg("ndvi_anom").over(last(3)))
          .withColumn("ndvi_anom_6m_min", F.min("ndvi_anom").over(last(6)))
          .withColumn("ndvi_anom_change_3m", F.col("ndvi_anom") - F.lag("ndvi_anom", 3).over(by_area)))

    # --- Conflict (ACLED via HAPI; HAPI series starts 2015, so zero-fill only from then on) ---
    # HAPI publishes Kenya's conflict only nationally. For a country with no admin-1 series, use the national
    # count spread evenly over its areas (keeps the time signal) and flag it so the model can tell.
    c = dlt.read("conflict_admin1_month").select("admin1_code", "month", "events_total",
                                                 "fatalities_political_violence", "events_civilian_targeting")
    a1_countries = dlt.read("conflict_admin1_month").select("location_code").distinct().withColumn("_has_a1", F.lit(True))
    n_areas = s.select("location_code", "admin1_code").distinct().groupBy("location_code").agg(F.count("*").alias("_n"))
    nat = (dlt.read("conflict_country_month")
           .select("location_code", "month", F.col("events_total").alias("_nat_ev"),
                   F.col("fatalities_political_violence").alias("_nat_fat")))
    c_end = (dlt.read("conflict_admin1_month").select("location_code", "month")
             .unionByName(dlt.read("conflict_country_month").select("location_code", "month"))
             .groupBy("location_code").agg(F.max("month").alias("_c_end")))
    s = (s.join(c, ["admin1_code", "month"], "left").join(c_end, "location_code", "left")
          .join(a1_countries, "location_code", "left").join(n_areas, "location_code", "left")
          .join(nat, ["location_code", "month"], "left")
          .withColumn("conflict_is_national", F.col("_has_a1").isNull().cast("int"))
          .withColumn("_c_cov", (F.col("month") >= F.lit("2015-01-01").cast("date")) & (F.col("month") <= F.col("_c_end")))
          .withColumn("conflict_events", F.when(F.col("_c_cov"), F.when(
              F.col("conflict_is_national") == 1, F.coalesce("_nat_ev", F.lit(0)) / F.col("_n"))
              .otherwise(F.coalesce("events_total", F.lit(0)))))
          .withColumn("conflict_fatalities", F.when(F.col("_c_cov"), F.when(
              F.col("conflict_is_national") == 1, F.coalesce("_nat_fat", F.lit(0)) / F.col("_n"))
              .otherwise(F.coalesce("fatalities_political_violence", F.lit(0)))))
          # civilian targeting is only published at admin-1 (not nationally), so it stays null for Kenya
          .withColumn("conflict_civilian", F.when(F.col("_c_cov") & (F.col("conflict_is_national") == 0),
                                                  F.coalesce("events_civilian_targeting", F.lit(0))))
          .drop("_has_a1", "_n", "_nat_ev", "_nat_fat", "events_civilian_targeting"))
    s = (s
          .withColumn("conflict_events_3m_log", F.log1p(F.sum("conflict_events").over(last(3))))
          .withColumn("conflict_fatalities_3m_log", F.log1p(F.sum("conflict_fatalities").over(last(3))))
          .withColumn("conflict_events_3m_vs_prior12m",
                      F.log1p(F.sum("conflict_events").over(last(3)) / 3)
                      - F.log1p(F.avg("conflict_events").over(prior(12, 4))))
          # expansion: violence against civilians and the fatality trend (escalation), aimed at conflict-driven onsets
          .withColumn("conflict_civilian_3m_log", F.log1p(F.sum("conflict_civilian").over(last(3))))
          .withColumn("conflict_fatalities_3m_vs_prior12m",
                      F.log1p(F.sum("conflict_fatalities").over(last(3)) / 3)
                      - F.log1p(F.avg("conflict_fatalities").over(prior(12, 4))))
          .withColumn("conflict_fatalities_6m_max_log", F.log1p(F.max("conflict_fatalities").over(last(6))))
          .drop("events_total", "fatalities_political_violence", "_c_end", "_c_cov"))

    # --- Displacement (IOM DTM via HAPI, optional): latest known IDP count, carried forward up to 12 months ---
    if _table_exists(f"{spark.conf.get('catalog', 'early_warning')}.bronze.idps"):
        d = dlt.read("idps_admin1_month").select("admin1_code", "month", "idps")
        s = (s.join(d, ["admin1_code", "month"], "left")
              .withColumn("_idp_known", F.last("idps", ignorenulls=True).over(by_area.rowsBetween(-11, 0)))
              .withColumn("idp_log", F.log1p("_idp_known"))
              .withColumn("idp_log_change_6m", F.col("idp_log") - F.lag("idp_log", 6).over(by_area))
              .withColumn("has_idp_data", F.col("idp_log").isNotNull().cast("int"))
              .drop("idps", "_idp_known"))
    else:
        s = (s.withColumn("idp_log", F.lit(None).cast("double"))
              .withColumn("idp_log_change_6m", F.lit(None).cast("double"))
              .withColumn("has_idp_data", F.lit(0)))

    # --- Staple prices (WFP; median across markets, log changes) ---
    p = dlt.read("prices_admin1_month").select("admin1_code", "month", "staple_logprice_mom", "staple_logprice_yoy")
    s = (s.join(p, ["admin1_code", "month"], "left")
          .withColumn("price_yoy", F.col("staple_logprice_yoy"))
          .withColumn("price_mom_3m_mean", F.avg("staple_logprice_mom").over(last(3)))
          .withColumn("price_yoy_max_6m", F.max("staple_logprice_yoy").over(last(6)))
          .withColumn("has_price_data", F.col("price_yoy_max_6m").isNotNull().cast("int"))
          .drop("staple_logprice_mom", "staple_logprice_yoy"))

    # --- Season and onset labels ---
    moy = F.month("month")
    s = (s.withColumn("month_of_year", moy)
          .withColumn("month_sin", F.sin(2 * 3.141592653589793 * moy / 12))
          .withColumn("month_cos", F.cos(2 * 3.141592653589793 * moy / 12)))
    for h in HORIZONS:
        # onset: not in 3+ at issue time, in 3+ at the horizon (the hard, useful case for early warning)
        s = s.withColumn(f"y_{h}m_onset",
                         F.when(F.col("cur_phase3plus") == 0, F.col(f"y_{h}m").cast("int")))
        s = s.withColumn(f"y_{h}m", F.col(f"y_{h}m").cast("int"))
    return s

# COMMAND ----------

@dlt.table(
    name="gold.fewsnet_benchmark",
    comment="FEWS NET's own projection for each label month, using only reports published on or before the issue month.",
)
@dlt.expect("published_by_issue", "bench_reporting_month IS NULL OR bench_reporting_month <= month")
def fewsnet_benchmark():
    lab = _labels()
    proj = (dlt.read("fewsnet_admin1").where(F.col("scenario").isin("near_term", "medium_term"))
            .select(F.col("admin1_code").alias("_a"), "scenario",
                    F.trunc("period_start", "month").alias("p_start"), F.trunc("period_end", "month").alias("p_end"),
                    F.trunc("reporting_date", "month").alias("bench_reporting_month"),
                    F.col("phase3plus").cast("int").alias("bench_phase3plus"),
                    F.col("share_units_phase3plus").alias("bench_share")))
    out = None
    for h in HORIZONS:
        l = lab.select("location_code", "admin1_code", "month", F.col(f"label_month_{h}m").alias("label_month"),
                       F.col(f"y_{h}m").cast("int").alias("y")).where(F.col("label_month").isNotNull())
        j = l.join(proj, (l.admin1_code == proj._a) & (proj.bench_reporting_month <= l.month)
                   & (proj.p_start <= l.label_month) & (proj.p_end >= l.label_month), "left").drop("_a")
        w = W.partitionBy("admin1_code", "month").orderBy(F.col("bench_reporting_month").desc_nulls_last(),
                                                          F.col("p_start").desc_nulls_last())
        j = (j.withColumn("_rn", F.row_number().over(w)).where("_rn = 1").drop("_rn", "p_start", "p_end")
              .withColumn("horizon_months", F.lit(h)))
        out = j if out is None else out.unionByName(j)
    return out
