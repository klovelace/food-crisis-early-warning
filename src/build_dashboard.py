"""Write dashboards/early_warning.lvdash.json: the AI/BI dashboard as code (layout in docs/DASHBOARD.md).

python src/build_dashboard.py           -> regenerates the JSON; deploy with `databricks bundle deploy`
python src/build_dashboard.py --check   -> exits 1 if the committed JSON is stale (run in CI)
"""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "dashboards" / "early_warning.lvdash.json"
RISK, HIST, SKILL, FAIR, FONS = "3d825c3a", "f5000603", "cc4e8b4b", "5be0f1a2", "7c19d4e3"

OUTLOOK_COLORS = {"1 In Phase 3+ now": "#E67800", "2 Watchlist: 3 months": "#6A3D9A",
                  "3 Watchlist: 6 months": "#B9A3D6", "4 Not on watchlist": "#E0E0E0"}
WHO_COLORS = {"1 FEWS NET": "#D94801", "2 Model, same budget": "#08519C", "3 Both lists (2x alerts)": "#9E9E9E"}
CAUGHT_COLORS = {"1 Model only": "#08519C", "2 Both": "#BDBDBD", "3 FEWS NET only": "#D94801", "4 Neither": "#525252"}


def dataset(name, display, source, measures=()):
    ms = [{"name": "count", "expr": "COUNT(*)", "displayName": "Count"}]
    ms += [{"name": n, "expr": e, "displayName": d} for n, e, d in measures]
    return {"name": name, "displayName": display,
            "config": {"version": "1.1", "source": f"early_warning.gold.{source}",
                       "dimensions": [{"expr": "source.*"}], "measures": ms}}


def field(f):
    if f.startswith("measure("):
        return {"name": f, "expression": f"MEASURE(`{f[8:-1]}`)"}
    if f.startswith("avg("):
        return {"name": f, "expression": f"AVG(`{f[4:-1]}`)"}
    return {"name": f, "expression": f"`{f}`"}


def widget(name, ds, fields, spec, pos, filters=(), orders=(), disaggregated=False):
    q = {"datasetName": ds, "fields": [field(f) for f in fields], "disaggregated": disaggregated}
    if filters:
        q["filters"] = [{"expression": e} for e in filters]
    if orders:
        q["orders"] = [{"direction": d, "expression": f"`{c}`"} for c, d in orders]
    spec = {**spec, "data": {"queryName": "main_query"}}
    return {"widget": {"name": name, "queries": [{"name": "main_query", "query": q}], "spec": spec},
            "position": dict(zip(["x", "y", "width", "height"], pos))}


def frame(title, subtitle=None):
    f = {"showTitle": True, "title": title}
    if subtitle:
        f.update(showDescription=True, description=subtitle)
    return f


def colors(field_name, mapping):
    return {"fieldName": field_name, "scale": {"type": "categorical",
            "mappings": [{"value": v, "color": c} for v, c in mapping.items()]}}


def counter(name, measure, title, pos):
    return widget(name, RISK, [f"measure({measure})"],
                  {"frame": frame(title), "version": 2, "widgetType": "counter",
                   "encodings": {"value": {"fieldName": f"measure({measure})"}}}, pos)


def text(name, lines, pos):
    return {"widget": {"name": name, "multilineTextboxSpec": {"lines": lines}},
            "position": dict(zip(["x", "y", "width", "height"], pos))}


def filt(name, ds, col, title, pos, single=False, default=None):
    qn = f"filter_{name}"
    spec = {"version": 2, "frame": frame(title),
            "widgetType": "filter-single-select" if single else "filter-multi-select",
            "encodings": {"fields": [{"fieldName": col, "queryName": qn}]}}
    if default:
        spec["selection"] = {"defaultSelection": {"values": {"dataType": "STRING", "values": [{"value": default}]}}}
    return {"widget": {"name": name, "queries": [{"name": qn, "query": {
                "datasetName": ds, "fields": [field(col), {"name": f"{col}_associativity",
                "expression": "COUNT_IF(`associative_filter_predicate_group`)"}], "disaggregated": False}}],
                       "spec": spec},
            "position": dict(zip(["x", "y", "width", "height"], pos))}


def table(name, ds, cols, title, pos, **kw):
    return widget(name, ds, [c for c, _ in cols],
                  {"frame": frame(title), "version": 2, "widgetType": "table",
                   "encodings": {"columns": [{"fieldName": c, "displayName": d} for c, d in cols]}},
                  pos, disaggregated=True, **kw)


ABOUT = [
    "**Watchlist** = the 10% of areas not yet in IPC Phase 3+ with the highest model risk of being in Phase 3+ "
    "at FEWS NET's analysis about 3 or 6 months out. In the 2019–2025 backtest across 23 countries, about 35% of "
    "watchlisted areas really moved into Phase 3+ (3× chance), even with every input treated as a month late. ",
    "Open data only (CHIRPS rainfall, MODIS NDVI, ACLED conflict, WFP prices). "
    "It complements FEWS NET and does not replace it.",
]
FAIR_NOTE = [
    "**A fair test against FEWS NET, 3 months ahead.** Both sides are scored on the same areas and months (only where "
    "FEWS NET had a projection on file), and each month the model may flag only as many areas as FEWS NET flagged. "
    "Forecasts issued 2019–2025, out of sample. FEWS NET's projections do not reach 6 months, so there is no fair "
    "6-month comparison.\n\n",
    "Against FEWS NET's own later analyses FEWS NET is clearly more accurate. Against independent IPC analyses "
    "(2021 onward, 1,233 area-months, a small sample) there is no detectable difference. With a country left out of "
    "training the model keeps most of its skill (average precision .35 to .29). Its value is as a second look at "
    "areas FEWS NET has not flagged, not a replacement.",
]

page1 = [
    counter("counter_phase3plus_now", "phase3plus_now", "In Phase 3+ now", (0, 0, 2, 3)),
    counter("counter_watchlist_3m", "watchlist_3m", "Watchlist: 3 months", (2, 0, 2, 3)),
    counter("counter_watchlist_6m", "watchlist_6m", "Watchlist: 6 months", (4, 0, 2, 3)),
    filt("filter_region", RISK, "region", "Region", (6, 0, 3, 3)),
    filt("filter_country", RISK, "country", "Country", (9, 0, 3, 3)),
    text("text_about", ABOUT, (0, 3, 12, 2)),
    widget("map_area_risk", RISK,
           ["outlook", "latitude", "longitude", "area", "onset_risk_3m", "onset_risk_6m",
            "rain_3m_anomaly_pct", "vegetation_anomaly_pct"],
           {"frame": frame("Outlook by area"), "version": 2, "widgetType": "symbol-map",
            "encodings": {"coordinates": {"coordinateType": "longitude-latitude",
                                          "latitude": {"fieldName": "latitude"},
                                          "longitude": {"fieldName": "longitude"}},
                          "color": colors("outlook", OUTLOOK_COLORS),
                          "extra": [{"fieldName": f} for f in ["area", "onset_risk_3m", "onset_risk_6m",
                                                               "rain_3m_anomaly_pct", "vegetation_anomaly_pct"]]}},
           (0, 5, 6, 12), disaggregated=True),
    table("table_top_risk", RISK,
          [("watchlist_rank_6m", "#"), ("country", "Country"), ("area", "Area"), ("outlook", "Outlook"),
           ("onset_risk_6m", "6-mo risk"), ("onset_risk_3m", "3-mo risk"),
           ("rain_3m_anomaly_pct", "Rain % avg"), ("vegetation_anomaly_pct", "NDVI % avg")],
          "Top 25 areas by 6-month onset risk", (6, 5, 6, 12),
          filters=["`watchlist_rank_6m` <= 25"], orders=[("watchlist_rank_6m", "ASC")]),
]

def fair_bar(name, scored_against, title, pos):
    return widget(name, FAIR, ["metric", "who", "avg(value)"],
                  {"frame": frame(title, "Same rows, same number of alerts per month, 3 months ahead"),
                   "version": 3, "mark": {"layout": "group"}, "widgetType": "bar",
                   "encodings": {"x": {"fieldName": "avg(value)", "scale": {"type": "quantitative"},
                                       "format": {"type": "number-percent"}, "axis": {"title": "Rate"}},
                                 "y": {"fieldName": "metric", "scale": {"type": "categorical"}, "axis": {"title": "Metric"}},
                                 "color": {**colors("who", WHO_COLORS), "legend": {"title": "Forecaster"}}}},
                  pos, filters=[f"`scored_against` = '{scored_against}'", "`horizon_months` = 3"])


page2 = [
    text("text_fair_note", FAIR_NOTE, (0, 0, 12, 3)),
    fair_bar("bar_fair_vs_fewsnet", "FEWS NET later analyses", "Scored against FEWS NET's later analyses", (0, 3, 6, 6)),
    fair_bar("bar_fair_vs_ipc", "Independent IPC analyses", "Scored against independent IPC analyses (2021+)", (6, 3, 6, 6)),
    table("table_fair_gap", FAIR,
          [("scored_against", "Scored against"), ("metric", "Metric"), ("value", "Model"),
           ("gap_vs_fewsnet_lo", "Model minus FEWS NET: low"), ("gap_vs_fewsnet_hi", "high"),
           ("area_months", "Area-months"), ("onsets", "Onsets")],
          "Model minus FEWS NET, 95% interval (an interval that excludes 0 is a real difference)", (0, 9, 12, 4),
          filters=["`who` = '2 Model, same budget'", "`horizon_months` = 3"],
          orders=[("scored_against", "ASC"), ("metric", "ASC")]),
    widget("bar_fair_onsets_country", FONS, ["country", "caught_by", "measure(count)"],
           {"frame": frame("Who caught each onset, by country",
                           "Onsets with a FEWS NET projection on file; same alert budget, 3 months ahead"),
            "version": 3, "mark": {"layout": "stack"}, "widgetType": "bar",
            "encodings": {"x": {"fieldName": "measure(count)", "scale": {"type": "quantitative"},
                                "axis": {"title": "Onsets"}},
                          "y": {"fieldName": "country", "scale": {"type": "categorical"}, "axis": {"title": "Country"}},
                          "color": {**colors("caught_by", CAUGHT_COLORS), "legend": {"title": "Caught by"}}}},
           (0, 13, 6, 8), filters=["`horizon_months` = 3"]),
    widget("bar_watchlist_skill", SKILL, ["watchlist", "horizon_months", "avg(hit_rate)"],
           {"frame": frame("Model watchlist hit rate (all areas)", "Share of watchlisted areas that moved into Phase 3+"),
            "version": 3, "mark": {"layout": "group"}, "widgetType": "bar",
            "encodings": {"x": {"fieldName": "avg(hit_rate)", "scale": {"type": "quantitative"},
                                "format": {"type": "number-percent"}, "axis": {"title": "Hit rate"}},
                          "y": {"fieldName": "watchlist", "scale": {"type": "categorical"}, "axis": {"title": "Watchlist"}},
                          "color": {"fieldName": "horizon_months", "scale": {"type": "categorical"},
                                    "legend": {"title": "Horizon (months)"}}}},
           (6, 13, 6, 8)),
    filt("filter_area", HIST, "area", "Area", (0, 21, 3, 2), single=True, default="Mandera"),
    widget("line_area_history", HIST, ["month", "avg(share_units_phase3plus)", "avg(onset_risk_6m)"],
           {"frame": frame("Area history: Phase 3+ share vs 6-month onset risk",
                           "Risk is out of sample and shown only while the area is not in Phase 3+"),
            "version": 3, "widgetType": "line",
            "encodings": {"x": {"fieldName": "month", "scale": {"type": "temporal"}, "axis": {"title": "Month"}},
                          "y": {"fields": [{"fieldName": "avg(share_units_phase3plus)", "displayName": "Phase 3+ share"},
                                           {"fieldName": "avg(onset_risk_6m)", "displayName": "Onset risk (6 mo)"}],
                                "scale": {"type": "quantitative"}, "axis": {"title": "Share / probability"}}}},
           (3, 21, 9, 6)),
    table("table_fair_onsets", FONS,
          [("country", "Country"), ("area", "Area"), ("onset_month", "Onset month"), ("caught_by", "Caught by")],
          "Onset events (fair comparison, 3 months ahead)", (0, 27, 12, 6),
          filters=["`horizon_months` = 3"], orders=[("onset_month", "DESC")]),
]

dash = {
    "datasets": [
        dataset(RISK, "dash_risk_map", "dash_risk_map", [
            ("phase3plus_now", "SUM(in_phase3plus_now)", "In Phase 3+ now"),
            ("watchlist_3m", "SUM(on_watchlist_3m)", "Watchlist: 3 months"),
            ("watchlist_6m", "SUM(on_watchlist_6m)", "Watchlist: 6 months")]),
        dataset(HIST, "dash_area_history", "dash_area_history"),
        dataset(SKILL, "dash_watchlist_skill", "dash_watchlist_skill"),
        dataset(FAIR, "dash_fair_scores", "dash_fair_scores"),
        dataset(FONS, "dash_fair_onsets", "dash_fair_onsets"),
    ],
    "pages": [
        {"name": "164638ea", "displayName": "Outlook now", "layout": page1,
         "pageType": "PAGE_TYPE_CANVAS", "layoutVersion": "GRID_V1"},
        {"name": "2402738c", "displayName": "Track record (backtest)", "layout": page2,
         "pageType": "PAGE_TYPE_CANVAS", "layoutVersion": "GRID_V1"},
    ],
    "uiSettings": {"theme": {"widgetHeaderAlignment": "ALIGNMENT_UNSPECIFIED"}, "applyModeEnabled": False},
}

TEXT = json.dumps(dash, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    if "--check" in sys.argv:   # CI: fail if the committed JSON is out of date with this script
        same = OUT.exists() and OUT.read_text(encoding="utf-8") == TEXT
        print("dashboard JSON is up to date" if same else f"{OUT} is stale: run python src/build_dashboard.py")
        sys.exit(0 if same else 1)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(TEXT, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")
