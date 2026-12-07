"""Write dashboards/early_warning.lvdash.json: the AI/BI dashboard as code (layout in docs/DASHBOARD.md).

python src/build_dashboard.py   -> regenerates the JSON; deploy with notebooks/10_deploy_dashboard
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "dashboards" / "early_warning.lvdash.json"
RISK, HIST, SKILL, ONS = "3d825c3a", "f5000603", "cc4e8b4b", "992d1aab"

OUTLOOK_COLORS = {"1 In Phase 3+ now": "#E67800", "2 Watchlist: 3 months": "#6A3D9A",
                  "3 Watchlist: 6 months": "#B9A3D6", "4 Not on watchlist": "#E0E0E0"}
WARN_COLORS = {"1 Model only": "#08519C", "2 Both, model first": "#6BAED6", "3 Both, same month": "#BDBDBD",
               "4 Both, FEWS NET first": "#FDAE6B", "5 FEWS NET only": "#D94801", "6 Neither": "#525252"}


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
    "at FEWS NET's analysis about 3 or 6 months out. In the 2019–2025 backtest, about 4 in 10 watchlisted areas "
    "really moved into Phase 3+ (3× chance). ",
    "Open data only (CHIRPS rainfall, MODIS NDVI, ACLED conflict, WFP prices). "
    "It complements FEWS NET and does not replace it.",
]
LEAD_NOTE = [
    "**Lead** = months between the first warning and the onset (the FEWS NET analysis that first found the area in "
    "Phase 3+). In this benchmark every FEWS NET warning came 4 months before the onset (the projection we compare "
    "against), while the model is scored up to 9 months ahead, so leads longer than 4 months favour the model by "
    "construction. 'Neither' onsets were missed by both."
]

page1 = [
    counter("counter_phase3plus_now", "phase3plus_now", "In Phase 3+ now", (0, 0, 3, 3)),
    counter("counter_watchlist_3m", "watchlist_3m", "Watchlist: 3 months", (3, 0, 3, 3)),
    counter("counter_watchlist_6m", "watchlist_6m", "Watchlist: 6 months", (6, 0, 3, 3)),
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
          "Top 15 areas by 6-month onset risk", (6, 5, 6, 12),
          filters=["`watchlist_rank_6m` <= 15"], orders=[("watchlist_rank_6m", "ASC")]),
]

page2 = [
    widget("bar_first_warning_country", ONS, ["country", "first_warning", "measure(count)"],
           {"frame": frame("Who warned first, by country", "247 onsets into Phase 3+; forecasts issued 2019–2025, out of sample"),
            "version": 3, "mark": {"layout": "stack"}, "widgetType": "bar",
            "encodings": {"x": {"fieldName": "measure(count)", "scale": {"type": "quantitative"},
                                "axis": {"title": "Onsets"}},
                          "y": {"fieldName": "country", "scale": {"type": "categorical"}, "axis": {"title": ""}},
                          "color": {**colors("first_warning", WARN_COLORS), "legend": {"title": "Who warned first"}}}},
           (0, 0, 6, 6)),
    widget("bar_model_lead", ONS, ["model_lead_months", "first_warning", "measure(count)"],
           {"frame": frame("How early the model warned", "Onsets the model caught, by months of warning"),
            "version": 3, "mark": {"layout": "stack"}, "widgetType": "bar",
            "encodings": {"x": {"fieldName": "model_lead_months", "scale": {"type": "categorical"},
                                "axis": {"title": "Model lead (months)"}},
                          "y": {"fieldName": "measure(count)", "scale": {"type": "quantitative"},
                                "axis": {"title": "Onsets"}},
                          "color": {**colors("first_warning", WARN_COLORS), "legend": {"title": "Who warned first"}}}},
           (6, 0, 6, 6), filters=["`model_lead_months` IS NOT NULL"]),
    widget("bar_head_start", ONS, ["head_start_months", "first_warning", "measure(count)"],
           {"frame": frame("When both warned: who was earlier", "Right of 0 = model warned earlier (months)"),
            "version": 3, "mark": {"layout": "stack"}, "widgetType": "bar",
            "encodings": {"x": {"fieldName": "head_start_months", "scale": {"type": "categorical"},
                                "axis": {"title": "Model head start (months)"}},
                          "y": {"fieldName": "measure(count)", "scale": {"type": "quantitative"},
                                "axis": {"title": "Onsets"}},
                          "color": {**colors("first_warning", WARN_COLORS), "legend": {"title": "Who warned first"}}}},
           (0, 6, 6, 5), filters=["`who_warned` = 'both'"]),
    widget("bar_watchlist_skill", SKILL, ["watchlist", "horizon_months", "avg(hit_rate)"],
           {"frame": frame("Watchlist hit rate", "Share of watchlisted areas that moved into Phase 3+"),
            "version": 3, "mark": {"layout": "group"}, "widgetType": "bar",
            "encodings": {"x": {"fieldName": "avg(hit_rate)", "scale": {"type": "quantitative"},
                                "format": {"type": "number-percent"}, "axis": {"title": "Hit rate"}},
                          "y": {"fieldName": "watchlist", "scale": {"type": "categorical"}, "axis": {"title": ""}},
                          "color": {"fieldName": "horizon_months", "scale": {"type": "categorical"},
                                    "legend": {"title": "Horizon (months)"}}}},
           (6, 6, 6, 5)),
    text("text_lead_note", LEAD_NOTE, (0, 11, 12, 2)),
    filt("filter_area", HIST, "area", "Area", (0, 13, 3, 2), single=True, default="Turkana"),
    widget("line_area_history", HIST, ["month", "avg(share_units_phase3plus)", "avg(onset_risk_6m)"],
           {"frame": frame("Area history: Phase 3+ share vs 6-month onset risk",
                           "Risk is out of sample and shown only while the area is not in Phase 3+"),
            "version": 3, "widgetType": "line",
            "encodings": {"x": {"fieldName": "month", "scale": {"type": "temporal"}, "axis": {"title": ""}},
                          "y": {"fields": [{"fieldName": "avg(share_units_phase3plus)", "displayName": "Phase 3+ share"},
                                           {"fieldName": "avg(onset_risk_6m)", "displayName": "Onset risk (6 mo)"}],
                                "scale": {"type": "quantitative"}, "axis": {"title": "Share / probability"}}}},
           (3, 13, 9, 6)),
    table("table_onset_events", ONS,
          [("country", "Country"), ("area", "Area"), ("onset_month", "Onset month"),
           ("first_warning", "Who warned first"), ("model_lead_months", "Model lead (months)"),
           ("fewsnet_lead_months", "FEWS NET lead (months)")],
          "Onset events", (0, 19, 12, 6), orders=[("onset_month", "DESC")]),
]

dash = {
    "datasets": [
        dataset(RISK, "dash_risk_map", "dash_risk_map", [
            ("phase3plus_now", "SUM(in_phase3plus_now)", "In Phase 3+ now"),
            ("watchlist_3m", "SUM(on_watchlist_3m)", "Watchlist: 3 months"),
            ("watchlist_6m", "SUM(on_watchlist_6m)", "Watchlist: 6 months")]),
        dataset(HIST, "dash_area_history", "dash_area_history"),
        dataset(SKILL, "dash_watchlist_skill", "dash_watchlist_skill"),
        dataset(ONS, "dash_onset_events", "dash_onset_events"),
    ],
    "pages": [
        {"name": "164638ea", "displayName": "Outlook now", "layout": page1,
         "pageType": "PAGE_TYPE_CANVAS", "layoutVersion": "GRID_V1"},
        {"name": "2402738c", "displayName": "Track record (backtest)", "layout": page2,
         "pageType": "PAGE_TYPE_CANVAS", "layoutVersion": "GRID_V1"},
    ],
    "uiSettings": {"theme": {"widgetHeaderAlignment": "ALIGNMENT_UNSPECIFIED"}, "applyModeEnabled": False},
}

OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(dash, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")
