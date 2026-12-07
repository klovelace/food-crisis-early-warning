"""Build data/admin1_boundaries.csv: simplified admin-1 polygons (WKT, WGS84) for the dashboard choropleth.

Source: OCHA COD administrative boundaries on HDX (same source as data/admin1_centroids.csv), GeoJSON downloads:
  https://data.humdata.org/dataset/cod-ab-eth  (and cod-ab-ken, cod-ab-som, cod-ab-ssd)

Usage (Python 3.13 + shapely):
  python src/admin1_boundaries.py path/to/eth_admin_boundaries.geojson.zip path/to/ken...zip ...
"""
import csv
import json
import sys
import zipfile
from pathlib import Path

from shapely import make_valid, set_precision
from shapely.geometry import mapping, shape

TOLERANCE_DEG = 0.01   # ~1 km; enough for a regional dashboard, keeps the file small
OUT = Path(__file__).resolve().parents[1] / "data" / "admin1_boundaries.csv"


def admin1_features(zip_path: str):
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.lower().endswith("_admin1.geojson")]   # not *_admin1_em (edge-matched)
        if len(names) != 1:
            raise SystemExit(f"{zip_path}: expected one admin-1 GeoJSON, found {names}")
        return json.loads(z.read(names[0]))["features"]


def main(paths):
    centroids = {r["admin1_code"]: r for r in csv.DictReader(open(OUT.with_name("admin1_centroids.csv"), encoding="utf-8"))}
    rows = []
    for p in paths:
        for f in admin1_features(p):
            props = f["properties"]
            code = props.get("adm1_pcode") or props.get("ADM1_PCODE")
            geom = make_valid(shape(f["geometry"]).simplify(TOLERANCE_DEG, preserve_topology=True))
            geom = set_precision(geom, 1e-4)
            if geom.geom_type == "GeometryCollection":   # keep polygon parts only
                from shapely.geometry import MultiPolygon
                geom = MultiPolygon([g for g in geom.geoms if g.geom_type == "Polygon"])
            rows.append({"admin1_code": code, "admin1_name": props.get("adm1_name") or props.get("ADM1_EN"),
                         "geometry_wkt": geom.wkt})
    missing = sorted(set(centroids) - {r["admin1_code"] for r in rows})
    extra = sorted({r["admin1_code"] for r in rows} - set(centroids))
    rows.sort(key=lambda r: r["admin1_code"])
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["admin1_code", "admin1_name", "geometry_wkt"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} areas to {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")
    print("in centroids but no shape:", missing or "none")
    print("shapes not in centroids:", extra or "none")


if __name__ == "__main__":
    main(sys.argv[1:])
