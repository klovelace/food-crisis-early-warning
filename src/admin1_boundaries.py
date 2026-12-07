"""Build the dashboard's map files for every country in src/countries.py from OCHA COD boundaries on HDX.

Writes:
  data/admin1_centroids.csv   location_code, admin1_code, admin1_name, center_lat, center_lon, area_sqkm (point map)
  data/admin1_boundaries.csv  admin1_code, admin1_name, geometry_wkt: simplified polygons, WGS84 (choropleth)

Source: https://data.humdata.org/dataset/cod-ab-<iso3> (GeoJSON zip). Zips are cached in landing/cod_ab/ (git-ignored).

Usage (Python 3.13 + shapely):
  python src/admin1_boundaries.py                 # download missing zips, rebuild both CSVs
  python src/admin1_boundaries.py --countries UGA SDN
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

from shapely import make_valid, set_precision
from shapely.geometry import MultiPolygon, shape

sys.path.insert(0, str(Path(__file__).resolve().parent))
from countries import ISO3  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "landing" / "cod_ab"
OUT_SHAPES = ROOT / "data" / "admin1_boundaries.csv"
OUT_CENTROIDS = ROOT / "data" / "admin1_centroids.csv"
TOLERANCE_DEG = 0.01   # ~1 km; enough for a regional dashboard, keeps the file small
UA = {"User-Agent": "food-crisis-early-warning (open research)"}


def download(iso3: str) -> Path:
    out = CACHE / f"{iso3.lower()}.zip"
    if out.exists():
        return out
    CACHE.mkdir(parents=True, exist_ok=True)
    url = f"https://data.humdata.org/api/3/action/package_show?id=cod-ab-{iso3.lower()}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        res = json.load(r)["result"]["resources"]
    geo = next(x["url"] for x in res if x["name"].lower().endswith(".geojson.zip"))
    with urllib.request.urlopen(urllib.request.Request(geo, headers=UA), timeout=1200) as r, out.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    return out


def admin1_features(zip_path: Path):
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.lower().endswith("_admin1.geojson")]   # not *_admin1_em (edge-matched)
        if len(names) != 1:
            raise SystemExit(f"{zip_path}: expected one admin-1 GeoJSON, found {names}")
        return json.loads(z.read(names[0]))["features"]


def main(countries):
    shapes, cents = [], []
    for iso3 in countries:
        feats = admin1_features(download(iso3))
        for f in feats:
            p = f["properties"]
            code = p.get("adm1_pcode") or p.get("ADM1_PCODE")
            name = p.get("adm1_name") or p.get("ADM1_EN")
            raw = make_valid(shape(f["geometry"]))
            geom = set_precision(make_valid(raw.simplify(TOLERANCE_DEG, preserve_topology=True)), 1e-4)
            if geom.geom_type == "GeometryCollection":   # keep polygon parts only
                geom = MultiPolygon([g for g in geom.geoms if g.geom_type == "Polygon"])
            pt = raw.representative_point()
            lat, lon = p.get("center_lat"), p.get("center_lon")
            shapes.append({"admin1_code": code, "admin1_name": name, "geometry_wkt": geom.wkt})
            cents.append({"location_code": iso3, "admin1_code": code, "admin1_name": name,
                          "center_lat": round(lat if lat is not None else pt.y, 5),
                          "center_lon": round(lon if lon is not None else pt.x, 5),
                          "area_sqkm": round(p["area_sqkm"], 1) if p.get("area_sqkm") else None})
        print(f"{iso3}: {len(feats)} admin-1 areas")
    for path, rows, cols in [(OUT_SHAPES, shapes, ["admin1_code", "admin1_name", "geometry_wkt"]),
                             (OUT_CENTROIDS, cents, ["location_code", "admin1_code", "admin1_name", "center_lat",
                                                     "center_lon", "area_sqkm"])]:
        rows.sort(key=lambda r: r["admin1_code"])
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} areas to {path.name} ({path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", nargs="+", default=ISO3)
    main(ap.parse_args().countries)
