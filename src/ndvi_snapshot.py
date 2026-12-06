"""Satellite vegetation (NDVI) per district (admin-2) from HDX, 2010 onward.

Same WFP publication family as the rainfall file ("<iso3>-ndvi-subnational", MODIS, dekadal, CC BY).
Rainfall says how much fell; NDVI says whether crops and pasture actually responded.

    python src/ndvi_snapshot.py

Writes landing/ndvi_hdx/ndvi_<ISO3>.csv -> upload to the Volume's landing/ndvi_hdx/.
Columns (WFP names): date = dekad start; vim = NDVI; vim_avg = long-term average; viq = anomaly (% of average).
"""
from __future__ import annotations

import csv
import io
import json
import urllib.request
from pathlib import Path

COUNTRIES = ["SOM", "ETH", "KEN", "SSD"]
START = "2010-01-01"
OUT = Path(__file__).resolve().parent.parent / "landing" / "ndvi_hdx"
UA = {"User-Agent": "food-crisis-early-warning (open research)"}
KEEP = ["date", "PCODE", "n_pixels", "vim", "vim_avg", "viq"]


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r:
        return r.read()


def snapshot(iso3: str) -> int:
    pkg = json.loads(_get(f"https://data.humdata.org/api/3/action/package_show?id={iso3.lower()}-ndvi-subnational"))
    url = next(r["url"] for r in pkg["result"]["resources"] if r["name"].endswith("-full.csv"))
    rows = csv.DictReader(io.StringIO(_get(url).decode("utf-8")))
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    with (OUT / f"ndvi_{iso3}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["location_code"] + KEEP, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            if r["adm_level"] == "2" and r["date"] >= START:
                w.writerow({"location_code": iso3, **r})
                n += 1
    return n


if __name__ == "__main__":
    for c in COUNTRIES:
        print(f"{c}: {snapshot(c):,} district-dekads -> landing/ndvi_hdx/ndvi_{c}.csv")
