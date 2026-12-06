"""Full-history CHIRPS rainfall per district (admin-2) from HDX, 2010 onward.

HAPI's /climate/rainfall only serves recent data (admin-2: the last ~12 months; admin-1: 2022 onward), which
is too short to train on FEWS NET labels from 2011. The same WFP dataset is published on HDX
("<iso3>-rainfall-subnational", CC BY, 1981 onward, dekadal), so take it from there.

    python src/rainfall_snapshot.py

Writes landing/rainfall_hdx/rainfall_<ISO3>.csv -> upload to the Volume's landing/rainfall_hdx/.
Columns (WFP names): date = dekad start; rfh = dekad rainfall (mm); r1h / r3h = 1- and 3-month rolling totals;
*_avg = long-term average; rfq / r1q / r3q = anomaly (% of average); n_pixels = CHIRPS cells in the district.
"""
from __future__ import annotations

import csv
import io
import json
import urllib.request
from pathlib import Path

COUNTRIES = ["SOM", "ETH", "KEN", "SSD"]
START = "2010-01-01"
OUT = Path(__file__).resolve().parent.parent / "landing" / "rainfall_hdx"
UA = {"User-Agent": "food-crisis-early-warning (open research)"}
KEEP = ["date", "PCODE", "n_pixels", "rfh", "rfh_avg", "r1h", "r1h_avg", "r3h", "r3h_avg", "rfq", "r1q", "r3q", "version"]


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r:
        return r.read()


def full_csv_url(iso3: str) -> str:
    pkg = json.loads(_get(f"https://data.humdata.org/api/3/action/package_show?id={iso3.lower()}-rainfall-subnational"))
    return next(r["url"] for r in pkg["result"]["resources"] if r["name"].endswith("-full.csv"))


def snapshot(iso3: str) -> int:
    rows = csv.DictReader(io.StringIO(_get(full_csv_url(iso3)).decode("utf-8")))
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    with (OUT / f"rainfall_{iso3}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["location_code"] + KEEP, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            if r["adm_level"] == "2" and r["date"] >= START:
                w.writerow({"location_code": iso3, **r})
                n += 1
    return n


if __name__ == "__main__":
    for c in COUNTRIES:
        print(f"{c}: {snapshot(c):,} district-dekads -> landing/rainfall_hdx/rainfall_{c}.csv")
