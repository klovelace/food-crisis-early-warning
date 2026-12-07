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
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from countries import ISO3 as COUNTRIES
START = "2010-01-01"
OUT = Path(__file__).resolve().parent.parent / "landing" / "ndvi_hdx"
UA = {"User-Agent": "food-crisis-early-warning (open research)"}
KEEP = ["date", "PCODE", "n_pixels", "vim", "vim_avg", "viq"]


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r:
        return r.read()


def full_csv_url(iso3: str) -> str:
    pkg = json.loads(_get(f"https://data.humdata.org/api/3/action/package_show?id={iso3.lower()}-ndvi-subnational"))
    return next(r["url"] for r in pkg["result"]["resources"] if r["name"].endswith("-full.csv"))


def snapshot(iso3: str, out_dir: Path | str = OUT) -> int:
    """Stream the full CSV (it can be a few hundred MB) and keep admin-2 rows from START onward."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    req = urllib.request.Request(full_csv_url(iso3), headers=UA)
    with urllib.request.urlopen(req, timeout=1800) as r,             (out_dir / f"ndvi_{iso3}.csv").open("w", newline="", encoding="utf-8") as f:
        rows = csv.DictReader(io.TextIOWrapper(r, encoding="utf-8-sig"))
        w = csv.DictWriter(f, fieldnames=["location_code"] + KEEP, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            if row.get("adm_level") == "2" and row["date"] >= START:
                w.writerow({"location_code": iso3, **row})
                n += 1
    return n


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", nargs="+", default=COUNTRIES)
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    for c in a.countries:
        if a.skip_existing and (OUT / f"ndvi_{c}.csv").exists():
            continue
        print(f"{c}: {snapshot(c):,} district-dekads -> landing/ndvi_hdx/ndvi_{c}.csv")
