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
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from countries import ISO3 as COUNTRIES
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


def snapshot(iso3: str, out_dir: Path | str = OUT) -> int:
    """Stream the full CSV (it can be a few hundred MB) and keep admin-2 rows from START onward."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    req = urllib.request.Request(full_csv_url(iso3), headers=UA)
    with urllib.request.urlopen(req, timeout=1800) as r,             (out_dir / f"rainfall_{iso3}.csv").open("w", newline="", encoding="utf-8") as f:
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
        if a.skip_existing and (OUT / f"rainfall_{c}.csv").exists():
            continue
        print(f"{c}: {snapshot(c):,} district-dekads -> landing/rainfall_hdx/rainfall_{c}.csv")
