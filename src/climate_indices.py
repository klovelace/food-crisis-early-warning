"""Monthly ENSO index (NOAA CPC Oceanic Nino Index) for the seasonal-climate features.

Writes data/climate_indices.csv: month (first day of the LAST month of the 3-month season), oni (anomaly, deg C).
A season is stamped with its last month, so the value is known at the end of that month, the same timing as the
monthly rainfall features (CPC posts it in the first days of the next month).

Source: https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt (public domain).
Usage:  python src/climate_indices.py
"""
from __future__ import annotations

import csv
import urllib.request
from pathlib import Path

URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
OUT = Path(__file__).resolve().parents[1] / "data" / "climate_indices.csv"
SEASON_END = {"DJF": 2, "JFM": 3, "FMA": 4, "MAM": 5, "AMJ": 6, "MJJ": 7,
              "JJA": 8, "JAS": 9, "ASO": 10, "SON": 11, "OND": 12, "NDJ": 1}


def main() -> None:
    req = urllib.request.Request(URL, headers={"User-Agent": "food-crisis-early-warning (open research)"})
    lines = urllib.request.urlopen(req, timeout=60).read().decode().splitlines()[1:]
    rows = []
    for line in lines:
        season, year, _total, anom = line.split()
        m, y = SEASON_END[season], int(year) + (season == "NDJ")   # NDJ 2025 ends in January 2026
        rows.append((f"{y}-{m:02d}-01", float(anom)))
    rows.sort()
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["month", "oni"])
        w.writerows(rows)
    print(f"{len(rows)} months, {rows[0][0]} to {rows[-1][0]}; latest ONI {rows[-1][1]:+.2f}")


if __name__ == "__main__":
    main()
