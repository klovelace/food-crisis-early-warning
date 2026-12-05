"""Snapshot FEWS NET IPC-compatible classifications (2011 onward) from the public FEWS NET Data Warehouse API.

FEWS NET's funding is uncertain, so keep a local copy. The records are marked data_usage_policy = "Public".

    python src/fewsnet_snapshot.py            # download + slim CSVs
    python src/fewsnet_snapshot.py --slim-only  # rebuild CSVs from existing JSON

Writes:
    landing/fewsnet_json/ipc_<CC>.json   full API response (large; kept locally, not uploaded)
    landing/fewsnet/fewsnet_ipc_<CC>.csv slim columns -> upload these to the Volume's landing/fewsnet/
"""
from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from pathlib import Path

API = "https://fdw.fews.net/api/ipcphase/?format=json&country_code={cc}"
COUNTRIES = {"SO": "SOM", "ET": "ETH", "KE": "KEN", "SS": "SSD"}
ROOT = Path(__file__).resolve().parent.parent / "landing"
KEEP = [
    "id", "country_code", "fnid", "unit_type", "geographic_unit_name", "geographic_unit_full_name",
    "classification_scale", "scenario_name", "is_allowing_for_assistance", "preference_rating",
    "projection_start", "projection_end", "reporting_date", "value",
    "pct_phase3", "pct_phase4", "pct_phase5", "source_organization", "source_document", "status",
]


def download(cc: str) -> Path:
    out = ROOT / "fewsnet_json" / f"ipc_{cc}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(API.format(cc=cc), headers={"User-Agent": "food-crisis-early-warning (open research)"})
    with urllib.request.urlopen(req, timeout=900) as r, out.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    return out


def slim(cc: str) -> int:
    rows = json.loads((ROOT / "fewsnet_json" / f"ipc_{cc}.json").read_text(encoding="utf-8"))
    out = ROOT / "fewsnet" / f"fewsnet_ipc_{cc}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=KEEP + ["iso3"], extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r["scenario_name"] = (r.get("scenario_name") or "").strip()
            r["iso3"] = COUNTRIES[cc]
            w.writerow(r)
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--slim-only", action="store_true")
    a = ap.parse_args()
    for cc in COUNTRIES:
        if not a.slim_only:
            download(cc)
        print(f"{cc}: {slim(cc):,} rows -> landing/fewsnet/fewsnet_ipc_{cc}.csv")
