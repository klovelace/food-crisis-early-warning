"""Snapshot FEWS NET IPC-compatible classifications (2011 onward) from the public FEWS NET Data Warehouse API.

FEWS NET's funding is uncertain, so keep a copy. The records are marked data_usage_policy = "Public".
Uses the CSV endpoint: it streams the whole country in one response (the JSON endpoint refuses deep paging and is
several times larger), so memory stays flat even for Ethiopia (~240,000 records).

    python src/fewsnet_snapshot.py                         # every country in src/countries.py
    python src/fewsnet_snapshot.py --countries UG SD --skip-existing

Writes landing/fewsnet/fewsnet_ipc_<CC>.csv (slim columns + iso3). Notebook 02b runs the same code inside Databricks
and writes straight to the landing Volume.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from countries import ISO2_TO_ISO3  # noqa: E402

API = "https://fdw.fews.net/api/ipcphase.csv?country_code={cc}"
OUT = Path(__file__).resolve().parent.parent / "landing" / "fewsnet"
UA = {"User-Agent": "food-crisis-early-warning (open research)"}
KEEP = [
    "id", "country_code", "fnid", "unit_type", "geographic_unit_name", "geographic_unit_full_name",
    "classification_scale", "scenario_name", "is_allowing_for_assistance", "preference_rating",
    "projection_start", "projection_end", "reporting_date", "value",
    "pct_phase3", "pct_phase4", "pct_phase5", "source_organization", "source_document", "status",
]
# Only sub-national units are used downstream (silver keeps fsc_admin / fsc_admin_lhz); drop the rest here
UNIT_TYPES = {"fsc_admin", "fsc_admin_lhz", "admin1", "admin2"}


def snapshot(cc: str, out_dir: Path | str = OUT) -> int:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    req = urllib.request.Request(API.format(cc=cc), headers=UA)
    with urllib.request.urlopen(req, timeout=1800) as r, \
            (out_dir / f"fewsnet_ipc_{cc}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=KEEP + ["iso3"], extrasaction="ignore")
        w.writeheader()
        for row in csv.DictReader(io.TextIOWrapper(r, encoding="utf-8-sig")):
            if row.get("unit_type") not in UNIT_TYPES:
                continue
            row["scenario_name"] = (row.get("scenario_name") or "").strip()
            # the CSV writes booleans as True/False like the JSON did; keep values as text
            row["iso3"] = ISO2_TO_ISO3[cc]
            w.writerow(row)
            n += 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", nargs="+", default=list(ISO2_TO_ISO3), help="FEWS NET ISO2 codes")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    for cc in a.countries:
        if a.skip_existing and (OUT / f"fewsnet_ipc_{cc}.csv").exists():
            continue
        print(f"{cc}: {snapshot(cc):,} rows -> landing/fewsnet/fewsnet_ipc_{cc}.csv")
