"""Fallback ingestion: pull HDX HAPI data on your laptop, then upload to a Databricks Volume.

Use this if notebooks/01_connectivity_test shows Databricks Free Edition can't reach HAPI.

Setup (once):
    python src/ingest_local.py --make-id "early-warning-portfolio" you@example.com
    # copy the printed value into an environment variable:
    #   PowerShell:  $env:HAPI_APP_ID = "<value>"

Run:
    python src/ingest_local.py                  # all datasets, all 4 countries
    python src/ingest_local.py --datasets ipc rainfall --countries SOM

Output: landing/<dataset>/<ISO3>.jsonl  (one JSON record per line, plus _ingested_at)
Upload the whole landing/ folder to /Volumes/<catalog>/bronze/landing/ (Catalog Explorer > Volume > Upload,
or `databricks fs cp -r landing dbfs:/Volumes/<catalog>/bronze/landing`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hapi_client import COUNTRIES, DATASETS, encode_app_identifier, fetch  # noqa: E402

LANDING = Path(__file__).resolve().parent.parent / "landing"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-id", nargs=2, metavar=("APP_NAME", "EMAIL"), help="generate a HAPI app identifier and exit")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--countries", nargs="+", default=COUNTRIES)
    args = ap.parse_args()

    if args.make_id:
        print(encode_app_identifier(*args.make_id))
        return

    app_id = os.environ.get("HAPI_APP_ID")
    if not app_id:
        sys.exit("Set HAPI_APP_ID first (see --make-id).")

    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for ds in args.datasets:
        out_dir = LANDING / ds
        out_dir.mkdir(parents=True, exist_ok=True)
        for iso3 in args.countries:
            out = out_dir / f"{iso3}.jsonl"
            n = 0
            with out.open("w", encoding="utf-8") as f:
                for rec in fetch(ds, iso3, app_id):
                    rec["_ingested_at"] = stamp
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
            print(f"{ds:12s} {iso3}: {n:>7,} rows -> {out.relative_to(LANDING.parent)}")


if __name__ == "__main__":
    main()
