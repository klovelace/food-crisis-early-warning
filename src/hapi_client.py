"""Minimal HDX HAPI v2 client shared by the local script and Databricks notebooks.

Standard library only, so it runs anywhere (laptop or Databricks serverless).
Docs: https://docs.humdata.org/build/hdx-apis/hapi/api-reference
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Iterator

BASE_URL = "https://hapi.humdata.org/api/v2"

# Scope for the project: Somalia, Ethiopia, Kenya, South Sudan
COUNTRIES = ["SOM", "ETH", "KEN", "SSD"]
START_DATE = "2015-01-01"

# dataset name -> (endpoint path, extra query params)
DATASETS: dict[str, tuple[str, dict]] = {
    "ipc": ("/food-security-nutrition-poverty/food-security", {}),
    "food_prices": ("/food-security-nutrition-poverty/food-prices-market-monitor", {}),
    # Monthly rainfall at admin-2; 'final' only, so preliminary values don't leak in and get revised later
    "rainfall": ("/climate/rainfall", {"aggregation_period": "1-month", "admin_level": "2", "version": "final"}),
    "conflict": ("/coordination-context/conflict-events", {}),
    # Internally displaced people (IOM DTM), admin-1/2, by reporting round
    "idps": ("/affected-people/idps", {}),
    "admin1": ("/metadata/admin1", {}),
    "admin2": ("/metadata/admin2", {}),
}

# Datasets that take start_date (metadata endpoints use it differently, so skip there)
DATED = {"ipc", "food_prices", "rainfall", "conflict", "idps"}

PAGE_SIZE = 10_000          # HAPI maximum per response
REQUEST_PAUSE_S = 1.1       # stay under ~60 requests/minute
MAX_RETRIES = 5


def encode_app_identifier(application: str, email: str) -> str:
    """Ask HAPI for an app identifier (base64 of 'application:email'). Run once and save it."""
    q = urllib.parse.urlencode({"application": application, "email": email})
    with urllib.request.urlopen(f"{BASE_URL}/encode_app_identifier?{q}", timeout=30) as r:
        return json.load(r)["encoded_app_identifier"]


def _get(path: str, params: dict) -> list[dict]:
    url = f"{BASE_URL}{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(MAX_RETRIES):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r).get("data", [])
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt * 5)
                continue
            body = e.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(f"HAPI {e.code} for {path} {params.get('location_code')}: {body}") from e
        except urllib.error.URLError:
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt * 5)
                continue
            raise
    return []


def fetch(dataset: str, location_code: str, app_identifier: str) -> Iterator[dict]:
    """Yield every record for one dataset and country, paging past the 10,000-row cap."""
    path, extra = DATASETS[dataset]
    params = {
        "app_identifier": app_identifier,
        "location_code": location_code,
        "output_format": "json",
        "limit": PAGE_SIZE,
        **extra,
    }
    if dataset in DATED:
        params["start_date"] = START_DATE
    offset = 0
    while True:
        params["offset"] = offset
        rows = _get(path, params)
        yield from rows
        time.sleep(REQUEST_PAUSE_S)
        if len(rows) < PAGE_SIZE:
            break
        offset += PAGE_SIZE


def smoke_test(app_identifier: str) -> tuple[bool, str]:
    """One tiny request. Returns (ok, message). Used to test Databricks outbound access."""
    try:
        rows = _get("/metadata/location", {"app_identifier": app_identifier, "code": "SOM", "limit": 1})
        return True, f"OK - got {len(rows)} row(s): {rows[:1]}"
    except Exception as e:  # noqa: BLE001 - we want the message whatever it is
        return False, f"{type(e).__name__}: {e}"
