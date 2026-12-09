"""Repository-level checks: generated files are current, the country list is consistent."""
import subprocess
import sys
from pathlib import Path

import pandas as pd

from countries import COUNTRIES

ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_json_is_up_to_date():
    r = subprocess.run([sys.executable, str(ROOT / "src" / "build_dashboard.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_country_codes_are_unique():
    iso3 = [v[0] for v in COUNTRIES.values()]
    assert len(iso3) == len(set(iso3))


def test_neighbour_file_is_symmetric():
    nb = pd.read_csv(ROOT / "data" / "admin1_neighbours.csv")
    a, b = nb.columns[:2]
    pairs = set(zip(nb[a], nb[b]))
    assert all((y, x) in pairs for x, y in pairs)
