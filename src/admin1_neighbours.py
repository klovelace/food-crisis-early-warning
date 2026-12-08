"""Which admin-1 areas border each other, from the simplified polygons in data/admin1_boundaries.csv.

Writes data/admin1_neighbours.csv (admin1_code, neighbour_code), one row per direction. Borders across countries
count too (crises spread along drought belts and trade routes, not along national lines). The polygons are
simplified one by one (~1 km), so shared borders no longer line up exactly: two areas are neighbours when they come
within BUFFER_DEG of each other.

Usage (Python 3.13 + shapely):  python src/admin1_neighbours.py
"""
from __future__ import annotations

import csv
from pathlib import Path

from shapely import STRtree, wkt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "admin1_boundaries.csv"
OUT = ROOT / "data" / "admin1_neighbours.csv"
BUFFER_DEG = 0.03   # ~3 km, a few times the simplification tolerance

csv.field_size_limit(10**9)


def main() -> None:
    with SRC.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    codes = [r["admin1_code"] for r in rows]
    shapes = [wkt.loads(r["geometry_wkt"]) for r in rows]
    grown = [s.buffer(BUFFER_DEG) for s in shapes]
    tree = STRtree(shapes)
    pairs = set()
    for i, g in enumerate(grown):
        for j in tree.query(g, predicate="intersects"):
            if i != j:
                pairs.add((codes[i], codes[int(j)]))
                pairs.add((codes[int(j)], codes[i]))
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["admin1_code", "neighbour_code"])
        w.writerows(sorted(pairs))
    n = {c: 0 for c in codes}
    for a, _ in pairs:
        n[a] += 1
    lonely = sorted(c for c, k in n.items() if k == 0)
    print(f"{len(codes)} areas, {len(pairs) // 2} borders; median {sorted(n.values())[len(n) // 2]} neighbours; "
          f"no neighbours: {lonely or 'none'}")


if __name__ == "__main__":
    main()
