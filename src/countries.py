"""The project's country list, in one place. Every script and notebook imports it from here.

Coverage: the countries where FEWS NET publishes sub-national (admin-1) classifications with enough history to train
on (at least ~5,000 records in the FEWS NET Data Warehouse) and HDX has CHIRPS rainfall, MODIS NDVI and OCHA COD
boundaries. HDX HAPI supplies conflict, prices, IPC, displacement and admin metadata where it covers the country.

To add a country: append it here, then run notebook 02b (FEWS NET, rainfall, NDVI snapshots), 02 (HAPI),
src/admin1_geo.py (map shapes), 03, the pipeline, and check `silver.fewsnet_unmatched`.
"""
from __future__ import annotations

# ISO2 (FEWS NET) -> (ISO3, name, region). Region is used for the region hold-out test and dashboard grouping.
COUNTRIES: dict[str, tuple[str, str, str]] = {
    "BI": ("BDI", "Burundi", "East Africa"),
    "ET": ("ETH", "Ethiopia", "East Africa"),
    "KE": ("KEN", "Kenya", "East Africa"),
    "SO": ("SOM", "Somalia", "East Africa"),
    "SS": ("SSD", "South Sudan", "East Africa"),
    "SD": ("SDN", "Sudan", "East Africa"),
    "UG": ("UGA", "Uganda", "East Africa"),
    "CD": ("COD", "DR Congo", "Central Africa"),
    "CM": ("CMR", "Cameroon", "Central Africa"),
    "TD": ("TCD", "Chad", "West Africa and Sahel"),
    "BF": ("BFA", "Burkina Faso", "West Africa and Sahel"),
    "ML": ("MLI", "Mali", "West Africa and Sahel"),
    "MR": ("MRT", "Mauritania", "West Africa and Sahel"),
    "NE": ("NER", "Niger", "West Africa and Sahel"),
    "NG": ("NGA", "Nigeria", "West Africa and Sahel"),
    "MG": ("MDG", "Madagascar", "Southern Africa"),
    "MW": ("MWI", "Malawi", "Southern Africa"),
    "MZ": ("MOZ", "Mozambique", "Southern Africa"),
    "ZW": ("ZWE", "Zimbabwe", "Southern Africa"),
    "GT": ("GTM", "Guatemala", "Central America and Caribbean"),
    "HT": ("HTI", "Haiti", "Central America and Caribbean"),
    "AF": ("AFG", "Afghanistan", "Asia and Middle East"),
    "YE": ("YEM", "Yemen", "Asia and Middle East"),
}

ISO2_TO_ISO3 = {k: v[0] for k, v in COUNTRIES.items()}
ISO3 = [v[0] for v in COUNTRIES.values()]
NAME = {v[0]: v[1] for v in COUNTRIES.values()}
REGION = {v[0]: v[2] for v in COUNTRIES.values()}
# The project started with these four; kept for the original case studies and comparisons
ORIGINAL_FOUR = ["SOM", "ETH", "KEN", "SSD"]


def sql_case(col: str, mapping: dict[str, str] | None = None) -> str:
    """SQL CASE expression mapping an ISO3 column to country names (or another mapping, e.g. REGION)."""
    m = NAME if mapping is None else mapping
    return "CASE " + col + " " + " ".join(f"WHEN '{k}' THEN '{v}'" for k, v in m.items()) + " END"
