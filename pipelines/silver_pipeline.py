# Databricks notebook source
# MAGIC %md
# MAGIC # Silver pipeline (Lakeflow Declarative Pipeline)
# MAGIC Bronze → silver: one row per **admin-1 (COD p-code) × period**, with data-quality expectations.
# MAGIC
# MAGIC Run this as a pipeline, not with "Run all". See README → Day 3. Pipeline settings:
# MAGIC - Default catalog: your catalog (`early_warning` or `workspace`); default schema: `silver`
# MAGIC - Configuration: `catalog` = same catalog name
# MAGIC
# MAGIC | Table | Grain |
# MAGIC |---|---|
# MAGIC | `admin1` | COD admin-1 areas (current boundaries) |
# MAGIC | `fewsnet_units` | FEWS NET unit × scenario × period (cleaned) |
# MAGIC | `fewsnet_admin1` | admin-1 × scenario × period: share of units in Phase 3+, label |
# MAGIC | `fewsnet_unmatched` | FEWS NET admin-1 names that didn't match a p-code (should be empty) |
# MAGIC | `ipc_admin1` | HAPI IPC admin-1 × period × type: population fraction in Phase 3+ |
# MAGIC | `rainfall_admin1_month` | admin-1 × month: pixel-weighted rainfall and anomaly |
# MAGIC | `prices_admin1_month` | admin-1 × month: median staple-price changes (log, month-on-month and year-on-year) |
# MAGIC | `conflict_admin1_month` | admin-1 × month: events and fatalities by type |
# MAGIC | `conflict_country_month` | country × month: national conflict totals (used for Kenya) |
# MAGIC | `ndvi_admin1_month` | admin-1 × month: pixel-weighted vegetation (NDVI) and anomaly |
# MAGIC | `idps_admin1_month` | admin-1 × month: internally displaced people (IOM DTM via HDX HAPI), latest round |

# COMMAND ----------

import dlt
from pyspark.sql import functions as F, Window as W

CATALOG = spark.conf.get("catalog", "early_warning")
B = f"{CATALOG}.bronze"

# Old Kenyan provinces (FEWS NET used them before the 2016 switch to counties). Dropped: no county mapping.
KE_OLD_PROVINCES = ["central", "coast", "eastern", "northeastern", "nyanza", "riftvalley", "western", "nairobi"]

# FEWS NET admin-1 name (normalized) -> COD admin-1 name (normalized), used only when the direct match fails.
# Start empty-ish; add entries when the `fewsnet_unmatched` table lists a name.
NAME_OVERRIDES = {
    ("SOM", "banaadir"): "banadir",
    ("SOM", "hiiraan"): "hiraan",
    ("ETH", "benshangulgumuz"): "benishangulgumuz",
    # Sudan
    ("SDN", "jazirah"): "ajjazirah", ("SDN", "aljazirah"): "ajjazirah", ("SDN", "qadarif"): "gedaref",
    ("SDN", "algedaref"): "gedaref", ("SDN", "sinnar"): "sennar",
    # Mali, Mauritania, Mozambique
    ("MLI", "tombouctou"): "timbuktu",
    ("MRT", "hodhechchargui"): "hodhchargui",
    ("MOZ", "maputocity"): "cidadedemaputo", ("MOZ", "maputocidade"): "cidadedemaputo",
    # Haiti: FEWS NET uses French department names, COD English
    ("HTI", "ouest"): "west", ("HTI", "nord"): "north", ("HTI", "sud"): "south", ("HTI", "nordest"): "northeast",
    ("HTI", "nordouest"): "northwest", ("HTI", "sudest"): "southeast", ("HTI", "grandanse"): "grandeanse",
    # Afghanistan transliterations
    ("AFG", "saripul"): "sarepul", ("AFG", "sarepol"): "sarepul", ("AFG", "hilmand"): "helmand",
    ("AFG", "wardak"): "maidanwardak", ("AFG", "paktia"): "paktya", ("AFG", "urozgan"): "uruzgan",
    ("AFG", "daikundi"): "daykundi", ("AFG", "panjshir"): "panjsher", ("AFG", "nimruz"): "nimroz",
    ("AFG", "jowzjan"): "jawzjan",
    # Yemen transliterations
    ("YEM", "taizz"): "taiz", ("YEM", "alhudaydah"): "alhodeidah", ("YEM", "almahrah"): "almaharah",
    ("YEM", "hadramaut"): "hadramawt", ("YEM", "lahij"): "lahj", ("YEM", "adan"): "aden",
    ("YEM", "amanatalasimah"): "sanaacity", ("YEM", "addhale"): "addali", ("YEM", "aldhale"): "addali",
    # Burundi's 2025 reform merged 18 provinces into 5; old names that are not also a commune name
    ("BDI", "bujumburarural"): "bujumbura", ("BDI", "bujumburamairie"): "bujumbura", ("BDI", "karuzi"): "gitega",
    ("BDI", "bubanza"): "bujumbura", ("BDI", "cibitoke"): "bujumbura", ("BDI", "muramvya"): "gitega",
    ("BDI", "mwaro"): "gitega", ("BDI", "kayanza"): "butanyerera", ("BDI", "kirundo"): "butanyerera",
    ("BDI", "ngozi"): "butanyerera", ("BDI", "cankuzo"): "buhumuza", ("BDI", "muyinga"): "buhumuza",
    ("BDI", "ruyigi"): "buhumuza", ("BDI", "bururi"): "burunga", ("BDI", "makamba"): "burunga",
    ("BDI", "rutana"): "burunga", ("BDI", "rumonge"): "burunga",
    # DR Congo: FEWS NET uses English names for some provinces
    ("COD", "southkivu"): "sudkivu", ("COD", "northkivu"): "nordkivu",
    ("COD", "southubangi"): "sudubangi", ("COD", "northubangi"): "nordubangi",
    # Burkina Faso's 2025 reform replaced 13 regions with 17. FEWS NET still uses the old names; each goes to the
    # new region holding its old capital (approximate: the old region also spans parts of a neighbouring new one)
    ("BFA", "centrenord"): "koulse", ("BFA", "sahel"): "liptako", ("BFA", "centreest"): "nakambe",
    ("BFA", "est"): "goulmou", ("BFA", "plateaucentral"): "oubri", ("BFA", "boucledumouhoun"): "bankui",
    ("BFA", "centreouest"): "nando",
    # regions that kept their territory under a new name (HAPI IPC and prices still use the old names)
    ("BFA", "hautsbassins"): "guiriko", ("BFA", "cascades"): "tannounyan", ("BFA", "sudouest"): "djoro",
    ("BFA", "nord"): "yaadga", ("BFA", "centre"): "kadiogo", ("BFA", "centresud"): "nazinon",
    # Chad: Ennedi split in 2012 into Ennedi Est and Ouest; the old capital Fada is in Ennedi Ouest.
    # Left unmatched (2011 only, split regions): Mayo-Kebbi, B.E.T.; Mauritania's Nouakchott (split into three in 2014).
    ("TCD", "ennedi"): "ennediouest",
}

# SNNPR (used by FEWS NET until 2023) was split into Sidama (2020), South West Ethiopia (2021),
# and Central + South Ethiopia (2023). Re-assign its units by zone (3rd-from-last name part) to today's regions.
SNNPR_ZONES = {
    **dict.fromkeys(["sidama"], "sidama"),
    **dict.fromkeys(["gurage", "guraghe", "eastgurage", "hadiya", "kembata", "kembatatembaro", "kembatatibaro", "silltie",
                     "siltie", "alaba", "halaba", "yem", "yemspecial", "tembaro", "kebena", "mareko"],
                    "centralethiopia"),
    **dict.fromkeys(["wolayita", "welayta", "wolaita", "gamo", "gofa", "gamogofa", "gedeo", "southomo", "konso", "burji", "amaro", "alle",
                     "derashe", "basketo", "segen"], "southethiopia"),
    **dict.fromkeys(["benchmaji", "benchsheko", "mirabomo", "westomo", "dawro", "dawuro", "kefa", "keffa", "sheka",
                     "konta", "kontaspecial"], "southwestethiopia"),
}

# Current Ethiopian region p-codes for the regions SNNPR was split into
SNNPR_REGION_CODE = {"centralethiopia": "ET07", "southethiopia": "ET08", "southwestethiopia": "ET11", "sidama": "ET16"}

def norm(col):
    """lowercase (first, so upper-case accents like OUADDAÏ are caught), strip accents/punctuation/spaces and generic words so names line up across sources."""
    c = F.translate(F.lower(col), "áàâäãéèêëíìîïóòôöõúùûüçñ'’`-/", "aaaaaeeeeiiiiooooouuuucn")
    c = F.regexp_replace(c, r"\b(region|state|county|province)\b", "")
    return F.regexp_replace(c, r"[^a-z]", "")

# COMMAND ----------

@dlt.table(comment="COD admin-1 areas for every country in scope (src/countries.py), with a normalized name for matching")
@dlt.expect_or_fail("has_code", "admin1_code IS NOT NULL")
def admin1():
    a = spark.read.table(f"{B}.admin1")
    # keep the current boundary version (reference_period_end is null)
    a = a.where(F.col("reference_period_end").isNull())
    return a.select(
        F.col("location_code"),
        F.col("code").alias("admin1_code"),
        F.col("name").alias("admin1_name"),
        norm(F.col("name")).alias("admin1_norm"),
    ).dropDuplicates(["admin1_code"])

# COMMAND ----------

# Fallback ISO2 -> ISO3 for the first snapshots; newer snapshot files carry an iso3 column (src/fewsnet_snapshot.py)
ISO3 = {"SO": "SOM", "ET": "ETH", "KE": "KEN", "SS": "SSD"}
SCENARIO = {"Current Situation": "current", "Near Term Projection": "near_term", "Medium Term Projection": "medium_term"}

@dlt.table(comment="FEWS NET IPC-compatible classifications, one row per unit × scenario × period")
@dlt.expect_or_drop("valid_phase", "phase BETWEEN 1 AND 5")
@dlt.expect_or_drop("has_period", "period_start IS NOT NULL")
@dlt.expect("period_order", "period_end IS NULL OR period_end >= period_start")
def fewsnet_units():
    f = spark.read.table(f"{B}.fewsnet_raw")
    scen = F.create_map([F.lit(x) for kv in SCENARIO.items() for x in kv])
    iso = F.create_map([F.lit(x) for kv in ISO3.items() for x in kv])
    snnpr = F.create_map([F.lit(x) for kv in SNNPR_ZONES.items() for x in kv])
    # DR Congo's country name contains commas ("..., Democratic Republic of the Congo, Congo, The Democratic Republic
    # of the"); collapse it so the admin-1 name is again the second-to-last part
    full = F.regexp_replace("geographic_unit_full_name",
                            r", Democratic Republic of the Congo, Congo, The Democratic Republic of the$", ", DR Congo")
    parts = F.split(full, ", ")
    f = (
        f.where(F.col("unit_type").isin("fsc_admin", "fsc_admin_lhz"))
        .withColumn("scenario", scen[F.trim("scenario_name")])
        .where(F.col("scenario").isNotNull())
        .withColumn("location_code", F.coalesce(F.col("iso3"), iso[F.col("country_code")]))
        .withColumn("fewsnet_admin1", F.element_at(parts, -2))
        .withColumn("fewsnet_admin1_norm", norm(F.col("fewsnet_admin1")))
        .withColumn("fewsnet_admin2_norm", norm(F.element_at(parts, -3)))
        .withColumn("_zone_region", snnpr[norm(F.element_at(parts, -3))])
        .withColumn("fewsnet_admin1_norm",
                    F.when((F.col("fewsnet_admin1_norm") == "snnpr") & F.col("_zone_region").isNotNull(),
                           F.col("_zone_region")).otherwise(F.col("fewsnet_admin1_norm")))
        .withColumn("phase", F.col("value").cast("double"))
        .withColumn("period_start", F.to_date(F.substring("projection_start", 1, 10)))
        .withColumn("period_end", F.to_date(F.substring("projection_end", 1, 10)))
        .withColumn("reporting_date", F.to_date(F.substring("reporting_date", 1, 10)))
        .withColumn("with_assistance", F.coalesce(F.col("is_allowing_for_assistance").cast("boolean"), F.lit(False)))
        .where(~((F.col("location_code") == "KEN") & F.col("fewsnet_admin1_norm").isin(KE_OLD_PROVINCES)))
    )
    # one row per unit/scenario/period/report: prefer the standard classification over the "allowing for assistance"
    # variant. reporting_date stays in the key: FEWS NET re-issues projections for the same period in later
    # monthly updates, and the Day 8 benchmark must only use the version that existed at forecast time.
    w = W.partitionBy("fnid", "scenario", "period_start", "reporting_date").orderBy(F.col("with_assistance").asc(),
                                                                  F.col("id").cast("long").desc())
    return (
        f.withColumn("_rn", F.row_number().over(w)).where("_rn = 1")
        .select("location_code", "fnid", "geographic_unit_full_name", "fewsnet_admin1", "fewsnet_admin1_norm",
                "fewsnet_admin2_norm",
                "scenario", "period_start", "period_end", "reporting_date", "classification_scale", "phase")
    )

# COMMAND ----------

def _admin2_lookup():
    """Current admin-2 names -> their admin-1, keeping only names that are unique within a country."""
    a2 = (spark.read.table(f"{B}.admin2").where(F.col("reference_period_end").isNull())
          .select("location_code", norm(F.col("name")).alias("a2_norm"), F.col("admin1_code").alias("a2_admin1")))
    uniq = a2.groupBy("location_code", "a2_norm").agg(F.countDistinct("a2_admin1").alias("_n"),
                                                      F.first("a2_admin1").alias("a2_admin1"))
    return uniq.where("_n = 1").drop("_n")


def _fewsnet_with_pcode():
    """Match each FEWS NET unit to a current admin-1 p-code, in this order:
    1. its admin-1 name (second-to-last part of the full name) = a COD admin-1 name;
    2. the same via NAME_OVERRIDES (spelling differences);
    3. that name is an admin-2 name (e.g. Uganda and Malawi, where COD admin-1 is a region and FEWS NET's is a
       district; Burundi after the 2025 reform) -> its admin-1;
    4. the third-to-last part is an admin-2 name (e.g. Burkina Faso's provinces under its 2025 regions) -> its admin-1.
    """
    u = dlt.read("fewsnet_units")
    a = dlt.read("admin1")
    ov = spark.createDataFrame([(k[0], k[1], v) for k, v in NAME_OVERRIDES.items()],
                               "location_code string, fewsnet_admin1_norm string, override_norm string")
    u = u.join(ov, ["location_code", "fewsnet_admin1_norm"], "left")
    a = a.withColumnRenamed("location_code", "a_loc")
    names = a.select(F.col("a_loc").alias("n_loc"), F.col("admin1_code").alias("n_code"), "admin1_name")
    direct = a.select("a_loc", F.col("admin1_norm").alias("d_norm"), F.col("admin1_code").alias("d_code"))
    via_ov = a.select("a_loc", F.col("admin1_norm").alias("o_norm"), F.col("admin1_code").alias("o_code"))
    a2 = _admin2_lookup().withColumnRenamed("location_code", "b_loc")
    a2_from_1 = a2.select("b_loc", F.col("a2_norm").alias("e_norm"), F.col("a2_admin1").alias("e_code"))
    a2_from_2 = a2.select("b_loc", F.col("a2_norm").alias("f_norm"), F.col("a2_admin1").alias("f_code"))
    u = (u.join(direct, (u.location_code == direct.a_loc) & (u.fewsnet_admin1_norm == direct.d_norm), "left").drop("a_loc")
          .join(via_ov, (u.location_code == via_ov.a_loc) & (u.override_norm == via_ov.o_norm), "left").drop("a_loc")
          .join(a2_from_1, (u.location_code == a2_from_1.b_loc) & (u.fewsnet_admin1_norm == a2_from_1.e_norm), "left")
          .drop("b_loc")
          .join(a2_from_2, (u.location_code == a2_from_2.b_loc) & (u.fewsnet_admin2_norm == a2_from_2.f_norm), "left")
          .drop("b_loc"))
    u = (u.withColumn("admin1_code", F.coalesce("d_code", "o_code", "e_code", "f_code"))
          .withColumn("match_method", F.when(F.col("d_code").isNotNull(), "admin1")
                      .when(F.col("o_code").isNotNull(), "admin1_override")
                      .when(F.col("e_code").isNotNull(), "admin2_name")
                      .when(F.col("f_code").isNotNull(), "admin2_parent")))
    u = (u.join(names, (u.location_code == names.n_loc) & (u.admin1_code == names.n_code), "left")
           .drop("n_loc", "n_code"))
    return u.drop("d_norm", "d_code", "o_norm", "o_code", "e_norm", "e_code", "f_norm", "f_code")

@dlt.table(comment="FEWS NET admin-1 names that did not match a COD p-code; add NAME_OVERRIDES until empty")
def fewsnet_unmatched():
    return (_fewsnet_with_pcode().where(F.col("admin1_code").isNull())
            .groupBy("location_code", "fewsnet_admin1").agg(F.count("*").alias("rows"),
                                                            F.min("period_start").alias("first_seen"),
                                                            F.max("period_start").alias("last_seen")))

@dlt.table(comment="FEWS NET per admin-1 × scenario × period × report: share of units in Phase 3+; label = share >= 0.2")
@dlt.expect_or_drop("matched_pcode", "admin1_code IS NOT NULL")
@dlt.expect("enough_units", "n_units >= 1")
def fewsnet_admin1():
    u = _fewsnet_with_pcode()
    # reporting_date can be missing on old rows; fall back to period_start so the key stays complete
    u = u.withColumn("reporting_date", F.coalesce("reporting_date", "period_start"))
    return (u.groupBy("location_code", "admin1_code", "admin1_name", "scenario", "period_start", "period_end",
                      "reporting_date")
            .agg(F.count("*").alias("n_units"),
                 F.avg((F.col("phase") >= 3).cast("double")).alias("share_units_phase3plus"),
                 F.max("phase").alias("max_phase"),
                 F.avg("phase").alias("mean_phase"))
            .withColumn("phase3plus", F.col("share_units_phase3plus") >= 0.2))

# COMMAND ----------

def _fix_placeholder_admin1(df):
    """HAPI files areas whose old admin-1 no longer exists under '<ISO3>-XXX' with the old name, e.g. Burkina Faso's
    Est, Sahel and Boucle du Mouhoun after the 2025 reform (most of the country's ACLED events). Match those rows by
    name to a current admin-1, with the same NAME_OVERRIDES as the FEWS NET labels."""
    a = (spark.read.table(f"{B}.admin1").where(F.col("reference_period_end").isNull())
         .select(F.col("location_code").alias("_ploc"), norm(F.col("name")).alias("_pnorm"), F.col("code").alias("_pcode"))
         .dropDuplicates(["_ploc", "_pnorm"]))
    ov = F.create_map([F.lit(x) for (loc, n), t in NAME_OVERRIDES.items() for x in (f"{loc}|{n}", t)])
    n = norm(F.col("admin1_name"))
    df = df.withColumn("_pkey", F.coalesce(ov[F.concat_ws("|", "location_code", n)], n))
    df = df.join(a, (df.location_code == a._ploc) & (df._pkey == a._pnorm), "left")
    return (df.withColumn("admin1_code", F.when(F.col("admin1_code").endswith("-XXX") & F.col("_pcode").isNotNull(),
                                                F.col("_pcode")).otherwise(F.col("admin1_code")))
              .drop("_pkey", "_ploc", "_pnorm", "_pcode"))


@dlt.table(comment="HDX HAPI IPC (2021+): population fraction in Phase 3+ per admin-1 × period × type")
@dlt.expect_or_drop("valid_fraction", "frac_phase3plus BETWEEN 0 AND 1")
def ipc_admin1():
    i = _fix_placeholder_admin1(spark.read.table(f"{B}.ipc"))
    return (i.where((F.col("admin_level") == 1) & (F.col("ipc_phase") == "3+"))
            .select("location_code", "admin1_code", "admin1_name",
                    F.regexp_replace("ipc_type", " ", "_").alias("ipc_type"),
                    F.to_date("reference_period_start").alias("period_start"),
                    F.to_date("reference_period_end").alias("period_end"),
                    F.col("population_in_phase").alias("pop_phase3plus"),
                    F.col("population_fraction_in_phase").alias("frac_phase3plus"))
            .withColumn("phase3plus", F.col("frac_phase3plus") >= 0.2)
            .dropDuplicates(["admin1_code", "ipc_type", "period_start"]))

# COMMAND ----------

# HDX (WFP) district codes that predate a boundary reform. Exact codes win over the HAPI admin-2 lookup, because
# some old codes were reused for a different place (Mali's ML0901 was Bamako, it is now a Taoudenni district).
DISTRICT_ADMIN1 = {
    "ML0901": "ML20",                                                   # Bamako (9 CHIRPS cells)
    # Madagascar 2021: Vatovavy-Fitovinany (MG23) split; Ambatosoa (MG34) carved from Analanjirofo (MG32)
    "MG23206": "MG26", "MG23207": "MG26", "MG23209": "MG26",            # Ifanadiana, Nosy-Varika, Mananjary
    "MG23210": "MG27", "MG23211": "MG27", "MG23212": "MG27",            # Manakara, Ikongo, Vohipeno
    "MG32303": "MG34", "MG32304": "MG34",                               # Maroantsetra, Mananara-Avaratra
}
# Code prefixes of old regions/provinces -> current admin-1 (whole old unit to one new one; approximate where split).
DISTRICT_PREFIX_ADMIN1 = {
    # Burkina Faso 2025: the three regions that were split go to the region holding the old capital, the same rule
    # the FEWS NET labels use (NAME_OVERRIDES); the regions that survived kept their codes and match directly
    "BF46": "BF62", "BF52": "BF63", "BF56": "BF64",                     # Boucle du Mouhoun, Est, Sahel
    # Burundi 2025: 18 provinces -> 5. HDX numbers the old provinces alphabetically, then Bujumbura Mairie and
    # Rumonge (checked against the number of communes in each)
    "BDI001": "BI2", "BDI002": "BI2", "BDI005": "BI2", "BDI017": "BI2",  # Bubanza, Bujumbura Rural, Cibitoke, Mairie
    "BDI006": "BI5", "BDI007": "BI5", "BDI011": "BI5", "BDI013": "BI5",  # Gitega, Karuzi, Muramvya, Mwaro
    "BDI008": "BI4", "BDI009": "BI4", "BDI014": "BI4",                  # Kayanza, Kirundo, Ngozi
    "BDI004": "BI1", "BDI012": "BI1", "BDI016": "BI1",                  # Cankuzo, Muyinga, Ruyigi
    "BDI003": "BI3", "BDI010": "BI3", "BDI015": "BI3", "BDI018": "BI3",  # Bururi, Makamba, Rutana, Rumonge
}


def _with_admin1(r):
    """District p-code (HDX WFP files) -> current admin-1 via HAPI admin-2 metadata, with the fixes above. The HDX
    files also still use pre-2023 Ethiopian codes for some former-SNNPR zones: ET16xx -> Sidama (ET16); the rest of
    ET07xx -> South Ethiopia (ET08), since the zones that moved to Central and South West Ethiopia match directly."""
    a2 = (spark.read.table(f"{B}.admin2").where(F.col("reference_period_end").isNull())
          .select(F.col("code").alias("PCODE"), F.col("admin1_code").alias("a2_admin1")).dropDuplicates(["PCODE"]))
    exact = F.create_map([F.lit(x) for kv in DISTRICT_ADMIN1.items() for x in kv])
    return (r.join(a2, "PCODE", "left")
             .withColumn("admin1_code", F.coalesce(
                 exact[F.col("PCODE")],
                 "a2_admin1",
                 F.when(F.col("PCODE").startswith("ET16"), F.lit("ET16")),
                 F.when(F.col("PCODE").startswith("ET07"), F.lit("ET08")),
                 *[F.when(F.col("PCODE").startswith(old), F.lit(new)) for old, new in DISTRICT_PREFIX_ADMIN1.items()]))
             .drop("a2_admin1"))


@dlt.table(comment="Monthly vegetation (NDVI) per admin-1 (2010 onward, HDX MODIS): district values weighted by pixel count")
@dlt.expect_or_drop("has_admin1", "admin1_code IS NOT NULL")
@dlt.expect("plausible_ndvi_anomaly", "ndvi_anomaly_pct BETWEEN 0 AND 500")
def ndvi_admin1_month():
    v = _with_admin1(spark.read.table(f"{B}.ndvi_hdx").withColumn("date", F.to_date("date")))
    wgt = F.coalesce(F.col("n_pixels").cast("double"), F.lit(1.0))
    wavg = lambda c: F.sum(F.col(c).cast("double") * wgt) / F.sum(F.when(F.col(c).isNotNull(), wgt))
    # average the month's dekads (NDVI changes slowly, so the mean is a stable monthly value)
    return (v.withColumn("month", F.trunc("date", "month"))
            .groupBy("location_code", "admin1_code", "month")
            .agg(wavg("vim").alias("ndvi"), wavg("vim_avg").alias("ndvi_lta"),
                 wavg("viq").alias("ndvi_anomaly_pct"), F.countDistinct("PCODE").alias("n_admin2")))


@dlt.table(comment="Monthly rainfall per admin-1 (2010 onward, HDX CHIRPS): district values weighted by pixel count")
@dlt.expect_or_drop("has_admin1", "admin1_code IS NOT NULL")
@dlt.expect("plausible_rain", "rainfall_mm BETWEEN 0 AND 2000")
def rainfall_admin1_month():
    # The dekad starting on the 21st carries the 1- and 3-month rolling totals for the calendar month just ending.
    r = (spark.read.table(f"{B}.rainfall_hdx")
         .withColumn("date", F.to_date("date"))
         .where((F.dayofmonth("date") == 21) & (F.col("version") == "final")))
    r = _with_admin1(r)
    wgt = F.coalesce(F.col("n_pixels").cast("double"), F.lit(1.0))
    wavg = lambda c: F.sum(F.col(c).cast("double") * wgt) / F.sum(F.when(F.col(c).isNotNull(), wgt))
    return (r.withColumn("month", F.trunc("date", "month"))
            .groupBy("location_code", "admin1_code", "month")
            .agg(wavg("r1h").alias("rainfall_mm"),
                 wavg("r1h_avg").alias("rainfall_lta_mm"),
                 wavg("r1q").alias("rainfall_anomaly_pct"),
                 wavg("r3h").alias("rainfall_3m_mm"),
                 wavg("r3q").alias("rainfall_3m_anomaly_pct"),
                 F.count("*").alias("n_admin2")))

# COMMAND ----------

STAPLES = ["cereals and tubers", "pulses and nuts", "oil and fats"]

@dlt.table(comment="Monthly staple-price changes per admin-1 (median across market × commodity series, log scale)")
@dlt.expect_or_drop("has_admin1", "admin1_code IS NOT NULL")
def prices_admin1_month():
    p = (_fix_placeholder_admin1(spark.read.table(f"{B}.food_prices"))
         .where(F.col("commodity_category").isin(STAPLES) & (F.col("price_type") == "Retail")
                & F.col("price_flag").startswith("actual") & (F.col("price") > 0))
         .withColumn("month", F.trunc(F.to_date("reference_period_start"), "month"))
         .groupBy("location_code", "admin1_code", "market_code", "commodity_code", "unit", "currency_code", "month")
         .agg(F.avg("price").alias("price")))
    s = W.partitionBy("market_code", "commodity_code", "unit", "currency_code").orderBy("month")
    p = (p.withColumn("lp", F.log("price"))
          .withColumn("prev_month", F.lag("month", 1).over(s))
          .withColumn("lp_1", F.lag("lp", 1).over(s))
          .withColumn("lp_12", F.lag("lp", 12).over(s))
          .withColumn("month_12", F.lag("month", 12).over(s))
          # only compare against the actual previous month / same month last year (gaps make lags lie)
          .withColumn("mom", F.when(F.months_between("month", "prev_month") == 1, F.col("lp") - F.col("lp_1")))
          .withColumn("yoy", F.when(F.months_between("month", "month_12") == 12, F.col("lp") - F.col("lp_12"))))
    return (p.groupBy("location_code", "admin1_code", "month")
            .agg(F.percentile_approx("mom", 0.5).alias("staple_logprice_mom"),
                 F.percentile_approx("yoy", 0.5).alias("staple_logprice_yoy"),
                 F.countDistinct("market_code").alias("n_markets"),
                 F.count("*").alias("n_series")))

# COMMAND ----------

def _remap_snnpr(df):
    """HAPI files every former-SNNPR zone under ET07 'Central Ethiopia' (zones without a current code get admin2_code
    'ET07-XXX'), so South Ethiopia's events landed in Central Ethiopia. Re-assign each zone by name to its current
    region (same zone list as the FEWS NET fix above)."""
    zone_region = F.create_map([F.lit(x) for kv in SNNPR_ZONES.items() for x in kv])
    region_code = F.create_map([F.lit(x) for kv in SNNPR_REGION_CODE.items() for x in kv])
    new_code = region_code[zone_region[norm(F.col("admin2_name"))]]
    fix = (F.col("location_code") == "ETH") & (F.col("admin1_code") == "ET07") & new_code.isNotNull()
    return df.withColumn("admin1_code", F.when(fix, new_code).otherwise(F.col("admin1_code")))


@dlt.table(comment="Monthly conflict events and fatalities per admin-1 (ACLED via HDX HAPI; attribution required)")
@dlt.expect_or_drop("has_admin1", "admin1_code IS NOT NULL")
@dlt.expect("non_negative", "events_total >= 0 AND fatalities_political_violence >= 0")
def conflict_admin1_month():
    c = spark.read.table(f"{B}.conflict").withColumn("month", F.trunc(F.to_date("reference_period_start"), "month"))
    c = _fix_placeholder_admin1(_remap_snnpr(c))
    # use the most detailed admin level each country reports, to avoid double counting
    lvl = c.groupBy("location_code").agg(F.max("admin_level").alias("use_level"))
    c = c.join(lvl, "location_code").where(F.col("admin_level") == F.col("use_level"))
    # HAPI's event types overlap (civilian targeting is part of political violence), so never sum all rows.
    def by_type(t, col):
        return F.sum(F.when(F.col("event_type") == t, F.coalesce(col, F.lit(0))).otherwise(0))
    return (c.groupBy("location_code", "admin1_code", "month")
            .agg(by_type("political_violence", "events").alias("events_political_violence"),
                 by_type("civilian_targeting", "events").alias("events_civilian_targeting"),
                 by_type("demonstration", "events").alias("events_demonstration"),
                 by_type("political_violence", "fatalities").alias("fatalities_political_violence"))
            .withColumn("events_total", F.col("events_political_violence") + F.col("events_demonstration")))

@dlt.table(comment="Monthly national conflict totals (ACLED via HDX HAPI). Kenya is only published nationally in HAPI.")
@dlt.expect("non_negative", "events_total >= 0 AND fatalities_political_violence >= 0")
def conflict_country_month():
    c = (spark.read.table(f"{B}.conflict").where(F.col("admin_level") == 0)
         .withColumn("month", F.trunc(F.to_date("reference_period_start"), "month")))
    def by_type(t, col):
        return F.sum(F.when(F.col("event_type") == t, F.coalesce(col, F.lit(0))).otherwise(0))
    return (c.groupBy("location_code", "month")
            .agg(by_type("political_violence", "events").alias("events_political_violence"),
                 by_type("demonstration", "events").alias("events_demonstration"),
                 by_type("political_violence", "fatalities").alias("fatalities_political_violence"))
            .withColumn("events_total", F.col("events_political_violence") + F.col("events_demonstration")))


# COMMAND ----------

def _table_exists(name):
    """spark.catalog.tableExists is blocked inside pipelines; resolving the schema (no data read) works."""
    try:
        spark.read.table(name).schema
        return True
    except Exception:
        return False


if _table_exists(f"{B}.idps"):
    @dlt.table(comment="Internally displaced people per admin-1 × month (IOM DTM via HDX HAPI): latest reporting round "
                       "per operation, summed over districts; month = one month after the reference period ends")
    @dlt.expect_or_drop("has_admin1", "admin1_code IS NOT NULL")
    @dlt.expect("non_negative", "idps >= 0")
    def idps_admin1_month():
        d = _fix_placeholder_admin1(_remap_snnpr(spark.read.table(f"{B}.idps").where(F.col("admin_level") >= 1)))
        # dated one month after the reference period ends: DTM rounds are published with a lag, and a forecast
        # issued at t must not use a round that wasn't out yet
        d = d.withColumn("month", F.trunc(F.add_months(F.to_date(
            F.coalesce("reference_period_end", "reference_period_start")), 1), "month"))
        # within one round, sum districts; across overlapping operations/assessment types in a month, keep the largest
        rnd = (d.groupBy("location_code", "admin1_code", "operation", "assessment_type", "reporting_round", "month")
                .agg(F.sum(F.col("population").cast("double")).alias("pop")))
        w = W.partitionBy("admin1_code", "operation", "assessment_type", "month").orderBy(F.col("reporting_round").desc())
        rnd = rnd.withColumn("_rn", F.row_number().over(w)).where("_rn = 1")
        return (rnd.groupBy("location_code", "admin1_code", "month")
                   .agg(F.max("pop").alias("idps"), F.countDistinct("operation").alias("n_operations")))
